# SPDX-License-Identifier: Apache-2.0
"""Table 2 benchmark: throughput of one system at one concurrency C on the S192 prompts,
offline vLLM engine.

The paper measured every Table 2 cell this way (the same engine arguments, order and
timing as its harness):

* One engine per (system, C, pass): ``vllm.LLM(**engine)`` with ``max_num_seqs = C`` and
  prefix caching off (``systems.yaml`` ``common.engine`` plus the system's ``engine``
  keys and speculative config).
* Warm-up, not timed: the first C prompts of the first fold, 128 tokens, EOS ignored,
  greedy.
* For each thinking mode (``on`` then ``off``), the four 48-prompt folds run back to
  back. The fold order is shuffled with ``random.Random(f"{seed}/folds/{mode}")``.
  Inside a fold, the prompts (two copies of each at C = 32, so every run has at least
  three full waves) are shuffled with ``random.Random(f"{seed}/{fold}")`` and submitted
  in one ``generate()`` call: continuous admission, the engine keeps at most C requests
  active.
* Greedy decoding, at most 256 new tokens, EOS honored.
* Full-wall throughput of a mode = sum of emitted tokens / sum of the ``generate()``
  wall times over its four folds (prefill and the final drain included).
* A Table 2 cell is the mean over four passes with seeds 1, 2, 3 and 4, each in a fresh
  engine. Within a C, the paper ran the systems in a fixed order and then in the reverse
  order, twice (pass p uses seed p for every system).

Usage::

  python bench.py --system uno-half --conc 1 --seed 1 --prompts S192_DIR --out
  results/uno-half-c01-s1.json
  python bench.py --report results/*.json            # tok/s per (system, C, mode) next
  to expected.json

``S192_DIR`` holds ``s192_fold{0..3}_{on,off}.jsonl`` (prompts.py writes them, see
prompts.md). ``--target`` and ``--draft`` point at local copies of the verifier and of
the drafter's checkpoint. The environment variables of ``systems.yaml`` (``common.env``
and the system's ``env``) are set before vLLM is imported. Only the offline engine is
supported: the paper did not time an HTTP server, and a server would add its own
overhead to every cell.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WARMUP_TOKENS = 128


def load_yaml(path):
    import yaml

    return yaml.safe_load(Path(path).read_text())


def engine_kwargs(systems, name, conc, target=None, draft=None):
    common, sysd = systems["common"], systems["systems"][name]
    kw = dict(common["engine"])
    kw.update(sysd.get("engine") or {})
    if target:  # a local copy of the verifier at the pinned revision
        kw["model"] = target
    else:
        kw["model"] = common["target"]["model"]
        kw["revision"] = common["target"].get("revision")
    kw["max_num_seqs"] = conc
    spec = sysd.get("speculative_config")
    if spec:
        spec = dict(spec)
        if (
            draft
        ):  # a local copy of the drafter's checkpoint (no Hugging Face revision to pin)
            spec["model"] = draft
            spec.pop("revision", None)
        k = spec.get("num_speculative_tokens")
        if isinstance(k, dict):  # a fixed K per engine, chosen by C (DFlash2, MTP)
            spec["num_speculative_tokens"] = k[conc]
        spec.setdefault("draft_sample_method", "greedy")
        kw["speculative_config"] = spec
        kw.setdefault("per_request_spec_decode_metrics", "summary")
    return kw


def set_env(systems, name):
    """The environment of systems.yaml (common.env, then the system's env), before vLLM
    is imported."""
    env = dict(systems["common"].get("env") or {})
    env.update(systems["systems"][name].get("env") or {})
    for k, v in env.items():
        if os.environ.get(k, str(v)) != str(v):
            print(
                f"bench.py: {k}={os.environ[k]!r} in the environment, systems.yaml "
                f"sets {v!r}",
                file=sys.stderr,
            )
        os.environ[k] = str(v)
    return env


def fold_order(seed, mode):
    folds = list(range(4))
    random.Random(f"{seed}/folds/{mode}").shuffle(folds)
    return folds


def load_fold(prompts_dir, fold, mode, conc, seed):
    rows = [
        json.loads(x)
        for x in (Path(prompts_dir) / f"s192_fold{fold}_{mode}.jsonl").open()
    ]
    if conc == 32:
        rows = rows * 2
    random.Random(f"{seed}/{fold}").shuffle(rows)
    return rows


def spec_counters(llm):
    out = {}
    for m in llm.get_metrics():
        if m.name in (
            "vllm:spec_decode_num_drafts",
            "vllm:spec_decode_num_accepted_tokens",
        ):
            out[m.name] = getattr(m, "value", 0)
    return out


def gpu_info():
    q = (
        subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,driver_version,clocks.max.sm",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
        )
        .stdout.strip()
        .splitlines()
    )
    return q[0] if q else None


def run(a):
    systems = load_yaml(a.systems)
    env = set_env(systems, a.system)
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    kw = engine_kwargs(systems, a.system, a.conc, a.target, a.draft)
    t0 = time.time()
    llm = LLM(**kw)
    t_loaded = time.time()
    modes = a.modes.split(",")
    keep = [int(x) for x in a.folds.split(",")]
    order = [(m, f) for m in modes for f in fold_order(a.seed, m) if f in keep]
    warm = load_fold(a.prompts, order[0][1], order[0][0], a.conc, a.seed)[: a.conc]
    llm.generate(
        [TokensPrompt(prompt_token_ids=r["prompt_ids"]) for r in warm],
        SamplingParams(
            temperature=0.0,
            max_tokens=WARMUP_TOKENS,
            ignore_eos=True,
            skip_special_tokens=False,
        ),
        use_tqdm=False,
    )
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=a.max_tokens,
        ignore_eos=False,
        skip_special_tokens=False,
    )
    folds = []
    for mode, fold in order:
        rows = load_fold(a.prompts, fold, mode, a.conc, a.seed)
        before = spec_counters(llm)
        t = time.perf_counter()
        outs = llm.generate(
            [TokensPrompt(prompt_token_ids=r["prompt_ids"]) for r in rows],
            sp,
            use_tqdm=False,
        )
        wall = time.perf_counter() - t
        after = spec_counters(llm)
        lens = [len(o.outputs[0].token_ids) for o in outs]
        f = dict(
            mode=mode,
            fold=fold,
            requests=len(rows),
            ids=sum(lens),
            wall=wall,
            tok_s=sum(lens) / wall,
            cap_hits=sum(n >= a.max_tokens for n in lens),
            drafts=after.get("vllm:spec_decode_num_drafts", 0)
            - before.get("vllm:spec_decode_num_drafts", 0),
            accepted=(
                after.get("vllm:spec_decode_num_accepted_tokens", 0)
                - before.get("vllm:spec_decode_num_accepted_tokens", 0)
            ),
        )
        if a.keep_ids:
            f["outputs"] = [
                dict(
                    row=r["row"],
                    ids=list(o.outputs[0].token_ids),
                    finish=o.outputs[0].finish_reason,
                )
                for r, o in zip(rows, outs)
            ]
        folds.append(f)
        print(
            json.dumps(
                {
                    k: (round(v, 3) if isinstance(v, float) else v)
                    for k, v in f.items()
                    if k != "outputs"
                }
            ),
            flush=True,
        )
    summary = {}
    for mode in modes:
        fs = [f for f in folds if f["mode"] == mode]
        ids, wall = sum(f["ids"] for f in fs), sum(f["wall"] for f in fs)
        drafts, acc = sum(f["drafts"] for f in fs), sum(f["accepted"] for f in fs)
        summary[mode] = dict(
            full_wall_tok_s=round(ids / wall, 2),
            ids=ids,
            wall=round(wall, 3),
            tau=round(1 + acc / drafts, 4) if drafts else None,
            cap_share=round(
                sum(f["cap_hits"] for f in fs) / sum(f["requests"] for f in fs), 4
            ),
        )
    res = dict(
        system=a.system,
        conc=a.conc,
        seed=a.seed,
        max_tokens=a.max_tokens,
        folds_run=keep,
        engine=kw,
        env=env,
        summary=summary,
        folds=folds,
        gpu=gpu_info(),
        vllm=vllm.__version__,
        load_s=round(t_loaded - t0, 1),
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res) + "\n")
    print(json.dumps(dict(out=a.out, summary=summary)), flush=True)


def report(paths, expected_path):
    exp = json.loads(Path(expected_path).read_text())
    cells = {}
    for p in paths:
        r = json.loads(Path(p).read_text())
        if sorted(r.get("folds_run", [0, 1, 2, 3])) != [0, 1, 2, 3]:
            print(f"{p}: skipped, it ran folds {r['folds_run']} only")
            continue
        for mode, s in r["summary"].items():
            cells.setdefault((r["system"], r["conc"], mode), []).append(
                s["full_wall_tok_s"]
            )
    print("| system | C | mode | passes | measured tok/s | paper tok/s | change |")
    print("|---|---:|---|---:|---:|---:|---:|")
    for (name, c, mode), v in sorted(cells.items()):
        mean = sum(v) / len(v)
        block = exp.get(f"thinking_{mode}", {}).get(name) or exp["appendix_only"].get(
            name, {}
        ).get(f"thinking_{mode}")
        ref = None
        if block:
            ref = (block.get("cells") or block).get(str(c), {}).get("tok_s")
        change = f"{100 * (mean / ref - 1):+.1f}%" if ref else "n/a"
        print(
            f"| {name} | {c} | {mode} | {len(v)} | {mean:.1f} | "
            f"{ref if ref else 'n/a'} | {change} |"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--system", help='a key of systems.yaml "systems"')
    ap.add_argument("--conc", type=int, help="C: 1, 2, 4, 8, 16 or 32")
    ap.add_argument(
        "--seed", type=int, default=1, help="pass seed (the paper ran seeds 1-4)"
    )
    ap.add_argument(
        "--modes",
        default="on,off",
        help="thinking modes in run order (the paper: on,off)",
    )
    ap.add_argument("--prompts", help="directory with s192_fold{0..3}_{on,off}.jsonl")
    ap.add_argument("--systems", default=str(HERE / "systems.yaml"))
    ap.add_argument(
        "--target",
        help="a local copy of the verifier "
        "(default: the systems.yaml repo at its revision)",
    )
    ap.add_argument(
        "--draft",
        help="a local copy of the drafter's checkpoint "
        "(default: the systems.yaml model)",
    )
    ap.add_argument(
        "--folds",
        default="0,1,2,3",
        help="folds to run, for a quick check (the paper ran all four)",
    )
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument(
        "--keep-ids", action="store_true", help="store every output token id in --out"
    )
    ap.add_argument("--out")
    ap.add_argument(
        "--report",
        nargs="+",
        metavar="RESULT_JSON",
        help="summarize results against expected.json",
    )
    ap.add_argument("--expected", default=str(HERE / "expected.json"))
    a = ap.parse_args()
    if a.report:
        return report(a.report, a.expected)
    if not (a.system and a.conc and a.prompts and a.out):
        ap.error("--system, --conc, --prompts and --out are required to run")
    run(a)


if __name__ == "__main__":
    sys.exit(main())

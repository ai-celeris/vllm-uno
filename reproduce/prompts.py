# SPDX-License-Identifier: Apache-2.0
"""Rebuild the paper's prompt files, S192 (timing) or dev48 (tuning), and check every
hash against the manifest.

  python prompts.py --set s192  --out S192_DIR  --suite-prompts prompts.jsonl
  python prompts.py --set dev48 --out DEV48_DIR --source-dir DATA_DIR

1. Read the prompt texts, from one of:
   --suite-prompts FILE  the suite's built prompts.jsonl (1,055 rows; its sha256 is
                         checked);
   --source-dir DIR      a folder with the suite's source files (aime.jsonl,
                         gsm8k.jsonl, ...; each sha256 is checked);
   --source-repo CLONE   a git clone of the source repository, read at the pinned
                         commit;
   (none)                the source files fetched from GitHub at the pinned commit. The
                         repository answered 404 on 17 Dec 2026, so this route fails
                         today.
2. Take the prompts the manifest (s192.json or dev48.json) lists, by suite uid or by
source file and id, and check
   the sha256 of each prompt text.
3. Render each prompt as one user turn with the Qwen3.8-27B chat template
(add_generation_prompt; enable_thinking
   True for "on", False for "off"), check the sha256 of the token ids, and write the
   files in the record format of the paper's harness. Check each file's sha256.

The manifests hold no prompt text and no token ids. Rendering needs transformers 5.17.0
(other versions tokenize some multilingual prompts differently) and the tokenizer of
Qwen/Qwen3.8-27B at the pinned revision (--tokenizer gives a local copy).
"""

import argparse
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
# sha256 of each source file at the pinned commit
SOURCE_SHA256 = {
    "aime.jsonl": "e23c996953bf332fe71f4c91b40cb7ecb83f67fbc61cfd9e23e60e10d137c197",
    "gpqa_diamond.jsonl": "8e7534ae8d375529e4a5fc7426746fb7ff94d25a0962210db7cc31948c5c6c88",  # noqa: E501
    "livecodebench.jsonl": "e2aac276f2e27c1d9614f97f3228ec806c41359147c92c453d24afb102f4b5d4",  # noqa: E501
    "gsm8k.jsonl": "d6e4ed6e121ad9a1a1c0d9a4c365da4345b6164ceb72b35cb9d47873f80bca60",
    "humaneval.jsonl": "dcc3cc9cb881156eb5c39c3f42d74b0a7c1ea7b2625d95b2efc6d3b702ff4137",  # noqa: E501
    "mbpp.jsonl": "dd78c86e842f753de2bb2e49ca75a70e33a678fa973c99050592669290db1852",
    "math500.jsonl": "66d568493a4cfad878e1fce29e30e0c1d61eb210e3505188e037a36d0e76dd51",
    "mt-bench.jsonl": "c5f238d4fed95f52b21cb85b0ac561995c14bb7bf21607eb550c70dc90b732ed",  # noqa: E501
    "aime26.jsonl": "42467172ace18d3d7787c31b6386e194c88ef952840188104e5f48c7ba8391d5",
    "bfcl.jsonl": "ebf36d02d436f55ba5af07942556f6df6109ae15d6c426a32cb513b9509bfbc4",
    "swe-bench-pro.jsonl": "37acb87016332544974d8f719cf9df62b4cf53a3f4745a846f390bf61393c622",  # noqa: E501
    "speed-coding.jsonl": "699d6af7d28fb44028acb9dabfb693117101a8a55f2d6378a97c3581301e5908",  # noqa: E501
    "speed-multilingual.jsonl": "13a7c2d3e8bcaeb7ad18e4d98f351ad8a2e520f89091e7ed196f02a185816f59",  # noqa: E501
    "speed-rag.jsonl": "69fae110a45de149c8c26a4a82848634108146584bf740d8960b293742d9a520",  # noqa: E501
    "speed-qa.jsonl": "cf7c9492c8341661174e3e301227d2ae43361688271cb6e9c48f2ef4cc15a2bb",  # noqa: E501
    "speed-writing.jsonl": "ab593ed22f491ebdcfdaa8c14ea4c7a47d35e29a522911a175db046f69c919e1",  # noqa: E501
    "HumanEval.jsonl": "b310def58c241154c0133408f710636f142ee6778c17f8aafb210ed15c61ab43",  # noqa: E501
    "math_reasoning.jsonl": "4094be0b2e9da2f66100b452d40acdc95d96de80c7841b21735c90147eda821e",  # noqa: E501
    "rag.jsonl": "6a010af92a9f75ed224ff47b809032bb916069aacf05ca86b7a5969204125918",
    "summarization.jsonl": "c29008ab0caf6275c2c572652b6ab7b7d3359846429ced24ff7c6089c0927843",  # noqa: E501
    "tool_call.jsonl": "757b9ad29abae3ced4ea6d7ec816e5dbcba02ff2f7670fad69b2e73b7d60ca58",  # noqa: E501
    "translation.jsonl": "937e4d611827ad83ef50b0554d7b74807b7bf6ea1708a40af02cbbd126e278d0",  # noqa: E501
}
TAIL = {
    "on": "<|im_start|>assistant\n<think>\n",
    "off": "<|im_start|>assistant\n<think>\n\n</think>\n\n",
}


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def read_source(suite, fname, source_dir, source_repo):
    path = f"{suite['source_dir']}/{fname}"
    if source_dir:
        data = (Path(source_dir) / fname).read_bytes()
    elif source_repo:
        data = subprocess.run(
            ["git", "-C", str(source_repo), "show", f"{suite['source_commit']}:{path}"],
            check=True,
            capture_output=True,
        ).stdout
    else:
        url = f"https://raw.githubusercontent.com/{suite['source_repo']}/{suite['source_commit']}/{path}"
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
        except OSError as e:
            sys.exit(
                f"{url}: {e}. The source repository is no longer public; use "
                "--suite-prompts or --source-dir."
            )
    if sha256(data) != SOURCE_SHA256[fname]:
        sys.exit(f"{fname}: sha256 {sha256(data)} != pinned {SOURCE_SHA256[fname]}")
    return {
        str(r["id"]): r["prompt"]
        for r in map(json.loads, data.decode("utf-8").splitlines())
        if r
    }


def read_suite_prompts(suite, path):
    data = Path(path).read_bytes()
    if sha256(data) != suite["prompts_jsonl_sha256"]:
        sys.exit(f"{path}: sha256 {sha256(data)} != {suite['prompts_jsonl_sha256']}")
    return {
        r["uid"]: r["prompt"]
        for r in map(json.loads, data.decode("utf-8").splitlines())
    }


def render(tok, prompt, mode):
    ids = tok.apply_chat_template(
        [dict(role="user", content=prompt)],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=(mode == "on"),
    )
    ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
    if not tok.decode(ids).endswith(TAIL[mode]):
        raise SystemExit(f"rendered prompt does not end with the thinking-{mode} tail")
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--out", required=True, help="folder for the prompt files")
    ap.add_argument(
        "--set",
        default="s192",
        choices=("s192", "dev48"),
        help="which set (default s192)",
    )
    ap.add_argument(
        "--manifest", help="manifest file (default: <set>.json next to this script)"
    )
    src = ap.add_mutually_exclusive_group()
    src.add_argument(
        "--suite-prompts", help="the suite's built prompts.jsonl (1,055 rows)"
    )
    src.add_argument(
        "--source-dir", type=Path, help="a folder with the suite's source files"
    )
    src.add_argument(
        "--source-repo", type=Path, help="a git clone of the source repository"
    )
    ap.add_argument(
        "--tokenizer",
        help="tokenizer folder or repo (default: the manifest repo at its revision)",
    )
    a = ap.parse_args()
    man = json.loads(Path(a.manifest or HERE / f"{a.set}.json").read_text())
    suite, tk = man["suite"], man["tokenizer"]
    pattern = man.get("file_pattern", "s192_fold{fold}_{mode}.jsonl")
    import transformers
    from transformers import AutoTokenizer

    if transformers.__version__ != tk["transformers"]:
        print(
            f"warning: transformers {transformers.__version__}, the hashes were made "
            f"with {tk['transformers']}",
            file=sys.stderr,
        )
    tok = (
        AutoTokenizer.from_pretrained(a.tokenizer)
        if a.tokenizer
        else AutoTokenizer.from_pretrained(tk["repo"], revision=tk["revision"])
    )
    if a.suite_prompts:
        by_uid = read_suite_prompts(suite, a.suite_prompts)
        text = lambda r: by_uid[r["uid"]]  # noqa: E731
    else:
        sources = {
            f: read_source(suite, f, a.source_dir, a.source_repo)
            for f in sorted({r["source_file"] for r in man["rows"]})
        }
        text = lambda r: sources[r["source_file"]][str(r["source_id"])]  # noqa: E731
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bad = 0
    for fold in sorted({r["fold"] for r in man["rows"]}):
        rows = [r for r in man["rows"] if r["fold"] == fold]
        for mode in ("on", "off"):
            recs = []
            for r in rows:
                prompt = text(r)
                if sha256(prompt.encode("utf-8")) != r["prompt_sha256"]:
                    sys.exit(
                        f"{r['uid']}: prompt text sha256 differs from the manifest"
                    )
                ids = render(tok, prompt, mode)
                if (
                    sha256(json.dumps(ids, separators=(",", ":")).encode())
                    != r[mode]["ids_sha256"]
                ):
                    print(
                        f"{r['uid']} ({mode}): token ids differ from the manifest",
                        file=sys.stderr,
                    )
                    bad += 1
                recs.append(
                    dict(
                        row=r["row"],
                        bench=r["benchmark"],
                        split=r["benchmark"],
                        item_id=r["uid"],
                        category=r["category"],
                        think=mode,
                        prompt_ids=ids,
                        response_ids=[],
                    )
                )
            data = "".join(json.dumps(x) + "\n" for x in recs).encode()
            p = out / pattern.format(fold=fold, mode=mode)
            p.write_bytes(data)
            want = man["fold_files"][f"fold{fold}_{mode}"]["sha256"]
            print(
                json.dumps(
                    dict(file=str(p), rows=len(recs), sha256_ok=sha256(data) == want)
                )
            )
            bad += sha256(data) != want
    if bad:
        sys.exit(
            f"{bad} mismatches: the rebuilt prompts are not the paper's {man['name']}"
        )
    print(f"{man['name']} rebuilt; every hash matches the paper's files")


if __name__ == "__main__":
    main()

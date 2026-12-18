<!-- SPDX-License-Identifier: Apache-2.0 -->
# Reproducing Table 2

This folder holds the benchmark behind Table 2 of the paper, its prompt manifests and the paper's numbers.
Install the fork first ([UNO.md](../UNO.md)).
Everything here runs in that environment.

| File | What it is |
|---|---|
| `bench.py` | the Table 2 procedure for one system, load C and seed, with the offline engine (`vllm.LLM`) |
| `systems.yaml` | each system's engine settings, speculative config and K per load, and its `vllm serve` line |
| `expected.json` | every Table 2 cell, thinking on and off, with its four passes, K and acceptance length |
| `prompts.py` | rebuilds the prompt files from the prompt texts and checks every hash |
| `s192.json`, `dev48.json` | the prompt manifests: ids, folds and hashes, with no prompt text |
| `prompts.md` | how the prompts were drawn, and what is and is not redistributed |
| `requirements-lock.txt` | the Python packages the paper's numbers were measured with |

## 1. Rebuild the prompts

Table 2 times 192 prompts (S192), each rendered with thinking on and with thinking off.
The prompt text is not in this repository (see `prompts.md`).
With a copy of the suite's `prompts.jsonl`, or of its source files, run

```bash
python reproduce/prompts.py --set s192 --out s192 --suite-prompts prompts.jsonl
```

It writes `s192/s192_fold{0,1,2,3}_{on,off}.jsonl` and stops if any hash differs from `s192.json`.
It needs transformers 5.17.0 and the verifier's tokenizer at the pinned revision.
`--set dev48` rebuilds the 48 prompts on which the speculation settings were tuned.

## 2. Run the benchmark

One call is one fresh engine for one system, one load C and one seed.

```bash
python reproduce/bench.py --system uno-half --conc 1 --seed 1 --prompts s192 --out results/uno-half-c01-s1.json
```

The systems are `uno-half`, `uno-full`, `dflash2`, `mtp` and `ar`, plus `dflash2-sf` and `uno-half-bf16`.
The loads are 1, 2, 4, 8, 16 and 32.
`--target` and `--draft` point at local copies of the verifier and of the drafter's checkpoint.

A call does this, as the paper's harness did.

1. It starts the engine with `max_num_seqs = C` and prefix caching off, and warms it up with the first C prompts
   (128 tokens, EOS ignored, not timed).
2. It runs the four folds of 48 prompts with thinking on, then the four with thinking off.
   The fold order and the order inside each fold are shuffled from the seed.
   At C = 32 each fold is run as two shuffled copies, so every run has at least three full waves.
3. Each fold is one `generate()` call, so the engine keeps at most C requests running and admits the next prompt as
   soon as one finishes.
   Decoding is greedy, with at most 256 new tokens, and EOS ends a request.
4. The throughput of a mode is the sum of the emitted tokens over the sum of the `generate()` wall times of its four
   folds, prefill and the final drain included.

A Table 2 cell is the mean of four calls with seeds 1, 2, 3 and 4.
Within one load, the paper ran the systems in a fixed order and then in the reverse order, twice, with seed p in
pass p for every system.
The loop below does the same for all five systems in one session.

```bash
systems="uno-full uno-half dflash2 mtp ar"
reversed="ar mtp dflash2 uno-half uno-full"
for c in 1 2 4 8 16 32; do
  for seed in 1 2 3 4; do
    order=$systems; [ $((seed % 2)) -eq 0 ] && order=$reversed
    for s in $order; do
      python reproduce/bench.py --system $s --conc $c --seed $seed --prompts s192 \
        --out results/$s-c$(printf %02d $c)-s$seed.json
    done
  done
done
```

The whole table is 120 calls and takes about 12 hours on one H200.
Every call takes 85% of the GPU's memory (`gpu_memory_utilization` 0.85).

## 3. Compare with the paper

```bash
python reproduce/bench.py --report results/*.json
```

This prints the mean tok/s of each system, load and mode next to the paper's value in `expected.json`.
In the paper the four passes of a cell spread around their mean by at most 0.7% at C1, 1.3% at C2 and C4, 2.4% at
C8, 3.9% at C16 and 1.6% at C32.
Different H200s differed by up to 1.7% between sessions.
So compare the ratios between systems measured in one session, rather than absolute values across GPUs.
On another H200, the paper's stack gave each system within 0.2% to 3.4% below the paper's means, and the ratio of
Uno-Half to DFlash2 within 2.2 points of the paper's.

The output tokens can differ between engine starts at near-tie tokens (UNO.md, "Known behaviour").
The paper's four passes were four engine starts, so the spread above includes this effect.

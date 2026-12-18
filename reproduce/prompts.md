<!-- SPDX-License-Identifier: Apache-2.0 -->
# The prompts: S192 and dev48

Table 2 times every system on **S192**, 192 prompts, each rendered twice, with thinking on and with thinking off.
The speculation settings were tuned on **dev48**, 48 other prompts.
`prompts.py` rebuilds both sets from the prompt texts and checks every hash against `s192.json` or `dev48.json`.

## What is redistributed here

- **Shipped:** the manifests `s192.json` and `dev48.json`, the builder `prompts.py`, and `bench.py`.
  The manifests hold suite ids, source ids, fold assignments and sha256 hashes.
  They hold no prompt text and no token ids.
- **Not shipped: any prompt text or rendered prompt.**
  The 9 science prompts of S192 (and 2 of dev48) come from GPQA diamond (`Idavidrein/gpqa`).
  That dataset is gated, and its terms ask that its questions not be redistributed in plain text.
  This covers the text, the rendered token ids (which decode to the text) and any file that contains them.
  We have not reviewed the licenses of the other sources for redistribution, so we ship no text of theirs either.

So this repository alone cannot rebuild the prompts.
The builder needs a copy of the prompt texts, as described under "Rebuilding".

## Where the prompts come from

- **The suite.** Both sets are drawn from one suite of 1,055 prompts across 22 benchmarks and 7 categories.
  The suite is the seed-42 sample of 50 prompts per benchmark from the evaluation data of the speculators project,
  at commit `40e894037a1ce48033103b0aaf9dbaf6e563b430` of `raviraju1113/speculators`, folder
  `scripts/evaluate/mtp_server_eval/data/`.
  Three duplicate benchmarks were dropped, and a prompt already held by an earlier benchmark was swapped for the
  next unused row.
  The built suite file (`prompts.jsonl`, one user turn per row) has sha256
  `3f5582a1696ade6e96cc351b91835d75d2d2b05f732cfc062ba0d208363c8f00`.
- **The sources** of the 22 benchmarks:

  | Category | Benchmark (suite file) | Original source |
  |---|---|---|
  | math | aime, aime26, gsm8k, math500, math_reasoning | AIME 2024, `MathArena/aime_2026`, `openai/gsm8k`, `HuggingFaceH4/MATH-500`, `RedHatAI/speculator_benchmarks` |
  | science | gpqa | `Idavidrein/gpqa` (diamond) |
  | code | humaneval, HumanEval, livecodebench, mbpp, speed-coding | `openai/openai_humaneval`, `RedHatAI/speculator_benchmarks`, `livecodebench/code_generation_lite` (release_v6), `google-research-datasets/mbpp`, `nvidia/SPEED-Bench` |
  | chat | mt-bench, speed-qa, speed-writing | `HuggingFaceH4/mt_bench_prompts` (first turn), `nvidia/SPEED-Bench` |
  | tool | bfcl, swe-bench-pro, tool_call | `gorilla-llm/Berkeley-Function-Calling-Leaderboard` (v3 AST), `ScaleAI/SWE-bench_Pro`, `RedHatAI/speculator_benchmarks` |
  | rag | rag, speed-rag, summarization | `RedHatAI/speculator_benchmarks`, `nvidia/SPEED-Bench` |
  | multilingual | speed-multilingual, translation | `nvidia/SPEED-Bench`, `RedHatAI/speculator_benchmarks` |

- **S192** is stratified by category in proportion to the suite, with largest-remainder rounding: code 46, math 38,
  chat 27, tool 27, rag 27, multilingual 18 and science 9.
  Within each category the rows are shuffled with `random.Random(f"20261121/{category}")` and taken in order.
  A row is skipped if it is in dev48, if its prompt has more than 4,096 tokens in either rendering, or if its prompt
  equals one of the 48 prompts of an earlier prompt set.
  The chosen rows are dealt round-robin into four folds of 48 prompts, continuing the deal across categories in
  sorted category order.
  Each fold is therefore a stratified sample, within one prompt per category.
  The longest prompt has 3,513 tokens with thinking on and 3,473 with thinking off.
- **dev48** takes 2 prompts per benchmark and 4 more from the rest of the suite, with seed 20261120
  (`random.Random(f"20261120/{benchmark}")` within a benchmark, `random.Random("20261120/extra")` for the rest).
  It excludes the 48 prompts of a held-out evaluation set (seed 20261119), and applies the same 4,096-token and
  earlier-set rules.
  It shares no prompt with S192.

Both draws depend on prompt sets that are not public, so the manifests list the selections themselves rather than
the code that drew them.

## Rendering

Each prompt is a single user turn.
It is rendered with the chat template of `Qwen/Qwen3.8-27B` at revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`,
with transformers 5.17.0 and `add_generation_prompt=True`.

| Mode | Template call | System turn | The prompt ends with |
|---|---|---|---|
| on | `enable_thinking=True` (the template default) | the template's reasoning instructions | `<\|im_start\|>assistant\n<think>\n` |
| off | `enable_thinking=False` | none | `<\|im_start\|>assistant\n<think>\n\n</think>\n\n` |

Other transformers versions can split some multilingual prompts into other tokens.
For example, 5.18.0 tokenizes 13 Thai prompts of the suite differently.
Pin 5.17.0 whenever the ids must match.

Each record has the format of the paper's harness, with the fields `row`, `bench`, `split`, `item_id`, `category`,
`think`, `prompt_ids` and an empty `response_ids`, written with `json.dumps` defaults, one per line.

## What the manifests hold

- the seed, the suite's source and its sha256, and the tokenizer pin;
- per prompt, the fold, the suite row and uid, the benchmark and category, the source file and id, and the sha256
  of the prompt text (UTF-8);
- per prompt and mode, the rendered length and the sha256 of the token ids,
  `sha256(json.dumps(prompt_ids, separators=(',', ':')))`;
- per file, the sha256 of the exact file that the paper's harness read.

## Rebuilding

```bash
python prompts.py --set s192  --out S192_DIR  --suite-prompts prompts.jsonl   # from the suite's built file
python prompts.py --set s192  --out S192_DIR  --source-dir DATA_DIR           # from the suite's source files
python prompts.py --set s192  --out S192_DIR  --source-repo CLONE             # from a clone at 40e89403
python prompts.py --set dev48 --out DEV48_DIR --suite-prompts prompts.jsonl
```

`prompts.py` checks the sha256 of each source file (or of `prompts.jsonl`), of each prompt text, of each rendering
and of each output file, in this order.
It exits non-zero if any check fails.

- From the suite's `prompts.jsonl`, it reproduces all eight S192 files and both dev48 files byte for byte
  (checked on 17 Dec 2026, with transformers 5.17.0).
- Fetching the sources from GitHub, its default, fails today.
  `github.com/raviraju1113/speculators` has answered 404 since at least 17 Dec 2026, and
  `vllm-project/speculators` holds neither the commit nor the data files.

So today the prompt text can be rebuilt only from a copy of the suite.

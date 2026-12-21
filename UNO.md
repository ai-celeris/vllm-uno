<!-- SPDX-License-Identifier: Apache-2.0 -->
# vLLM with the Uno speculator

This repository is vLLM v0.30.0 with the Uno speculator of the paper
"Making Self-Drafting Fast on a Hybrid Model: A Study of Uno on Qwen3.8-27B" (arXiv link to follow).
It serves the paper's systems on one H200 and reproduces its Table 2.

Uno is a self-drafting speculator for Qwen3.8-27B, a hybrid model with Gated DeltaNet (GDN) and attention layers.
The verifier drafts its own next tokens through a LoRA adapter, and the drafts are verified in the same model.
The Uno method itself is from Sahoo et al. (arXiv 2609.04010), and this fork serves it on a hybrid model.
The Uno changes are ordinary commits on top of the upstream tag `v0.30.0`.
`git log --oneline v0.30.0..HEAD` lists them.

## What this fork adds

- The speculative method `uno`, in `vllm/v1/worker/gpu/spec_decode/uno/`.
  It reads a Uno checkpoint folder and its `uno_config.json`.
- A verification of the GDN layers that keeps two state pages per request and writes no state per drafted token.
  We call it state-free verification.
  Method `uno` always uses it.
  The other speculative methods can use it through `VLLM_UNO_STATE_FREE_VERIFY=1`.
- Sibling leaves. With one or two requests, a verify round also checks the drafter's second choice at the first eight
  draft positions.
- A speculation table that sets the number of drafted tokens by the number of running requests.
- The CUDA kernels of the speculator and of the verification, in `csrc/uno/`.
  `tools/build_uno_kernels.py` builds them.
- `reproduce/`, the benchmark behind Table 2, its prompts manifest and the paper's numbers.

The fork changes ten of vLLM's Python files, to hook these parts in, and puts a pointer to this file at the top of
`README.md`.
The hooks act only for method `uno`, or for another method with `VLLM_UNO_STATE_FREE_VERIFY` set.
The compiled code of vLLM itself is that of the official `vllm==0.30.0` wheel, unchanged.

## Systems

| System | Checkpoint | In the paper |
|---|---|---|
| Uno-Half (as served) | [`Celeris-AI/Qwen3.8-27B-Uno-Half-int4`](https://huggingface.co/Celeris-AI/Qwen3.8-27B-Uno-Half-int4) | Table 2 |
| Uno-Full | [`Celeris-AI/Qwen3.8-27B-Uno-Full`](https://huggingface.co/Celeris-AI/Qwen3.8-27B-Uno-Full) | Table 2 |
| Uno-Half, bf16 weights | [`Celeris-AI/Qwen3.8-27B-Uno-Half`](https://huggingface.co/Celeris-AI/Qwen3.8-27B-Uno-Half) | not timed |
| DFlash2 with our state-free verification (DFlash2-SF) | `z-lab/Qwen3.8-27B-DFlash2` | appendix |
| DFlash2 as released, MTP head, AR | stock vLLM | Table 2 |

- **Uno-Half** drafts with 32 of the verifier's 64 layers.
  A fitted linear bridge replaces layers 4 to 35.
  The LoRA is merged into the draft weights.
  The draft reads int4 weights at up to 32 draft rows and a W8A8 copy above, with an fp8 copy of the output head.
- **Uno-Full** drafts with every layer of the bf16 verifier, plus the LoRA adapter.
- **Uno-Half, bf16 weights** is the same drafter with its merged weights in bf16, without the int4 and W8A8 copies.
  The paper did not time it.
- **DFlash2-SF** is DFlash2 as released, verified with our state-free verification.

The verifier is `Qwen/Qwen3.8-27B` at revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.

## Requirements

- One NVIDIA H100 or H200 (sm_90a).
  The kernels are built for sm_90 and sm_90a only.
  The paper's numbers are from one H200 with 141 GB.
- Linux on x86_64, with an NVIDIA driver for CUDA 13.0.
- The CUDA 13.0 toolkit (nvcc 13.0), g++ and ninja, to build the Uno kernels.
  We checked the kernels' machine code with nvcc 13.0.88.
  The toolkit is also needed at run time, because FlashInfer compiles its sampling kernels at the first start.
  It finds the toolkit through `CUDA_HOME` or at `/usr/local/cuda`.
- Python 3.12 with its headers (`Python.h`).
  Triton compiles a small C launcher at its first use and fails without them.
  The Python that [uv](https://docs.astral.sh/uv/) installs ships them.
  A system Python needs its `-dev` package (for example `python3.12-dev`).
- PyTorch 2.13.0 built for CUDA 13.0.
  This is the build on PyPI, and the install step below installs it.
- About 9 GB of disk for the checkout, the environment and uv's download cache, and up to 15 GB when uv cannot
  link the cache's files into the environment (a cache on another file system).
  The verifier takes 52 GB, Uno-Half-int4 7.4 GB and Uno-Full 3.0 GB.

## Install

```bash
git clone https://github.com/ai-celeris/vllm-uno.git
cd vllm-uno
uv venv --python 3.12 --managed-python .venv
source .venv/bin/activate
export VLLM_USE_PRECOMPILED=1
export VLLM_PRECOMPILED_WHEEL_LOCATION=https://files.pythonhosted.org/packages/1a/25/f5087a8f382e197a73672768b389d020b9d92e38371c3b0fc6dd883bbb34/vllm-0.30.0-cp38-abi3-manylinux_2_28_x86_64.whl
uv pip install -e . -c reproduce/requirements-lock.txt
python tools/build_uno_kernels.py
```

- `VLLM_USE_PRECOMPILED=1` takes vLLM's compiled code from the official v0.30.0 wheel on PyPI
  (sha256 `ef52ee58c410ead0b8afb190838fa4cbcb52075596f67862a03859d984966ac4`), so no vLLM C++ or CUDA code is compiled.
  The wheel is downloaded to `$TMPDIR` (315 MB).
- `-c reproduce/requirements-lock.txt` pins every package to the version the paper's numbers were measured with.
  Leave it out to take the newest versions that vLLM 0.30.0 allows.
- The install must be editable (`-e`).
  The Uno kernels are built into the package folder of this checkout, and a non-editable install does not copy them.
- `vllm --version` then reports `0.30.1.devN+g<commit>.precompiled`, the version that `setuptools-scm` derives
  from git.
- On our H200 machine (16 CPU cores) the install took 4 minutes and the kernel build 3.5 minutes.
  The environment took 6.8 GB and the checkout 1.3 GB.
  uv's cache added 0.3 GB, since it shares the environment's files through hard links.
- The first engine start compiles and tunes kernels (Inductor, Triton, FlashInfer) into their caches.
  It took 3.5 to 5 minutes from launch to the first request with Uno-Half, and later starts are faster.

## Build the Uno kernels

```bash
python tools/build_uno_kernels.py
```

This builds ten libraries from `csrc/uno/` with `torch.utils.cpp_extension`.
It writes them to `vllm/v1/worker/gpu/spec_decode/uno/kernels/<library>/` and its build files to `build/uno_kernels/`.
Both folders are ignored by git.
It finds the CUDA toolkit through `CUDA_HOME`, or through `nvcc` on `PATH`, or at `/usr/local/cuda`.
It stops with a clear message without nvcc 13.0, a torch built for CUDA 13.0, ninja or a C++ compiler.
No GPU is needed to build.

- `python tools/build_uno_kernels.py uno_tree uno_sf_verify` builds only the named libraries.
- `--jobs N` sets how many libraries build at once (default 4).
  Each runs `MAX_JOBS` nvcc processes (default 4).
- `--out DIR` writes the libraries to another folder.
  Set `VLLM_UNO_KERNEL_DIR=DIR` at run time to load them from there.

A missing library stops the engine with the build command in the error message.
Nothing falls back to slower kernels.

## Serve

Each Uno system is one `--speculative-config` that names its checkpoint.
The checkpoint's `uno_config.json` holds every setting the drafter was served with.

```bash
# Uno-Half, as served in the paper
vllm serve Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 \
  --speculative-config '{"method": "uno", "model": "Celeris-AI/Qwen3.8-27B-Uno-Half-int4"}' \
  --max-model-len 8192 --gpu-memory-utilization 0.85 --no-enable-prefix-caching --max-num-seqs 32

# Uno-Full
vllm serve Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 \
  --speculative-config '{"method": "uno", "model": "Celeris-AI/Qwen3.8-27B-Uno-Full"}' \
  --max-model-len 8192 --gpu-memory-utilization 0.85 --no-enable-prefix-caching --max-num-seqs 32

# Uno-Half with bf16 weights
vllm serve Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 \
  --speculative-config '{"method": "uno", "model": "Celeris-AI/Qwen3.8-27B-Uno-Half"}' \
  --max-model-len 8192 --gpu-memory-utilization 0.85 --no-enable-prefix-caching --max-num-seqs 32

# DFlash2 with our state-free verification (the paper used K = 7, and K = 4 at 32 requests)
VLLM_UNO_STATE_FREE_VERIFY=1 vllm serve Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 \
  --speculative-config '{"method": "dflash", "model": "z-lab/Qwen3.8-27B-DFlash2",
                          "revision": "50307d4c4cde6860d4eee73e2547cd786fe8e8a4", "num_speculative_tokens": 7}' \
  --max-model-len 8192 --gpu-memory-utilization 0.85 --no-enable-prefix-caching --max-num-seqs 32
```

- `"model"` may also be a local folder with the checkpoint's files.
  `"revision"` pins a Hugging Face revision.
- DFlash2 as released, the MTP head and AR run with the stock vLLM 0.30.0 lines.
  `reproduce/systems.yaml` has them, with the K the paper used at each load.
- The other arguments are the paper's settings.
  `--max-num-seqs` was the load C (1 to 32) in each measurement.
- The offline engine takes the same settings.

```python
from vllm import LLM, SamplingParams

llm = LLM(model="Qwen/Qwen3.8-27B", revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
          speculative_config={"method": "uno", "model": "Celeris-AI/Qwen3.8-27B-Uno-Half-int4"},
          max_model_len=8192, gpu_memory_utilization=0.85, enable_prefix_caching=False, max_num_seqs=1)
out = llm.generate(["Explain speculative decoding in one paragraph."], SamplingParams(temperature=0, max_tokens=256))
print(out[0].outputs[0].text)
```

The engine logs every setting that is not at its default, with its source, for example
`Uno setting draft_skip = '4-35' (.../uno_config.json)`.
The Uno speculator runs on vLLM's V2 model runner, which is the default in v0.30.0.
The paper's runs also set `VLLM_USE_V2_MODEL_RUNNER=1`.

The paper measured greedy decoding.
Sampled decoding is exact too, because a round uses sibling leaves only when every request in the batch is greedy.
A leaf gives the verifier's most likely token, which is the right token only for a greedy request without logits
processing (penalties, logit bias, bad words, `min_p`, `top_k`, `top_p`) and without logprobs.
While any other request is running, each round verifies the chain alone and vLLM's rejection sampler samples it.

## Options

A setting comes from the code default, then the checkpoint's `uno_config.json`, then an explicit override.
There are two ways to override a setting.
One is its `VLLM_UNO_*` environment variable.
The other is the `"uno"` entry of the speculative config, for example
`'{"method": "uno", "model": "...", "uno": {"spec_table": "1-2:16/0,3-8:7/0,9-16:6/0,17-64:4/0"}}'`.
If both set the same setting to different values, the engine refuses to start.
An unknown setting name also stops it.

### The speculation table

`spec_table` sets the drafted tokens and the sibling leaves by the number of running requests.
Its format is `<n_lo>-<n_hi>:<b>/<L>,...`, with b drafted tokens per request and L sibling leaves.
The default, and the paper's table, is `1-2:16/8,3-8:7/0,9-16:6/0,17-64:4/0`.

| Running requests | Drafted tokens | Sibling leaves |
|---|---|---|
| 1 to 2 | 16 | 8 |
| 3 to 8 | 7 | 0 |
| 9 to 16 | 6 | 0 |
| 17 to 64 | 4 | 0 |

The table follows the number of running requests at each step, so it also changes while a batch drains.
`num_speculative_tokens` defaults to the table's largest block.
An empty table drafts `num_speculative_tokens` tokens in every round, with `tree_max_leaves` leaves.

### Sibling leaves

The leaves of a round are its L in the table, when every request in the batch is greedy (see Serve).
Otherwise the round verifies the chain alone, with the CUDA graphs of `L = 0`, which the engine also captures.
`L = 0` verifies the chain alone, which is how the paper's ablation turns them off.
With an empty table, a round of a batch that is not all greedy still computes its leaves, but sampling ignores them.
`tree_max_leaves` (`VLLM_UNO_TREE`, 1 to 8, default 8) caps L and sizes the leaf buffers.

### The chain kernel

The state-free verification picks its GDN kernel by the number of requests.
`VLLM_UNO_CHAIN_RULE` holds that rule, `1-6:42,7-9:14,10-11:42,12-13:14,14-64:42` by default.
`VLLM_UNO_CHAIN_KERNEL=0` runs the original kernel at every count instead.
This is the chain-kernel ablation of the paper.

### Fuse-post

`VLLM_UNO_FUSE_POST=1` lets each adapted projection leave its LoRA delta to the next kernel, at up to 128 draft rows.
`VLLM_UNO_FUSE_CONV=1` (with fuse-post) adds the delta of `in_proj_qkvz` inside the draft convolution.
Both are off in every system of Table 2.
The paper's fuse-post ablation rows turn them on.

### State-free verification for other methods

`VLLM_UNO_STATE_FREE_VERIFY` applies to any speculative method other than `uno`.

- `0` (the default) keeps vLLM's GDN verification, which writes one state page per verified token.
- `1` verifies without writing state, and replays the accepted rows into the next step's page after sampling.
  This is DFlash2-SF and MTP-SF in the paper.
- `check` runs vLLM's kernel and ours side by side and logs how many outputs and state elements differ.
  It needs eager mode (`--enforce-eager`).

Method `uno` always verifies state-free and refuses this variable.

### All settings

| Setting | Variable | Default | What it does |
|---|---|---|---|
| `spec_table` | `VLLM_UNO_SPEC_TABLE` | `1-2:16/8,3-8:7/0,9-16:6/0,17-64:4/0` | the speculation table, above |
| `tree_max_leaves` | `VLLM_UNO_TREE` | 8 | the most sibling leaves per request |
| `draft_weights` | `VLLM_UNO_DRAFT_WEIGHTS` | the verifier's | the draft's copy of each adapted projection: `int4`, `int4g32`, `fp8`, `w8a8`, or `bf16` for a merged-bf16 checkpoint |
| `draft_weights_max_rows` | `VLLM_UNO_DRAFT_WEIGHTS_MAX_ROWS` | 32 | above this many draft rows the draft reads `draft_large` |
| `draft_large` | `VLLM_UNO_DRAFT_LARGE` | none | the copy read above `draft_weights_max_rows` (`w8a8`), built at load |
| `draft_lmhead` | `VLLM_UNO_DRAFT_LMHEAD` | the verifier's | a copy of the output head for the draft (`fp8`, `int4`), built at load |
| `draft_skip` | `VLLM_UNO_DRAFT_SKIP` | none | the layers the draft skips, for example `4-35` |
| `draft_bridge` | `VLLM_UNO_DRAFT_BRIDGE` | none | the linear bridge over the skipped layers, `LO-HI:<file>` |
| `draft_gptq` | `VLLM_UNO_DRAFT_GPTQ` | none | the precomputed int4 draft weights |
| `merge_lora` | `VLLM_UNO_MERGE_LORA` | off | the draft weights hold the merged LoRA, so no delta is added |
| `merged_kernels` | `VLLM_UNO_MERGED_KERNELS` | `conv,act,norm` | the LoRA-free kernels of a merged draft |
| `fold_ba` | `VLLM_UNO_FOLD_BA` | off | `in_proj_ba` runs in the same draft GEMM as `in_proj_qkvz` |
| `marlin_small_rows` | `VLLM_UNO_MARLIN_SMALL_ROWS` | none | per weight shape, the configuration of the int4 draft GEMM at 9 to 16 rows (a JSON file with a `shapes` entry, when set by the variable) |
| `fuse_post` | `VLLM_UNO_FUSE_POST` | off | fuse-post, above |
| `fuse_conv` | `VLLM_UNO_FUSE_CONV` | off | the LoRA delta of `in_proj_qkvz` inside the draft convolution |
| `fuse_pdl` | `VLLM_UNO_FUSE_PDL` | 1 | programmatic dependent launch for the fused LoRA, merged and convolution kernels |
| `fuse_prefetch` | `VLLM_UNO_FUSE_PREFETCH` | off | each fused LoRA kernel prefetches the next one's B into L2 |
| `fuse_cluster` | `VLLM_UNO_FUSE_CLUSTER` | 16 | thread blocks per cluster of the fused LoRA RMSNorm |
| `fast_meta` | `VLLM_UNO_FAST_META` | on | after the first round of a shape, refresh only the GDN metadata the draft reads |
| `fast_rows` | `VLLM_UNO_FAST_ROWS` | on | seed positions, padding and noise ids in one kernel |
| `fast_tables` | `VLLM_UNO_FAST_TABLES` | on | the draft's state tables in one kernel per GDN group |
| `stage_batched` | `VLLM_UNO_STAGE_BATCHED` | on | one kernel per GDN group stages every layer's convolution history |

The checkpoints set the settings that differ between drafters.
Each `uno_config.json` sets exactly these, and every other setting keeps its default.

| Checkpoint | Settings in its `uno_config.json` |
|---|---|
| `Qwen3.8-27B-Uno-Half-int4` | `draft_weights int4`, `draft_gptq draft-int4.safetensors`, `draft_weights_max_rows 32`, `draft_large w8a8`, `draft_lmhead fp8`, `draft_skip 4-35`, `draft_bridge 4-35:bridge.safetensors`, `merge_lora`, `fold_ba`, `marlin_small_rows` (a table for its four int4 weight shapes) and `spec_table` |
| `Qwen3.8-27B-Uno-Half` | `draft_weights bf16`, `draft_lmhead fp8`, `draft_skip 4-35`, `draft_bridge 4-35:bridge.safetensors`, `merge_lora`, `merged_kernels conv`, `fold_ba` and `spec_table` |
| `Qwen3.8-27B-Uno-Full` | `draft_lmhead fp8` and `spec_table` |

`draft_weights_max_rows` and `spec_table` are at their defaults in every checkpoint.
A relative file name in `uno_config.json` is read from the checkpoint folder.

Some variables are not settings.

| Variable | Default | What it does |
|---|---|---|
| `VLLM_UNO_STATE_FREE_VERIFY` | 0 | state-free verification for the other methods, above |
| `VLLM_UNO_KERNEL_DIR` | the package's `kernels/` | where the Uno kernel libraries are loaded from |
| `VLLM_UNO_CHAIN_RULE` | `1-6:42,7-9:14,10-11:42,12-13:14,14-64:42` | the verification's GDN kernel by request count |
| `VLLM_UNO_CHAIN_KERNEL` | unset | `0` runs the original GDN kernel at every request count |
| `VLLM_UNO_GDN_DRAFT_PDL` | 1 | programmatic dependent launch for the draft's GDN kernels |

## Reproduce Table 2

`reproduce/README.md` gives the steps.
In short, rebuild the 192 prompts with `reproduce/prompts.py`, run `reproduce/bench.py` once per system, load C and
seed, and compare with `reproduce/expected.json`.
The benchmark uses the offline engine (`vllm.LLM`), as the paper did.
A full table is 120 engine runs (5 systems, 6 loads, 4 passes) and takes about 12 hours on one H200.

## Known behaviour

Greedy outputs can differ between two starts of the engine, at tokens where two candidates nearly tie.
Inductor tunes some of its kernels by timing them at the first forward pass of a new compile cache.
One example is the block size of an RMSNorm reduction, 2048 or 4096.
A different choice changes the order of a sum, which moves the last bits of some logits.
That flips the greedy token only where two tokens nearly tie, and the outputs then separate.
Within one engine the outputs do not change.
Throughput and acceptance are not affected beyond the usual spread between runs.

After an upgrade, start from an empty compile cache (`VLLM_CACHE_ROOT`, `TORCHINDUCTOR_CACHE_DIR`).
A cache that mixes files from two versions can keep an unusual choice for every later start.

## License

This repository is licensed under Apache-2.0, as vLLM is (see `LICENSE`).
Every upstream file we changed carries the line `Modified by Celeris in 2026 to add <what changed>.`
right after its SPDX header.
`README.md` has no SPDX header and carries the line as an HTML comment at its top.
Every file we added starts with `SPDX-License-Identifier: Apache-2.0`, except the JSON files, which have no comments.
Three kernel files under `csrc/uno/` start from vLLM v0.30.0's code and keep its header, or Marlin's, together with
that line: `uno_tree.cu` and `uno_sf_verify.cu` from `csrc/libtorch_stable/gdn/fused_gdn_decode_kernel.cu`, and
`marlin_pdl_template.h` from `csrc/libtorch_stable/quantization/marlin/marlin_template.h`.
Two added Python files also keep vLLM's copyright line and name their source.
`capture_sizes.py` transcribes two vLLM functions, and `speculator.py` follows vLLM's DFlash speculator.
The checkpoints on Hugging Face are released under Apache-2.0, as the verifier is.

## Citation

Please cite our paper, and the Uno paper for the method.

```bibtex
@misc{wan2026uno,
  title  = {Making Self-Drafting Fast on a Hybrid Model: A Study of Uno on Qwen3.8-27B},
  author = {Wan, Li and Lu, Wentao and Clark, Jesse},
  year   = {2026},
  note   = {arXiv preprint}
}

@article{sahoo2026uno,
  title   = {Unlocking Lossless Speedups in {LLMs} via Discrete Diffusion},
  author  = {Sahoo, Subham Sekhar and Chen, Lingjie and Pham, Khiem and Geuter, Jonathan and Dwivedi, Chaitanya and
             Pimpalkhute, Varad and Akhauri, Yash and Moreno, Alexander and Yurochkin, Mikhail and Wang, Zhenting and
             Elhoushi, Mostafa and Dey, Nolan and Bergsma, Shane and Hestness, Joel and Thickstun, John and Xing, Eric
             and Liu, Zhengzhong},
  journal = {arXiv preprint arXiv:2609.04010},
  year    = {2026},
  url     = {https://arxiv.org/abs/2609.04010}
}
```

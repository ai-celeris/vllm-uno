# SPDX-License-Identifier: Apache-2.0
"""Uno's sibling leaves and sampled decoding: a round has leaves only when every request
of its batch is greedy.

A leaf row gives the target's argmax, which is the token vLLM's sampler draws only for a
greedy request without logits processing or logprobs. These tests run one Uno engine in
this process and read the tree verify's counters (spec_decode/uno/tree_verify.py):
requests at temperature 0.7, and greedy requests that ask for logprobs (top-k or of
given token ids), run without leaves; plain greedy requests run with them.

They need an H100 or H200, the target and an Uno checkpoint, and are skipped otherwise:

    UNO_TEST_DRAFT=Celeris-AI/Qwen3.8-27B-Uno-Half-int4 pytest
    tests/v1/spec_decode/test_uno_sampling.py

UNO_TEST_DRAFT is the checkpoint (a Hugging Face repo or a local copy), UNO_TEST_TARGET
the target (default Qwen/Qwen3.8-27B).
"""

import os

import pytest
import torch

DRAFT = os.environ.get("UNO_TEST_DRAFT")
TARGET = os.environ.get("UNO_TEST_TARGET", "Qwen/Qwen3.8-27B")
PROMPTS = [
    "Explain how a hash table handles collisions, with a short example.",
    "Write a Python function that returns the n-th Fibonacci number.",
]

pytestmark = pytest.mark.skipif(
    not DRAFT
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (9, 0),
    reason="needs UNO_TEST_DRAFT and an sm_90 GPU",
)


@pytest.fixture(scope="module")
def llm():
    from vllm import LLM

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
        # the engine core in this process, so that the test can read its counters
        mp.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        engine = LLM(
            model=TARGET,
            speculative_config={"method": "uno", "model": DRAFT},
            max_model_len=4096,
            max_num_seqs=2,
            gpu_memory_utilization=0.85,
            enable_prefix_caching=False,
            seed=0,
        )
        yield engine
        del engine


def _counts() -> tuple[int, int, int]:
    """(rounds sampled with leaves, drafts made without leaves, rounds sampled without
    the leaves they computed)"""
    from vllm.v1.worker.gpu.spec_decode.uno import tree_verify

    t = tree_verify.T
    return t.leaf_rounds, t.leafless_drafts, t.leafless_rounds


def _generate(llm, **params) -> tuple[int, int, int]:
    from vllm import SamplingParams

    before = _counts()
    outputs = llm.generate(PROMPTS, SamplingParams(max_tokens=96, **params))
    assert all(len(o.outputs[0].token_ids) > 0 for o in outputs)
    return tuple(a - b for a, b in zip(_counts(), before))


def test_sampled_requests_run_without_leaves(llm):
    leaf_rounds, leafless_drafts, _ = _generate(llm, temperature=0.7, seed=1)
    assert leaf_rounds == 0
    assert leafless_drafts > 0


@pytest.mark.parametrize(
    "params",
    [dict(logprobs=1), dict(logprob_token_ids=[0, 1])],
    ids=["logprobs", "logprob_token_ids"],
)
def test_greedy_requests_with_logprobs_run_without_leaves(llm, params):
    leaf_rounds, leafless_drafts, _ = _generate(llm, temperature=0.0, **params)
    assert leaf_rounds == 0
    assert leafless_drafts > 0


def test_greedy_requests_run_with_leaves(llm):
    leaf_rounds, leafless_drafts, leafless_rounds = _generate(llm, temperature=0.0)
    assert leaf_rounds > 0
    assert leafless_drafts == 0 and leafless_rounds == 0

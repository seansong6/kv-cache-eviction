"""Regression tests for the mutant hunt, one per row of student/MUTANTS.md.

Each test fails on the planted bug and passes on the fix. Run with:
    python -m pytest student/my_tests -q
"""
import pytest
import torch

from nanogpt.model import GPT, GPTConfig
from student.kv_cache import KVCache, _next_token, forward_with_cache, new_cache
from student.policy import topk_keep


@pytest.fixture(scope="module")
def tiny():
    """2-layer random GPT on CPU, small enough that every test runs in well under a second."""
    torch.manual_seed(0)
    cfg = GPTConfig(n_layer=2, n_head=4, n_embd=64, vocab_size=101, block_size=64, bias=True, dropout=0.0)
    return GPT(cfg).eval()


def full_logits(model, idx):
    """Logits at every position from nanoGPT itself (passing targets makes it keep all T)."""
    logits, _ = model(idx, targets=idx)
    return logits


def test_1_append_returns_every_slot():
    """MUTANTS #1: append has to hand back all n + T slots, including the ones just written."""
    c = KVCache(1, 1, 1, 2, 8, "cpu", torch.float32)
    c.append(0, torch.ones(1, 1, 2, 2), torch.ones(1, 1, 2, 2))
    c.advance(2)
    K, V = c.append(0, torch.full((1, 1, 3, 2), 7.0), torch.full((1, 1, 3, 2), 7.0))
    assert K.shape[2] == 5 and V.shape[2] == 5
    assert torch.all(K[:, :, -1] == 7)  # the newest token is the one the old slice cut off


@torch.no_grad()
def test_2_one_token_step_sees_the_whole_cache(tiny):
    """MUTANTS #2: a 1-token decode step must attend to every cached key, not only key 0."""
    idx = torch.randint(0, 101, (2, 9))
    c = new_cache(tiny, 2, 9, "cpu", torch.float32)
    forward_with_cache(tiny, idx[:, :8], c)
    step = forward_with_cache(tiny, idx[:, 8:], c)[:, -1]
    torch.testing.assert_close(step, full_logits(tiny, idx)[:, -1], rtol=1e-4, atol=1e-4)


@torch.no_grad()
def test_3_multi_token_chunk_keeps_heads_apart(tiny):
    """MUTANTS #3: a T > 1 chunk has to transpose heads back before merging them."""
    idx = torch.randint(0, 101, (2, 10))
    c = new_cache(tiny, 2, 10, "cpu", torch.float32)
    forward_with_cache(tiny, idx[:, :4], c)
    chunk = forward_with_cache(tiny, idx[:, 4:], c)
    torch.testing.assert_close(chunk, full_logits(tiny, idx)[:, 4:], rtol=1e-4, atol=1e-4)


@torch.no_grad()
def test_4_positions_keep_counting_after_eviction(tiny):
    """MUTANTS #4: after evict_to, the next token gets its true position (cache.pos), not cache.n."""
    seen = []
    hook = tiny.transformer.wpe.register_forward_hook(lambda m, inp, out: seen.append(inp[0].tolist()))
    try:
        c = new_cache(tiny, 1, 8, "cpu", torch.float32)
        forward_with_cache(tiny, torch.randint(0, 101, (1, 6)), c)
        c.evict_to(3)  # n drops to 3, pos stays 6
        forward_with_cache(tiny, torch.randint(0, 101, (1, 1)), c)
    finally:
        hook.remove()
    assert seen[-1] == [6]


@torch.no_grad()
def test_5_prefill_logits_match_gpt_forward(tiny):
    """MUTANTS #5: logits need the final LayerNorm (ln_f) before lm_head, like GPT.forward."""
    idx = torch.randint(0, 101, (2, 7))
    c = new_cache(tiny, 2, 7, "cpu", torch.float32)
    torch.testing.assert_close(forward_with_cache(tiny, idx, c), full_logits(tiny, idx), rtol=1e-4, atol=1e-4)


def test_6_high_temperature_flattens():
    """MUTANTS #6: temperature divides the logits, so T = 10 makes two close logits near 50/50."""
    torch.manual_seed(0)
    logits = torch.tensor([[0.0, 1.0]]).repeat(4000, 1)
    picks = _next_token(logits, greedy=False, temperature=10.0, top_k=None)
    assert 0.4 < picks.float().mean().item() < 0.65  # multiplying by 10 would give ~1.0


def test_7_top_k_keeps_k_candidates():
    """MUTANTS #7: top_k=3 samples from the 3 largest logits, not only the argmax."""
    torch.manual_seed(0)
    logits = torch.tensor([[3.0, 2.9, 2.8, -5.0, -5.0]]).repeat(4000, 1)
    picks = set(_next_token(logits, greedy=False, temperature=1.0, top_k=3).flatten().tolist())
    assert picks == {0, 1, 2}


def test_8_recent_means_largest_positions():
    """MUTANTS #8: 'newest' is the largest position; slot order is not time order after an eviction."""
    pos = torch.tensor([[[0, 20, 5, 13, 31, 30, 7]]])
    scores = torch.tensor([[[0.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0]]])
    idx = topk_keep(scores, pos, budget=4, sink=1, recent=2)
    assert set(idx[0, 0].tolist()) == {0, 1, 4, 5}  # sink, top scorer, positions 31 and 30


@pytest.mark.parametrize("left", [True, False])
def test_9_padding_never_protected(left):
    """MUTANTS #9: padding (pos -1) must lose to every real token, even when recent > newest."""
    real = torch.tensor([0, 1, 2])
    pad = torch.full((6,), -1)
    pos = torch.cat([pad, real] if left else [real, pad]).view(1, 1, 9)
    idx = topk_keep(torch.zeros(1, 1, 9), pos, budget=5, sink=1, recent=4)
    kept = pos[0, 0, idx[0, 0]]
    assert set(real.tolist()) <= set(kept.tolist())  # all three real tokens survive

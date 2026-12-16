# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-07, at Aaron's request.
# Ours: design and direction by Aaron; no hand edits to this file are recorded. Full record: AUTHORSHIP.md.
"""Checks on the GPT itself: shapes, size, causality and the loss mask."""

import torch

from bgpt.model import GPT, GPTConfig, load_checkpoint, save_checkpoint

SMALL = GPTConfig(vocab_size=151, block_size=64, n_layer=2, n_head=4, d_model=32)


def test_shapes_and_residual_stream():
    model = GPT(SMALL)
    idx = torch.randint(0, 151, (3, 20))
    logits, loss, resid = model(idx, return_resid=True)
    assert logits.shape == (3, 20, 151)
    assert loss is None
    assert len(resid) == SMALL.n_layer + 1  # embeddings + one per block
    assert all(r.shape == (3, 20, 32) for r in resid)


def test_default_config_is_in_the_proposal_range():
    # The proposal says 5-8M parameters.
    n = GPT(GPTConfig()).num_params()
    assert 5e6 <= n <= 8e6, n


def test_causal_no_peeking_at_future_tokens():
    """Changing token 10 must not change any output at positions 0..9."""
    torch.manual_seed(0)
    model = GPT(SMALL).eval()
    a = torch.randint(0, 151, (1, 20))
    b = a.clone()
    b[0, 10] = (a[0, 10] + 1) % 151
    with torch.no_grad():
        la, _, ra = model(a, return_resid=True)
        lb, _, rb = model(b, return_resid=True)
    assert torch.allclose(la[0, :10], lb[0, :10], atol=1e-6)
    assert not torch.allclose(la[0, 10:], lb[0, 10:])
    for x, y in zip(ra, rb):
        assert torch.allclose(x[0, :10], y[0, :10], atol=1e-6)


def test_loss_mask_ignores_masked_positions():
    """Masked targets must not affect the loss at all."""
    torch.manual_seed(0)
    model = GPT(SMALL)
    idx = torch.randint(0, 151, (2, 12))
    tgt = torch.randint(0, 151, (2, 12))
    mask = torch.ones(2, 12, dtype=torch.bool)
    mask[:, ::3] = False
    _, l1, _ = model(idx, tgt, mask)
    tgt2 = tgt.clone()
    tgt2[~mask] = (tgt2[~mask] + 7) % 151  # change only masked targets
    _, l2, _ = model(idx, tgt2, mask)
    assert torch.allclose(l1, l2)


def test_initial_loss_is_near_uniform():
    """At initialisation the model should be close to guessing uniformly,
    i.e. loss ~ ln(vocab). A much higher value means a broken init."""
    torch.manual_seed(0)
    model = GPT(GPTConfig(block_size=64))
    idx = torch.randint(0, 151, (4, 64))
    targets = torch.randint(0, 151, (4, 64))  # independent of the inputs
    _, loss, _ = model(idx, targets)
    assert abs(loss.item() - torch.log(torch.tensor(151.0)).item()) < 0.3


def test_checkpoint_round_trip(tmp_path):
    torch.manual_seed(0)
    model = GPT(SMALL)
    save_checkpoint(tmp_path / "m.pt", model, {"step": 5})
    model2, ckpt = load_checkpoint(tmp_path / "m.pt")
    assert ckpt["step"] == 5
    idx = torch.randint(0, 151, (1, 10))
    assert torch.equal(model(idx)[0], model2(idx)[0])

"""Padding invariance and explicit EOS-mask preservation tests on a tiny Qwen2 model."""

from __future__ import annotations

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from grpolab.losses import compute_rlvr_loss
from grpolab.rollout import build_completion_mask, compute_completion_logprobs


def _make_tiny_qwen2() -> Qwen2ForCausalLM:
    torch.manual_seed(123)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    return model


def test_build_completion_mask_preserves_first_eos_when_pad_equals_eos() -> None:
    """When pad_token_id == eos_token_id, the first EOS must still have mask=1.0."""
    eos_id = 2
    comp_ids = torch.tensor(
        [
            [5, 6, eos_id, eos_id, eos_id],  # EOS at idx 2 -> mask [1,1,1,0,0]
            [eos_id, eos_id, 9, 9, 9],  # EOS at idx 0 -> mask [1,0,0,0,0]
            [4, 5, 6, 7, 8],  # No EOS -> truncated at max_completion_tokens=5
        ]
    )
    mask, lengths, truncated = build_completion_mask(
        comp_ids, eos_token_ids={eos_id}, max_completion_tokens=5
    )
    expected_mask = torch.tensor(
        [
            [1.0, 1.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0],
        ]
    )
    assert torch.equal(mask, expected_mask)
    assert torch.equal(lengths, torch.tensor([3, 1, 5]))
    assert torch.equal(truncated, torch.tensor([False, False, True]))


def test_left_and_right_padding_invariance_logprobs_and_gradients() -> None:
    """Adding arbitrary left-pad on prompts and right-pad on completions must not alter outputs."""
    model = _make_tiny_qwen2()
    pad_id = 0
    eos_id = 2

    # Base unpadded sequences (2 prompts of length 4, completions of length 3).
    p_base = torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.long)
    pm_base = torch.ones_like(p_base)
    c_base = torch.tensor([[30, 31, eos_id], [40, 41, eos_id]], dtype=torch.long)
    cm_base = torch.ones_like(c_base, dtype=torch.float32)

    # Padded version: add 7 left-pad tokens to prompts and 6 right-pad tokens to completions.
    left_pad = 7
    right_pad = 6
    p_pad = torch.cat([torch.full((2, left_pad), pad_id, dtype=torch.long), p_base], dim=1)
    pm_pad = torch.cat([torch.zeros((2, left_pad), dtype=torch.long), pm_base], dim=1)
    c_pad = torch.cat([c_base, torch.full((2, right_pad), 55, dtype=torch.long)], dim=1)
    cm_pad = torch.cat([cm_base, torch.zeros((2, right_pad), dtype=torch.float32)], dim=1)

    lp_base, ent_base = compute_completion_logprobs(model, p_base, pm_base, c_base, cm_base)
    lp_pad, ent_pad = compute_completion_logprobs(model, p_pad, pm_pad, c_pad, cm_pad)

    # Log-probs and entropies on valid tokens must match closely; pad slots must be 0.
    assert torch.allclose(lp_pad[:, :3], lp_base, atol=1e-5)
    assert torch.allclose(lp_pad[:, 3:], torch.zeros(2, right_pad), atol=1e-6)
    assert ent_base is not None and ent_pad is not None
    assert torch.allclose(ent_pad[:, :3], ent_base, atol=1e-5)
    assert torch.allclose(ent_pad[:, 3:], torch.zeros(2, right_pad), atol=1e-6)

    # Loss and model parameter gradients must also be padding-invariant.
    adv = torch.tensor([0.5, -0.5])
    old_base = lp_base.detach() - 0.03
    old_pad = torch.cat([old_base, torch.zeros(2, right_pad)], dim=1)

    model.zero_grad(set_to_none=True)
    loss_base = compute_rlvr_loss(
        lp_base, old_base, adv, cm_base, loss_agg="dr_grpo", max_completion_tokens=16,
        clip_eps_low=0.2, clip_eps_high=0.28,
    ).loss
    loss_base.backward()
    grads_base = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    model.zero_grad(set_to_none=True)
    lp_pad2, _ = compute_completion_logprobs(model, p_pad, pm_pad, c_pad, cm_pad, return_entropy=False)
    loss_pad = compute_rlvr_loss(
        lp_pad2, old_pad, adv, cm_pad, loss_agg="dr_grpo", max_completion_tokens=16,
        clip_eps_low=0.2, clip_eps_high=0.28,
    ).loss
    loss_pad.backward()

    assert torch.allclose(loss_pad.detach(), loss_base.detach(), atol=1e-5)
    for name, g_base in grads_base.items():
        g_pad = dict(model.named_parameters())[name].grad
        assert g_pad is not None
        assert torch.allclose(g_pad, g_base, atol=1e-4), f"Gradient mismatch on {name}"

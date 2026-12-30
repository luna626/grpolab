"""Analytical unit tests for Vanilla GRPO, Dr. GRPO, DAPO additions, and safeguards."""

from __future__ import annotations

import math

import pytest
import torch

from grpolab.losses import (
    apply_overlong_soft_penalty,
    compute_effective_clip_high,
    compute_group_advantages,
    compute_k3_kl,
    compute_rlvr_loss,
)


def test_group_advantages_grpo_vs_dr_grpo_std_bias() -> None:
    """Vanilla GRPO divides by group std (upweighting extreme-difficulty groups); Dr. GRPO does not."""
    # Group 1: 1/4 correct (low variance, harder); Group 2: 2/4 correct (higher variance, medium)
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0], dtype=torch.float32)

    adv_dr = compute_group_advantages(rewards, group_size=4, mode="dr_grpo")
    expected_dr = torch.tensor([0.75, -0.25, -0.25, -0.25, 0.5, 0.5, -0.5, -0.5])
    assert torch.allclose(adv_dr, expected_dr, atol=1e-6)

    adv_grpo = compute_group_advantages(rewards, group_size=4, mode="grpo", eps=1e-6)
    std_g1 = math.sqrt(0.75 * 0.25)  # 0.4330127
    std_g2 = 0.5
    expected_grpo = torch.tensor(
        [
            0.75 / (std_g1 + 1e-6),
            -0.25 / (std_g1 + 1e-6),
            -0.25 / (std_g1 + 1e-6),
            -0.25 / (std_g1 + 1e-6),
            0.5 / (std_g2 + 1e-6),
            0.5 / (std_g2 + 1e-6),
            -0.5 / (std_g2 + 1e-6),
            -0.5 / (std_g2 + 1e-6),
        ]
    )
    assert torch.allclose(adv_grpo, expected_grpo, atol=1e-5)
    # Zero-variance groups must produce exact 0 advantage without NaN.
    zero_var = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    assert torch.allclose(compute_group_advantages(zero_var, 4, mode="grpo"), torch.zeros(8))
    assert torch.allclose(compute_group_advantages(zero_var, 4, mode="dr_grpo"), torch.zeros(8))


def test_length_bias_in_vanilla_grpo_vs_invariance_in_dr_grpo() -> None:
    """Verify Dr. GRPO eliminates Vanilla GRPO's per-token gradient dilution on longer sequences."""
    # Sequence 0 has length 2, Sequence 1 has length 4, both on-policy (ratio = 1.0) with adv = -0.5.
    lp_base = torch.tensor(
        [
            [-1.0, -1.2, 0.0, 0.0],
            [-0.8, -0.9, -1.1, -1.3],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    old_lp = lp_base.detach().clone()
    adv = torch.tensor([-0.5, -0.5], dtype=torch.float32)
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=torch.float32)

    # Vanilla GRPO (seq_mean): per-token grad for seq i is -adv_i / (N * |o_i|).
    out_seq = compute_rlvr_loss(
        lp_base, old_lp, adv, mask, loss_agg="seq_mean", max_completion_tokens=16,
        clip_eps_low=0.2, clip_eps_high=0.2,
    )
    out_seq.loss.backward()
    grad_seq = lp_base.grad.clone()
    # Short seq (len 2): +0.5 / (2 * 2) = 0.125; Long seq (len 4): +0.5 / (2 * 4) = 0.0625 (half!)
    assert torch.allclose(grad_seq[0, :2], torch.full((2,), 0.125), atol=1e-6)
    assert torch.allclose(grad_seq[1, :4], torch.full((4,), 0.0625), atol=1e-6)
    assert torch.allclose(grad_seq[0, 2:], torch.zeros(2), atol=1e-6)

    # Dr. GRPO (dr_grpo): per-token grad is -adv_i / (N * L_max) regardless of response length!
    lp_dr = lp_base.detach().clone().requires_grad_(True)
    out_dr = compute_rlvr_loss(
        lp_dr, old_lp, adv, mask, loss_agg="dr_grpo", max_completion_tokens=16,
        clip_eps_low=0.2, clip_eps_high=0.2,
    )
    out_dr.loss.backward()
    expected_tok_grad = 0.5 / (2.0 * 16.0)  # identical for both short and long sequences
    assert torch.allclose(lp_dr.grad[0, :2], torch.full((2,), expected_tok_grad), atol=1e-6)
    assert torch.allclose(lp_dr.grad[1, :4], torch.full((4,), expected_tok_grad), atol=1e-6)

    # DAPO token_mean: per-token grad is -adv_i / sum(|o_i|) = +0.5 / 6.
    lp_tok = lp_base.detach().clone().requires_grad_(True)
    out_tok = compute_rlvr_loss(
        lp_tok, old_lp, adv, mask, loss_agg="token_mean", max_completion_tokens=16,
        clip_eps_low=0.2, clip_eps_high=0.2,
    )
    out_tok.loss.backward()
    expected_tm = 0.5 / 6.0
    assert torch.allclose(lp_tok.grad[0, :2], torch.full((2,), expected_tm), atol=1e-6)
    assert torch.allclose(lp_tok.grad[1, :4], torch.full((4,), expected_tm), atol=1e-6)


@pytest.mark.parametrize("loss_agg", ["seq_mean", "dr_grpo", "token_mean"])
def test_microbatch_accumulation_exact_equivalence(loss_agg: str) -> None:
    """Summing micro-batches with denom_override matches full mini-batch loss & gradients exactly."""
    torch.manual_seed(0)
    lp = torch.randn(4, 5, requires_grad=True)
    old_lp = lp.detach() + 0.05 * torch.randn(4, 5)
    adv = torch.tensor([0.5, -0.5, 0.25, -0.25])
    # Unequal lengths + 1 fully masked sequence to stress-test edge cases.
    mask = torch.tensor(
        [
            [1.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0, 0.0],
        ]
    )
    max_len = 10

    full_out = compute_rlvr_loss(
        lp, old_lp, adv, mask, loss_agg=loss_agg, max_completion_tokens=max_len,
        clip_eps_low=0.2, clip_eps_high=0.28,
    )
    full_out.loss.backward()
    full_grad = lp.grad.clone()

    # Exact mini-batch denominator used by trainer.py
    mb_valid_tokens = float(mask.sum().item())
    mb_active_seqs = float((mask.sum(dim=1) > 0).sum().item())
    if loss_agg == "seq_mean":
        denom = mb_active_seqs
    elif loss_agg == "dr_grpo":
        denom = mb_active_seqs * max_len
    else:
        denom = mb_valid_tokens

    lp_mb = lp.detach().clone().requires_grad_(True)
    total_mb_loss = 0.0
    for s in (slice(0, 2), slice(2, 4)):
        out = compute_rlvr_loss(
            lp_mb[s], old_lp[s], adv[s], mask[s], loss_agg=loss_agg,
            max_completion_tokens=max_len, clip_eps_low=0.2, clip_eps_high=0.28,
            denom_override=denom,
        )
        out.loss.backward()
        total_mb_loss += float(out.loss.detach().item())

    assert math.isclose(total_mb_loss, float(full_out.loss.detach().item()), abs_tol=1e-6)
    assert torch.allclose(lp_mb.grad, full_grad, atol=1e-6)


def test_clip_higher_asymmetric_bounds() -> None:
    """Clip-Higher (0.20 / 0.28) allows ratio=1.25 when adv>0 while symmetric 0.20 clips it."""
    # ratio = exp(log(1.25)) = 1.25 -> inside [0.80, 1.28] but above 1.20.
    old_lp = torch.tensor([[-1.0, -1.0]])
    lp_pos = torch.tensor([[-1.0 + math.log(1.25), -1.0 + math.log(0.75)]], requires_grad=True)
    adv_pos = torch.tensor([1.0])
    mask = torch.ones(1, 2)

    out_sym = compute_rlvr_loss(
        lp_pos, old_lp, adv_pos, mask, loss_agg="token_mean", max_completion_tokens=8,
        clip_eps_low=0.20, clip_eps_high=0.20,
    )
    out_asym = compute_rlvr_loss(
        lp_pos, old_lp, adv_pos, mask, loss_agg="token_mean", max_completion_tokens=8,
        clip_eps_low=0.20, clip_eps_high=0.28,
    )
    # Token 0 (ratio=1.25, adv=+1): clipped under symmetric 0.20, unclipped under 0.28.
    assert math.isclose(out_sym.clip_high_fraction, 0.5, abs_tol=1e-6)
    assert math.isclose(out_asym.clip_high_fraction, 0.0, abs_tol=1e-6)
    assert float(out_asym.loss.item()) < float(out_sym.loss.item())

    # Negative advantage with ratio=0.75 (< 1 - 0.20) must clip on lower bound.
    adv_neg = torch.tensor([-1.0])
    out_neg = compute_rlvr_loss(
        lp_pos, old_lp, adv_neg, mask, loss_agg="token_mean", max_completion_tokens=8,
        clip_eps_low=0.20, clip_eps_high=0.28,
    )
    assert math.isclose(out_neg.clip_low_fraction, 0.5, abs_tol=1e-6)
    assert math.isclose(out_neg.clip_high_fraction, 0.0, abs_tol=1e-6)


def test_entropy_adaptive_clip_higher() -> None:
    """Verify Entropy-Adaptive Clip-Higher widens smoothly below target and respects cap."""
    # Disabled -> always returns base clip_eps_high.
    assert compute_effective_clip_high(0.28, batch_entropy=0.05, adaptive=False) == pytest.approx(0.28)
    # Above target -> unchanged.
    assert compute_effective_clip_high(
        0.28, batch_entropy=0.35, adaptive=True, entropy_target=0.25,
        adaptive_clip_gain=0.4, clip_eps_high_max=0.40,
    ) == pytest.approx(0.28)
    # Below target (deficit = 0.10 -> +0.04 = 0.32).
    assert compute_effective_clip_high(
        0.28, batch_entropy=0.15, adaptive=True, entropy_target=0.25,
        adaptive_clip_gain=0.4, clip_eps_high_max=0.40,
    ) == pytest.approx(0.32)
    # Severe entropy collapse -> clamped at clip_eps_high_max.
    assert compute_effective_clip_high(
        0.28, batch_entropy=0.0, adaptive=True, entropy_target=0.50,
        adaptive_clip_gain=0.8, clip_eps_high_max=0.40,
    ) == pytest.approx(0.40)


def test_k3_kl_and_overlong_modes_and_empty_mask_guard() -> None:
    """Verify K3 KL math, overlong soft penalty ramp, and all-masked safeguard."""
    lp = torch.tensor([[-1.0, -2.0]], requires_grad=True)
    ref_lp = torch.tensor([[-1.0, -1.5]])
    kl = compute_k3_kl(lp, ref_lp)
    assert kl[0, 0].item() == pytest.approx(0.0, abs=1e-6)
    expected_kl1 = math.exp(0.5) - 0.5 - 1.0
    assert kl[0, 1].item() == pytest.approx(expected_kl1, abs=1e-6)
    assert (kl >= -1e-7).all()

    # Overlong soft penalty: L_max=512, L_cache=64 -> threshold=448.
    rewards = torch.tensor([1.0, 1.0, 1.0, 0.0])
    lengths = torch.tensor([300, 448, 480, 512])
    penalized = apply_overlong_soft_penalty(rewards, lengths, 512, 64, penalty=0.5)
    assert torch.allclose(penalized, torch.tensor([1.0, 1.0, 0.75, -0.5]), atol=1e-6)

    # Verify K3 KL contributes to loss and gradients when kl_coef > 0.
    lp_kl = torch.tensor([[-1.0, -2.0]], requires_grad=True)
    out_kl = compute_rlvr_loss(
        lp_kl, lp_kl.detach(), torch.tensor([0.0]), torch.ones(1, 2),
        loss_agg="token_mean", max_completion_tokens=16,
        clip_eps_low=0.2, clip_eps_high=0.2, kl_coef=0.1, ref_logprobs=ref_lp,
    )
    assert out_kl.ref_kl == pytest.approx(expected_kl1 / 2.0, abs=1e-6)
    assert float(out_kl.loss.item()) == pytest.approx(0.1 * expected_kl1 / 2.0, abs=1e-6)
    out_kl.loss.backward()
    assert lp_kl.grad[0, 0].item() == pytest.approx(0.0, abs=1e-6)
    assert lp_kl.grad[0, 1].item() < 0.0  # Pulls lp (-2.0) upward toward ref_lp (-1.5)

    # All-masked safeguard: returns finite 0.0 loss, valid_tokens=0, backward produces zero grads.
    empty_mask = torch.zeros_like(lp)
    out = compute_rlvr_loss(
        lp, lp.detach(), torch.tensor([1.0]), empty_mask,
        loss_agg="token_mean", max_completion_tokens=16,
        clip_eps_low=0.2, clip_eps_high=0.28, kl_coef=0.05, ref_logprobs=ref_lp,
    )
    assert out.valid_tokens == 0
    assert out.active_seqs == 0
    assert float(out.loss.item()) == 0.0
    out.loss.backward()
    assert torch.allclose(lp.grad, torch.zeros_like(lp))

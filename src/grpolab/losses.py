"""Pure PyTorch RLVR objectives: Vanilla GRPO, Dr. GRPO, and DAPO additions.

All math is computed explicitly in float32 for numerical stability across CPU,
T4 (fp16), and A100/L4/G4 (bf16).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LossOutput:
    """Scalar loss tensor plus detached diagnostic scalars for logging."""

    loss: torch.Tensor
    valid_tokens: int
    active_seqs: int
    clip_fraction: float
    clip_high_fraction: float
    clip_low_fraction: float
    approx_kl: float
    ref_kl: float
    mean_entropy: float


def apply_overlong_soft_penalty(
    rewards: torch.Tensor,
    response_lengths: torch.Tensor,
    max_completion_tokens: int,
    cache_tokens: int,
    penalty: float,
) -> torch.Tensor:
    """DAPO soft overlong punishment ramping linearly over [L_max - L_cache, L_max].

    Args:
        rewards: [B] float tensor of raw verifier rewards.
        response_lengths: [B] int/float tensor of generated token counts.
        max_completion_tokens: L_max token budget.
        cache_tokens: L_cache soft-penalty ramp width (> 0).
        penalty: Maximum penalty subtracted at length == L_max.
    """
    rewards_f = rewards.float()
    lengths_f = response_lengths.float()
    threshold = float(max_completion_tokens - cache_tokens)
    excess = (lengths_f - threshold).clamp(min=0.0, max=float(cache_tokens))
    soft_pen = float(penalty) * (excess / float(cache_tokens))
    return rewards_f - soft_pen


def compute_group_advantages(
    rewards: torch.Tensor,
    group_size: int,
    mode: str = "dr_grpo",
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute group-relative advantages for P prompts x G rollouts.

    Args:
        rewards: [P * G] reward tensor grouped contiguously by prompt.
        group_size: G rollouts per prompt (>= 2).
        mode:
            - "grpo" (Vanilla GRPO): (r_i - mean(r)) / (std(r) + eps)
            - "dr_grpo" (Dr. GRPO):  r_i - mean(r)   (removes question-difficulty bias)
    """
    if rewards.ndim != 1 or rewards.numel() % group_size != 0:
        raise ValueError(
            f"rewards must be 1-D with length divisible by group_size={group_size}, "
            f"got shape {tuple(rewards.shape)}"
        )

    grouped = rewards.float().view(-1, group_size)  # [P, G]
    mean = grouped.mean(dim=1, keepdim=True)
    centered = grouped - mean

    if mode == "dr_grpo":
        adv = centered
    elif mode == "grpo":
        # Population std over the G rollouts; zero-variance groups yield exact 0.0 advantage.
        std = grouped.std(dim=1, unbiased=False, keepdim=True)
        adv = centered / (std + eps)
    else:
        raise ValueError(f"Unsupported advantage mode: {mode!r}")

    return adv.reshape(-1)


def compute_effective_clip_high(
    clip_eps_high: float,
    batch_entropy: float,
    adaptive: bool = False,
    entropy_target: float = 0.25,
    adaptive_clip_gain: float = 0.40,
    clip_eps_high_max: float = 0.40,
) -> float:
    """Compute upper clip bound, optionally widening smoothly when entropy drops.

    Formula (Entropy-Adaptive Clip-Higher):
        eps_high_eff = clip(
            eps_high + gain * max(0, entropy_target - batch_entropy),
            eps_high,
            clip_eps_high_max,
        )
    """
    base = float(clip_eps_high)
    if not adaptive:
        return base
    deficit = max(0.0, float(entropy_target) - float(batch_entropy))
    widened = base + float(adaptive_clip_gain) * deficit
    return min(float(clip_eps_high_max), max(base, widened))


def compute_k3_kl(
    logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
) -> torch.Tensor:
    """Unbiased K3 KL divergence estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1.

    Computed in float32 with safe exponent clamping to prevent fp16/bf16 overflow.
    """
    delta = (ref_logprobs.float() - logprobs.float()).clamp(min=-20.0, max=20.0)
    return torch.exp(delta) - delta - 1.0


def compute_rlvr_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    loss_agg: str,
    max_completion_tokens: int,
    clip_eps_low: float,
    clip_eps_high: float,
    kl_coef: float = 0.0,
    ref_logprobs: torch.Tensor | None = None,
    token_entropy: torch.Tensor | None = None,
    denom_override: float | None = None,
) -> LossOutput:
    """Compute Vanilla GRPO, Dr. GRPO, or DAPO clipped policy-gradient loss.

    Tensor shapes:
        logprobs:      [B, C] current policy log pi_theta(o_{i,t} | q, o_{i,<t})
        old_logprobs:  [B, C] detached behavior policy log pi_{theta_old}
        advantages:    [B]    detached group-relative advantage A_i
        loss_mask:     [B, C] 1.0 for active completion tokens, 0.0 for pad / masked seqs
        ref_logprobs:  [B, C] optional detached reference policy log pi_ref
        token_entropy: [B, C] optional detached per-token policy entropy (for logging)

    When `denom_override` is passed (for exact micro-batch gradient accumulation across
    a larger mini-batch), the returned scalar is `numerator / denom_override`, where
    `numerator` is the unnormalized sum of per-sequence means (`seq_mean`) or per-token
    losses (`dr_grpo` / `token_mean`).
    """
    lp = logprobs.float()
    old_lp = old_logprobs.detach().float()
    adv = advantages.detach().float().unsqueeze(1)  # [B, 1]
    mask = loss_mask.float()  # [B, C]

    seq_lengths = mask.sum(dim=1)  # [B]
    active_seq_mask = (seq_lengths > 0).float()  # [B]
    num_active_seqs = int(active_seq_mask.sum().item())
    total_tokens_t = mask.sum()
    valid_tokens = int(total_tokens_t.item())

    # Empty / all-masked safeguard: return zero loss without NaN or division by zero.
    if valid_tokens == 0 or num_active_seqs == 0:
        zero_loss = lp.sum() * 0.0
        return LossOutput(
            loss=zero_loss,
            valid_tokens=0,
            active_seqs=0,
            clip_fraction=0.0,
            clip_high_fraction=0.0,
            clip_low_fraction=0.0,
            approx_kl=0.0,
            ref_kl=0.0,
            mean_entropy=0.0,
        )

    # Importance ratio rho_{i,t} = exp(log pi_theta - log pi_old)
    log_ratio = (lp - old_lp).clamp(min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - float(clip_eps_low), 1.0 + float(clip_eps_high))

    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    pg_loss = -torch.minimum(surr1, surr2)  # [B, C]

    per_token_loss = pg_loss
    ref_kl_mean = 0.0
    if kl_coef > 0.0:
        if ref_logprobs is None:
            raise ValueError("ref_logprobs must be provided when kl_coef > 0")
        k3_kl = compute_k3_kl(lp, ref_logprobs.detach())
        per_token_loss = per_token_loss + float(kl_coef) * k3_kl
        ref_kl_mean = float(((k3_kl * mask).sum() / total_tokens_t.clamp(min=1.0)).item())

    masked_loss = per_token_loss * mask  # [B, C]

    if loss_agg == "seq_mean":
        # Vanilla GRPO: (1 / N_active) * sum_i [ (1 / |o_i|) * sum_t ell_{i,t} ]
        per_seq_mean = masked_loss.sum(dim=1) / seq_lengths.clamp(min=1.0)
        numerator = (per_seq_mean * active_seq_mask).sum()
        denom = float(denom_override) if denom_override is not None else float(num_active_seqs)
        loss = numerator / max(denom, 1.0)
    elif loss_agg == "dr_grpo":
        # Dr. GRPO: (1 / (N_active * L_max)) * sum_i sum_t ell_{i,t}
        numerator = masked_loss.sum()
        default_denom = float(num_active_seqs) * float(max_completion_tokens)
        denom = float(denom_override) if denom_override is not None else default_denom
        loss = numerator / max(denom, 1.0)
    elif loss_agg == "token_mean":
        # DAPO token-level policy gradient: (1 / sum_i |o_i|) * sum_i sum_t ell_{i,t}
        numerator = masked_loss.sum()
        denom = float(denom_override) if denom_override is not None else float(valid_tokens)
        loss = numerator / max(denom, 1.0)
    else:
        raise ValueError(f"Unsupported loss_agg: {loss_agg!r}")

    with torch.no_grad():
        active_tok = mask > 0.5
        # Active clipping occurs only when the clipped surrogate actually binds.
        clipped_high = active_tok & (adv > 0.0) & (ratio > 1.0 + float(clip_eps_high))
        clipped_low = active_tok & (adv < 0.0) & (ratio < 1.0 - float(clip_eps_low))
        clipped_any = clipped_high | clipped_low

        denom_tok = float(max(valid_tokens, 1))
        clip_high_frac = float(clipped_high.float().sum().item() / denom_tok)
        clip_low_frac = float(clipped_low.float().sum().item() / denom_tok)
        clip_frac = float(clipped_any.float().sum().item() / denom_tok)

        # Standard Schulman approx KL between old and new policy: (r - 1) - log(r)
        approx_kl_tok = ((ratio - 1.0) - log_ratio) * mask
        approx_kl = float(approx_kl_tok.sum().item() / denom_tok)

        if token_entropy is not None:
            mean_ent = float((token_entropy.detach().float() * mask).sum().item() / denom_tok)
        else:
            mean_ent = 0.0

    return LossOutput(
        loss=loss,
        valid_tokens=valid_tokens,
        active_seqs=num_active_seqs,
        clip_fraction=clip_frac,
        clip_high_fraction=clip_high_frac,
        clip_low_fraction=clip_low_frac,
        approx_kl=approx_kl,
        ref_kl=ref_kl_mean,
        mean_entropy=mean_ent,
    )

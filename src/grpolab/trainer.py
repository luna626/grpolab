"""Unified RLVR trainer supporting Vanilla GRPO, Dr. GRPO, DAPO, and adaptive Clip-Higher."""

from __future__ import annotations

import json
import math
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from grpolab.config import ExperimentConfig
from grpolab.data import MathExample, format_prompt, load_gsm8k_eval, load_gsm8k_train
from grpolab.grader import grade_response
from grpolab.losses import (
    apply_overlong_soft_penalty,
    compute_effective_clip_high,
    compute_group_advantages,
    compute_rlvr_loss,
)
from grpolab.preflight import DeviceSpec, check_writable_dir, resolve_device_and_dtype
from grpolab.rollout import (
    RolloutBatch,
    compute_batched_logprobs,
    compute_completion_logprobs,
    generate_rollouts,
    load_model_and_tokenizer,
    set_model_for_training,
)


@dataclass
class GroupFilterResult:
    """Result of identifying zero-variance (all-correct or all-wrong) rollout groups."""

    keep_group_mask: torch.Tensor  # [P] bool
    keep_seq_indices: list[int]  # indices into [0, P * G)
    total_groups: int
    kept_groups: int
    zero_var_groups: int
    all_correct_groups: int
    all_wrong_groups: int


def filter_zero_variance_groups(
    rewards: torch.Tensor,
    group_size: int,
    tol: float = 1e-6,
) -> GroupFilterResult:
    """Identify prompt groups whose G rollouts all received identical reward.

    Used both for diagnostic logging (all runs) and DAPO Dynamic Sampling filtering.
    """
    if rewards.ndim != 1 or rewards.numel() % group_size != 0:
        raise ValueError(
            f"rewards must be 1-D with length divisible by group_size={group_size}, "
            f"got shape {tuple(rewards.shape)}"
        )

    grouped = rewards.float().view(-1, group_size)  # [P, G]
    num_groups = grouped.shape[0]
    row_min = grouped.min(dim=1).values
    row_max = grouped.max(dim=1).values

    zero_var = (row_max - row_min) <= tol
    all_correct = zero_var & (row_min >= 1.0 - tol)
    all_wrong = zero_var & (row_max <= tol)
    keep_group_mask = ~zero_var

    keep_seq_indices: list[int] = []
    for g_idx in range(num_groups):
        if bool(keep_group_mask[g_idx].item()):
            base = g_idx * group_size
            keep_seq_indices.extend(range(base, base + group_size))

    return GroupFilterResult(
        keep_group_mask=keep_group_mask,
        keep_seq_indices=keep_seq_indices,
        total_groups=num_groups,
        kept_groups=int(keep_group_mask.sum().item()),
        zero_var_groups=int(zero_var.sum().item()),
        all_correct_groups=int(all_correct.sum().item()),
        all_wrong_groups=int(all_wrong.sum().item()),
    )


def seed_everything(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _concat_rollout_batches(
    batches: list[tuple[RolloutBatch, list[int], torch.Tensor, list[bool]]],
    pad_token_id: int,
) -> tuple[RolloutBatch, torch.Tensor, list[bool]]:
    """Slice and concatenate kept trajectories across dynamic-sampling rounds.

    Prompts are left-padded to the max prompt width across rounds; completions are
    right-padded to the max completion width across rounds.
    """
    max_p = max(b.prompt_ids.shape[1] for b, _, _, _ in batches)
    max_c = max(b.completion_ids.shape[1] for b, _, _, _ in batches)

    p_ids_list: list[torch.Tensor] = []
    p_mask_list: list[torch.Tensor] = []
    c_ids_list: list[torch.Tensor] = []
    c_mask_list: list[torch.Tensor] = []
    c_len_list: list[torch.Tensor] = []
    trunc_list: list[torch.Tensor] = []
    texts: list[str] = []
    rewards_list: list[torch.Tensor] = []
    has_boxed_list: list[bool] = []

    for batch, keep_idxs, raw_rewards, has_boxed in batches:
        if not keep_idxs:
            continue
        idx_t = torch.tensor(keep_idxs, dtype=torch.long)

        p_ids = batch.prompt_ids[idx_t]
        p_mask = batch.prompt_mask[idx_t]
        if p_ids.shape[1] < max_p:
            pad_w = max_p - p_ids.shape[1]
            p_ids = torch.cat(
                [torch.full((p_ids.shape[0], pad_w), pad_token_id, dtype=p_ids.dtype), p_ids],
                dim=1,
            )
            p_mask = torch.cat(
                [torch.zeros((p_mask.shape[0], pad_w), dtype=p_mask.dtype), p_mask],
                dim=1,
            )

        c_ids = batch.completion_ids[idx_t]
        c_mask = batch.completion_mask[idx_t]
        if c_ids.shape[1] < max_c:
            pad_w = max_c - c_ids.shape[1]
            c_ids = torch.cat(
                [c_ids, torch.full((c_ids.shape[0], pad_w), pad_token_id, dtype=c_ids.dtype)],
                dim=1,
            )
            c_mask = torch.cat(
                [c_mask, torch.zeros((c_mask.shape[0], pad_w), dtype=c_mask.dtype)],
                dim=1,
            )

        p_ids_list.append(p_ids)
        p_mask_list.append(p_mask)
        c_ids_list.append(c_ids)
        c_mask_list.append(c_mask)
        c_len_list.append(batch.completion_lengths[idx_t])
        trunc_list.append(batch.truncated[idx_t])
        rewards_list.append(raw_rewards[idx_t])
        for i in keep_idxs:
            texts.append(batch.completion_texts[i])
            has_boxed_list.append(has_boxed[i])

    merged = RolloutBatch(
        prompt_ids=torch.cat(p_ids_list, dim=0),
        prompt_mask=torch.cat(p_mask_list, dim=0),
        completion_ids=torch.cat(c_ids_list, dim=0),
        completion_mask=torch.cat(c_mask_list, dim=0),
        completion_lengths=torch.cat(c_len_list, dim=0),
        truncated=torch.cat(trunc_list, dim=0),
        completion_texts=texts,
    )
    return merged, torch.cat(rewards_list, dim=0), has_boxed_list


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay to 10% of peak learning rate."""
    warmup = max(0, int(warmup_steps))
    total = max(1, int(total_steps))

    def _lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if total <= warmup:
            return 1.0
        progress = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def find_latest_checkpoint(run_dir: Path) -> Path | None:
    """Return the highest-numbered `checkpoints/step_*` directory inside run_dir."""
    ckpt_root = run_dir / "checkpoints"
    if not ckpt_root.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for path in ckpt_root.iterdir():
        if path.is_dir() and path.name.startswith("step_"):
            try:
                step_num = int(path.name.split("_", 1)[1])
                if (path / "trainer_state.pt").is_file():
                    candidates.append((step_num, path))
            except ValueError:
                continue
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def save_checkpoint(
    ckpt_dir: Path,
    model: nn.Module,
    tokenizer: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
    step: int,
    data_cursor: int,
    cfg: ExperimentConfig,
) -> Path:
    """Persist adapter/model weights, optimizer/scheduler/scaler, and exact RNG states."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    is_peft = hasattr(model, "peft_config")
    weights_subdir = ckpt_dir / ("adapter" if is_peft else "model")
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(weights_subdir)
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(ckpt_dir / "tokenizer")

    state: dict[str, Any] = {
        "step": step,
        "data_cursor": data_cursor,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "py_rng": random.getstate(),
        "np_rng": np.random.get_state(),
        "torch_rng": torch.random.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "is_peft": is_peft,
    }
    if is_peft:
        from peft import get_peft_model_state_dict

        state["peft_state_dict"] = get_peft_model_state_dict(model)
    else:
        state["model_state_dict"] = model.state_dict()

    torch.save(state, ckpt_dir / "trainer_state.pt")
    cfg.save_yaml(ckpt_dir / "config.yaml")
    return ckpt_dir


def load_checkpoint(
    ckpt_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
) -> tuple[int, int]:
    """Restore model/adapter weights, optimizer, scheduler, scaler, and RNG states."""
    state_path = ckpt_dir / "trainer_state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(f"Missing trainer_state.pt in checkpoint: {ckpt_dir}")

    state = torch.load(state_path, map_location="cpu", weights_only=False)
    if state.get("is_peft"):
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(model, state["peft_state_dict"])
    elif "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])

    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if scaler is not None and state.get("scaler") is not None:
        scaler.load_state_dict(state["scaler"])

    if "py_rng" in state:
        random.setstate(state["py_rng"])
    if "np_rng" in state:
        np.random.set_state(state["np_rng"])
    if "torch_rng" in state:
        torch.random.set_rng_state(state["torch_rng"])
    if torch.cuda.is_available() and state.get("cuda_rng") is not None:
        torch.cuda.set_rng_state_all(state["cuda_rng"])

    return int(state["step"]), int(state["data_cursor"])


def _prune_old_checkpoints(run_dir: Path, keep_last: int) -> None:
    """Delete older step_* checkpoints beyond keep_last to stay light on Drive disk."""
    if keep_last <= 0:
        return
    ckpt_root = run_dir / "checkpoints"
    if not ckpt_root.is_dir():
        return
    step_dirs: list[tuple[int, Path]] = []
    for path in ckpt_root.iterdir():
        if path.is_dir() and path.name.startswith("step_"):
            try:
                step_dirs.append((int(path.name.split("_", 1)[1]), path))
            except ValueError:
                continue
    step_dirs.sort(key=lambda x: x[0])
    for _, old_dir in step_dirs[:-keep_last]:
        shutil.rmtree(old_dir, ignore_errors=True)


@torch.no_grad()
def _run_inline_eval(
    model: nn.Module,
    tokenizer: Any,
    examples: list[MathExample],
    cfg: ExperimentConfig,
    device: torch.device,
) -> dict[str, float]:
    """Quick deterministic greedy validation slice during training."""
    if not examples:
        return {}
    prompts = [format_prompt(ex.question, tokenizer) for ex in examples]
    rollout = generate_rollouts(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        group_size=1,
        max_prompt_tokens=cfg.max_prompt_tokens,
        max_completion_tokens=cfg.max_completion_tokens,
        temperature=1.0,
        top_p=1.0,
        gen_batch_size=cfg.eval_batch_size,
        device=device,
        do_sample=False,
    )
    correct_flags: list[bool] = []
    for text, ex in zip(rollout.completion_texts, examples, strict=True):
        res = grade_response(text, ex.answer, require_boxed=cfg.require_boxed)
        correct_flags.append(res.correct)

    acc = float(sum(correct_flags)) / float(len(correct_flags))
    mean_len = float(rollout.completion_lengths.float().mean().item())
    return {"val_gsm8k_acc": acc, "val_gsm8k_len": mean_len}


def train_rlvr(
    cfg: ExperimentConfig,
    model: nn.Module | None = None,
    tokenizer: Any | None = None,
    train_examples: list[MathExample] | None = None,
    inline_val_examples: list[MathExample] | None = None,
    device_spec: DeviceSpec | None = None,
) -> list[dict[str, Any]]:
    """Execute the unified GRPO / Dr. GRPO / DAPO training loop.

    Optional `model`, `tokenizer`, `train_examples`, and `device_spec` arguments allow
    deterministic CPU unit and smoke tests to inject tiny synthetic models/datasets
    without touching Hugging Face downloads.
    """
    cfg.validate()
    run_dir = check_writable_dir(cfg.resolved_output_dir())
    cfg.save_yaml(run_dir / "config.yaml")

    if device_spec is None:
        device_spec = resolve_device_and_dtype(cfg.dtype)

    seed_everything(cfg.seed)

    if model is None or tokenizer is None:
        model, tokenizer = load_model_and_tokenizer(cfg, device_spec)
    else:
        model.to(device_spec.device)
        set_model_for_training(model, cfg.gradient_checkpointing)

    if train_examples is None:
        train_examples = load_gsm8k_train(seed=cfg.seed)
    if not train_examples:
        raise ValueError("train_examples must be non-empty")

    if inline_val_examples is None and cfg.eval_every > 0 and cfg.inline_eval_size > 0:
        inline_val_examples = load_gsm8k_eval(num_samples=cfg.inline_eval_size, seed=cfg.seed)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters found on model.")

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = build_lr_scheduler(optimizer, cfg.warmup_steps, cfg.num_steps)
    has_fp32_trainable = all(p.dtype == torch.float32 for p in trainable_params)
    scaler = (
        torch.amp.GradScaler("cuda", enabled=True)
        if (device_spec.use_grad_scaler and device_spec.device.type == "cuda" and has_fp32_trainable)
        else None
    )

    start_step = 0
    data_cursor = 0
    if cfg.resume and cfg.resume != "none":
        resume_dir = (
            find_latest_checkpoint(run_dir)
            if cfg.resume == "auto"
            else Path(cfg.resume).expanduser().resolve()
        )
        if resume_dir is not None and resume_dir.is_dir():
            start_step, data_cursor = load_checkpoint(
                resume_dir, model, optimizer, scheduler, scaler
            )
            print(f"[grpolab] Resumed from {resume_dir} at step {start_step}")
        elif cfg.resume != "auto":
            raise FileNotFoundError(f"Requested resume checkpoint not found: {resume_dir}")

    metrics_path = run_dir / "metrics.jsonl"
    history: list[dict[str, Any]] = []
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def _next_examples(count: int) -> list[MathExample]:
        nonlocal data_cursor
        picked: list[MathExample] = []
        n_total = len(train_examples)
        for _ in range(count):
            picked.append(train_examples[data_cursor % n_total])
            data_cursor += 1
        return picked

    for step in range(start_step + 1, cfg.num_steps + 1):
        step_t0 = time.perf_counter()
        if device_spec.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device_spec.device)

        # ---- 1. Rollout generation & grading (with optional DAPO Dynamic Sampling) ----
        rollout_t0 = time.perf_counter()
        max_rounds = (cfg.max_resample_rounds + 1) if cfg.dynamic_sampling else 1
        kept_chunks: list[tuple[RolloutBatch, list[int], torch.Tensor, list[bool]]] = []
        kept_groups_so_far = 0
        total_groups_sampled = 0
        total_zero_var_groups = 0
        total_all_correct_groups = 0
        total_all_wrong_groups = 0
        sampled_correct_sum = 0.0
        sampled_total_count = 0
        sampled_boxed_sum = 0
        rounds_used = 0

        for round_idx in range(max_rounds):
            rounds_used = round_idx + 1
            need_prompts = (
                cfg.prompts_per_step - kept_groups_so_far
                if cfg.dynamic_sampling
                else cfg.prompts_per_step
            )
            if need_prompts <= 0:
                break

            batch_examples = _next_examples(need_prompts)
            batch_prompts = [format_prompt(ex.question, tokenizer) for ex in batch_examples]
            rollout = generate_rollouts(
                model=model,
                tokenizer=tokenizer,
                prompts=batch_prompts,
                group_size=cfg.group_size,
                max_prompt_tokens=cfg.max_prompt_tokens,
                max_completion_tokens=cfg.max_completion_tokens,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                gen_batch_size=cfg.gen_batch_size,
                device=device_spec.device,
                do_sample=True,
            )

            expanded_answers = [ex.answer for ex in batch_examples for _ in range(cfg.group_size)]
            grades = [
                grade_response(txt, ans, require_boxed=cfg.require_boxed)
                for txt, ans in zip(rollout.completion_texts, expanded_answers, strict=True)
            ]
            raw_rewards = torch.tensor([g.reward for g in grades], dtype=torch.float32)
            has_boxed = [g.has_boxed for g in grades]
            sampled_correct_sum += float(raw_rewards.sum().item())
            sampled_total_count += int(raw_rewards.numel())
            sampled_boxed_sum += sum(has_boxed)

            filt = filter_zero_variance_groups(raw_rewards, cfg.group_size)
            total_groups_sampled += filt.total_groups
            total_zero_var_groups += filt.zero_var_groups
            total_all_correct_groups += filt.all_correct_groups
            total_all_wrong_groups += filt.all_wrong_groups

            if cfg.dynamic_sampling:
                if filt.keep_seq_indices:
                    kept_chunks.append((rollout, filt.keep_seq_indices, raw_rewards, has_boxed))
                    kept_groups_so_far += filt.kept_groups
                if kept_groups_so_far >= cfg.prompts_per_step:
                    break
            else:
                all_idxs = list(range(raw_rewards.numel()))
                kept_chunks.append((rollout, all_idxs, raw_rewards, has_boxed))
                kept_groups_so_far = filt.total_groups
                break

        rollout_time = time.perf_counter() - rollout_t0
        zero_var_rate = total_zero_var_groups / float(max(total_groups_sampled, 1))
        all_correct_rate = total_all_correct_groups / float(max(total_groups_sampled, 1))
        all_wrong_rate = total_all_wrong_groups / float(max(total_groups_sampled, 1))
        unbiased_train_acc = sampled_correct_sum / float(max(sampled_total_count, 1))
        unbiased_boxed_rate = sampled_boxed_sum / float(max(sampled_total_count, 1))

        # Safeguard: if dynamic sampling yielded 0 informative groups, skip cleanly.
        if not kept_chunks or kept_groups_so_far == 0:
            step_time = time.perf_counter() - step_t0
            peak_vram_mb = (
                torch.cuda.max_memory_allocated(device_spec.device) / (1024**2)
                if device_spec.device.type == "cuda"
                else 0.0
            )
            record = {
                "step": step,
                "skipped_step": True,
                "performed_updates": 0,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_acc": unbiased_train_acc,
                "kept_train_acc": None,
                "mean_reward": unbiased_train_acc,
                "has_boxed_rate": unbiased_boxed_rate,
                "mean_len": 0.0,
                "mean_len_correct": float("nan"),
                "mean_len_incorrect": float("nan"),
                "truncation_rate": 0.0,
                "loss": 0.0,
                "entropy": 0.0,
                "rollout_entropy": 0.0,
                "clip_fraction": 0.0,
                "clip_high_fraction": 0.0,
                "clip_low_fraction": 0.0,
                "effective_clip_eps_high": float(cfg.clip_eps_high),
                "approx_kl": 0.0,
                "ref_kl": 0.0,
                "grad_norm": 0.0,
                "zero_var_rate": zero_var_rate,
                "all_correct_rate": all_correct_rate,
                "all_wrong_rate": all_wrong_rate,
                "resample_rounds": rounds_used,
                "kept_groups": 0,
                "step_time_sec": round(step_time, 3),
                "rollout_time_sec": round(rollout_time, 3),
                "update_time_sec": 0.0,
                "peak_vram_mb": round(peak_vram_mb, 1),
            }
            history.append(record)
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
            if cfg.save_every > 0 and step % cfg.save_every == 0:
                save_checkpoint(
                    run_dir / "checkpoints" / f"step_{step:04d}",
                    model,
                    tokenizer,
                    optimizer,
                    scheduler,
                    scaler,
                    step,
                    data_cursor,
                    cfg,
                )
                _prune_old_checkpoints(run_dir, cfg.keep_last_checkpoints)
            continue

        merged_rollout, raw_rewards, _ = _concat_rollout_batches(
            kept_chunks, pad_token_id=pad_id
        )

        # ---- 2. Rewards, overlong handling, advantages, and old/ref log-probs ----
        update_t0 = time.perf_counter()
        eff_rewards = raw_rewards.clone()
        if cfg.overlong_mode == "soft_penalty":
            eff_rewards = apply_overlong_soft_penalty(
                rewards=eff_rewards,
                response_lengths=merged_rollout.completion_lengths,
                max_completion_tokens=cfg.max_completion_tokens,
                cache_tokens=cfg.overlong_cache_tokens,
                penalty=cfg.overlong_penalty,
            )

        advantages = compute_group_advantages(
            rewards=eff_rewards,
            group_size=cfg.group_size,
            mode=cfg.advantage_norm,
        )

        loss_mask = merged_rollout.completion_mask.clone()
        if cfg.overlong_mode == "mask":
            loss_mask[merged_rollout.truncated] = 0.0

        # Old policy log-probs and rollout entropy (for Entropy-Adaptive Clip-Higher)
        old_logprobs, rollout_ent = compute_batched_logprobs(
            model=model,
            prompt_ids=merged_rollout.prompt_ids,
            prompt_mask=merged_rollout.prompt_mask,
            completion_ids=merged_rollout.completion_ids,
            completion_mask=merged_rollout.completion_mask,
            micro_batch_size=cfg.micro_batch_size,
            device=device_spec.device,
            disable_adapter=False,
            return_entropy=True,
        )
        total_comp_tokens = float(merged_rollout.completion_mask.sum().item())
        rollout_entropy_mean = (
            float((rollout_ent * merged_rollout.completion_mask).sum().item() / total_comp_tokens)
            if (rollout_ent is not None and total_comp_tokens > 0)
            else 0.0
        )

        effective_clip_high = compute_effective_clip_high(
            clip_eps_high=cfg.clip_eps_high,
            batch_entropy=rollout_entropy_mean,
            adaptive=cfg.adaptive_clip_higher,
            entropy_target=cfg.entropy_target,
            adaptive_clip_gain=cfg.adaptive_clip_gain,
            clip_eps_high_max=cfg.clip_eps_high_max,
        )

        ref_logprobs: torch.Tensor | None = None
        if cfg.kl_coef > 0.0:
            ref_logprobs, _ = compute_batched_logprobs(
                model=model,
                prompt_ids=merged_rollout.prompt_ids,
                prompt_mask=merged_rollout.prompt_mask,
                completion_ids=merged_rollout.completion_ids,
                completion_mask=merged_rollout.completion_mask,
                micro_batch_size=cfg.micro_batch_size,
                device=device_spec.device,
                disable_adapter=True,
                return_entropy=False,
            )

        # ---- 3. PPO / GRPO multi-epoch mini-batch updates (use_cache=False) ----
        set_model_for_training(model, cfg.gradient_checkpointing)
        num_seqs = merged_rollout.prompt_ids.shape[0]
        actual_num_mb = max(1, min(cfg.num_mini_batches, num_seqs))

        loss_vals: list[float] = []
        ent_vals: list[float] = []
        clip_vals: list[float] = []
        clip_hi_vals: list[float] = []
        clip_lo_vals: list[float] = []
        approx_kl_vals: list[float] = []
        ref_kl_vals: list[float] = []
        grad_norms: list[float] = []
        performed_updates = 0

        use_autocast = device_spec.device.type == "cuda" and device_spec.torch_dtype in (
            torch.bfloat16,
            torch.float16,
        )

        for _epoch in range(cfg.ppo_epochs):
            perm = torch.randperm(num_seqs)
            mini_batches = torch.chunk(perm, actual_num_mb)
            for mb_idx_t in mini_batches:
                mb_mask = loss_mask[mb_idx_t]
                mb_valid_tokens = int(mb_mask.sum().item())
                mb_active_seqs = int((mb_mask.sum(dim=1) > 0).sum().item())

                # Safeguard: skip all-masked mini-batch without NaN or bogus optimizer step.
                if mb_valid_tokens == 0 or mb_active_seqs == 0:
                    continue

                if cfg.loss_agg == "seq_mean":
                    mb_denom = float(mb_active_seqs)
                elif cfg.loss_agg == "dr_grpo":
                    mb_denom = float(mb_active_seqs) * float(cfg.max_completion_tokens)
                elif cfg.loss_agg == "token_mean":
                    mb_denom = float(mb_valid_tokens)
                else:
                    raise ValueError(f"Unsupported loss_agg: {cfg.loss_agg!r}")

                optimizer.zero_grad(set_to_none=True)
                mb_loss_acc = 0.0
                mb_tok_total = 0
                mb_ent_sum = 0.0
                mb_clip_sum = 0.0
                mb_clip_hi_sum = 0.0
                mb_clip_lo_sum = 0.0
                mb_akl_sum = 0.0
                mb_rkl_sum = 0.0

                for start in range(0, mb_idx_t.numel(), cfg.micro_batch_size):
                    sub_idx = mb_idx_t[start : start + cfg.micro_batch_size]
                    sub_loss_mask = loss_mask[sub_idx].to(device_spec.device)
                    if int(sub_loss_mask.sum().item()) == 0:
                        continue

                    sub_p_ids = merged_rollout.prompt_ids[sub_idx].to(device_spec.device)
                    sub_p_mask = merged_rollout.prompt_mask[sub_idx].to(device_spec.device)
                    sub_c_ids = merged_rollout.completion_ids[sub_idx].to(device_spec.device)
                    sub_c_mask = merged_rollout.completion_mask[sub_idx].to(device_spec.device)
                    sub_old_lp = old_logprobs[sub_idx].to(device_spec.device)
                    sub_adv = advantages[sub_idx].to(device_spec.device)
                    sub_ref_lp = (
                        ref_logprobs[sub_idx].to(device_spec.device)
                        if ref_logprobs is not None
                        else None
                    )

                    with torch.amp.autocast(
                        device_type=device_spec.device.type,
                        dtype=device_spec.torch_dtype,
                        enabled=use_autocast,
                    ):
                        curr_lp, curr_ent = compute_completion_logprobs(
                            model=model,
                            prompt_ids=sub_p_ids,
                            prompt_mask=sub_p_mask,
                            completion_ids=sub_c_ids,
                            completion_mask=sub_c_mask,
                            return_entropy=True,
                        )

                    out = compute_rlvr_loss(
                        logprobs=curr_lp,
                        old_logprobs=sub_old_lp,
                        advantages=sub_adv,
                        loss_mask=sub_loss_mask,
                        loss_agg=cfg.loss_agg,
                        max_completion_tokens=cfg.max_completion_tokens,
                        clip_eps_low=cfg.clip_eps_low,
                        clip_eps_high=effective_clip_high,
                        kl_coef=cfg.kl_coef,
                        ref_logprobs=sub_ref_lp,
                        token_entropy=curr_ent,
                        denom_override=mb_denom,
                    )
                    if out.valid_tokens == 0:
                        continue

                    if scaler is not None:
                        scaler.scale(out.loss).backward()
                    else:
                        out.loss.backward()

                    mb_loss_acc += float(out.loss.detach().item())
                    mb_tok_total += out.valid_tokens
                    mb_ent_sum += out.mean_entropy * out.valid_tokens
                    mb_clip_sum += out.clip_fraction * out.valid_tokens
                    mb_clip_hi_sum += out.clip_high_fraction * out.valid_tokens
                    mb_clip_lo_sum += out.clip_low_fraction * out.valid_tokens
                    mb_akl_sum += out.approx_kl * out.valid_tokens
                    mb_rkl_sum += out.ref_kl * out.valid_tokens

                if mb_tok_total == 0:
                    optimizer.zero_grad(set_to_none=True)
                    continue

                if scaler is not None:
                    scaler.unscale_(optimizer)
                gnorm = float(
                    torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm).item()
                )
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                performed_updates += 1
                loss_vals.append(mb_loss_acc)
                ent_vals.append(mb_ent_sum / mb_tok_total)
                clip_vals.append(mb_clip_sum / mb_tok_total)
                clip_hi_vals.append(mb_clip_hi_sum / mb_tok_total)
                clip_lo_vals.append(mb_clip_lo_sum / mb_tok_total)
                approx_kl_vals.append(mb_akl_sum / mb_tok_total)
                ref_kl_vals.append(mb_rkl_sum / mb_tok_total)
                grad_norms.append(gnorm)

        skipped_step = performed_updates == 0
        if not skipped_step:
            scheduler.step()

        update_time = time.perf_counter() - update_t0
        step_time = time.perf_counter() - step_t0
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(device_spec.device) / (1024**2)
            if device_spec.device.type == "cuda"
            else 0.0
        )

        # ---- 4. Diagnostic stats (including correct vs. incorrect response lengths) ----
        lengths_f = merged_rollout.completion_lengths.float()
        correct_mask = raw_rewards >= 0.5
        incorrect_mask = ~correct_mask
        mean_len = float(lengths_f.mean().item())
        mean_len_correct = (
            float(lengths_f[correct_mask].mean().item())
            if bool(correct_mask.any().item())
            else float("nan")
        )
        mean_len_incorrect = (
            float(lengths_f[incorrect_mask].mean().item())
            if bool(incorrect_mask.any().item())
            else float("nan")
        )

        record = {
            "step": step,
            "skipped_step": skipped_step,
            "performed_updates": performed_updates,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_acc": unbiased_train_acc,
            "kept_train_acc": float(raw_rewards.mean().item()),
            "mean_reward": float(eff_rewards.mean().item()),
            "has_boxed_rate": unbiased_boxed_rate,
            "mean_len": round(mean_len, 2),
            "mean_len_correct": (
                round(mean_len_correct, 2) if math.isfinite(mean_len_correct) else None
            ),
            "mean_len_incorrect": (
                round(mean_len_incorrect, 2) if math.isfinite(mean_len_incorrect) else None
            ),
            "truncation_rate": float(merged_rollout.truncated.float().mean().item()),
            "loss": float(np.mean(loss_vals)) if loss_vals else 0.0,
            "entropy": float(np.mean(ent_vals)) if ent_vals else rollout_entropy_mean,
            "rollout_entropy": rollout_entropy_mean,
            "clip_fraction": float(np.mean(clip_vals)) if clip_vals else 0.0,
            "clip_high_fraction": float(np.mean(clip_hi_vals)) if clip_hi_vals else 0.0,
            "clip_low_fraction": float(np.mean(clip_lo_vals)) if clip_lo_vals else 0.0,
            "effective_clip_eps_high": round(effective_clip_high, 4),
            "approx_kl": float(np.mean(approx_kl_vals)) if approx_kl_vals else 0.0,
            "ref_kl": float(np.mean(ref_kl_vals)) if ref_kl_vals else 0.0,
            "grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
            "zero_var_rate": zero_var_rate,
            "all_correct_rate": all_correct_rate,
            "all_wrong_rate": all_wrong_rate,
            "resample_rounds": rounds_used,
            "kept_groups": kept_groups_so_far,
            "step_time_sec": round(step_time, 3),
            "rollout_time_sec": round(rollout_time, 3),
            "update_time_sec": round(update_time, 3),
            "peak_vram_mb": round(peak_vram_mb, 1),
        }

        if cfg.eval_every > 0 and step % cfg.eval_every == 0 and inline_val_examples:
            val_stats = _run_inline_eval(
                model=model,
                tokenizer=tokenizer,
                examples=inline_val_examples,
                cfg=cfg,
                device=device_spec.device,
            )
            set_model_for_training(model, cfg.gradient_checkpointing)
            record.update(val_stats)

        history.append(record)
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

        print(
            f"[step {step:03d}/{cfg.num_steps}] "
            f"acc={record['train_acc']:.3f} len={record['mean_len']:.1f} "
            f"(ok={record['mean_len_correct']}, bad={record['mean_len_incorrect']}) "
            f"ent={record['entropy']:.3f} clip={record['clip_fraction']:.3f} "
            f"zvar={record['zero_var_rate']:.2f} t={record['step_time_sec']:.1f}s"
            + (" [SKIPPED]" if skipped_step else "")
        )

        if cfg.save_every > 0 and step % cfg.save_every == 0:
            save_checkpoint(
                run_dir / "checkpoints" / f"step_{step:04d}",
                model,
                tokenizer,
                optimizer,
                scheduler,
                scaler,
                step,
                data_cursor,
                cfg,
            )
            _prune_old_checkpoints(run_dir, cfg.keep_last_checkpoints)

    # Always save final checkpoint on clean completion.
    save_checkpoint(
        run_dir / "checkpoints" / "final",
        model,
        tokenizer,
        optimizer,
        scheduler,
        scaler,
        cfg.num_steps,
        data_cursor,
        cfg,
    )
    return history

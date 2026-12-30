"""Standalone deterministic greedy Pass@1 evaluator for GSM8K and MATH-500."""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from grpolab.data import MathExample, format_prompt, load_gsm8k_eval, load_math500_eval
from grpolab.grader import grade_response
from grpolab.preflight import DeviceSpec, resolve_device_and_dtype
from grpolab.rollout import dtype_load_kwargs, generate_rollouts


def load_eval_model(
    model_name: str,
    checkpoint: str | Path | None,
    device_spec: DeviceSpec,
    attn_implementation: str = "sdpa",
) -> tuple[nn.Module, Any]:
    """Load base model and optionally attach a saved PEFT LoRA adapter checkpoint."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = dtype_load_kwargs(device_spec.torch_dtype)
    if attn_implementation:
        load_kwargs["attn_implementation"] = attn_implementation

    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    except Exception:
        load_kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

    if checkpoint is not None and str(checkpoint).lower() != "none":
        ckpt_path = Path(checkpoint).expanduser().resolve()
        adapter_dir = ckpt_path / "adapter" if (ckpt_path / "adapter").is_dir() else ckpt_path
        if not adapter_dir.is_dir():
            raise FileNotFoundError(f"Checkpoint adapter directory not found: {adapter_dir}")
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir)

    model.to(device_spec.device)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def evaluate_dataset(
    model: nn.Module,
    tokenizer: Any,
    examples: list[MathExample],
    dataset_name: str,
    max_prompt_tokens: int,
    max_completion_tokens: int,
    batch_size: int,
    device: torch.device,
    require_boxed: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run greedy Pass@1 decoding on a fixed dataset slice and return summary + predictions."""
    t0 = time.perf_counter()
    prompts = [format_prompt(ex.question, tokenizer) for ex in examples]
    rollout = generate_rollouts(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        group_size=1,
        max_prompt_tokens=max_prompt_tokens,
        max_completion_tokens=max_completion_tokens,
        temperature=1.0,
        top_p=1.0,
        gen_batch_size=batch_size,
        device=device,
        do_sample=False,
    )
    wall_sec = time.perf_counter() - t0

    predictions: list[dict[str, Any]] = []
    strict_correct = 0
    fallback_correct = 0
    boxed_count = 0
    correct_lens: list[int] = []
    incorrect_lens: list[int] = []
    by_level_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [correct, total]

    for idx, (ex, text) in enumerate(zip(examples, rollout.completion_texts, strict=True)):
        strict_res = grade_response(text, ex.answer, require_boxed=require_boxed)
        fb_res = grade_response(text, ex.answer, require_boxed=False)
        comp_len = int(rollout.completion_lengths[idx].item())
        trunc = bool(rollout.truncated[idx].item())

        if strict_res.correct:
            strict_correct += 1
            correct_lens.append(comp_len)
        else:
            incorrect_lens.append(comp_len)
        if fb_res.correct:
            fallback_correct += 1
        if strict_res.has_boxed:
            boxed_count += 1
        if ex.level is not None:
            by_level_counts[ex.level][1] += 1
            if strict_res.correct:
                by_level_counts[ex.level][0] += 1

        predictions.append(
            {
                "example_id": ex.example_id,
                "source": ex.source,
                "level": ex.level,
                "ground_truth": ex.answer,
                "extracted": strict_res.extracted,
                "has_boxed": strict_res.has_boxed,
                "correct": strict_res.correct,
                "fallback_correct": fb_res.correct,
                "completion_len": comp_len,
                "truncated": trunc,
                "completion": text,
            }
        )

    n = max(len(examples), 1)
    mean_len = float(rollout.completion_lengths.float().mean().item())
    mean_len_ok = float(sum(correct_lens)) / len(correct_lens) if correct_lens else float("nan")
    mean_len_bad = (
        float(sum(incorrect_lens)) / len(incorrect_lens) if incorrect_lens else float("nan")
    )
    by_level = {
        lvl: round(cnt[0] / float(max(cnt[1], 1)), 4)
        for lvl, cnt in sorted(by_level_counts.items())
    }

    summary: dict[str, Any] = {
        "dataset": dataset_name,
        "num_examples": len(examples),
        "accuracy": round(strict_correct / float(n), 4),
        "fallback_accuracy": round(fallback_correct / float(n), 4),
        "has_boxed_rate": round(boxed_count / float(n), 4),
        "mean_len": round(mean_len, 2),
        "mean_len_correct": round(mean_len_ok, 2) if math.isfinite(mean_len_ok) else None,
        "mean_len_incorrect": round(mean_len_bad, 2) if math.isfinite(mean_len_bad) else None,
        "truncation_rate": round(float(rollout.truncated.float().mean().item()), 4),
        "by_level": by_level,
        "wall_time_sec": round(wall_sec, 2),
    }
    return summary, predictions


def run_eval_suite(
    model_name: str,
    checkpoint: str | Path | None,
    output_json: str | Path,
    gsm8k_size: int = 250,
    math500_size: int = 250,
    seed: int = 42,
    max_prompt_tokens: int = 256,
    max_completion_tokens: int = 512,
    batch_size: int = 16,
    dtype: str = "auto",
    require_boxed: bool = True,
    model: nn.Module | None = None,
    tokenizer: Any | None = None,
    datasets_override: dict[str, list[MathExample]] | None = None,
    device_spec: DeviceSpec | None = None,
) -> dict[str, Any]:
    """Run full deterministic eval suite and persist summary JSON + per-item predictions."""
    if device_spec is None:
        device_spec = resolve_device_and_dtype(dtype)

    if model is None or tokenizer is None:
        model, tokenizer = load_eval_model(
            model_name=model_name,
            checkpoint=checkpoint,
            device_spec=device_spec,
        )

    eval_sets: dict[str, list[MathExample]] = {}
    if datasets_override is not None:
        eval_sets = datasets_override
    else:
        if gsm8k_size > 0:
            eval_sets["gsm8k"] = load_gsm8k_eval(num_samples=gsm8k_size, seed=seed)
        if math500_size > 0:
            eval_sets["math500"] = load_math500_eval(num_samples=math500_size, seed=seed)

    results: dict[str, Any] = {
        "model_name": model_name,
        "checkpoint": str(checkpoint) if checkpoint else "base",
        "seed": seed,
        "max_completion_tokens": max_completion_tokens,
        "device": device_spec.gpu_name,
        "dtype": str(device_spec.torch_dtype),
        "datasets": {},
    }

    out_path = Path(output_json).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pred_path = out_path.with_suffix(".predictions.jsonl")

    all_preds: list[dict[str, Any]] = []
    for ds_name, examples in eval_sets.items():
        summary, preds = evaluate_dataset(
            model=model,
            tokenizer=tokenizer,
            examples=examples,
            dataset_name=ds_name,
            max_prompt_tokens=max_prompt_tokens,
            max_completion_tokens=max_completion_tokens,
            batch_size=batch_size,
            device=device_spec.device,
            require_boxed=require_boxed,
        )
        results["datasets"][ds_name] = summary
        all_preds.extend(preds)
        print(
            f"[eval:{ds_name}] acc={summary['accuracy']:.4f} "
            f"(boxed={summary['has_boxed_rate']:.3f}, len={summary['mean_len']:.1f}, "
            f"trunc={summary['truncation_rate']:.3f}, t={summary['wall_time_sec']:.1f}s)"
        )

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    with pred_path.open("w", encoding="utf-8") as fh:
        for pred in all_preds:
            fh.write(json.dumps(pred) + "\n")

    return results

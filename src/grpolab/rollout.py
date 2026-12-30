"""Model loading, left-padded rollout generation, explicit EOS masking, and log-prob scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from grpolab.config import ExperimentConfig
from grpolab.preflight import DeviceSpec


@dataclass
class RolloutBatch:
    """Padded rollout tensors for a batch of prompt-completion trajectories."""

    prompt_ids: torch.Tensor  # [N, P] left-padded prompt token IDs
    prompt_mask: torch.Tensor  # [N, P] 1 for real prompt tokens, 0 for left pad
    completion_ids: torch.Tensor  # [N, C] right-padded completion token IDs
    completion_mask: torch.Tensor  # [N, C] 1 up to and including first EOS, 0 after
    completion_lengths: torch.Tensor  # [N] number of valid completion tokens
    truncated: torch.Tensor  # [N] bool: True if hit max_completion_tokens without EOS
    completion_texts: list[str]  # Decoded completion strings (length N)


def get_eos_token_ids(tokenizer: Any, model: nn.Module | None = None) -> set[int]:
    """Collect all valid EOS token IDs from tokenizer and model generation config."""
    ids: set[int] = set()
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(tok_eos, int):
        ids.add(tok_eos)
    elif isinstance(tok_eos, (list, tuple, set)):
        ids.update(int(x) for x in tok_eos if x is not None)

    if model is not None:
        gen_cfg = getattr(model, "generation_config", None)
        gen_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
        if isinstance(gen_eos, int):
            ids.add(gen_eos)
        elif isinstance(gen_eos, (list, tuple, set)):
            ids.update(int(x) for x in gen_eos if x is not None)

    return ids


def build_completion_mask(
    completion_ids: torch.Tensor,
    eos_token_ids: set[int],
    max_completion_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build explicit EOS-inclusive completion mask without relying on pad_token_id.

    Why explicit: when pad_token_id == eos_token_id (common on base LLMs), naive
    `(ids != pad_id)` masks out the first EOS token so the model receives no gradient
    for stopping. Here, every token up to and INCLUDING the first EOS gets mask = 1,
    and all tokens strictly after the first EOS get mask = 0.

    Returns:
        completion_mask: [B, C] float tensor (1.0 valid, 0.0 post-EOS padding)
        completion_lengths: [B] long tensor
        truncated: [B] bool tensor (True if no EOS was emitted and C >= max_completion_tokens)
    """
    bsz, seq_len = completion_ids.shape
    device = completion_ids.device

    if seq_len == 0:
        empty_mask = torch.zeros((bsz, 0), dtype=torch.float32, device=device)
        empty_len = torch.zeros((bsz,), dtype=torch.long, device=device)
        empty_trunc = torch.zeros((bsz,), dtype=torch.bool, device=device)
        return empty_mask, empty_len, empty_trunc

    if eos_token_ids:
        is_eos = torch.zeros_like(completion_ids, dtype=torch.bool)
        for eid in eos_token_ids:
            is_eos |= completion_ids == eid
    else:
        is_eos = torch.zeros_like(completion_ids, dtype=torch.bool)

    has_eos = is_eos.any(dim=1)  # [B]
    first_eos_idx = is_eos.int().argmax(dim=1)  # [B], 0 when has_eos is False

    positions = torch.arange(seq_len, device=device).unsqueeze(0)  # [1, C]
    # Keep positions <= first_eos_idx when EOS exists; keep all positions otherwise.
    cutoff = torch.where(has_eos, first_eos_idx, torch.full_like(first_eos_idx, seq_len - 1))
    mask = (positions <= cutoff.unsqueeze(1)).float()  # [B, C]
    lengths = mask.long().sum(dim=1)  # [B]
    truncated = (~has_eos) & (seq_len >= max_completion_tokens)
    return mask, lengths, truncated


def set_model_for_generation(model: nn.Module) -> None:
    """Switch model to fast KV-cached generation mode (eval + use_cache=True)."""
    model.eval()
    if hasattr(model, "activation_checkpointing_disable"):
        model.activation_checkpointing_disable()
    elif hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "config"):
        model.config.use_cache = True


def set_model_for_training(model: nn.Module, gradient_checkpointing: bool) -> None:
    """Switch model to training mode (train + use_cache=False for grad checkpointing)."""
    model.train()
    if hasattr(model, "config"):
        model.config.use_cache = False
    if gradient_checkpointing:
        if hasattr(model, "activation_checkpointing_enable"):
            try:
                model.activation_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                model.activation_checkpointing_enable()
        elif hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                model.gradient_checkpointing_enable()


def dtype_load_kwargs(torch_dtype: torch.dtype) -> dict[str, Any]:
    """Return `dtype` on transformers>=5 and `torch_dtype` on transformers<5."""
    import transformers

    major = int(transformers.__version__.split(".", 1)[0])
    key = "dtype" if major >= 5 else "torch_dtype"
    return {key: torch_dtype}


def load_model_and_tokenizer(
    cfg: ExperimentConfig,
    device_spec: DeviceSpec,
) -> tuple[nn.Module, Any]:
    """Load tokenizer and causal LM with optional SDPA, LoRA, and grad checkpointing."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = dtype_load_kwargs(device_spec.torch_dtype)
    if cfg.attn_implementation:
        load_kwargs["attn_implementation"] = cfg.attn_implementation

    try:
        model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **load_kwargs)
    except Exception:
        # Graceful fallback if SDPA is unsupported on a specific model/platform.
        load_kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **load_kwargs)

    if cfg.use_lora:
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=list(cfg.lora_target_modules),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        if cfg.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    model.to(device_spec.device)
    set_model_for_training(model, cfg.gradient_checkpointing)
    return model, tokenizer


@torch.no_grad()
def generate_rollouts(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[str],
    group_size: int,
    max_prompt_tokens: int,
    max_completion_tokens: int,
    temperature: float,
    top_p: float,
    gen_batch_size: int,
    device: torch.device,
    do_sample: bool = True,
) -> RolloutBatch:
    """Generate `group_size` completions per prompt using left-padded batched generation."""
    if not prompts:
        raise ValueError("prompts must be non-empty")

    orig_padding_side = getattr(tokenizer, "padding_side", "left")
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    expanded_prompts = [p for p in prompts for _ in range(group_size)]
    encoded = tokenizer(
        expanded_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_prompt_tokens,
    )
    all_prompt_ids = encoded["input_ids"]  # [N, P]
    all_prompt_mask = encoded["attention_mask"]  # [N, P]
    prompt_len = all_prompt_ids.shape[1]

    set_model_for_generation(model)

    gen_chunks: list[torch.Tensor] = []
    total_n = all_prompt_ids.shape[0]
    for start in range(0, total_n, gen_batch_size):
        end = min(start + gen_batch_size, total_n)
        chunk_ids = all_prompt_ids[start:end].to(device)
        chunk_mask = all_prompt_mask[start:end].to(device)

        gen_kwargs: dict[str, Any] = {
            "input_ids": chunk_ids,
            "attention_mask": chunk_mask,
            "max_new_tokens": max_completion_tokens,
            "do_sample": do_sample,
            "pad_token_id": pad_id,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
        else:
            # Clear sampling defaults from model generation_config to avoid noisy warnings.
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None

        sequences = model.generate(**gen_kwargs)
        comp_chunk = sequences[:, prompt_len:].cpu()  # [chunk, C_i]
        gen_chunks.append(comp_chunk)

    tokenizer.padding_side = orig_padding_side

    # Right-pad completion chunks to uniform length across all chunks.
    max_c = max(c.shape[1] for c in gen_chunks)
    padded_comps: list[torch.Tensor] = []
    for chunk in gen_chunks:
        if chunk.shape[1] < max_c:
            pad_cols = torch.full(
                (chunk.shape[0], max_c - chunk.shape[1]),
                fill_value=pad_id,
                dtype=chunk.dtype,
            )
            chunk = torch.cat([chunk, pad_cols], dim=1)
        padded_comps.append(chunk)

    completion_ids = torch.cat(padded_comps, dim=0)  # [N, C]
    eos_ids = get_eos_token_ids(tokenizer, model)
    completion_mask, completion_lengths, truncated = build_completion_mask(
        completion_ids=completion_ids,
        eos_token_ids=eos_ids,
        max_completion_tokens=max_completion_tokens,
    )

    completion_texts: list[str] = []
    for idx in range(total_n):
        valid_len = int(completion_lengths[idx].item())
        toks = completion_ids[idx, :valid_len]
        completion_texts.append(tokenizer.decode(toks, skip_special_tokens=True))

    return RolloutBatch(
        prompt_ids=all_prompt_ids,
        prompt_mask=all_prompt_mask,
        completion_ids=completion_ids,
        completion_mask=completion_mask,
        completion_lengths=completion_lengths,
        truncated=truncated,
        completion_texts=completion_texts,
    )


def compute_completion_logprobs(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    completion_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    return_entropy: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute exact, padding-invariant per-token completion log-probs (and optional entropy).

    Constructs explicit `position_ids` from `attention_mask` so arbitrary left-padding
    on prompts and right-padding on completions have zero effect on RoPE positions,
    logits, log-probs, or gradients.

    Shapes:
        prompt_ids, prompt_mask:         [B, P]
        completion_ids, completion_mask: [B, C]
    Returns:
        token_logprobs: [B, C] float32 (zeroed on pad tokens)
        token_entropy:  [B, C] float32 detached (zeroed on pad tokens), or None
    """
    bsz, prompt_len = prompt_ids.shape
    comp_len = completion_ids.shape[1]
    if comp_len == 0:
        empty = torch.zeros((bsz, 0), dtype=torch.float32, device=prompt_ids.device)
        return empty, (empty if return_entropy else None)

    input_ids = torch.cat([prompt_ids, completion_ids], dim=1)  # [B, P + C]
    attention_mask = torch.cat([prompt_mask.long(), completion_mask.long()], dim=1)  # [B, P + C]
    # Explicit cumulative position IDs ensure left-padding never shifts RoPE positions.
    position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=False,
    )
    # Causal shift: logits at position (P - 1 + k) predict completion token k (at P + k).
    comp_logits = outputs.logits[:, prompt_len - 1 : prompt_len + comp_len - 1, :].float()

    # Memory-efficient exact log-prob via gathered logit - logsumexp in fp32.
    lse = torch.logsumexp(comp_logits, dim=-1)  # [B, C]
    target_logits = comp_logits.gather(dim=-1, index=completion_ids.unsqueeze(-1)).squeeze(-1)
    comp_mask_f = completion_mask.float()
    token_logprobs = (target_logits - lse) * comp_mask_f

    token_entropy: torch.Tensor | None = None
    if return_entropy:
        with torch.no_grad():
            log_p = comp_logits.detach() - lse.detach().unsqueeze(-1)
            ent = -(log_p.exp() * log_p).sum(dim=-1)
            token_entropy = ent * comp_mask_f

    return token_logprobs, token_entropy


@torch.no_grad()
def compute_batched_logprobs(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    completion_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    micro_batch_size: int,
    device: torch.device,
    disable_adapter: bool = False,
    return_entropy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute detached log-probs (old policy or ref policy) in memory-safe micro-batches."""
    was_training = model.training
    model.eval()
    total_n = prompt_ids.shape[0]
    lp_chunks: list[torch.Tensor] = []
    ent_chunks: list[torch.Tensor] = []

    def _run_forward() -> None:
        for start in range(0, total_n, micro_batch_size):
            end = min(start + micro_batch_size, total_n)
            lp, ent = compute_completion_logprobs(
                model=model,
                prompt_ids=prompt_ids[start:end].to(device),
                prompt_mask=prompt_mask[start:end].to(device),
                completion_ids=completion_ids[start:end].to(device),
                completion_mask=completion_mask[start:end].to(device),
                return_entropy=return_entropy,
            )
            lp_chunks.append(lp.cpu())
            if return_entropy and ent is not None:
                ent_chunks.append(ent.cpu())

    if disable_adapter and hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            _run_forward()
    else:
        _run_forward()

    if was_training:
        model.train()

    all_lp = torch.cat(lp_chunks, dim=0)
    all_ent = torch.cat(ent_chunks, dim=0) if return_entropy else None
    return all_lp, all_ent

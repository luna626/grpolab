"""Unit tests for DAPO Dynamic Sampling filtering and all-zero-variance skip safeguard."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from grpolab.config import ExperimentConfig
from grpolab.data import MathExample
from grpolab.preflight import DeviceSpec
from grpolab.trainer import filter_zero_variance_groups, train_rlvr


class _ToyTokenizer:
    """Minimal deterministic tokenizer for offline CPU dynamic-sampling tests."""

    pad_token_id = 0
    eos_token_id = 2
    padding_side = "left"
    chat_template = None

    def __call__(self, texts: list[str], return_tensors: str = "pt", **_kwargs):
        ids = torch.tensor([[3, 4, 5] for _ in texts], dtype=torch.long)
        mask = torch.ones_like(ids)
        return {"input_ids": ids, "attention_mask": mask}

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        # Always outputs a wrong answer so every group is all-0 (zero variance).
        return r"Wrong answer \boxed{999999}"


def test_filter_zero_variance_groups_accounting() -> None:
    # 4 prompts x 4 rollouts:
    # Group 0: all wrong [0,0,0,0] -> drop
    # Group 1: mixed     [1,0,1,0] -> keep (indices 4..7)
    # Group 2: all right [1,1,1,1] -> drop
    # Group 3: mixed     [0,0,0,1] -> keep (indices 12..15)
    rewards = torch.tensor(
        [0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1],
        dtype=torch.float32,
    )
    res = filter_zero_variance_groups(rewards, group_size=4)
    assert res.total_groups == 4
    assert res.kept_groups == 2
    assert res.zero_var_groups == 2
    assert res.all_correct_groups == 1
    assert res.all_wrong_groups == 1
    assert res.keep_seq_indices == [4, 5, 6, 7, 12, 13, 14, 15]


def test_dynamic_sampling_all_zero_variance_skips_step_cleanly(tmp_path: Path) -> None:
    """When all resample rounds yield 0 informative groups, trainer skips cleanly without crashing."""
    torch.manual_seed(7)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
            pad_token_id=0,
            eos_token_id=2,
        )
    )
    cfg = ExperimentConfig(
        run_name="dyn_skip_test",
        output_dir=str(tmp_path / "dyn_skip"),
        num_steps=1,
        prompts_per_step=2,
        group_size=2,
        gen_batch_size=4,
        max_prompt_tokens=16,
        max_completion_tokens=4,
        ppo_epochs=1,
        num_mini_batches=1,
        micro_batch_size=2,
        use_lora=False,
        gradient_checkpointing=False,
        dynamic_sampling=True,
        max_resample_rounds=2,
        eval_every=0,
        save_every=0,
    )
    examples = [
        MathExample(example_id=f"ex_{i}", question=f"What is {i}+{i}?", answer=str(2 * i), source="test")
        for i in range(10)
    ]
    spec = DeviceSpec(
        device=torch.device("cpu"),
        torch_dtype=torch.float32,
        use_grad_scaler=False,
        gpu_name="CPU",
        vram_gb=0.0,
        bf16_supported=False,
    )
    weights_before = {k: v.detach().clone() for k, v in model.named_parameters()}
    history = train_rlvr(
        cfg=cfg,
        model=model,
        tokenizer=_ToyTokenizer(),
        train_examples=examples,
        device_spec=spec,
    )
    assert len(history) == 1
    rec = history[0]
    assert rec["skipped_step"] is True
    assert rec["performed_updates"] == 0
    assert rec["kept_groups"] == 0
    assert rec["zero_var_rate"] == 1.0
    assert rec["resample_rounds"] == 3  # 1 initial + 2 max_resample_rounds
    # Model weights must remain completely untouched on a skipped step.
    for k, w0 in weights_before.items():
        assert torch.equal(w0, dict(model.named_parameters())[k])

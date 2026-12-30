"""Tests for exact checkpoint save/resume parity and cwd-independent CLI path resolution."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from grpolab.config import ExperimentConfig
from grpolab.data import MathExample
from grpolab.preflight import DeviceSpec
from grpolab.trainer import train_rlvr


class _AlternatingTokenizer:
    """Tokenizer that decodes even/odd parity into mixed correct/wrong answers for nonzero grad."""

    pad_token_id = 0
    eos_token_id = 2
    padding_side = "left"
    chat_template = None

    def __call__(self, texts: list[str], return_tensors: str = "pt", **_kwargs):
        ids = torch.tensor([[3, 4, 5, 6] for _ in texts], dtype=torch.long)
        mask = torch.ones_like(ids)
        return {"input_ids": ids, "attention_mask": mask}

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        # Deterministic parity based on first generated token -> mixed 0/1 rewards inside groups.
        val = int(token_ids[0].item()) if len(token_ids) > 0 else 0
        return r"\boxed{4}" if (val % 2 == 0) else r"\boxed{0}"


def _build_tiny_lora_model() -> torch.nn.Module:
    torch.manual_seed(99)
    base = Qwen2ForCausalLM(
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
    lora = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(base, lora)


def test_checkpoint_resume_matches_uninterrupted_run(tmp_path: Path) -> None:
    """Saving at step 1 and resuming to step 2 matches an uninterrupted 2-step run."""
    examples = [
        MathExample(example_id=f"ex_{i}", question="What is 2+2?", answer="4", source="test")
        for i in range(8)
    ]
    spec = DeviceSpec(
        device=torch.device("cpu"),
        torch_dtype=torch.float32,
        use_grad_scaler=False,
        gpu_name="CPU",
        vram_gb=0.0,
        bf16_supported=False,
    )

    def _make_cfg(out_dir: Path, num_steps: int, resume: str) -> ExperimentConfig:
        return ExperimentConfig(
            run_name="resume_test",
            output_dir=str(out_dir),
            seed=42,
            resume=resume,
            num_steps=num_steps,
            prompts_per_step=2,
            group_size=4,
            gen_batch_size=8,
            max_prompt_tokens=16,
            max_completion_tokens=4,
            ppo_epochs=2,
            num_mini_batches=2,
            micro_batch_size=2,
            learning_rate=1e-3,
            warmup_steps=1,
            use_lora=True,
            gradient_checkpointing=False,
            advantage_norm="dr_grpo",
            loss_agg="dr_grpo",
            clip_eps_low=0.2,
            clip_eps_high=0.28,
            save_every=1,
            eval_every=0,
        )

    # Uninterrupted 2-step run
    model_full = _build_tiny_lora_model()
    hist_full = train_rlvr(
        cfg=_make_cfg(tmp_path / "full", num_steps=2, resume="none"),
        model=model_full,
        tokenizer=_AlternatingTokenizer(),
        train_examples=examples,
        device_spec=spec,
    )

    # Interrupted: run step 1, save checkpoint, then resume from fresh model instance for step 2.
    resumed_dir = tmp_path / "resumed"
    model_part1 = _build_tiny_lora_model()
    train_rlvr(
        cfg=_make_cfg(resumed_dir, num_steps=1, resume="none"),
        model=model_part1,
        tokenizer=_AlternatingTokenizer(),
        train_examples=examples,
        device_spec=spec,
    )
    assert (resumed_dir / "checkpoints" / "step_0001" / "trainer_state.pt").is_file()

    model_part2 = _build_tiny_lora_model()
    hist_part2 = train_rlvr(
        cfg=_make_cfg(resumed_dir, num_steps=2, resume="auto"),
        model=model_part2,
        tokenizer=_AlternatingTokenizer(),
        train_examples=examples,
        device_spec=spec,
    )

    assert len(hist_part2) == 1
    assert hist_part2[0]["step"] == 2
    assert hist_part2[0]["train_acc"] == hist_full[1]["train_acc"]

    for (n1, p1), (n2, p2) in zip(
        model_full.named_parameters(), model_part2.named_parameters(), strict=True
    ):
        assert n1 == n2
        assert torch.allclose(p1.detach(), p2.detach(), atol=1e-5), f"Weight mismatch on {n1}"


def test_cli_invoked_from_tmp_resolves_paths_cleanly(tmp_path: Path) -> None:
    """Running CLI subcommands with cwd=/tmp must work with zero hardcoded repo paths."""
    out_dir = tmp_path / "preflight_out"
    res = subprocess.run(
        [sys.executable, "-m", "grpolab.cli", "preflight", "--output-dir", str(out_dir)],
        cwd="/tmp",
        capture_output=True,
        text=True,
        check=True,
    )
    assert "grpolab preflight" in res.stdout
    assert str(out_dir.resolve()) in res.stdout

    # Also test `grpolab plot` from /tmp on synthetic JSONL + eval JSON.
    run_a = tmp_path / "run_a"
    run_a.mkdir()
    (run_a / "metrics.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "step": s,
                    "train_acc": 0.5 + 0.1 * s,
                    "mean_len_correct": 100.0,
                    "mean_len_incorrect": 140.0,
                    "entropy": 0.3,
                    "clip_fraction": 0.05,
                    "zero_var_rate": 0.25,
                    "grad_norm": 0.4,
                    "rollout_time_sec": 2.0,
                    "update_time_sec": 0.5,
                    "peak_vram_mb": 1024.0,
                }
            )
            for s in (1, 2, 3)
        )
        + "\n",
        encoding="utf-8",
    )
    eval_a = tmp_path / "eval_a.json"
    eval_a.write_text(
        json.dumps(
            {
                "datasets": {
                    "gsm8k": {"accuracy": 0.72, "mean_len": 150.0, "truncation_rate": 0.01},
                    "math500": {"accuracy": 0.44, "mean_len": 260.0, "truncation_rate": 0.08},
                }
            }
        ),
        encoding="utf-8",
    )
    fig_dir = tmp_path / "figs"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "grpolab.cli",
            "plot",
            "--runs",
            f"TestRun={run_a}",
            "--evals",
            f"TestRun={eval_a}",
            "--output-dir",
            str(fig_dir),
        ],
        cwd="/tmp",
        capture_output=True,
        text=True,
        check=True,
    )
    assert (fig_dir / "training_accuracy_and_length.png").is_file()
    assert (fig_dir / "rl_diagnostics.png").is_file()
    assert (fig_dir / "eval_comparison.png").is_file()
    assert (fig_dir / "summary_table.md").is_file()

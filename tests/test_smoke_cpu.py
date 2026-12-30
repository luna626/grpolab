"""End-to-end CPU smoke test: train (DAPO + Adaptive Clip) -> eval -> plots."""

from __future__ import annotations

from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from grpolab.config import ExperimentConfig, load_config
from grpolab.data import MathExample
from grpolab.eval import run_eval_suite
from grpolab.plots import generate_plots
from grpolab.preflight import DeviceSpec, _has_native_bf16
from grpolab.rollout import dtype_load_kwargs
from grpolab.trainer import train_rlvr


class _SmokeTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    padding_side = "left"
    chat_template = None

    def __call__(self, texts: list[str], return_tensors: str = "pt", **_kwargs):
        ids = torch.tensor([[3, 4, 5, 6] for _ in texts], dtype=torch.long)
        mask = torch.ones_like(ids)
        return {"input_ids": ids, "attention_mask": mask}

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        val = int(token_ids[0].item()) if len(token_ids) > 0 else 0
        return r"Therefore \boxed{10}" if (val % 2 == 0) else r"Guess \boxed{99}"


def test_t4_native_bf16_gating_and_dtype_kwargs() -> None:
    """Turing (sm_75 / T4) must never be treated as native bf16; dtype kwargs match transformers."""
    assert _has_native_bf16(7) is False
    kw = dtype_load_kwargs(torch.float16)
    assert kw in ({"dtype": torch.float16}, {"torch_dtype": torch.float16})


def test_all_shipped_yaml_configs_load_and_validate() -> None:
    """Every YAML config in configs/ must parse and pass ExperimentConfig.validate()."""
    repo_root = Path(__file__).resolve().parent.parent
    cfg_dir = repo_root / "configs"
    yaml_files = sorted(cfg_dir.glob("*.yaml"))
    assert len(yaml_files) >= 5
    for yml in yaml_files:
        cfg = load_config(yml)
        assert cfg.run_name
        assert cfg.group_size >= 2


def test_end_to_end_cpu_smoke_train_eval_plot(tmp_path: Path) -> None:
    """Run 2 steps of training (with adaptive Clip-Higher + K3 KL), eval, and plotting on CPU."""
    torch.manual_seed(7)
    base = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
            pad_token_id=0,
            eos_token_id=2,
        )
    )
    model = get_peft_model(
        base,
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    tokenizer = _SmokeTokenizer()
    spec = DeviceSpec(
        device=torch.device("cpu"),
        torch_dtype=torch.float32,
        use_grad_scaler=False,
        gpu_name="CPU",
        vram_gb=0.0,
        bf16_supported=False,
    )
    train_examples = [
        MathExample(example_id=f"tr_{i}", question="What is 5+5?", answer="10", source="gsm8k")
        for i in range(12)
    ]
    val_examples = [
        MathExample(example_id="v_0", question="5+5?", answer="10", source="gsm8k", level="1"),
        MathExample(example_id="v_1", question="6+4?", answer="10", source="gsm8k", level="2"),
    ]

    run_dir = tmp_path / "smoke_run"
    cfg = ExperimentConfig(
        run_name="smoke_cpu",
        output_dir=str(run_dir),
        seed=42,
        num_steps=2,
        prompts_per_step=2,
        group_size=4,
        gen_batch_size=8,
        max_prompt_tokens=16,
        max_completion_tokens=6,
        ppo_epochs=2,
        num_mini_batches=2,
        micro_batch_size=2,
        learning_rate=5e-4,
        warmup_steps=1,
        use_lora=True,
        gradient_checkpointing=False,
        advantage_norm="dr_grpo",
        loss_agg="token_mean",
        clip_eps_low=0.20,
        clip_eps_high=0.28,
        kl_coef=0.01,
        overlong_mode="soft_penalty",
        overlong_cache_tokens=2,
        overlong_penalty=0.25,
        adaptive_clip_higher=True,
        entropy_target=4.0,  # Force adaptive widening to activate on tiny vocab
        adaptive_clip_gain=0.1,
        clip_eps_high_max=0.40,
        save_every=1,
        eval_every=2,
        inline_eval_size=2,
        eval_batch_size=2,
    )

    history = train_rlvr(
        cfg=cfg,
        model=model,
        tokenizer=tokenizer,
        train_examples=train_examples,
        inline_val_examples=val_examples,
        device_spec=spec,
    )
    assert len(history) == 2
    assert (run_dir / "metrics.jsonl").is_file()
    assert (run_dir / "checkpoints" / "final" / "trainer_state.pt").is_file()
    assert "val_gsm8k_acc" in history[1]
    assert history[0]["effective_clip_eps_high"] > cfg.clip_eps_high
    assert model.config.use_cache is False  # Restored for training after generation

    # Standalone eval using the trained model
    eval_json = tmp_path / "eval_smoke.json"
    eval_res = run_eval_suite(
        model_name="tiny_qwen2",
        checkpoint="final",
        output_json=eval_json,
        max_prompt_tokens=16,
        max_completion_tokens=6,
        batch_size=2,
        model=model,
        tokenizer=tokenizer,
        datasets_override={"gsm8k": val_examples, "math500": val_examples},
        device_spec=spec,
    )
    assert eval_json.is_file()
    assert eval_json.with_suffix(".predictions.jsonl").is_file()
    assert "gsm8k" in eval_res["datasets"] and "math500" in eval_res["datasets"]

    # Generate all plots + summary table
    written = generate_plots(
        runs={"Smoke": run_dir},
        evals={"Smoke": eval_json},
        output_dir=tmp_path / "figures",
        smooth_window=1,
    )
    names = {p.name for p in written}
    assert {
        "training_accuracy_and_length.png",
        "rl_diagnostics.png",
        "efficiency_summary.png",
        "eval_comparison.png",
        "summary_table.md",
    }.issubset(names)

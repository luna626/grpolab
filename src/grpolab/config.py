"""Configuration dataclass, YAML loader, CLI override handling, and validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

VALID_ADVANTAGE_NORMS = {"grpo", "dr_grpo"}
VALID_LOSS_AGGS = {"seq_mean", "dr_grpo", "token_mean"}
VALID_OVERLONG_MODES = {"none", "mask", "soft_penalty"}
VALID_DTYPES = {"auto", "bf16", "fp16", "fp32"}


@dataclass
class ExperimentConfig:
    """Unified configuration for Vanilla GRPO, Dr. GRPO, and DAPO runs."""

    # Run identity & paths
    run_name: str = "grpolab_run"
    output_dir: str = ""
    seed: int = 42
    resume: str = "none"  # "none", "auto", or explicit checkpoint directory path

    # Model & PEFT
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    dtype: str = "auto"
    attn_implementation: str = "sdpa"
    gradient_checkpointing: bool = True
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )

    # Data & prompting
    train_dataset: str = "gsm8k"
    max_prompt_tokens: int = 256
    max_completion_tokens: int = 512
    eval_gsm8k_size: int = 250
    eval_math500_size: int = 250
    inline_eval_size: int = 50
    eval_every: int = 50
    eval_batch_size: int = 16

    # Rollout & PPO optimization
    num_steps: int = 200
    prompts_per_step: int = 8
    group_size: int = 8
    gen_batch_size: int = 32
    temperature: float = 1.0
    top_p: float = 1.0
    ppo_epochs: int = 2
    num_mini_batches: int = 2
    micro_batch_size: int = 4
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    warmup_steps: int = 10
    max_grad_norm: float = 1.0

    # Checkpointing
    save_every: int = 25
    keep_last_checkpoints: int = 2

    # Core RLVR algorithm switches
    advantage_norm: str = "dr_grpo"  # "grpo" | "dr_grpo"
    loss_agg: str = "dr_grpo"  # "seq_mean" | "dr_grpo" | "token_mean"
    clip_eps_low: float = 0.20
    clip_eps_high: float = 0.20
    kl_coef: float = 0.0
    dynamic_sampling: bool = False
    max_resample_rounds: int = 3
    overlong_mode: str = "none"  # "none" | "mask" | "soft_penalty"
    overlong_cache_tokens: int = 64
    overlong_penalty: float = 0.5
    require_boxed: bool = True

    # Run 4 original addition: Entropy-Adaptive Clip-Higher
    adaptive_clip_higher: bool = False
    entropy_target: float = 0.25
    adaptive_clip_gain: float = 0.40
    clip_eps_high_max: float = 0.40

    def resolved_output_dir(self) -> Path:
        """Return absolute output directory for this run without hardcoding paths."""
        if self.output_dir:
            return Path(self.output_dir).expanduser().resolve()
        return (Path.cwd() / "runs" / self.run_name).resolve()

    def validate(self) -> None:
        """Fail fast on invalid hyperparameters or flag combinations."""
        if self.advantage_norm not in VALID_ADVANTAGE_NORMS:
            raise ValueError(
                f"advantage_norm must be one of {sorted(VALID_ADVANTAGE_NORMS)}, "
                f"got {self.advantage_norm!r}"
            )
        if self.loss_agg not in VALID_LOSS_AGGS:
            raise ValueError(
                f"loss_agg must be one of {sorted(VALID_LOSS_AGGS)}, got {self.loss_agg!r}"
            )
        if self.overlong_mode not in VALID_OVERLONG_MODES:
            raise ValueError(
                f"overlong_mode must be one of {sorted(VALID_OVERLONG_MODES)}, "
                f"got {self.overlong_mode!r}"
            )
        if self.dtype not in VALID_DTYPES:
            raise ValueError(f"dtype must be one of {sorted(VALID_DTYPES)}, got {self.dtype!r}")
        if self.group_size < 2:
            raise ValueError(f"group_size must be >= 2 for group-relative RL, got {self.group_size}")
        if self.prompts_per_step < 1:
            raise ValueError(f"prompts_per_step must be >= 1, got {self.prompts_per_step}")
        if self.num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {self.num_steps}")
        if self.ppo_epochs < 1 or self.num_mini_batches < 1 or self.micro_batch_size < 1:
            raise ValueError("ppo_epochs, num_mini_batches, and micro_batch_size must be >= 1")
        if self.clip_eps_low <= 0 or self.clip_eps_high <= 0:
            raise ValueError("clip_eps_low and clip_eps_high must be > 0")
        if self.clip_eps_high_max < self.clip_eps_high:
            raise ValueError(
                f"clip_eps_high_max ({self.clip_eps_high_max}) must be >= "
                f"clip_eps_high ({self.clip_eps_high})"
            )
        if self.kl_coef < 0:
            raise ValueError(f"kl_coef must be >= 0, got {self.kl_coef}")
        if self.max_completion_tokens < 1 or self.max_prompt_tokens < 1:
            raise ValueError("max_prompt_tokens and max_completion_tokens must be >= 1")
        if self.overlong_mode == "soft_penalty":
            if self.overlong_cache_tokens <= 0:
                raise ValueError("overlong_cache_tokens must be > 0 when using soft_penalty")
            if self.overlong_cache_tokens > self.max_completion_tokens:
                raise ValueError(
                    "overlong_cache_tokens must be <= max_completion_tokens when using soft_penalty"
                )
        if self.adaptive_clip_gain < 0 or self.entropy_target < 0:
            raise ValueError("adaptive_clip_gain and entropy_target must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: str | Path) -> Path:
        target = Path(path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)
        return target


def load_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> ExperimentConfig:
    """Load an ExperimentConfig from an optional YAML file and apply overrides."""
    raw: dict[str, Any] = {}
    if config_path is not None:
        path = Path(config_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected YAML mapping in {path}, got {type(loaded).__name__}")
        raw.update(loaded)

    if overrides:
        for key, value in overrides.items():
            if value is not None:
                raw[key] = value

    valid_names = {f.name for f in fields(ExperimentConfig)}
    unknown = sorted(set(raw.keys()) - valid_names)
    if unknown:
        raise ValueError(f"Unknown config keys: {unknown}")

    cfg = ExperimentConfig(**raw)
    cfg.validate()
    return cfg

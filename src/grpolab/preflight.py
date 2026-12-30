"""Lightweight pre-flight self-check for macOS CPU, Kaggle T4, and Colab GPUs."""

from __future__ import annotations

import importlib
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

from grpolab.config import ExperimentConfig

REQUIRED_PACKAGES = [
    "torch",
    "transformers",
    "peft",
    "datasets",
    "accelerate",
    "yaml",
    "sympy",
    "matplotlib",
    "numpy",
]


@dataclass
class DeviceSpec:
    """Resolved compute device and precision settings."""

    device: torch.device
    torch_dtype: torch.dtype
    use_grad_scaler: bool
    gpu_name: str
    vram_gb: float
    bf16_supported: bool


def _has_native_bf16(major: int) -> bool:
    """Return True only when the CUDA GPU has native hardware bf16 (Ampere sm_80+).

    PyTorch's `torch.cuda.is_bf16_supported()` defaults to `including_emulation=True`,
    which returns True on Turing (Tesla T4, sm_75) even though T4 lacks native bf16
    tensor cores and should run in native fp16 + GradScaler.
    """
    if major < 8:
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def resolve_device_and_dtype(dtype_pref: str = "auto") -> DeviceSpec:
    """Safely select device and precision across CUDA (A100/L4/G4/T4) and macOS CPU.

    All `torch.cuda.*` calls are guarded behind `torch.cuda.is_available()` so
    macOS Apple Silicon runs cleanly with zero CUDA errors.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        gpu_name = f"{props.name} (sm_{props.major}{props.minor})"
        vram_gb = props.total_memory / (1024**3)
        bf16_supported = _has_native_bf16(props.major)

        if dtype_pref == "auto":
            torch_dtype = torch.bfloat16 if bf16_supported else torch.float16
        elif dtype_pref == "bf16":
            if not bf16_supported:
                raise RuntimeError(
                    f"Requested dtype='bf16' but {gpu_name} does not support native bfloat16. "
                    "Use dtype='auto' or dtype='fp16'."
                )
            torch_dtype = torch.bfloat16
        elif dtype_pref == "fp16":
            torch_dtype = torch.float16
        elif dtype_pref == "fp32":
            torch_dtype = torch.float32
        else:
            raise ValueError(f"Unsupported dtype: {dtype_pref!r}")

        use_grad_scaler = torch_dtype == torch.float16
        return DeviceSpec(
            device=device,
            torch_dtype=torch_dtype,
            use_grad_scaler=use_grad_scaler,
            gpu_name=gpu_name,
            vram_gb=vram_gb,
            bf16_supported=bf16_supported,
        )

    # CPU fallback (safe on Apple Silicon MacBook Air for unit tests & smoke tests).
    # We keep CPU in fp32 for deterministic, NaN-free unit & dummy-model tests.
    return DeviceSpec(
        device=torch.device("cpu"),
        torch_dtype=torch.float32,
        use_grad_scaler=False,
        gpu_name=f"CPU ({platform.machine()})",
        vram_gb=0.0,
        bf16_supported=False,
    )


def check_writable_dir(target_dir: Path) -> Path:
    """Ensure the output/checkpoint directory exists and is writable."""
    target_dir.mkdir(parents=True, exist_ok=True)
    probe = target_dir / ".grpolab_write_probe"
    probe.write_text("ok", encoding="utf-8")
    probe.unlink()
    return target_dir


def run_preflight(
    cfg: ExperimentConfig,
    check_tokenizer: bool = False,
) -> dict[str, object]:
    """Run startup checks before launching any GPU run.

    Verifies:
    - Python version & platform
    - Required package imports
    - Resolved repo & writable output/checkpoint directory
    - GPU / VRAM / dtype (fp16 vs bf16) availability
    - Optional tokenizer load & left-padding / EOS / PAD ID inspection
    """
    cfg.validate()

    missing: list[str] = []
    versions: dict[str, str] = {}
    for pkg in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "installed"))
        except ImportError:
            missing.append(pkg)

    if missing:
        raise RuntimeError(f"Missing required packages: {missing}")

    out_dir = check_writable_dir(cfg.resolved_output_dir())
    spec = resolve_device_and_dtype(cfg.dtype)
    hf_token_present = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))

    tokenizer_info: dict[str, object] | None = None
    if check_tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(cfg.model_name)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tokenizer_info = {
            "model_name": cfg.model_name,
            "padding_side": tok.padding_side,
            "pad_token_id": tok.pad_token_id,
            "eos_token_id": tok.eos_token_id,
            "pad_equals_eos": tok.pad_token_id == tok.eos_token_id,
            "vocab_size": len(tok),
        }

    report: dict[str, object] = {
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} ({platform.machine()})",
        "cwd": str(Path.cwd().resolve()),
        "package_root": str(Path(__file__).resolve().parent),
        "output_dir": str(out_dir),
        "device": str(spec.device),
        "gpu_name": spec.gpu_name,
        "vram_gb": round(spec.vram_gb, 2),
        "bf16_supported": spec.bf16_supported,
        "resolved_dtype": str(spec.torch_dtype),
        "use_grad_scaler": spec.use_grad_scaler,
        "hf_token_present": hf_token_present,
        "versions": versions,
        "tokenizer": tokenizer_info,
    }
    return report


def format_preflight_report(report: dict[str, object]) -> str:
    """Format preflight dictionary as a concise, human-readable summary."""
    lines = [
        "=== grpolab preflight ===",
        f"Python / OS      : {report['python']} on {report['platform']}",
        f"Working dir      : {report['cwd']}",
        f"Package root     : {report['package_root']}",
        f"Output dir (OK)  : {report['output_dir']}",
        f"Compute device   : {report['device']} | {report['gpu_name']} "
        f"(VRAM: {report['vram_gb']} GB)",
        f"Dtype / Scaler   : {report['resolved_dtype']} | bf16={report['bf16_supported']} | "
        f"GradScaler={report['use_grad_scaler']}",
        f"HF_TOKEN set     : {report['hf_token_present']}",
    ]
    versions = report.get("versions", {})
    if isinstance(versions, dict):
        key_pkgs = ["torch", "transformers", "peft", "datasets", "sympy"]
        ver_str = ", ".join(f"{k}={versions.get(k, '?')}" for k in key_pkgs)
        lines.append(f"Core packages    : {ver_str}")
    tok = report.get("tokenizer")
    if isinstance(tok, dict):
        lines.append(
            f"Tokenizer        : padding_side={tok['padding_side']}, "
            f"pad_id={tok['pad_token_id']}, eos_id={tok['eos_token_id']}, "
            f"pad==eos={tok['pad_equals_eos']}"
        )
    lines.append("=========================")
    return "\n".join(lines)

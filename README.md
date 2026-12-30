# grpolab — Reproducible RLVR Ablation Study in Pure PyTorch

A clean, modular, from-scratch PyTorch implementation and controlled ablation of Reinforcement Learning with Verifiable Rewards (RLVR) on symbolic math reasoning (`Qwen/Qwen2.5-1.5B-Instruct` + LoRA), comparing:

- **Vanilla GRPO** (DeepSeekMath / DeepSeek-R1 baseline)
- **Dr. GRPO** (*Understanding R1-Zero-Like Training: A Critical Perspective*, [arXiv:2503.20783](https://arxiv.org/abs/2503.20783))
- **Dr. GRPO + DAPO** (*An Open-Source LLM Reinforcement Learning System at Scale*, [arXiv:2503.14476](https://arxiv.org/abs/2503.14476))
- **Dr. GRPO + DAPO + Entropy-Adaptive Clip-Higher** (original exploration-preserving addition)

All core RLVR math—advantages, K3 KL estimator, asymmetric PPO clipping, token/sequence/constant-length loss aggregation, explicit EOS masking, padding-invariant RoPE log-probs, and deterministic symbolic grading—is implemented transparently in PyTorch without black-box trainer wrappers.

---

## Results Summary *(Pending Colab GPU Runs)*

> Status: Local implementation, CPU unit/smoke tests, and lint checks complete. Exact training curves, GSM8K-250 / MATH-500-250 Pass@1 numbers, hardware telemetry, and honest negative findings will be populated here immediately after the Kaggle T4 smoke test and Colab A100/L4/G4 runs finish.

| Run | Algorithm | GSM8K-250 Pass@1 | MATH-500-250 Pass@1 | Mean Len (OK / Bad) | Hardware / Time |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 0 | Base `Qwen2.5-1.5B-Instruct` | *TBD* | *TBD* | *TBD* | *TBD* |
| 1 | Vanilla GRPO (`configs/vanilla_grpo.yaml`) | *TBD* | *TBD* | *TBD* | *TBD* |
| 2 | Dr. GRPO (`configs/dr_grpo.yaml`) | *TBD* | *TBD* | *TBD* | *TBD* |
| 3 | Dr. GRPO + DAPO (`configs/dr_grpo_dapo.yaml`) | *TBD* | *TBD* | *TBD* | *TBD* |
| 4 | + Entropy-Adaptive Clip-Higher (`configs/dr_grpo_dapo_adaptive.yaml`) | *TBD* | *TBD* | *TBD* | *TBD* |

---

## Repository Structure

```text
grpolab/
├── pyproject.toml                   # macOS-safe deps; CUDA extras strictly Linux-only
├── configs/
│   ├── smoke_t4.yaml                # Kaggle T4 fp16 8-step end-to-end smoke test
│   ├── vanilla_grpo.yaml            # Run 1: Vanilla GRPO baseline
│   ├── dr_grpo.yaml                 # Run 2: Dr. GRPO (no std norm, constant L_max denom)
│   ├── dr_grpo_dapo.yaml            # Run 3: Dr. GRPO + DAPO (token_mean, Clip-Higher, Dynamic Sampling, Overlong Mask)
│   └── dr_grpo_dapo_adaptive.yaml   # Run 4: + Entropy-Adaptive Clip-Higher
├── src/grpolab/
│   ├── config.py                    # ExperimentConfig dataclass + YAML/CLI overrides + validation
│   ├── preflight.py                 # Startup check (Python, packages, paths, GPU/dtype, tokenizer)
│   ├── data.py                      # Deterministic GSM8K & stratified MATH-500 loaders
│   ├── grader.py                    # Balanced \boxed{} parser + deterministic numeric/SymPy verifier
│   ├── losses.py                    # Pure PyTorch GRPO / Dr. GRPO / DAPO losses & K3 KL
│   ├── rollout.py                   # Left-padded generation, explicit EOS mask, fp32 log-probs
│   ├── trainer.py                   # Unified RLVR loop, dynamic sampling, JSONL logs, checkpoint/resume
│   ├── eval.py                      # Deterministic greedy Pass@1 evaluator
│   ├── plots.py                     # Matplotlib diagnostic curves + Markdown table generator
│   └── cli.py                       # `grpolab preflight | train | eval | plot`
└── tests/                           # Deterministic CPU pytest suite (0 GPU units)
```

---

## Local Setup & Verification (macOS Apple Silicon / Linux CPU)

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Static lint + CPU preflight + full deterministic test suite
ruff check src tests
grpolab preflight --config configs/dr_grpo.yaml
pytest -v
```

---

## Remote Execution Workflows

### Kaggle T4x2 Smoke Test (`fp16`, Free)

```python
import os
from kaggle_secrets import UserSecretsClient

try:
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    print("HF_TOKEN secret not set; continuing with anonymous HF access.")
```

```bash
!git clone https://github.com/<YOUR_USER>/grpolab.git /kaggle/working/grpolab
%cd /kaggle/working/grpolab
!pip install -q -e .
!grpolab preflight --config configs/smoke_t4.yaml --output-dir /kaggle/working/runs/smoke_t4 --check-tokenizer
!grpolab train --config configs/smoke_t4.yaml --output-dir /kaggle/working/runs/smoke_t4
# Verify checkpoint resume from step 4 -> 8 (or re-run with --num-steps 10 --resume auto)
!grpolab train --config configs/smoke_t4.yaml --output-dir /kaggle/working/runs/smoke_t4 --num-steps 10 --resume auto
```

### Google Colab Training Runs (A100 / G4 / L4 + Google Drive Persistence)

```python
# Cell 1: Mount Drive & load HF token
import os
from google.colab import drive, userdata

drive.mount("/content/drive")
try:
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except Exception:
    print("HF_TOKEN secret not set; continuing with anonymous HF access.")
```

```bash
# Cell 2: Clone/pull repo & install
!git clone https://github.com/<YOUR_USER>/grpolab.git /content/grpolab || (cd /content/grpolab && git pull)
%cd /content/grpolab
!pip install -q -e .
!grpolab preflight --config configs/vanilla_grpo.yaml --output-dir /content/drive/MyDrive/grpolab_runs/vanilla_grpo --check-tokenizer
```

```bash
# Cell 3: Run training (safe to re-run with --resume auto after any disconnect)
!grpolab train --config configs/vanilla_grpo.yaml \
  --output-dir /content/drive/MyDrive/grpolab_runs/vanilla_grpo \
  --resume auto
```

```python
# Final Cell: Release Colab GPU runtime immediately after completion so compute units do not drain idle
from google.colab import runtime
runtime.unassign()
```

### Plotting Comparison Curves

```bash
grpolab plot \
  --runs \
    "Vanilla GRPO=results/vanilla_grpo" \
    "Dr. GRPO=results/dr_grpo" \
    "Dr. GRPO + DAPO=results/dr_grpo_dapo" \
    "Adaptive Clip-Higher=results/dr_grpo_dapo_adaptive" \
  --evals \
    "Base=results/eval_base.json" \
    "Vanilla GRPO=results/eval_vanilla_grpo.json" \
    "Dr. GRPO=results/eval_dr_grpo.json" \
    "Dr. GRPO + DAPO=results/eval_dr_grpo_dapo.json" \
    "Adaptive Clip-Higher=results/eval_dr_grpo_dapo_adaptive.json" \
  --output-dir figures
```

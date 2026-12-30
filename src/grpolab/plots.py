"""Generate comparison curves and a Markdown summary table from JSONL logs and eval JSONs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

# Non-interactive backend for headless Linux (Colab/Kaggle) and macOS CLI safety.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_metrics_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load per-step JSONL metrics from a run directory or explicit metrics.jsonl path."""
    p = Path(path).expanduser().resolve()
    if p.is_dir():
        p = p / "metrics.jsonl"
    if not p.is_file():
        raise FileNotFoundError(f"Metrics file not found: {p}")

    by_step: dict[int, dict[str, Any]] = {}
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                # Keep latest record per step so resume-after-disconnect logs stay monotonic.
                by_step[int(rec["step"])] = rec
    return [by_step[s] for s in sorted(by_step.keys())]


def _rolling_mean(values: list[float], window: int = 10) -> np.ndarray:
    """Centered/trailing NaN-safe moving average for cleaner diagnostic curves."""
    arr = np.array(values, dtype=float)
    if len(arr) == 0:
        return arr
    w = max(1, min(window, len(arr)))
    out = np.empty_like(arr)
    for i in range(len(arr)):
        lo = max(0, i - w + 1)
        chunk = arr[lo : i + 1]
        finite = chunk[np.isfinite(chunk)]
        out[i] = float(finite.mean()) if finite.size > 0 else np.nan
    return out


def _extract_series(records: list[dict[str, Any]], key: str) -> tuple[np.ndarray, np.ndarray]:
    steps = np.array([r["step"] for r in records], dtype=float)
    vals = np.array(
        [float(r[key]) if (key in r and r[key] is not None) else np.nan for r in records],
        dtype=float,
    )
    return steps, vals


def generate_plots(
    runs: dict[str, str | Path],
    output_dir: str | Path,
    evals: dict[str, str | Path] | None = None,
    smooth_window: int = 10,
) -> list[Path]:
    """Generate diagnostic comparison plots and a Markdown results table."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    loaded_runs: dict[str, list[dict[str, Any]]] = {
        label: load_metrics_jsonl(path) for label, path in runs.items()
    }
    colors = plt.cm.tab10(np.linspace(0, 0.9, max(len(loaded_runs), 1)))

    # 1. Training Pass@1 & Correct vs. Incorrect Response Length (signature Dr. GRPO plot)
    if loaded_runs:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        ax_acc, ax_len = axes

        for color, (label, recs) in zip(colors, loaded_runs.items(), strict=True):
            steps, acc = _extract_series(recs, "train_acc")
            ax_acc.plot(steps, _rolling_mean(acc.tolist(), smooth_window), label=label, color=color, lw=2)
            # Overlay inline validation accuracy points if present.
            val_steps = [r["step"] for r in recs if "val_gsm8k_acc" in r]
            val_accs = [r["val_gsm8k_acc"] for r in recs if "val_gsm8k_acc" in r]
            if val_steps:
                ax_acc.scatter(val_steps, val_accs, color=color, marker="o", s=36, zorder=5)

            _, len_ok = _extract_series(recs, "mean_len_correct")
            _, len_bad = _extract_series(recs, "mean_len_incorrect")
            ax_len.plot(
                steps,
                _rolling_mean(len_ok.tolist(), smooth_window),
                label=f"{label} (correct)",
                color=color,
                lw=2,
                linestyle="-",
            )
            ax_len.plot(
                steps,
                _rolling_mean(len_bad.tolist(), smooth_window),
                label=f"{label} (incorrect)",
                color=color,
                lw=1.8,
                linestyle="--",
                alpha=0.85,
            )

        ax_acc.set_title("Training Pass@1 Accuracy (dots = inline val)")
        ax_acc.set_xlabel("RL Step")
        ax_acc.set_ylabel("Accuracy")
        ax_acc.grid(True, alpha=0.3)
        ax_acc.legend(fontsize=8)

        ax_len.set_title("Mean Response Length: Correct (solid) vs Incorrect (dashed)")
        ax_len.set_xlabel("RL Step")
        ax_len.set_ylabel("Tokens")
        ax_len.grid(True, alpha=0.3)
        ax_len.legend(fontsize=7, ncol=1)

        fig.tight_layout()
        p1 = out_dir / "training_accuracy_and_length.png"
        fig.savefig(p1, dpi=160)
        plt.close(fig)
        saved.append(p1)

        # 2. 4-panel RLVR diagnostics: Entropy, Clip Fraction, Zero-Var Rate, Grad Norm
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
        panels = [
            (axes[0, 0], "entropy", "Token Policy Entropy (nats)", "Entropy"),
            (axes[0, 1], "clip_fraction", "Active Clip Fraction", "Fraction"),
            (axes[1, 0], "zero_var_rate", "Zero-Variance Group Rate (all-0 / all-1)", "Rate"),
            (axes[1, 1], "grad_norm", "Gradient Norm", "L2 Norm"),
        ]
        for ax, metric_key, title, ylabel in panels:
            for color, (label, recs) in zip(colors, loaded_runs.items(), strict=True):
                steps, vals = _extract_series(recs, metric_key)
                ax.plot(
                    steps,
                    _rolling_mean(vals.tolist(), smooth_window),
                    label=label,
                    color=color,
                    lw=2,
                )
            ax.set_title(title)
            ax.set_xlabel("RL Step")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

        fig.tight_layout()
        p2 = out_dir / "rl_diagnostics.png"
        fig.savefig(p2, dpi=160)
        plt.close(fig)
        saved.append(p2)

        # 3. Efficiency: Step Time & Peak VRAM
        fig, (ax_t, ax_m) = plt.subplots(1, 2, figsize=(11, 4.2))
        labels = list(loaded_runs.keys())
        roll_times = [
            float(np.nanmean([r.get("rollout_time_sec", 0.0) for r in recs]))
            for recs in loaded_runs.values()
        ]
        upd_times = [
            float(np.nanmean([r.get("update_time_sec", 0.0) for r in recs]))
            for recs in loaded_runs.values()
        ]
        peak_vram = [
            float(np.nanmax([r.get("peak_vram_mb", 0.0) for r in recs]))
            for recs in loaded_runs.values()
        ]
        x = np.arange(len(labels))
        ax_t.bar(x, roll_times, label="Rollout (s)", color="#4C78A8")
        ax_t.bar(x, upd_times, bottom=roll_times, label="Update (s)", color="#F58518")
        ax_t.set_xticks(x)
        ax_t.set_xticklabels(labels, rotation=15, ha="right")
        ax_t.set_title("Mean Wall-Clock Time per Step")
        ax_t.set_ylabel("Seconds")
        ax_t.legend()
        ax_t.grid(True, axis="y", alpha=0.3)

        ax_m.bar(x, [v / 1024.0 for v in peak_vram], color="#54A24B")
        ax_m.set_xticks(x)
        ax_m.set_xticklabels(labels, rotation=15, ha="right")
        ax_m.set_title("Peak GPU VRAM")
        ax_m.set_ylabel("GB")
        ax_m.grid(True, axis="y", alpha=0.3)

        fig.tight_layout()
        p3 = out_dir / "efficiency_summary.png"
        fig.savefig(p3, dpi=160)
        plt.close(fig)
        saved.append(p3)

    # 4. Eval comparison bar chart & Markdown summary table
    loaded_evals: dict[str, dict[str, Any]] = {}
    if evals:
        for label, path in evals.items():
            ep = Path(path).expanduser().resolve()
            loaded_evals[label] = json.loads(ep.read_text(encoding="utf-8"))

        ds_names = sorted({ds for ev in loaded_evals.values() for ds in ev.get("datasets", {})})
        if ds_names:
            fig, ax = plt.subplots(figsize=(9, 4.6))
            eval_labels = list(loaded_evals.keys())
            x = np.arange(len(eval_labels))
            width = 0.72 / max(len(ds_names), 1)
            for idx, ds in enumerate(ds_names):
                accs = [
                    loaded_evals[lbl].get("datasets", {}).get(ds, {}).get("accuracy", 0.0) * 100.0
                    for lbl in eval_labels
                ]
                bars = ax.bar(x + (idx - (len(ds_names) - 1) / 2) * width, accs, width, label=ds)
                for bar, val in zip(bars, accs, strict=True):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        val + 0.8,
                        f"{val:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
            ax.set_xticks(x)
            ax.set_xticklabels(eval_labels, rotation=15, ha="right")
            ax.set_ylabel("Greedy Pass@1 Accuracy (%)")
            ax.set_ylim(0, 100)
            ax.set_title("Deterministic Final Evaluation Comparison")
            ax.legend()
            ax.grid(True, axis="y", alpha=0.3)

            fig.tight_layout()
            p4 = out_dir / "eval_comparison.png"
            fig.savefig(p4, dpi=160)
            plt.close(fig)
            saved.append(p4)

        # Write Markdown summary table directly from raw eval JSONs.
        md_lines = [
            "| Run | GSM8K Pass@1 | GSM8K Mean Len | MATH-500 Pass@1 | MATH-500 Mean Len | Truncation (MATH) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for label, ev in loaded_evals.items():
            g = ev.get("datasets", {}).get("gsm8k", {})
            m = ev.get("datasets", {}).get("math500", {})
            g_acc = f"{g['accuracy'] * 100:.2f}%" if "accuracy" in g else "—"
            g_len = f"{g['mean_len']:.1f}" if "mean_len" in g else "—"
            m_acc = f"{m['accuracy'] * 100:.2f}%" if "accuracy" in m else "—"
            m_len = f"{m['mean_len']:.1f}" if "mean_len" in m else "—"
            m_tr = f"{m['truncation_rate'] * 100:.1f}%" if "truncation_rate" in m else "—"
            md_lines.append(f"| {label} | {g_acc} | {g_len} | {m_acc} | {m_len} | {m_tr} |")
        md_path = out_dir / "summary_table.md"
        md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        saved.append(md_path)

    return saved

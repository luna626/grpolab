"""Command-line interface for grpolab: preflight, train, eval, and plot."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from grpolab.config import load_config
from grpolab.eval import run_eval_suite
from grpolab.plots import generate_plots
from grpolab.preflight import format_preflight_report, run_preflight
from grpolab.trainer import train_rlvr


def _parse_kv_pairs(items: list[str] | None) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Expected LABEL=PATH format, got {item!r}")
        label, path = item.split("=", 1)
        pairs[label.strip()] = path.strip()
    return pairs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grpolab",
        description="Clean PyTorch RLVR ablation suite (Vanilla GRPO / Dr. GRPO / DAPO).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- preflight ----
    p_pre = sub.add_parser("preflight", help="Run environment, path, GPU/dtype, and tokenizer checks.")
    p_pre.add_argument("--config", type=str, default=None, help="Optional YAML config path.")
    p_pre.add_argument("--output-dir", type=str, default=None, help="Output directory to verify.")
    p_pre.add_argument(
        "--check-tokenizer",
        action="store_true",
        help="Also download/load tokenizer to verify pad/EOS IDs and left-padding.",
    )

    # ---- train ----
    p_tr = sub.add_parser("train", help="Run unified GRPO / Dr. GRPO / DAPO training.")
    p_tr.add_argument("--config", type=str, required=True, help="Path to YAML experiment config.")
    p_tr.add_argument("--run-name", type=str, default=None, help="Override run_name.")
    p_tr.add_argument("--output-dir", type=str, default=None, help="Run output/checkpoint directory.")
    p_tr.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume mode: 'none', 'auto' (latest checkpoint), or explicit checkpoint path.",
    )
    p_tr.add_argument("--num-steps", type=int, default=None, help="Override num_steps.")
    p_tr.add_argument("--seed", type=int, default=None, help="Override random seed.")
    p_tr.add_argument("--model-name", type=str, default=None, help="Override HF model name.")
    p_tr.add_argument("--kl-coef", type=float, default=None, help="Override kl_coef.")
    p_tr.add_argument("--save-every", type=int, default=None, help="Override save_every.")
    p_tr.add_argument("--eval-every", type=int, default=None, help="Override eval_every.")
    p_tr.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Skip startup preflight check.",
    )

    # ---- eval ----
    p_ev = sub.add_parser("eval", help="Run deterministic greedy Pass@1 eval on GSM8K & MATH-500.")
    p_ev.add_argument(
        "--model-name",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Base Hugging Face model name.",
    )
    p_ev.add_argument(
        "--checkpoint",
        type=str,
        default="none",
        help="Path to saved checkpoint dir (or 'none' for zero-shot base eval).",
    )
    p_ev.add_argument("--output-json", type=str, required=True, help="Output summary JSON path.")
    p_ev.add_argument("--gsm8k-size", type=int, default=250, help="Number of fixed GSM8K test items.")
    p_ev.add_argument("--math500-size", type=int, default=250, help="Number of fixed MATH-500 items.")
    p_ev.add_argument("--seed", type=int, default=42, help="Dataset sampling seed.")
    p_ev.add_argument("--max-prompt-tokens", type=int, default=256)
    p_ev.add_argument("--max-completion-tokens", type=int, default=512)
    p_ev.add_argument("--batch-size", type=int, default=16)
    p_ev.add_argument("--dtype", type=str, default="auto")

    # ---- plot ----
    p_pl = sub.add_parser("plot", help="Generate comparison plots and Markdown summary table.")
    p_pl.add_argument(
        "--runs",
        nargs="*",
        default=[],
        help="Training runs as LABEL=RUN_DIR_OR_JSONL pairs.",
    )
    p_pl.add_argument(
        "--evals",
        nargs="*",
        default=[],
        help="Eval summaries as LABEL=EVAL_JSON pairs.",
    )
    p_pl.add_argument("--output-dir", type=str, required=True, help="Directory to write PNGs and table.")
    p_pl.add_argument("--smooth-window", type=int, default=10, help="Moving average window size.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "preflight":
        cfg = load_config(
            args.config,
            overrides={"output_dir": args.output_dir},
        )
        report = run_preflight(cfg, check_tokenizer=args.check_tokenizer)
        print(format_preflight_report(report))
        return 0

    if args.command == "train":
        overrides = {
            "run_name": args.run_name,
            "output_dir": args.output_dir,
            "resume": args.resume,
            "num_steps": args.num_steps,
            "seed": args.seed,
            "model_name": args.model_name,
            "kl_coef": args.kl_coef,
            "save_every": args.save_every,
            "eval_every": args.eval_every,
        }
        cfg = load_config(args.config, overrides=overrides)
        if not args.skip_preflight:
            report = run_preflight(cfg, check_tokenizer=False)
            print(format_preflight_report(report))
        train_rlvr(cfg)
        return 0

    if args.command == "eval":
        run_eval_suite(
            model_name=args.model_name,
            checkpoint=args.checkpoint,
            output_json=args.output_json,
            gsm8k_size=args.gsm8k_size,
            math500_size=args.math500_size,
            seed=args.seed,
            max_prompt_tokens=args.max_prompt_tokens,
            max_completion_tokens=args.max_completion_tokens,
            batch_size=args.batch_size,
            dtype=args.dtype,
        )
        return 0

    if args.command == "plot":
        saved = generate_plots(
            runs=_parse_kv_pairs(args.runs),
            evals=_parse_kv_pairs(args.evals),
            output_dir=args.output_dir,
            smooth_window=args.smooth_window,
        )
        for path in saved:
            print(f"[plot] wrote {path}")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

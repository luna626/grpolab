"""Deterministic math dataset loaders (GSM8K & MATH-500) and prompt formatting."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

SYSTEM_PROMPT = (
    "You are a helpful math assistant. Solve the problem step by step, "
    "and put your final answer within \\boxed{}."
)


@dataclass(frozen=True)
class MathExample:
    """Single symbolic math reasoning problem and ground-truth answer."""

    example_id: str
    question: str
    answer: str
    source: str
    level: str | None = None


def extract_gsm8k_ground_truth(raw_answer: str) -> str:
    """Extract the canonical final answer following '####' in GSM8K."""
    if "####" in raw_answer:
        ans = raw_answer.split("####")[-1].strip()
    else:
        ans = raw_answer.strip()
    # Strip thousands commas from numeric GSM8K answers (e.g. "1,250" -> "1250").
    ans = re.sub(r"(?<=\d),(?=\d{3}\b)", "", ans)
    return ans.strip()


def format_prompt(question: str, tokenizer: Any) -> str:
    """Format a math question using the tokenizer's chat template when available."""
    user_msg = (
        f"{question.strip()}\n\n"
        "Please reason step by step, and put your final answer within \\boxed{}."
    )
    if getattr(tokenizer, "chat_template", None) and hasattr(tokenizer, "apply_chat_template"):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )

    # Clean fallback for base models or minimal test tokenizers without a chat template.
    return f"Question: {user_msg}\nAnswer:\n"


def load_gsm8k_train(seed: int = 42, limit: int | None = None) -> list[MathExample]:
    """Load and deterministically shuffle the GSM8K training split."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="train")
    examples = [
        MathExample(
            example_id=f"gsm8k_train_{idx}",
            question=str(row["question"]),
            answer=extract_gsm8k_ground_truth(str(row["answer"])),
            source="gsm8k_train",
        )
        for idx, row in enumerate(ds)
    ]
    rng = random.Random(seed)
    rng.shuffle(examples)
    if limit is not None:
        return examples[:limit]
    return examples


def load_gsm8k_eval(num_samples: int = 250, seed: int = 42) -> list[MathExample]:
    """Load a fixed, deterministic GSM8K test subset."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    examples = [
        MathExample(
            example_id=f"gsm8k_test_{idx}",
            question=str(row["question"]),
            answer=extract_gsm8k_ground_truth(str(row["answer"])),
            source="gsm8k_test",
        )
        for idx, row in enumerate(ds)
    ]
    rng = random.Random(seed)
    rng.shuffle(examples)
    return examples[: min(num_samples, len(examples))]


def load_math500_eval(num_samples: int = 250, seed: int = 42) -> list[MathExample]:
    """Load a fixed, level-stratified subset of HuggingFaceH4/MATH-500."""
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_level: dict[str, list[MathExample]] = defaultdict(list)
    for idx, row in enumerate(ds):
        level = str(row.get("level", "unknown"))
        uid = str(row.get("unique_id", f"math500_{idx}"))
        by_level[level].append(
            MathExample(
                example_id=uid,
                question=str(row["problem"]),
                answer=str(row["answer"]).strip(),
                source="math500",
                level=level,
            )
        )

    rng = random.Random(seed)
    levels = sorted(by_level.keys())
    for lvl in levels:
        rng.shuffle(by_level[lvl])

    total_available = sum(len(v) for v in by_level.values())
    target = min(num_samples, total_available)

    # Round-robin across sorted difficulty levels for balanced stratification.
    selected: list[MathExample] = []
    cursors = {lvl: 0 for lvl in levels}
    while len(selected) < target:
        progressed = False
        for lvl in levels:
            idx = cursors[lvl]
            if idx < len(by_level[lvl]):
                selected.append(by_level[lvl][idx])
                cursors[lvl] += 1
                progressed = True
                if len(selected) >= target:
                    break
        if not progressed:
            break

    return selected

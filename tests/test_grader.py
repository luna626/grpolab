"""Unit tests for deterministic symbolic math answer extraction and grading."""

from __future__ import annotations

import time

import pytest

from grpolab.grader import answers_equivalent, extract_boxed_answer, grade_response


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"Therefore the answer is \boxed{42}.", "42"),
        (r"Step 1: \boxed{10}. Wait, actually \boxed{\frac{1}{2}}.", r"\frac{1}{2}"),
        (r"Result: \boxed{\sqrt{\frac{3}{4}}}", r"\sqrt{\frac{3}{4}}"),
        (r"Unclosed truncated output \boxed{\frac{1}{2", None),
        ("No boxed answer at all: 42", None),
    ],
)
def test_extract_boxed_answer(text: str, expected: str | None) -> None:
    assert extract_boxed_answer(text) == expected


@pytest.mark.parametrize(
    ("pred", "gold", "expected"),
    [
        ("42", "42", True),
        ("1,250", "1250", True),
        ("$42.50", "42.5", True),
        ("-0", "0", True),
        (r"\frac{1}{2}", "0.5", True),
        (r"\dfrac{-3}{4}", "-0.75", True),
        (r"-\frac{2}{4}", r"\frac{-1}{2}", True),
        (r"\sqrt{16}", "4", True),
        (r"2\pi + \pi", r"3\pi", True),
        ("2x + x", "3x", True),
        ("x = 7", "7", True),
        (r"50\%", "0.5", True),
        (r"50\%", "50%", True),
        (r"(\frac{1}{2}, -3)", "(0.5, -3)", True),
        (r"\text{12}.", "12", True),
        ("41", "42", False),
        (r"\frac{1}{3}", "0.33", False),
        ("50%", "50", False),
    ],
)
def test_answers_equivalent(pred: str, gold: str, expected: bool) -> None:
    assert answers_equivalent(pred, gold) is expected


def test_grade_response_require_boxed_and_fallback() -> None:
    gsm8k_style = "We compute 6 * 7 = 42.\n#### 42"
    strict = grade_response(gsm8k_style, "42", require_boxed=True)
    assert strict.correct is False
    assert strict.has_boxed is False
    assert strict.reward == 0.0

    fallback = grade_response(gsm8k_style, "42", require_boxed=False)
    assert fallback.correct is True
    assert fallback.reward == 1.0
    assert fallback.extracted == "42"


@pytest.mark.parametrize(
    "nasty",
    [
        r"Answer: \boxed{9^{9^{9^{9^{9}}}}}",
        r"Answer: \boxed{2^{2^{2^{2}}}}",
        r"Answer: \boxed{10^{10000}}",
    ],
)
def test_pathological_expressions_do_not_hang(nasty: str) -> None:
    """Adversarial/malformed giant-exponent strings must return False almost instantaneously."""
    t0 = time.perf_counter()
    res = grade_response(nasty, "42", require_boxed=True)
    elapsed = time.perf_counter() - t0
    assert res.correct is False
    assert elapsed < 0.2

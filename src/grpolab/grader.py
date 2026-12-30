"""Deterministic symbolic & numerical math answer extraction and grading."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

# Hard limits to prevent SymPy from hanging on adversarial/malformed model outputs.
MAX_EXPR_CHARS = 128
MAX_EXPONENT_OPS = 4
MAX_NUMERIC_EXPONENT = 100.0
NUMERIC_TOL = 1e-6

_SYMPY_TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)
_SYMPY_LOCALS = {
    "pi": sp.pi,
    "e": sp.E,
    "i": sp.I,
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "log": sp.log,
    "ln": sp.log,
    "exp": sp.exp,
    "abs": sp.Abs,
    "oo": sp.oo,
    "inf": sp.oo,
    "Rational": sp.Rational,
}


@dataclass(frozen=True)
class GradeResult:
    """Deterministic grading outcome for a single model completion."""

    reward: float
    correct: bool
    has_boxed: bool
    extracted: str | None


def _extract_braced_group(text: str, open_brace_idx: int) -> tuple[str, int] | None:
    """Return (content, end_idx_exclusive) for a balanced '{...}' starting at open_brace_idx."""
    if open_brace_idx >= len(text) or text[open_brace_idx] != "{":
        return None
    depth = 0
    for idx in range(open_brace_idx, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : idx], idx + 1
    return None


def extract_boxed_answer(text: str) -> str | None:
    """Extract content of the last balanced \\boxed{...} (or \\fbox{...}) in text."""
    matches = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))
    if not matches:
        return None
    # Walk backwards so the last valid balanced \boxed{} wins.
    for match in reversed(matches):
        open_idx = match.end() - 1
        extracted = _extract_braced_group(text, open_idx)
        if extracted is not None:
            content = extracted[0].strip()
            if content:
                return content
    return None


def extract_fallback_answer(text: str) -> str | None:
    """Fallback extractor for GSM8K '####' or explicit final-answer lines."""
    if "####" in text:
        tail = text.split("####")[-1].strip().splitlines()[0].strip()
        if tail:
            return tail
    final_match = re.findall(
        r"(?:final answer is|answer is|therefore,?\s*the answer is)\s*[:=]?\s*([^\n.]+)",
        text,
        flags=re.IGNORECASE,
    )
    if final_match:
        return final_match[-1].strip()
    return None


def _unwrap_latex_command(text: str, command: str) -> str:
    """Replace \\command{inner} with inner while handling nested braces."""
    token = f"\\{command}"
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        pos = text.find(token, i)
        if pos == -1:
            out.append(text[i:])
            break
        out.append(text[i:pos])
        j = pos + len(token)
        while j < n and text[j].isspace():
            j += 1
        if j < n and text[j] == "{":
            grp = _extract_braced_group(text, j)
            if grp is not None:
                out.append(grp[0])
                i = grp[1]
                continue
        out.append(token)
        i = pos + len(token)
    return "".join(out)


def _replace_latex_frac(text: str) -> str:
    """Convert \\frac{a}{b} (and \\dfrac/\\tfrac/\\cfrac) to ((a)/(b)), handling nesting."""
    s = re.sub(r"\\(?:dfrac|tfrac|cfrac)\b", r"\\frac", text)
    # Repeat until no \frac remains (bounded for safety).
    for _ in range(16):
        pos = s.find(r"\frac")
        if pos == -1:
            break
        j = pos + len(r"\frac")
        while j < len(s) and s[j].isspace():
            j += 1
        # Support both \frac{a}{b} and shorthand \frac12.
        if j < len(s) and s[j] == "{":
            num_grp = _extract_braced_group(s, j)
            if num_grp is None:
                break
            num, next_j = num_grp
        elif j < len(s):
            num, next_j = s[j], j + 1
        else:
            break

        while next_j < len(s) and s[next_j].isspace():
            next_j += 1
        if next_j < len(s) and s[next_j] == "{":
            den_grp = _extract_braced_group(s, next_j)
            if den_grp is None:
                break
            den, end_j = den_grp
        elif next_j < len(s):
            den, end_j = s[next_j], next_j + 1
        else:
            break

        s = f"{s[:pos]}(({num})/({den})){s[end_j:]}"
    return s


def _replace_latex_sqrt(text: str) -> str:
    """Convert \\sqrt{x} -> sqrt(x) and \\sqrt[n]{x} -> ((x)**(1/(n)))."""
    s = text
    for _ in range(16):
        pos = s.find(r"\sqrt")
        if pos == -1:
            break
        j = pos + len(r"\sqrt")
        while j < len(s) and s[j].isspace():
            j += 1
        root_deg: str | None = None
        if j < len(s) and s[j] == "[":
            close_bracket = s.find("]", j + 1)
            if close_bracket == -1:
                break
            root_deg = s[j + 1 : close_bracket].strip()
            j = close_bracket + 1
            while j < len(s) and s[j].isspace():
                j += 1
        if j < len(s) and s[j] == "{":
            grp = _extract_braced_group(s, j)
            if grp is None:
                break
            inner, end_j = grp
        elif j < len(s):
            inner, end_j = s[j], j + 1
        else:
            break

        if root_deg is not None:
            replacement = f"(({inner})**(1/({root_deg})))"
        else:
            replacement = f"sqrt({inner})"
        s = f"{s[:pos]}{replacement}{s[end_j:]}"
    return s


def normalize_math_str(expr: str) -> str:
    """Normalize LaTeX formatting noise into a clean canonical math string."""
    s = expr.strip()
    # Strip enclosing math delimiters ($...$, \(...\), \[...\]).
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = re.sub(r"^\\\(|\\\)$", "", s).strip()
    s = re.sub(r"^\\\[|\\\]$", "", s).strip()

    # Unwrap styling/text commands.
    for cmd in ("text", "textrm", "mathrm", "mathbf", "textbf", "mbox", "operatorname", "boldsymbol"):
        s = _unwrap_latex_command(s, cmd)

    # Normalize common spacing, sizing, and symbol variants.
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\displaystyle", "").replace(r"\limits", "")
    s = re.sub(r"\\[,;:!]|\\quad|\\qquad", "", s)
    s = s.replace(r"\%", "%").replace(r"\$", "")
    s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace(r"\div", "/")
    s = s.replace(r"\infty", "oo")
    s = re.sub(r"\\pi\b", "pi", s)
    s = s.replace("°", "").replace(r"^\circ", "").replace(r"^{\circ}", "")

    # Remove thousands commas inside integers/decimals (preserve tuples like (1, 2)).
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)

    # Strip leading currency symbols and trailing punctuation.
    s = s.lstrip("$").strip()
    s = s.rstrip(".").strip()
    return s


def _strip_var_prefix(pred: str, gold: str) -> str:
    """If prediction is 'x = 5' and gold has no '=', strip the LHS assignment."""
    if "=" in pred and "=" not in gold:
        parts = pred.split("=")
        if len(parts) == 2 and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", parts[0].strip()):
            return parts[1].strip()
    return pred


def _to_sympy_ready(expr: str) -> str:
    """Convert normalized LaTeX string into SymPy-parseable expression syntax."""
    s = _replace_latex_frac(expr)
    s = _replace_latex_sqrt(s)
    # Replace remaining LaTeX braces around exponents/groups with parentheses.
    s = s.replace("{", "(").replace("}", ")")
    # Clean stray backslashes from trig/log commands (\sin -> sin).
    s = re.sub(r"\\(sin|cos|tan|log|ln|exp|abs)\b", r"\1", s)
    return s.strip()


def _parse_fast_float(expr: str) -> float | None:
    """Fast exact parser for plain numbers and simple fractions without SymPy overhead."""
    s = expr.replace(" ", "")
    if not s:
        return None
    try:
        val = float(Decimal(s))
        return val if math.isfinite(val) else None
    except (InvalidOperation, ValueError, OverflowError):
        pass

    # Handle simple rational a/b or ((a)/(b)) or -(a/b).
    frac_str = _to_sympy_ready(s).replace(" ", "")
    # Repeatedly strip matching outer parentheses.
    while frac_str.startswith("(") and frac_str.endswith(")"):
        depth = 0
        balanced = True
        for i, ch in enumerate(frac_str):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i != len(frac_str) - 1:
                    balanced = False
                    break
        if balanced and depth == 0:
            frac_str = frac_str[1:-1]
        else:
            break

    m = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)/([+-]?\d+(?:\.\d+)?)", frac_str)
    if m:
        try:
            num = float(Decimal(m.group(1)))
            den = float(Decimal(m.group(2)))
            if den != 0.0 and math.isfinite(num / den):
                return num / den
        except (InvalidOperation, ValueError, OverflowError, ZeroDivisionError):
            return None
    return None


def _is_safe_for_sympy(expr: str) -> bool:
    """Reject overly long or explosively nested exponent expressions before SymPy."""
    if not expr or len(expr) > MAX_EXPR_CHARS:
        return False
    # Block deeply nested or massive exponents like 9^(9^(9^9)) or 2**1000000.
    exp_ops = expr.count("^") + expr.count("**")
    if exp_ops > MAX_EXPONENT_OPS:
        return False
    for m in re.finditer(r"(?:\^|\*\*)\s*\(?\s*([+-]?\d+(?:\.\d+)?)", expr):
        try:
            if abs(float(m.group(1))) > MAX_NUMERIC_EXPONENT:
                return False
        except ValueError:
            return False
    # Reject remaining unknown LaTeX commands or unsafe characters.
    if "\\" in expr or any(tok in expr for tok in ("__", ";", "import", "lambda", "eval")):
        return False
    return True


def _is_safe_ast(expr: sp.Basic, max_nodes: int = 64, max_pow_exp: float = 20.0) -> bool:
    """Inspect an unevaluated SymPy AST to block nested power towers and giant exponents."""
    nodes = 0
    for node in sp.preorder_traversal(expr):
        nodes += 1
        if nodes > max_nodes:
            return False
        if isinstance(node, sp.Pow):
            # Reject any power tower like 9^(9^9) before evaluation.
            if node.exp.has(sp.Pow):
                return False
            if node.exp.is_number:
                try:
                    if abs(complex(node.exp.evalf())) > max_pow_exp:
                        return False
                except Exception:
                    return False
    return True


def _sympy_equivalent(a_norm: str, b_norm: str) -> bool:
    """Check algebraic/numerical equivalence via guarded SymPy parsing."""
    a_ready = _to_sympy_ready(a_norm)
    b_ready = _to_sympy_ready(b_norm)
    if not (_is_safe_for_sympy(a_ready) and _is_safe_for_sympy(b_ready)):
        return False

    try:
        # Parse unevaluated first so power towers (e.g. 9^(9^9)) are caught before evaluation.
        raw_a = parse_expr(
            a_ready,
            local_dict=_SYMPY_LOCALS,
            transformations=_SYMPY_TRANSFORMATIONS,
            evaluate=False,
        )
        raw_b = parse_expr(
            b_ready,
            local_dict=_SYMPY_LOCALS,
            transformations=_SYMPY_TRANSFORMATIONS,
            evaluate=False,
        )
        if not (_is_safe_ast(raw_a) and _is_safe_ast(raw_b)):
            return False
        expr_a = raw_a.doit()
        expr_b = raw_b.doit()
    except Exception:
        return False

    if expr_a == expr_b:
        return True

    try:
        # Fast numerical check when both expressions are constant (no free symbols).
        if not expr_a.free_symbols and not expr_b.free_symbols:
            va = complex(expr_a.evalf(15))
            vb = complex(expr_b.evalf(15))
            if (
                math.isfinite(va.real)
                and math.isfinite(va.imag)
                and math.isfinite(vb.real)
                and math.isfinite(vb.imag)
            ):
                return abs(va - vb) <= NUMERIC_TOL * max(1.0, abs(va), abs(vb))

        diff = sp.simplify(expr_a - expr_b)
        if diff == 0:
            return True
        if not diff.free_symbols:
            val = complex(diff.evalf(15))
            return math.isfinite(val.real) and math.isfinite(val.imag) and abs(val) <= NUMERIC_TOL
    except Exception:
        return False
    return False


def answers_equivalent(pred: str, gold: str) -> bool:
    """Return True if predicted and ground-truth math answers are equivalent."""
    g = normalize_math_str(gold)
    p = _strip_var_prefix(normalize_math_str(pred), g)
    if not p or not g:
        return False

    # Exact canonical string match (whitespace-insensitive).
    if re.sub(r"\s+", "", p) == re.sub(r"\s+", "", g):
        return True

    # Consistent percent handling (e.g., 50% == 0.5, or 50% == 50%).
    p_pct = p.endswith("%")
    g_pct = g.endswith("%")
    if p_pct and g_pct:
        return answers_equivalent(p[:-1], g[:-1])
    if p_pct != g_pct:
        p_val = _parse_fast_float(p[:-1] if p_pct else p)
        g_val = _parse_fast_float(g[:-1] if g_pct else g)
        if p_val is not None and g_val is not None:
            if p_pct:
                p_val /= 100.0
            else:
                g_val /= 100.0
            return math.isclose(p_val, g_val, rel_tol=NUMERIC_TOL, abs_tol=NUMERIC_TOL)

    # Tuple / coordinate list comparison (e.g., "(1/2, -3)" vs "(0.5, -3)").
    if (p.startswith("(") and p.endswith(")")) and (g.startswith("(") and g.endswith(")")):
        p_items = [x.strip() for x in p[1:-1].split(",")]
        g_items = [x.strip() for x in g[1:-1].split(",")]
        if len(p_items) == len(g_items) and len(p_items) > 1:
            return all(answers_equivalent(pi, gi) for pi, gi in zip(p_items, g_items, strict=True))

    # Fast numerical equivalence.
    p_num = _parse_fast_float(p)
    g_num = _parse_fast_float(g)
    if p_num is not None and g_num is not None:
        return math.isclose(p_num, g_num, rel_tol=NUMERIC_TOL, abs_tol=NUMERIC_TOL)

    # Symbolic equivalence via guarded SymPy.
    return _sympy_equivalent(p, g)


def grade_response(
    response_text: str,
    ground_truth: str,
    require_boxed: bool = True,
) -> GradeResult:
    """Extract the final answer and grade deterministically against ground_truth."""
    boxed = extract_boxed_answer(response_text)
    has_boxed = boxed is not None
    extracted = boxed
    if extracted is None and not require_boxed:
        extracted = extract_fallback_answer(response_text)

    if extracted is None:
        return GradeResult(reward=0.0, correct=False, has_boxed=has_boxed, extracted=None)

    is_correct = answers_equivalent(extracted, ground_truth)
    return GradeResult(
        reward=1.0 if is_correct else 0.0,
        correct=is_correct,
        has_boxed=has_boxed,
        extracted=extracted,
    )

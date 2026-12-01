"""Chapter 01 — Error Analysis, IEEE-754 Machine Arithmetic, and Conditioning."""

from __future__ import annotations

import math
import re
import struct
from typing import Any

import numpy as np


def count_significant_digits(value_str: str) -> dict[str, Any]:
    """Parse a conventional decimal number and report significant digits & error bounds.

    Follows HUST Slide 01 convention: if an approximate decimal number ends at
    10^{-m} (in scientific mantissa*10^E form), its conventional rounding absolute
    error bound is Delta_a <= 0.5 * 10^{E - d_frac}.
    """
    raw = value_str.strip()
    if not raw:
        raise ValueError("Empty value string.")

    match = re.fullmatch(r"([+-])?(?:(\d+)(?:\.(\d*))?|\.(\d+))(?:[eE]([+-]?\d+))?", raw)
    if not match:
        raise ValueError(f"Invalid numeric literal: {value_str!r}")

    int_part, frac_part, leading_frac, exp_part = match.group(2), match.group(3), match.group(4), match.group(5)
    exp10 = int(exp_part) if exp_part is not None else 0
    has_dot = "." in raw.split("e")[0].split("E")[0]

    if leading_frac is not None:
        int_digits = ""
        frac_digits = leading_frac
    else:
        int_digits = int_part or ""
        frac_digits = frac_part or ""

    d_frac = len(frac_digits)
    all_digits = int_digits + frac_digits
    if set(all_digits) == {"0"}:
        sig_figs = max(1, d_frac + (1 if int_digits == "0" and has_dot else 0))
    else:
        stripped_lead = all_digits.lstrip("0")
        if has_dot:
            sig_figs = len(stripped_lead)
        else:
            sig_figs = len(stripped_lead.rstrip("0"))

    if has_dot:
        abs_bound = 0.5 * (10.0 ** (exp10 - d_frac))
        decimal_places = max(0, d_frac - exp10)
    else:
        trailing_zeros = len(int_digits) - len(int_digits.rstrip("0")) if set(int_digits) != {"0"} else 0
        abs_bound = 0.5 * (10.0 ** (exp10 + trailing_zeros))
        decimal_places = max(0, -exp10 - trailing_zeros)

    val = float(raw)
    rel_bound = abs_bound / abs(val) if val != 0.0 else float("inf")
    return {
        "value": val,
        "raw": raw,
        "sig_figs": int(sig_figs),
        "decimal_places": int(decimal_places),
        "abs_bound": float(abs_bound),
        "rel_bound": float(rel_bound),
    }


def reliable_digits(approx: float, abs_error: float) -> dict[str, Any]:
    """Compute strict and wide reliable digits (chu so dang tin) for an approximation.

    - Strict (chat): digit at 10^k is reliable iff abs_error <= 0.5 * 10^k.
    - Wide   (rong): digit at 10^k is reliable iff abs_error <= 1.0 * 10^k.
    """
    approx_f = float(approx)
    err = abs(float(abs_error))
    if err == 0.0:
        return {
            "approx": approx_f,
            "abs_error": 0.0,
            "k_strict": -16,
            "k_wide": -16,
            "strict_decimal_places": 16,
            "wide_decimal_places": 16,
            "strict_sig_digits": 16,
            "wide_sig_digits": 16,
            "rounded_strict": approx_f,
            "rounded_wide": approx_f,
        }

    tol_fp = 1e-12
    k_strict = int(math.ceil(math.log10(2.0 * err) - tol_fp))
    k_wide = int(math.ceil(math.log10(err) - tol_fp))

    if approx_f == 0.0:
        m = k_wide - 1
    else:
        m = int(math.floor(math.log10(abs(approx_f)) + tol_fp))

    strict_sig = max(0, m - k_strict + 1)
    wide_sig = max(0, m - k_wide + 1)
    strict_dp = max(0, -k_strict)
    wide_dp = max(0, -k_wide)

    scale_s = 10.0 ** k_strict
    scale_w = 10.0 ** k_wide
    rounded_strict = round(approx_f / scale_s) * scale_s if strict_dp == 0 else round(approx_f, strict_dp)
    rounded_wide = round(approx_f / scale_w) * scale_w if wide_dp == 0 else round(approx_f, wide_dp)

    return {
        "approx": approx_f,
        "abs_error": err,
        "k_strict": k_strict,
        "k_wide": k_wide,
        "strict_decimal_places": strict_dp,
        "wide_decimal_places": wide_dp,
        "strict_sig_digits": strict_sig,
        "wide_sig_digits": wide_sig,
        "rounded_strict": float(rounded_strict),
        "rounded_wide": float(rounded_wide),
    }


def forward_error_propagation(
    expr: str,
    vars_values: dict[str, tuple[float, float]],
) -> dict[str, Any]:
    """Compute linear first-order forward error bound via SymPy partial derivatives.

    Parameters
    ----------
    expr : str
        Symbolic formula string, e.g. ``"(r**2 / 2) * (x - sin(x))"``.
    vars_values : dict[str, tuple[float, float]]
        Mapping ``var_name -> (nominal_value, abs_error_bound)``.
    """
    import sympy as sp

    syms = {name: sp.Symbol(name, real=True) for name in vars_values}
    parsed = sp.sympify(expr, locals=syms)
    subs_map = {syms[name]: float(val_err[0]) for name, val_err in vars_values.items()}

    val = float(parsed.evalf(subs=subs_map))
    partials: dict[str, float] = {}
    contributions: dict[str, float] = {}
    abs_err_total = 0.0

    for name, (_, dx) in vars_values.items():
        d_expr = sp.diff(parsed, syms[name])
        df_i = float(d_expr.evalf(subs=subs_map))
        contrib = abs(df_i) * abs(float(dx))
        partials[name] = df_i
        contributions[name] = contrib
        abs_err_total += contrib

    rel_err = abs_err_total / abs(val) if val != 0.0 else float("inf")
    return {
        "value": val,
        "abs_error": float(abs_err_total),
        "rel_error": float(rel_err),
        "rel_error_pct": float(rel_err * 100.0) if math.isfinite(rel_err) else float("inf"),
        "partials": partials,
        "contributions": contributions,
        "latex_expr": sp.latex(parsed),
    }


def inverse_error_equal_effects(
    expr: str,
    vars_values: dict[str, float],
    target_abs_error: float | None = None,
    target_rel_error: float | None = None,
) -> dict[str, Any]:
    """Inverse error problem using HUST Principle of Equal Effects (Nguyen ly anh huong deu).

    Splits target total error equally across all variables with non-zero sensitivity
    ``|df / dx_i|`` so ``|df / dx_i| * Delta_x_i = Delta_f / n_active``.
    """
    if target_abs_error is None and target_rel_error is None:
        raise ValueError("Specify target_abs_error and/or target_rel_error.")

    import sympy as sp

    syms = {name: sp.Symbol(name, real=True) for name in vars_values}
    parsed = sp.sympify(expr, locals=syms)
    subs_map = {syms[name]: float(val) for name, val in vars_values.items()}
    val = float(parsed.evalf(subs=subs_map))

    budgets: list[float] = []
    if target_abs_error is not None:
        budgets.append(abs(float(target_abs_error)))
    if target_rel_error is not None:
        if val == 0.0:
            raise ValueError("Cannot convert target_rel_error when f(x) == 0.")
        budgets.append(abs(float(target_rel_error)) * abs(val))
    target_delta_f = min(budgets)

    partials = {
        name: float(sp.diff(parsed, syms[name]).evalf(subs=subs_map))
        for name in vars_values
    }
    active = [name for name, p in partials.items() if abs(p) > 0.0]
    if not active:
        raise ValueError("All partial derivatives vanish at nominal point; inverse sensitivity is undefined.")

    per_var_df = target_delta_f / len(active)
    allowed_abs: dict[str, float] = {}
    allowed_rel: dict[str, float] = {}
    allowed_rel_pct: dict[str, float] = {}

    for name, nominal in vars_values.items():
        p = abs(partials[name])
        if p == 0.0:
            dx = float("inf")
            rx = float("inf")
        else:
            dx = per_var_df / p
            rx = dx / abs(float(nominal)) if float(nominal) != 0.0 else float("inf")
        allowed_abs[name] = float(dx)
        allowed_rel[name] = float(rx)
        allowed_rel_pct[name] = float(rx * 100.0) if math.isfinite(rx) else float("inf")

    return {
        "value": val,
        "target_abs_error": float(target_delta_f),
        "target_rel_error": float(target_delta_f / abs(val)) if val != 0.0 else float("inf"),
        "partials": partials,
        "allowed_abs_errors": allowed_abs,
        "allowed_rel_errors": allowed_rel,
        "allowed_rel_pct": allowed_rel_pct,
    }


def ieee754_bits(value: float, precision: str = "float64") -> dict[str, Any]:
    """Decode IEEE-754 sign, exponent, and mantissa bitfields for float64 or float32."""
    prec = precision.lower().strip()
    if prec in {"float64", "double", "64"}:
        packed = struct.pack(">d", float(value))
        bits = "".join(f"{b:08b}" for b in packed)
        sign_bit = bits[0]
        exp_bits = bits[1:12]
        mant_bits = bits[12:]
        bias = 1023
    elif prec in {"float32", "single", "32"}:
        packed = struct.pack(">f", float(value))
        bits = "".join(f"{b:08b}" for b in packed)
        sign_bit = bits[0]
        exp_bits = bits[1:9]
        mant_bits = bits[9:]
        bias = 127
    else:
        raise ValueError("precision must be 'float64' or 'float32'.")

    exp_int = int(exp_bits, 2)
    is_subnormal = exp_int == 0 and int(mant_bits, 2) != 0
    is_special = exp_int == (2 * bias + 1)
    if exp_int == 0:
        exp_unbiased = 1 - bias if int(mant_bits, 2) != 0 else 0
    elif is_special:
        exp_unbiased = exp_int - bias
    else:
        exp_unbiased = exp_int - bias

    return {
        "value": float(value),
        "precision": "float64" if bias == 1023 else "float32",
        "sign": int(sign_bit),
        "exponent_bits": exp_bits,
        "exponent_int": exp_int,
        "exponent_unbiased": exp_unbiased,
        "mantissa_bits": mant_bits,
        "binary_str": f"{sign_bit} {exp_bits} {mant_bits}",
        "hex": "0x" + packed.hex().upper(),
        "is_subnormal": is_subnormal,
        "is_special": is_special,
    }


def machine_epsilon(dtype: Any = np.float64) -> float:
    """Empirically compute IEEE machine epsilon: smallest eps with 1 + eps != 1."""
    one = dtype(1.0)
    eps = dtype(1.0)
    while dtype(one + dtype(eps / dtype(2.0))) != one:
        eps = dtype(eps / dtype(2.0))
    return float(eps)


def hilbert_matrix(n: int) -> np.ndarray:
    """Return the n x n classic ill-conditioned Hilbert matrix H_{ij} = 1 / (i + j + 1)."""
    if n <= 0:
        raise ValueError("Matrix size n must be positive.")
    idx = np.arange(n, dtype=float)
    return 1.0 / (idx[:, None] + idx[None, :] + 1.0)


def condition_number(A: Any) -> dict[str, float]:
    """Return L1, L2, Linf, and Frobenius norms alongside corresponding condition numbers."""
    mat = np.asarray(A, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError("Condition numbers require a square 2D matrix.")
    return {
        "norm_1": float(np.linalg.norm(mat, 1)),
        "norm_2": float(np.linalg.norm(mat, 2)),
        "norm_inf": float(np.linalg.norm(mat, np.inf)),
        "norm_fro": float(np.linalg.norm(mat, "fro")),
        "cond_1": float(np.linalg.cond(mat, 1)),
        "cond_2": float(np.linalg.cond(mat, 2)),
        "cond_inf": float(np.linalg.cond(mat, np.inf)),
        "cond_fro": float(np.linalg.cond(mat, "fro")),
    }

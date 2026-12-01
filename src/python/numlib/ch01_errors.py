"""Chapter 01 — Error Analysis, IEEE-754 Machine Arithmetic, and Conditioning (Ground-Up)."""

from __future__ import annotations

import math
import re
import struct
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd


_SAFE_MATH_ENV: dict[str, Any] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "sqrt": math.sqrt,
    "fabs": math.fabs,
    "abs": abs,
    "pi": math.pi,
    "e": math.e,
}


def _safe_eval_expr(expr: str, var_map: dict[str, float]) -> float:
    """Evaluate an algebraic expression safely without invoking SymPy."""
    cleaned = expr.strip().replace("^", "**")
    env = dict(_SAFE_MATH_ENV)
    env.update({k: float(v) for k, v in var_map.items()})
    return float(eval(cleaned, {"__builtins__": {}}, env))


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


def central_partial_derivatives(
    f: Callable[[np.ndarray], float],
    x_vals: Sequence[float],
    h_scale: float = 1e-4,
) -> np.ndarray:
    """Compute partial derivatives df/dx_i using 4th-order Richardson central differences.

    D_1(h) = (f(x + h*e_i) - f(x - h*e_i)) / (2h),
    D_2(h) = (4 * D_1(h/2) - D_1(h)) / 3   [O(h^4) truncation error].
    """
    x = np.asarray(x_vals, dtype=float).ravel()
    n = x.size
    partials = np.zeros(n, dtype=float)
    for i in range(n):
        h = float(h_scale) * max(1.0, abs(float(x[i])))
        xp, xm = x.copy(), x.copy()
        xp[i] = x[i] + h
        xm[i] = x[i] - h
        d1 = (float(f(xp)) - float(f(xm))) / (2.0 * h)

        h2 = 0.5 * h
        xp2, xm2 = x.copy(), x.copy()
        xp2[i] = x[i] + h2
        xm2[i] = x[i] - h2
        d2 = (float(f(xp2)) - float(f(xm2))) / (2.0 * h2)

        partials[i] = (4.0 * d2 - d1) / 3.0
    return partials


def forward_error_propagation_numeric(
    f: Callable[[np.ndarray], float],
    x_vals: Sequence[float],
    dx_vals: Sequence[float],
    var_names: Sequence[str] | None = None,
    grad_f: Callable[[np.ndarray], Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Ground-up first-order forward error propagation via Richardson central FD or supplied grad_f."""
    x = np.asarray(x_vals, dtype=float).ravel()
    dx = np.abs(np.asarray(dx_vals, dtype=float).ravel())
    if x.size != dx.size or x.size == 0:
        raise ValueError("x_vals and dx_vals must be non-empty vectors of equal length.")
    names = list(var_names) if var_names is not None else [f"x_{i + 1}" for i in range(x.size)]

    val = float(f(x))
    raw_partials = np.asarray(grad_f(x), dtype=float).ravel() if grad_f is not None else central_partial_derivatives(f, x)
    abs_contribs = np.abs(raw_partials) * dx
    abs_err_total = float(np.sum(abs_contribs))
    rel_err = abs_err_total / abs(val) if val != 0.0 else float("inf")

    rows: list[dict[str, Any]] = []
    partials_dict: dict[str, float] = {}
    contribs_dict: dict[str, float] = {}
    for name, xi, dxi, dfi, ci in zip(names, x, dx, raw_partials, abs_contribs):
        partials_dict[name] = float(dfi)
        contribs_dict[name] = float(ci)
        share_pct = (100.0 * float(ci) / abs_err_total) if abs_err_total > 0.0 else 0.0
        rows.append(
            {
                "variable": name,
                "nominal": float(xi),
                "delta_x": float(dxi),
                "df_dx": float(dfi),
                "abs_df_dx": abs(float(dfi)),
                "abs_contribution": float(ci),
                "share_pct": share_pct,
            }
        )

    rel_info = reliable_digits(val, abs_err_total)
    return {
        "value": val,
        "abs_error": abs_err_total,
        "rel_error": float(rel_err),
        "rel_error_pct": float(rel_err * 100.0) if math.isfinite(rel_err) else float("inf"),
        "partials": partials_dict,
        "contributions": contribs_dict,
        "table": pd.DataFrame(rows),
        "reliable_strict": rel_info["rounded_strict"],
        "reliable_wide": rel_info["rounded_wide"],
        "reliable_info": rel_info,
    }


def inverse_error_equal_effects_numeric(
    f: Callable[[np.ndarray], float],
    x_vals: Sequence[float],
    target_abs_error: float | None = None,
    target_rel_error: float | None = None,
    var_names: Sequence[str] | None = None,
    grad_f: Callable[[np.ndarray], Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Ground-up Inverse Error Problem via Principle of Equal Effects (Nguyen ly anh huong deu)."""
    if target_abs_error is None and target_rel_error is None:
        raise ValueError("Specify target_abs_error and/or target_rel_error.")

    x = np.asarray(x_vals, dtype=float).ravel()
    names = list(var_names) if var_names is not None else [f"x_{i + 1}" for i in range(x.size)]
    val = float(f(x))

    budgets: list[float] = []
    if target_abs_error is not None:
        budgets.append(abs(float(target_abs_error)))
    if target_rel_error is not None:
        if val == 0.0:
            raise ValueError("Cannot convert target_rel_error when f(x) == 0.")
        budgets.append(abs(float(target_rel_error)) * abs(val))
    target_delta_f = min(budgets)

    raw_partials = np.asarray(grad_f(x), dtype=float).ravel() if grad_f is not None else central_partial_derivatives(f, x)
    active_count = int(np.sum(np.abs(raw_partials) > 0.0))
    if active_count == 0:
        raise ValueError("All partial derivatives vanish at nominal point; inverse sensitivity is undefined.")

    per_var_df = target_delta_f / active_count
    partials_dict: dict[str, float] = {}
    allowed_abs: dict[str, float] = {}
    allowed_rel: dict[str, float] = {}
    allowed_rel_pct: dict[str, float] = {}
    rows: list[dict[str, Any]] = []

    for name, nominal, dfi in zip(names, x, raw_partials):
        p = abs(float(dfi))
        partials_dict[name] = float(dfi)
        if p == 0.0:
            dx = float("inf")
            rx = float("inf")
            strict_dp = 0
        else:
            dx = per_var_df / p
            rx = dx / abs(float(nominal)) if nominal != 0.0 else float("inf")
            strict_dp = reliable_digits(float(nominal), dx)["strict_decimal_places"]
        allowed_abs[name] = float(dx)
        allowed_rel[name] = float(rx)
        rel_pct = float(rx * 100.0) if math.isfinite(rx) else float("inf")
        allowed_rel_pct[name] = rel_pct
        rows.append(
            {
                "variable": name,
                "nominal": float(nominal),
                "df_dx": float(dfi),
                "abs_df_dx": p,
                "equal_budget_df": float(per_var_df) if p > 0.0 else 0.0,
                "allowed_abs_err": float(dx),
                "allowed_rel_pct": rel_pct,
                "strict_dec_places": strict_dp,
            }
        )

    return {
        "value": val,
        "target_abs_error": float(target_delta_f),
        "target_rel_error": float(target_delta_f / abs(val)) if val != 0.0 else float("inf"),
        "partials": partials_dict,
        "allowed_abs_errors": allowed_abs,
        "allowed_rel_errors": allowed_rel,
        "allowed_rel_pct": allowed_rel_pct,
        "table": pd.DataFrame(rows),
    }


def forward_error_propagation(
    expr_or_fn: str | Callable[[np.ndarray], float],
    vars_values: dict[str, tuple[float, float]],
    grad_f: Callable[[np.ndarray], Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Compute linear first-order forward error bound completely from the ground up."""
    names = list(vars_values.keys())
    x_vals = [float(vars_values[k][0]) for k in names]
    dx_vals = [float(vars_values[k][1]) for k in names]
    if isinstance(expr_or_fn, str):
        expr = expr_or_fn
        f_call = lambda vec: _safe_eval_expr(expr, dict(zip(names, vec)))
    else:
        f_call = expr_or_fn
    return forward_error_propagation_numeric(f_call, x_vals, dx_vals, var_names=names, grad_f=grad_f)


def inverse_error_equal_effects(
    expr_or_fn: str | Callable[[np.ndarray], float],
    vars_values: dict[str, float],
    target_abs_error: float | None = None,
    target_rel_error: float | None = None,
    grad_f: Callable[[np.ndarray], Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Inverse error problem using HUST Principle of Equal Effects from the ground up."""
    names = list(vars_values.keys())
    x_vals = [float(vars_values[k]) for k in names]
    if isinstance(expr_or_fn, str):
        expr = expr_or_fn
        f_call = lambda vec: _safe_eval_expr(expr, dict(zip(names, vec)))
    else:
        f_call = expr_or_fn
    return inverse_error_equal_effects_numeric(
        f_call,
        x_vals,
        target_abs_error=target_abs_error,
        target_rel_error=target_rel_error,
        var_names=names,
        grad_f=grad_f,
    )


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

    mant_frac = sum(int(bit) * (2.0 ** -(idx + 1)) for idx, bit in enumerate(mant_bits))
    significand = mant_frac if is_subnormal or exp_int == 0 else (1.0 + mant_frac)

    return {
        "value": float(value),
        "precision": "float64" if bias == 1023 else "float32",
        "sign": int(sign_bit),
        "exponent_bits": exp_bits,
        "exponent_int": exp_int,
        "exponent_unbiased": exp_unbiased,
        "mantissa_bits": mant_bits,
        "significand": float(significand),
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


def gauss_solve_pp(A: Any, b: Any, pivot_tol: float = 1e-15) -> np.ndarray:
    """Solve Ax = b from scratch via Gaussian elimination with partial pivoting."""
    U = np.array(A, dtype=float, copy=True)
    rhs = np.array(b, dtype=float, copy=True).ravel()
    if U.ndim != 2 or U.shape[0] != U.shape[1]:
        raise ValueError("gauss_solve_pp requires a square 2D matrix A.")
    n = U.shape[0]
    if rhs.size != n:
        raise ValueError(f"Dimension mismatch: A is {n}x{n}, b has length {rhs.size}.")

    for k in range(n - 1):
        piv = k + int(np.argmax(np.abs(U[k:, k])))
        if abs(U[piv, k]) <= pivot_tol:
            raise ValueError(f"Matrix is singular or nearly singular at pivot column {k}.")
        if piv != k:
            U[[k, piv], :] = U[[piv, k], :]
            rhs[k], rhs[piv] = rhs[piv], rhs[k]
        for i in range(k + 1, n):
            factor = U[i, k] / U[k, k]
            U[i, k] = 0.0
            U[i, k + 1 :] -= factor * U[k, k + 1 :]
            rhs[i] -= factor * rhs[k]

    if abs(U[n - 1, n - 1]) <= pivot_tol:
        raise ValueError(f"Matrix is singular or nearly singular at pivot column {n - 1}.")

    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        s = float(np.dot(U[i, i + 1 :], x[i + 1 :]))
        x[i] = (rhs[i] - s) / U[i, i]
    return x


def gauss_jordan_invert(A: Any, pivot_tol: float = 1e-15) -> np.ndarray:
    """Invert square matrix A from scratch via Gauss-Jordan elimination with partial pivoting."""
    mat = np.asarray(A, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError("gauss_jordan_invert requires a square 2D matrix.")
    n = mat.shape[0]
    aug = np.zeros((n, 2 * n), dtype=float)
    aug[:, :n] = mat
    for i in range(n):
        aug[i, n + i] = 1.0

    for k in range(n):
        piv = k + int(np.argmax(np.abs(aug[k:, k])))
        if abs(aug[piv, k]) <= pivot_tol:
            raise ValueError(f"Matrix is singular to machine tolerance at pivot column {k}.")
        if piv != k:
            aug[[k, piv], :] = aug[[piv, k], :]
        aug[k, :] = aug[k, :] / aug[k, k]
        for i in range(n):
            if i != k and aug[i, k] != 0.0:
                aug[i, :] -= aug[i, k] * aug[k, :]

    return aug[:, n:].copy()


def _spectral_norm_power(A: Any, tol: float = 1e-13, max_iter: int = 400) -> float:
    """Estimate spectral norm ||A||_2 = sqrt(lambda_max(A^T A)) via Power Iteration from scratch."""
    mat = np.asarray(A, dtype=float)
    if mat.size == 0:
        return 0.0
    B = mat.T @ mat
    n = B.shape[0]
    # Deterministic non-degenerate initial vector combining all directions
    v = np.array([1.0 + 0.1 * (i + 1) / n for i in range(n)], dtype=float)
    v /= math.sqrt(float(np.sum(v * v)))
    lam = 0.0
    for _ in range(max_iter):
        w = B @ v
        w_norm = math.sqrt(float(np.sum(w * w)))
        if w_norm == 0.0:
            return 0.0
        v_next = w / w_norm
        lam_next = float(np.dot(v_next, B @ v_next))
        if lam > 0.0 and abs(lam_next - lam) <= tol * max(1.0, abs(lam_next)):
            lam = lam_next
            break
        v, lam = v_next, lam_next
    return math.sqrt(max(0.0, lam))


def matrix_norms_from_scratch(A: Any) -> dict[str, float]:
    """Compute L1, L2, Linf, and Frobenius norms explicitly from the ground up."""
    mat = np.asarray(A, dtype=float)
    if mat.ndim != 2:
        raise ValueError("matrix_norms_from_scratch requires a 2D matrix.")
    m, n = mat.shape
    norm_1 = max(float(np.sum(np.abs(mat[:, j]))) for j in range(n))
    norm_inf = max(float(np.sum(np.abs(mat[i, :]))) for i in range(m))
    norm_fro = math.sqrt(float(np.sum(mat * mat)))
    norm_2 = _spectral_norm_power(mat)
    return {
        "norm_1": norm_1,
        "norm_2": norm_2,
        "norm_inf": norm_inf,
        "norm_fro": norm_fro,
    }


def condition_number(A: Any) -> dict[str, float]:
    """Compute L1, L2, Linf, and Frobenius norms and condition numbers completely from scratch."""
    mat = np.asarray(A, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError("Condition numbers require a square 2D matrix.")
    norms_a = matrix_norms_from_scratch(mat)
    a_inv = gauss_jordan_invert(mat)
    norms_inv = matrix_norms_from_scratch(a_inv)
    return {
        "norm_1": norms_a["norm_1"],
        "norm_2": norms_a["norm_2"],
        "norm_inf": norms_a["norm_inf"],
        "norm_fro": norms_a["norm_fro"],
        "cond_1": float(norms_a["norm_1"] * norms_inv["norm_1"]),
        "cond_2": float(norms_a["norm_2"] * norms_inv["norm_2"]),
        "cond_inf": float(norms_a["norm_inf"] * norms_inv["norm_inf"]),
        "cond_fro": float(norms_a["norm_fro"] * norms_inv["norm_fro"]),
    }

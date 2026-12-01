"""Chapter 02 — 1D Nonlinear Equations, Root Isolation, and Polynomial Solvers (Ground-Up)."""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from .core import SolverResult, empirical_order_sequence, estimate_extrema_1d, relative_error


def _clean_poly_coeffs(coeffs: Sequence[float | complex]) -> np.ndarray:
    """Validate and trim leading zeros from descending-power polynomial coefficients."""
    raw = np.asarray(coeffs)
    is_cplx = bool(np.iscomplexobj(raw) and np.any(np.abs(raw.imag) > 1e-15))
    arr = np.asarray(raw.real if (np.iscomplexobj(raw) and not is_cplx) else raw, dtype=complex if is_cplx else float).ravel()
    nz = np.flatnonzero(np.abs(arr) > 0.0)
    if nz.size == 0:
        raise ValueError("Polynomial coefficients cannot be all zero.")
    arr = arr[nz[0] :]
    if arr.size < 2:
        raise ValueError("Polynomial must have degree >= 1.")
    return arr


def poly_from_roots(roots: Sequence[float | complex]) -> np.ndarray:
    """Build monic descending polynomial prod_k (x - r_k) from the ground up."""
    roots_list = list(roots)
    if not roots_list:
        raise ValueError("roots must contain at least one root.")
    cur = np.array([1.0 + 0.0j], dtype=complex)
    for r in roots_list:
        nxt = np.zeros(cur.size + 1, dtype=complex)
        nxt[:-1] += cur
        nxt[1:] -= complex(r) * cur
        cur = nxt
    if np.max(np.abs(cur.imag)) < 1e-12:
        return cur.real.astype(float)
    return cur


def vieta_check(coeffs: Sequence[float | complex], roots: Sequence[float | complex]) -> dict[str, Any]:
    """Verify roots from scratch via Horner residuals, Vieta sum/product, and factor expansion."""
    c = _clean_poly_coeffs(coeffs)
    r_arr = np.asarray(list(roots), dtype=complex).ravel()
    n = c.size - 1
    residuals = np.array([abs(horner_eval(c, rk)[0]) for rk in r_arr], dtype=float)
    max_res = float(np.max(residuals)) if residuals.size else 0.0

    sum_roots = complex(np.sum(r_arr))
    vieta_sum = -complex(c[1]) / complex(c[0])
    sum_err = abs(sum_roots - vieta_sum)

    prod_roots = complex(1.0)
    for rk in r_arr:
        prod_roots *= rk
    vieta_prod = ((-1.0) ** n) * complex(c[-1]) / complex(c[0])
    prod_err = abs(prod_roots - vieta_prod)

    reconstructed = complex(c[0]) * poly_from_roots(r_arr)
    coeff_max_err = float(np.max(np.abs(reconstructed - c))) if r_arr.size == n else float("inf")

    return {
        "max_horner_residual": max_res,
        "residuals": residuals,
        "sum_roots": sum_roots,
        "vieta_sum": vieta_sum,
        "sum_err": float(sum_err),
        "prod_roots": prod_roots,
        "vieta_prod": vieta_prod,
        "prod_err": float(prod_err),
        "reconstructed_coeffs": reconstructed.real if not np.iscomplexobj(c) and np.max(np.abs(reconstructed.imag)) < 1e-12 else reconstructed,
        "coeff_max_err": coeff_max_err,
    }


def _step_err(x_new: float, x_old: float, tol_type: str) -> float:
    if tol_type == "rel":
        err, _ = relative_error(x_new, x_old)
        return float(err)
    return abs(float(x_new) - float(x_old))


def _fd_deriv(f: Callable[[Any], Any], x: float, h: float = 1e-6) -> float:
    return float((f(x + h) - f(x - h)) / (2.0 * h))


def _estimate_convexity_sign(f: Callable[[Any], Any], a: float, b: float) -> float:
    mid = 0.5 * (a + b)
    h = max((b - a) * 1e-3, 1e-6)
    return float(f(mid + h) - 2.0 * f(mid) + f(mid - h)) / (h * h)


def _attach_empirical_p(df: pd.DataFrame, step_col: str = "step_diff") -> pd.DataFrame:
    if not df.empty and step_col in df.columns:
        df["empirical_p"] = empirical_order_sequence(df[step_col].to_numpy(dtype=float))
    return df


def horner_eval(
    coeffs: Sequence[float | complex],
    x: float | complex,
) -> tuple[float | complex, float | complex, np.ndarray]:
    """Evaluate P(x), P'(x), and deflated quotient Q(z) where P(z) = (z - x)Q(z) + P(x)."""
    c = _clean_poly_coeffs(coeffs)
    n = c.size - 1
    use_cplx = np.iscomplexobj(c) or isinstance(x, (complex, np.complexfloating))
    dtype = complex if use_cplx else float
    q = np.empty(n, dtype=dtype)
    val: Any = dtype(c[0])
    dval: Any = dtype(0.0)
    q[0] = val
    for i in range(1, n + 1):
        dval = dval * x + val
        val = val * x + dtype(c[i])
        if i < n:
            q[i] = val
    return (complex(val), complex(dval), q) if use_cplx else (float(val), float(dval), q)


def _cauchy_pos_upper(c: np.ndarray) -> float:
    c = np.asarray(c, dtype=float)
    if c[0] < 0.0:
        c = -c
    neg_idx = np.flatnonzero(c[1:] < 0.0) + 1
    if neg_idx.size == 0:
        return 0.0
    k = int(neg_idx[0])
    b_max = float(np.max(np.abs(c[neg_idx])))
    return 1.0 + (b_max / float(c[0])) ** (1.0 / k)


def cauchy_root_bounds(coeffs: Sequence[float]) -> dict[str, float]:
    """Compute Cauchy complex annulus and real positive/negative root bounds (Slide 02)."""
    c = np.asarray(_clean_poly_coeffs(coeffs), dtype=float)
    n = c.size - 1
    a0 = abs(float(c[0]))
    an = abs(float(c[-1]))
    max_tail = float(np.max(np.abs(c[1:])))
    max_head = float(np.max(np.abs(c[:-1])))
    r_max = 1.0 + max_tail / a0
    r_min = an / (an + max_head) if an > 0.0 else 0.0

    pos_upper = _cauchy_pos_upper(c)
    if an > 0.0:
        rev_upper = _cauchy_pos_upper(c[::-1])
        pos_lower = (1.0 / rev_upper) if rev_upper > 0.0 else 0.0
    else:
        pos_lower = 0.0

    signs = np.array([(-1.0) ** (n - i) for i in range(n + 1)], dtype=float)
    c_neg = c * signs
    neg_abs_upper = _cauchy_pos_upper(c_neg)
    neg_lower = -neg_abs_upper
    if abs(c_neg[-1]) > 0.0:
        rev_neg_upper = _cauchy_pos_upper(c_neg[::-1])
        neg_upper = -(1.0 / rev_neg_upper) if rev_neg_upper > 0.0 else 0.0
    else:
        neg_upper = 0.0

    return {
        "R_min": float(r_min),
        "R_max": float(r_max),
        "pos_lower": float(pos_lower),
        "pos_upper": float(pos_upper),
        "neg_lower": float(neg_lower),
        "neg_upper": float(neg_upper),
    }


def scan_brackets(
    f: Callable[[Any], Any],
    a: float,
    b: float,
    n_steps: int = 200,
) -> list[tuple[float, float]]:
    """Scan [a, b] uniformly and return all sign-change subintervals [x_i, x_{i+1}]."""
    if a > b:
        a, b = b, a
    xs = np.linspace(float(a), float(b), max(int(n_steps), 2) + 1)
    try:
        ys = np.asarray(f(xs), dtype=float)
        if ys.shape != xs.shape:
            raise ValueError
    except Exception:
        ys = np.array([float(f(float(xi))) for xi in xs], dtype=float)

    brackets: list[tuple[float, float]] = []
    eps = 1e-15
    for i in range(xs.size - 1):
        y0, y1 = float(ys[i]), float(ys[i + 1])
        if not (math.isfinite(y0) and math.isfinite(y1)):
            continue
        if y0 == 0.0:
            delta = (xs[1] - xs[0]) * 0.25
            brackets.append((max(float(a), float(xs[i]) - delta), min(float(b), float(xs[i]) + delta)))
        elif y1 == 0.0 and i == xs.size - 2:
            delta = (xs[1] - xs[0]) * 0.25
            brackets.append((max(float(a), float(xs[i + 1]) - delta), min(float(b), float(xs[i + 1]) + delta)))
        elif y0 * y1 < 0.0 and abs(y0) > eps and abs(y1) > eps:
            brackets.append((float(xs[i]), float(xs[i + 1])))
    return brackets


def isolate_polynomial_roots(
    coeffs: Sequence[float],
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Isolate all real roots of polynomial P(x) recursively via critical points of P'(x)."""
    c = np.asarray(_clean_poly_coeffs(coeffs), dtype=float)
    n = c.size - 1
    bounds = cauchy_root_bounds(c)
    lo = min(bounds["neg_lower"], -0.5) - 0.25
    hi = max(bounds["pos_upper"], 0.5) + 0.25

    def _p(z: float) -> float:
        return float(horner_eval(c, float(z))[0])

    if n == 1:
        root = float(-c[1] / c[0])
        brackets = [(root - 0.25, root + 0.25)]
        sign_df = pd.DataFrame(
            [
                {"point": lo, "P_val": _p(lo), "sign": "+" if _p(lo) > 0 else "-", "role": "left bound"},
                {"point": root, "P_val": 0.0, "sign": "0", "role": "exact degree-1 root"},
                {"point": hi, "P_val": _p(hi), "sign": "+" if _p(hi) > 0 else "-", "role": "right bound"},
            ]
        )
        return {
            "bounds": bounds,
            "critical_points": [],
            "even_roots": [],
            "brackets": brackets,
            "exact_roots": [root],
            "sign_table": sign_df,
            "derivative_trace": [{"degree": 1, "coeffs": c.tolist(), "roots": [root], "brackets": brackets}],
        }

    if n == 2:
        aa, bb, cc = float(c[0]), float(c[1]), float(c[2])
        disc = bb * bb - 4.0 * aa * cc
        crit = [-bb / (2.0 * aa)]
        brackets: list[tuple[float, float]] = []
        even_roots: list[float] = []
        if abs(disc) <= tol * max(1.0, bb * bb):
            even_roots.append(-bb / (2.0 * aa))
        elif disc > 0.0:
            sdisc = math.sqrt(disc)
            r1 = (-bb - sdisc) / (2.0 * aa)
            r2 = (-bb + sdisc) / (2.0 * aa)
            if r1 > r2:
                r1, r2 = r2, r1
            mid = 0.5 * (r1 + r2)
            brackets = [(r1 - 0.25, mid), (mid, r2 + 0.25)]
        pts = [lo] + crit + [hi]
        sign_rows = []
        for idx, pt in enumerate(pts):
            pv = _p(pt)
            role = "left bound" if idx == 0 else ("right bound" if idx == len(pts) - 1 else "critical point")
            sign_rows.append({"point": pt, "P_val": pv, "sign": "0" if abs(pv) < 1e-12 else ("+" if pv > 0 else "-"), "role": role})
        return {
            "bounds": bounds,
            "critical_points": crit,
            "even_roots": even_roots,
            "brackets": brackets,
            "exact_roots": [],
            "sign_table": pd.DataFrame(sign_rows),
            "derivative_trace": [{"degree": 2, "coeffs": c.tolist(), "critical_points": crit, "brackets": brackets}],
        }

    dcoeffs = np.array([c[i] * (n - i) for i in range(n)], dtype=float)
    deriv_res = isolate_polynomial_roots(dcoeffs, tol=tol)
    crit_points: list[float] = list(deriv_res["even_roots"]) + list(deriv_res["exact_roots"])

    def _dp(z: float) -> float:
        return float(horner_eval(dcoeffs, float(z))[0])

    for ba, bb in deriv_res["brackets"]:
        r_res = bisection(_dp, ba, bb, tol=1e-13, max_iter=150, trace=False)
        crit_points.append(float(r_res.solution))

    crit_points = sorted([cp for cp in crit_points if lo < cp < hi])
    dedup_crit: list[float] = []
    for cp in crit_points:
        if not dedup_crit or abs(cp - dedup_crit[-1]) > 1e-10:
            dedup_crit.append(cp)

    grid = [lo] + dedup_crit + [hi]
    even_roots = []
    root_tol = max(tol, 1e-10)
    is_root_cp = set()
    for idx, pt in enumerate(dedup_crit, start=1):
        if abs(_p(pt)) <= root_tol:
            even_roots.append(pt)
            is_root_cp.add(idx)

    sign_rows = []
    for idx, pt in enumerate(grid):
        pv = _p(pt)
        if idx == 0:
            role = "left bound (lo)"
        elif idx == len(grid) - 1:
            role = "right bound (hi)"
        elif idx in is_root_cp:
            role = "tangent/even root"
        else:
            role = "critical point (P'=0)"
        sgn = "0" if idx in is_root_cp or abs(pv) <= root_tol else ("+" if pv > 0 else "-")
        sign_rows.append({"point": float(pt), "P_val": float(pv), "sign": sgn, "role": role})

    brackets = []
    for idx in range(len(grid) - 1):
        if idx in is_root_cp or (idx + 1) in is_root_cp:
            continue
        va, vb = _p(grid[idx]), _p(grid[idx + 1])
        if va * vb < 0.0:
            brackets.append((float(grid[idx]), float(grid[idx + 1])))

    trace_list = list(deriv_res["derivative_trace"]) + [
        {"degree": n, "coeffs": c.tolist(), "critical_points": dedup_crit, "brackets": brackets}
    ]
    return {
        "bounds": bounds,
        "critical_points": dedup_crit,
        "even_roots": even_roots,
        "brackets": brackets,
        "exact_roots": [],
        "sign_table": pd.DataFrame(sign_rows),
        "derivative_trace": trace_list,
    }


def bisection(
    f: Callable[[Any], Any],
    a: float,
    b: float,
    tol: float = 1e-8,
    tol_type: str = "abs",
    max_iter: int = 200,
    stop_mode: str = "posterior",
    trace: bool = True,
) -> SolverResult:
    """Bisection method (Chia doi) with a priori and a posteriori stopping criteria."""
    a, b = float(a), float(b)
    if a > b:
        a, b = b, a
    a0, b0 = a, b
    fa, fb = float(f(a)), float(f(b))
    fa0, fb0 = fa, fb
    warnings: list[str] = []
    rows: list[dict[str, Any]] = []

    if fa == 0.0:
        return SolverResult(a, True, 0, 0.0, 0.0, pd.DataFrame(), warnings, {"stop_mode": stop_mode, "a0": a0, "b0": b0, "fa0": fa0, "fb0": fb0, "n_prior": 0}, "Bisection")
    if fb == 0.0:
        return SolverResult(b, True, 0, 0.0, 0.0, pd.DataFrame(), warnings, {"stop_mode": stop_mode, "a0": a0, "b0": b0, "fa0": fa0, "fb0": fb0, "n_prior": 0}, "Bisection")
    if fa * fb > 0.0:
        warnings.append("Bisection invalid: f(a) and f(b) have the same sign (no guaranteed bracket).")
        return SolverResult(float("nan"), False, 0, float("inf"), min(abs(fa), abs(fb)), pd.DataFrame(), warnings, {"a0": a0, "b0": b0, "fa0": fa0, "fb0": fb0}, "Bisection")

    n_prior = max(1, int(math.ceil(math.log2((b - a) / tol)))) if tol > 0 else max_iter
    target_iters = min(n_prior, max_iter) if stop_mode == "prior" and tol_type == "abs" else max_iter

    c = 0.5 * (a + b)
    fc = float(f(c))
    converged = False
    err_est = 0.5 * (b - a)

    for k in range(1, target_iters + 1):
        c = 0.5 * (a + b)
        fc = float(f(c))
        half_len = 0.5 * (b - a)
        rel_err = half_len / abs(c) if abs(c) >= 1e-15 else half_len
        err_est = rel_err if tol_type == "rel" else half_len
        sign_flag = "f(a)*f(c)<0" if fa * fc < 0.0 else ("f(c)=0" if fc == 0.0 else "f(c)*f(b)<0")

        if trace:
            rows.append(
                {
                    "iter": k,
                    "a": a,
                    "b": b,
                    "x": c,
                    "fx": fc,
                    "sign_check": sign_flag,
                    "abs_err": half_len,
                    "rel_err": rel_err,
                    "error_est": err_est,
                    "residual": abs(fc),
                }
            )

        if fc == 0.0:
            err_est = 0.0
            converged = True
            break
        if stop_mode == "posterior" and err_est <= tol:
            converged = True
            break
        if stop_mode == "prior" and k == target_iters:
            converged = err_est <= tol * 1.05 or n_prior <= max_iter
            break

        if fa * fc < 0.0:
            b, fb = c, fc
        else:
            a, fa = c, fc

    hist = pd.DataFrame(rows) if trace else None
    meta = {"a0": a0, "b0": b0, "fa0": fa0, "fb0": fb0, "n_prior": n_prior, "stop_mode": stop_mode, "tol_type": tol_type}
    return SolverResult(float(c), converged, len(rows) or k, float(err_est), abs(fc), hist, warnings, meta, "Bisection")


def chord_method(
    f: Callable[[Any], Any],
    a: float,
    b: float,
    d2f: Callable[[Any], Any] | None = None,
    tol: float = 1e-8,
    tol_type: str = "abs",
    max_iter: int = 200,
    error_mode: str = "step",
    m1: float | None = None,
    M1: float | None = None,
    trace: bool = True,
) -> SolverResult:
    """HUST Chord method (Day cung) keeping the Fourier-selected endpoint d fixed."""
    a, b = float(a), float(b)
    if a > b:
        a, b = b, a
    a0, b0 = a, b
    fa, fb = float(f(a)), float(f(b))
    warnings: list[str] = []

    if fa * fb > 0.0:
        warnings.append("Chord method invalid: f(a)*f(b) > 0.")
        return SolverResult(float("nan"), False, 0, float("inf"), min(abs(fa), abs(fb)), pd.DataFrame(), warnings, {}, "Chord")
    if fa == 0.0:
        return SolverResult(a, True, 0, 0.0, 0.0, pd.DataFrame(), warnings, {}, "Chord")
    if fb == 0.0:
        return SolverResult(b, True, 0, 0.0, 0.0, pd.DataFrame(), warnings, {}, "Chord")

    # Select fixed Fourier endpoint d where f(d) * f''(d) > 0
    if d2f is not None:
        d2a, d2b = float(d2f(a)), float(d2f(b))
        if fa * d2a > 0.0:
            d, fd, x = a, fa, b
        elif fb * d2b > 0.0:
            d, fd, x = b, fb, a
        else:
            d2m = float(d2f(0.5 * (a + b)))
            d, fd, x = (a, fa, b) if fa * d2m > 0.0 else (b, fb, a)
    else:
        d2_est = _estimate_convexity_sign(f, a, b)
        d, fd, x = (a, fa, b) if fa * d2_est > 0.0 else (b, fb, a)
    x0_start = x

    if m1 is None or M1 is None:
        m1_est, M1_est, _, _ = estimate_extrema_1d(lambda z: _fd_deriv(f, z), a, b, n_grid=1001, abs_val=True)
        m1 = m1_est if m1 is None else float(m1)
        M1 = M1_est if M1 is None else float(M1)

    if m1 <= 1e-14:
        warnings.append("Estimated min |f'(x)| is near zero; chord error bounds are unreliable.")
        m1 = 1e-14

    factor_step = ((M1 - m1) / m1) if M1 > m1 else 1.0
    fx = float(f(x))
    rows: list[dict[str, Any]] = []
    converged = False
    err_est = float("inf")

    for k in range(1, max_iter + 1):
        denom = fx - fd
        if abs(denom) < 1e-15:
            warnings.append("Near-zero chord denominator f(x_k) - f(d); stopped early.")
            break
        x_new = x - fx * (x - d) / denom
        fx_new = float(f(x_new))
        step_diff = abs(x_new - x)
        err_res_abs = abs(fx_new) / m1
        err_stp_abs = factor_step * step_diff
        rel_val, _ = relative_error(x_new, x)
        raw_step = _step_err(x_new, x, tol_type)

        if error_mode == "residual":
            err_est = abs(fx_new) / (m1 * abs(x_new) if tol_type == "rel" and abs(x_new) >= 1e-15 else m1)
        elif error_mode == "step" and M1 > m1:
            err_est = factor_step * raw_step
        else:
            err_est = raw_step

        if trace:
            rows.append(
                {
                    "iter": k,
                    "x_prev": x,
                    "x": x_new,
                    "fx": fx_new,
                    "step_diff": step_diff,
                    "err_residual": err_res_abs,
                    "err_step_bound": err_stp_abs,
                    "rel_err": rel_val,
                    "error_est": err_est,
                    "residual": abs(fx_new),
                }
            )

        x, fx = x_new, fx_new
        if err_est <= tol or fx == 0.0:
            if fx == 0.0:
                err_est = 0.0
            converged = True
            break

    hist = pd.DataFrame(rows) if trace else None
    meta = {
        "a0": a0,
        "b0": b0,
        "fa0": fa,
        "fb0": fb,
        "fixed_endpoint": d,
        "x0": x0_start,
        "m1": float(m1),
        "M1": float(M1),
        "factor_step": float(factor_step),
        "error_mode": error_mode,
    }
    return SolverResult(float(x), converged, len(rows), float(err_est), abs(fx), hist, warnings, meta, "Chord")


def regula_falsi(
    f: Callable[[Any], Any],
    a: float,
    b: float,
    tol: float = 1e-8,
    tol_type: str = "abs",
    max_iter: int = 200,
    variant: str = "illinois",
    trace: bool = True,
) -> SolverResult:
    """Bracketed Regula Falsi, Illinois, or Ridders solver."""
    a, b = float(a), float(b)
    if a > b:
        a, b = b, a
    fa, fb = float(f(a)), float(f(b))
    warnings: list[str] = []

    if fa * fb > 0.0:
        warnings.append("Regula Falsi invalid: f(a)*f(b) > 0.")
        return SolverResult(float("nan"), False, 0, float("inf"), min(abs(fa), abs(fb)), pd.DataFrame(), warnings, {}, f"RegulaFalsi({variant})")
    if fa == 0.0:
        return SolverResult(a, True, 0, 0.0, 0.0, pd.DataFrame(), warnings, {}, f"RegulaFalsi({variant})")
    if fb == 0.0:
        return SolverResult(b, True, 0, 0.0, 0.0, pd.DataFrame(), warnings, {}, f"RegulaFalsi({variant})")

    fa_w, fb_w = fa, fb
    last_kept = ""
    c_prev = a
    c = b
    fc = fb
    rows: list[dict[str, Any]] = []
    converged = False
    err_est = abs(b - a)

    for k in range(1, max_iter + 1):
        if variant == "ridders":
            mid = 0.5 * (a + b)
            fm = float(f(mid))
            s = math.sqrt(max(0.0, fm * fm - fa * fb))
            if s == 0.0:
                c, fc = mid, fm
                err_est = 0.0
                if trace:
                    rows.append({"iter": k, "a": a, "b": b, "bracket_width": abs(b - a), "x": c, "fx": fc, "step_diff": 0.0, "error_est": 0.0, "residual": abs(fc), "note": "exact midpoint"})
                converged = True
                break
            sign_diff = 1.0 if fa >= fb else -1.0
            c = mid + (mid - a) * (sign_diff * fm / s)
            fc = float(f(c))
            step_diff = abs(c - c_prev) if k > 1 else 0.5 * abs(b - a)
            err_est = _step_err(c, c_prev, tol_type) if k > 1 else 0.5 * abs(b - a)
            if trace:
                rows.append({"iter": k, "a": a, "b": b, "bracket_width": abs(b - a), "x": c, "fx": fc, "step_diff": step_diff, "error_est": err_est, "residual": abs(fc), "note": "Ridders exp-step"})
            if fc == 0.0 or (k > 1 and err_est <= tol):
                if fc == 0.0:
                    err_est = 0.0
                converged = True
                break
            if fm * fc < 0.0:
                a, fa, b, fb = mid, fm, c, fc
            elif fa * fc < 0.0:
                b, fb = c, fc
            else:
                a, fa = c, fc
            c_prev = c
            continue

        denom = fb_w - fa_w
        if abs(denom) < 1e-15:
            c = 0.5 * (a + b)
        else:
            c = (a * fb_w - b * fa_w) / denom
        fc = float(f(c))
        step_diff = abs(c - c_prev) if k > 1 else abs(b - a)
        err_est = _step_err(c, c_prev, tol_type) if k > 1 else abs(b - a)

        note = "standard"
        next_kept = "a" if fa * fc < 0.0 else "b"
        if variant == "illinois" and last_kept == next_kept:
            note = f"Illinois: halved {'fa' if next_kept == 'a' else 'fb'}"

        if trace:
            rows.append({"iter": k, "a": a, "b": b, "bracket_width": abs(b - a), "x": c, "fx": fc, "step_diff": step_diff, "error_est": err_est, "residual": abs(fc), "note": note})
        if fc == 0.0 or (k > 1 and err_est <= tol):
            if fc == 0.0:
                err_est = 0.0
            converged = True
            break

        if fa * fc < 0.0:
            b, fb, fb_w = c, fc, fc
            if variant == "illinois" and last_kept == "a":
                fa_w *= 0.5
            last_kept = "a"
        else:
            a, fa, fa_w = c, fc, fc
            if variant == "illinois" and last_kept == "b":
                fb_w *= 0.5
            last_kept = "b"
        c_prev = c

    hist = _attach_empirical_p(pd.DataFrame(rows)) if trace else None
    return SolverResult(float(c), converged, len(rows), float(err_est), abs(fc), hist, warnings, {"variant": variant}, f"RegulaFalsi({variant})")


def secant(
    f: Callable[[Any], Any],
    x0: float,
    x1: float,
    tol: float = 1e-8,
    tol_type: str = "abs",
    max_iter: int = 200,
    trace: bool = True,
) -> SolverResult:
    """True 2-moving-point Secant method (superlinear p ~ 1.618)."""
    x_prev, x_curr = float(x0), float(x1)
    f_prev, f_curr = float(f(x_prev)), float(f(x_curr))
    warnings: list[str] = []
    rows: list[dict[str, Any]] = []
    converged = False
    err_est = abs(x_curr - x_prev)

    for k in range(1, max_iter + 1):
        denom = f_curr - f_prev
        if abs(denom) < 1e-15:
            warnings.append("Secant denominator f(x_k) - f(x_{k-1}) collapsed to zero.")
            break
        slope = denom / (x_curr - x_prev) if x_curr != x_prev else float("inf")
        x_next = x_curr - f_curr * (x_curr - x_prev) / denom
        f_next = float(f(x_next))
        step_diff = abs(x_next - x_curr)
        rel_val, _ = relative_error(x_next, x_curr)
        err_est = rel_val if tol_type == "rel" else step_diff

        if trace:
            rows.append(
                {
                    "iter": k,
                    "x_prev": x_prev,
                    "x_curr": x_curr,
                    "x": x_next,
                    "fx": f_next,
                    "slope": slope,
                    "step_diff": step_diff,
                    "rel_err": rel_val,
                    "error_est": err_est,
                    "residual": abs(f_next),
                }
            )

        x_prev, f_prev = x_curr, f_curr
        x_curr, f_curr = x_next, f_next
        if err_est <= tol or f_curr == 0.0:
            if f_curr == 0.0:
                err_est = 0.0
            converged = True
            break

    hist = _attach_empirical_p(pd.DataFrame(rows)) if trace else None
    return SolverResult(float(x_curr), converged, len(rows), float(err_est), abs(f_curr), hist, warnings, {"tol_type": tol_type, "x0": float(x0), "x1": float(x1)}, "Secant")


def newton_raphson(
    f: Callable[[Any], Any],
    df: Callable[[Any], Any],
    x0: float,
    d2f: Callable[[Any], Any] | None = None,
    a: float | None = None,
    b: float | None = None,
    tol: float = 1e-8,
    tol_type: str = "abs",
    max_iter: int = 100,
    error_mode: str = "step",
    multiplicity: int = 1,
    safeguard_bracket: tuple[float, float] | None = None,
    trace: bool = True,
) -> SolverResult:
    """Newton-Raphson (Tiep tuyen) with Fourier check, bounds, multiplicity, and hybrid safeguard."""
    x = float(x0)
    fx0 = float(f(x))
    d2fx0 = float(d2f(x)) if d2f is not None else float("nan")
    fourier_prod = fx0 * d2fx0 if d2f is not None else float("nan")
    warnings: list[str] = []
    m1_val: float | None = None
    M2_val: float | None = None

    if a is not None and b is not None:
        aa, bb = min(float(a), float(b)), max(float(a), float(b))
        m1_val, _, _, _ = estimate_extrema_1d(df, aa, bb, n_grid=1001, abs_val=True)
        if d2f is not None:
            _, M2_val, _, _ = estimate_extrema_1d(d2f, aa, bb, n_grid=1001, abs_val=True)
            if fourier_prod <= 0.0:
                warnings.append("Fourier condition f(x0)*f''(x0) > 0 is not satisfied at x0.")

    lo, hi = (None, None)
    flo, fhi = 0.0, 0.0
    if safeguard_bracket is not None:
        lo, hi = min(float(safeguard_bracket[0]), float(safeguard_bracket[1])), max(float(safeguard_bracket[0]), float(safeguard_bracket[1]))
        flo, fhi = float(f(lo)), float(f(hi))
        if flo * fhi > 0.0:
            warnings.append("Safeguard bracket has same sign; falling back to unsafeguarded Newton.")
            lo = hi = None

    fx = fx0
    rows: list[dict[str, Any]] = []
    converged = False
    err_est = float("inf")
    quad_factor = (M2_val / (2.0 * m1_val)) if (m1_val is not None and M2_val is not None and m1_val > 1e-14) else float("nan")

    for k in range(1, max_iter + 1):
        dfx = float(df(x))
        took_bisect = False
        if abs(dfx) < 1e-15:
            if lo is not None and hi is not None:
                x_new = 0.5 * (lo + hi)
                took_bisect = True
            else:
                warnings.append("Zero derivative f'(x_k) ~ 0 encountered.")
                break
        else:
            x_new = x - float(multiplicity) * fx / dfx

        if lo is not None and hi is not None and (x_new <= lo or x_new >= hi or took_bisect):
            x_new = 0.5 * (lo + hi)
            took_bisect = True

        fx_new = float(f(x_new))
        step_diff = abs(x_new - x)
        rel_val, _ = relative_error(x_new, x)
        raw_step = _step_err(x_new, x, tol_type)

        err_res = (abs(fx_new) / m1_val) if (m1_val is not None and m1_val > 1e-14) else float("nan")
        err_quad = (quad_factor * (step_diff ** 2)) if math.isfinite(quad_factor) else float("nan")

        if error_mode == "residual" and m1_val is not None and m1_val > 1e-14:
            err_est = abs(fx_new) / (m1_val * abs(x_new) if tol_type == "rel" and abs(x_new) >= 1e-15 else m1_val)
        elif error_mode == "quadratic" and math.isfinite(err_quad):
            err_est = err_quad / abs(x_new) if (tol_type == "rel" and abs(x_new) >= 1e-15) else err_quad
        else:
            err_est = raw_step

        if lo is not None and hi is not None:
            if flo * fx_new < 0.0:
                hi, fhi = x_new, fx_new
            elif fhi * fx_new < 0.0:
                lo, flo = x_new, fx_new

        if trace:
            rows.append(
                {
                    "iter": k,
                    "x_prev": x,
                    "fx_prev": fx,
                    "dfx": dfx,
                    "x": x_new,
                    "fx": fx_new,
                    "step_diff": step_diff,
                    "err_residual": err_res,
                    "err_quadratic": err_quad,
                    "rel_err": rel_val,
                    "error_est": err_est,
                    "residual": abs(fx_new),
                    "step_type": "Bisect safeguard" if took_bisect else (f"Newton (m={multiplicity})" if multiplicity > 1 else "Newton"),
                }
            )

        x, fx = x_new, fx_new
        if err_est <= tol or fx == 0.0:
            if fx == 0.0:
                err_est = 0.0
            converged = True
            break

    hist = _attach_empirical_p(pd.DataFrame(rows)) if trace else None
    meta = {
        "x0": float(x0),
        "fx0": fx0,
        "d2fx0": d2fx0,
        "fourier_product": fourier_prod,
        "m1": m1_val,
        "M2": M2_val,
        "quad_factor": quad_factor,
        "multiplicity": multiplicity,
        "error_mode": error_mode,
    }
    return SolverResult(float(x), converged, len(rows), float(err_est), abs(fx), hist, warnings, meta, "NewtonRaphson")


def fixed_point(
    phi: Callable[[Any], Any],
    x0: float,
    dphi: Callable[[Any], Any] | None = None,
    a: float | None = None,
    b: float | None = None,
    tol: float = 1e-8,
    tol_type: str = "abs",
    max_iter: int = 200,
    stop_mode: str = "posterior",
    trace: bool = True,
) -> SolverResult:
    """Fixed-point iteration x_{k+1} = phi(x_k) (Lap don) with contraction tracking."""
    x = float(x0)
    warnings: list[str] = []
    q: float | None = None
    x_q_max: float | None = None

    if dphi is not None and a is not None and b is not None:
        _, q_max, _, x_max = estimate_extrema_1d(dphi, float(a), float(b), n_grid=1001, abs_val=True)
        q = float(q_max)
        x_q_max = float(x_max)
        if q >= 1.0:
            warnings.append(f"Contraction violated: max |phi'(x)| = {q:.4f} >= 1; iteration may diverge.")

    target_iters = max_iter
    n_prior: int | None = None
    first_step = abs(float(phi(x)) - x)
    if stop_mode == "prior" and q is not None and 0.0 < q < 1.0 and tol_type == "abs":
        if first_step > 0.0 and first_step > tol * (1.0 - q):
            n_prior = max(1, int(math.ceil(math.log((tol * (1.0 - q)) / first_step) / math.log(q))))
            target_iters = min(n_prior, max_iter)
        else:
            n_prior = 1
            target_iters = 1
    elif q is not None and 0.0 < q < 1.0 and tol_type == "abs" and first_step > 0.0:
        n_prior = max(1, int(math.ceil(math.log((tol * (1.0 - q)) / first_step) / math.log(q)))) if first_step > tol * (1.0 - q) else 1

    rows: list[dict[str, Any]] = []
    converged = False
    err_est = float("inf")
    factor = (q / (1.0 - q)) if (q is not None and 0.0 < q < 1.0) else 1.0

    for k in range(1, target_iters + 1):
        try:
            x_new = float(phi(x))
        except (OverflowError, ValueError) as exc:
            warnings.append(f"Iteration overflow/domain error: {exc}")
            break
        if not math.isfinite(x_new) or abs(x_new) > 1e100:
            warnings.append("Fixed-point iterate diverged beyond 1e100.")
            break

        step_diff = abs(x_new - x)
        rel_val, _ = relative_error(x_new, x)
        raw_step = _step_err(x_new, x, tol_type)
        err_est = factor * raw_step
        err_post_abs = factor * step_diff
        err_prior_abs = ((q ** k) / (1.0 - q) * first_step) if (q is not None and 0.0 < q < 1.0) else float("nan")

        if trace:
            rows.append(
                {
                    "iter": k,
                    "x_prev": x,
                    "x": x_new,
                    "phi_x": x_new,
                    "step_diff": step_diff,
                    "err_prior_bound": err_prior_abs,
                    "err_post_bound": err_post_abs,
                    "rel_err": rel_val,
                    "error_est": err_est,
                    "residual": step_diff,
                }
            )

        x = x_new
        if stop_mode == "posterior" and err_est <= tol:
            converged = True
            break
        if stop_mode == "prior" and k == target_iters:
            converged = True
            break

    hist = _attach_empirical_p(pd.DataFrame(rows)) if trace else None
    final_res = float(rows[-1]["residual"]) if rows else float("inf")
    meta = {
        "x0": float(x0),
        "q": q,
        "x_q_max": x_q_max,
        "factor_post": factor,
        "first_step": first_step,
        "n_prior": n_prior,
        "stop_mode": stop_mode,
    }
    return SolverResult(float(x), converged, len(rows), float(err_est), final_res, hist, warnings, meta, "FixedPoint")


def aitken_delta2(seq: Sequence[float]) -> np.ndarray:
    """Apply Aitken's Delta^2 acceleration to a numeric sequence x_0, x_1, ..."""
    x = np.asarray(seq, dtype=float).ravel()
    if x.size < 3:
        return np.array([], dtype=float)
    out = []
    for n in range(x.size - 2):
        dx = x[n + 1] - x[n]
        d2x = x[n + 2] - 2.0 * x[n + 1] + x[n]
        if abs(d2x) < 1e-15:
            out.append(float(x[n + 2]))
        else:
            out.append(float(x[n] - (dx * dx) / d2x))
    return np.asarray(out, dtype=float)


def steffensen(
    phi: Callable[[Any], Any],
    x0: float,
    tol: float = 1e-10,
    tol_type: str = "abs",
    max_iter: int = 100,
    trace: bool = True,
) -> SolverResult:
    """Steffensen's quadratically convergent derivative-free fixed-point accelerator."""
    x = float(x0)
    warnings: list[str] = []
    rows: list[dict[str, Any]] = []
    converged = False
    err_est = float("inf")
    res = abs(float(phi(x)) - x)

    for k in range(1, max_iter + 1):
        y1 = float(phi(x))
        y2 = float(phi(y1))
        delta1 = y1 - x
        delta2 = y2 - 2.0 * y1 + x
        if abs(delta2) < 1e-15:
            x_new = y2
            warnings.append("Aitken denominator near zero; took raw fixed-point iterate.")
        else:
            x_new = x - (delta1 * delta1) / delta2

        if not math.isfinite(x_new) or abs(x_new) > 1e100:
            warnings.append("Steffensen iterate diverged.")
            break

        step_diff = abs(x_new - x)
        err_est = _step_err(x_new, x, tol_type)
        res = abs(float(phi(x_new)) - x_new)
        if trace:
            rows.append(
                {
                    "iter": k,
                    "x_prev": x,
                    "p1": y1,
                    "p2": y2,
                    "delta1": delta1,
                    "delta2": delta2,
                    "x": x_new,
                    "step_diff": step_diff,
                    "error_est": err_est,
                    "residual": res,
                }
            )

        x = x_new
        if err_est <= tol or res == 0.0:
            converged = True
            break

    hist = _attach_empirical_p(pd.DataFrame(rows)) if trace else None
    return SolverResult(float(x), converged, len(rows), float(err_est), float(res), hist, warnings, {"tol_type": tol_type, "x0": float(x0)}, "Steffensen")


def muller(
    f: Callable[[Any], Any],
    x0: float | complex,
    x1: float | complex,
    x2: float | complex,
    tol: float = 1e-10,
    max_iter: int = 100,
    trace: bool = True,
) -> SolverResult:
    """Muller's quadratic-interpolation method supporting both real and complex roots."""
    p0, p1, p2 = complex(x0), complex(x1), complex(x2)
    f0, f1, f2 = complex(f(p0)), complex(f(p1)), complex(f(p2))
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    converged = False
    err_est = float("inf")

    for k in range(1, max_iter + 1):
        h1 = p1 - p0
        h2 = p2 - p1
        if abs(h1) < 1e-15 or abs(h2) < 1e-15 or abs(h1 + h2) < 1e-15:
            warnings.append("Muller points became nearly collinear/coincident.")
            break
        d1 = (f1 - f0) / h1
        d2 = (f2 - f1) / h2
        a = (d2 - d1) / (h2 + h1)
        b = a * h2 + d2
        c = f2
        disc = np.sqrt(b * b - 4.0 * a * c)
        den_plus = b + disc
        den_minus = b - disc
        denom = den_plus if abs(den_plus) >= abs(den_minus) else den_minus
        if abs(denom) < 1e-15:
            warnings.append("Muller denominator collapsed to zero.")
            break
        dx = -2.0 * c / denom
        p_new = p2 + dx
        f_new = complex(f(p_new))
        err_est = abs(dx)

        if trace:
            rows.append(
                {
                    "iter": k,
                    "a_quad": a,
                    "b_quad": b,
                    "c_quad": c,
                    "dx": dx,
                    "x": p_new,
                    "fx": f_new,
                    "step_diff": err_est,
                    "error_est": err_est,
                    "residual": abs(f_new),
                }
            )

        p0, p1, p2 = p1, p2, p_new
        f0, f1, f2 = f1, f2, f_new
        if err_est <= tol or abs(f_new) <= tol * 1e-2:
            converged = True
            break

    sol: Any = float(p2.real) if abs(p2.imag) < 1e-12 else p2
    hist = _attach_empirical_p(pd.DataFrame(rows)) if trace else None
    return SolverResult(sol, converged, len(rows), float(err_est), float(abs(f2)), hist, warnings, {}, "Muller")


def _polish_root_newton(coeffs: np.ndarray, z: complex, tol: float = 1e-13, max_iter: int = 30) -> complex:
    zc = complex(z)
    for _ in range(max_iter):
        val, dval, _ = horner_eval(coeffs, zc)
        if abs(val) < 1e-14 or abs(dval) < 1e-15:
            break
        step = val / dval
        zc -= step
        if abs(step) <= tol:
            break
    return complex(float(zc.real), 0.0) if abs(zc.imag) < 1e-11 else zc


def muller_polynomial_all_roots(
    coeffs: Sequence[float | complex],
    tol: float = 1e-10,
    max_iter: int = 120,
) -> SolverResult:
    """Find all polynomial roots via Muller + Horner deflation + Newton polishing."""
    orig = _clean_poly_coeffs(coeffs)
    cur = orig.copy()
    roots: list[complex] = []
    stages: list[dict[str, Any]] = []
    total_iters = 0
    warnings: list[str] = []
    stage_idx = 0

    while cur.size - 1 > 2:
        stage_idx += 1
        p = cur.copy()
        deg = p.size - 1
        res = muller(lambda z, pp=p: horner_eval(pp, z)[0], -0.8, 0.0, 0.9, tol=tol, max_iter=max_iter, trace=False)
        if not res.converged:
            res = muller(lambda z, pp=p: horner_eval(pp, z)[0], -0.3 + 0.4j, 0.1 + 0.1j, 0.7 - 0.3j, tol=tol, max_iter=max_iter, trace=False)
        total_iters += res.iterations
        r_raw = complex(res.solution)
        r_pol = _polish_root_newton(orig, r_raw)
        roots.append(r_pol)
        _, _, cur = horner_eval(cur, r_pol)
        if not res.converged:
            warnings.append(f"Muller stage did not fully converge before deflation at degree {deg}.")
        stages.append(
            {
                "stage": stage_idx,
                "degree": deg,
                "iters": res.iterations,
                "raw_root": r_raw,
                "raw_residual": float(abs(horner_eval(orig, r_raw)[0])),
                "polished_root": r_pol,
                "polished_residual": float(abs(horner_eval(orig, r_pol)[0])),
                "deflated_quotient": np.round(cur.real if np.max(np.abs(cur.imag)) < 1e-11 else cur, 6).tolist(),
            }
        )

    if cur.size - 1 == 2:
        stage_idx += 1
        aa, bb, cc = complex(cur[0]), complex(cur[1]), complex(cur[2])
        disc = np.sqrt(bb * bb - 4.0 * aa * cc)
        for cand in ((-bb + disc) / (2.0 * aa), (-bb - disc) / (2.0 * aa)):
            r_pol = _polish_root_newton(orig, cand)
            roots.append(r_pol)
            stages.append(
                {
                    "stage": stage_idx,
                    "degree": 2,
                    "iters": 0,
                    "raw_root": cand,
                    "raw_residual": float(abs(horner_eval(orig, cand)[0])),
                    "polished_root": r_pol,
                    "polished_residual": float(abs(horner_eval(orig, r_pol)[0])),
                    "deflated_quotient": [1.0],
                }
            )
    elif cur.size - 1 == 1:
        stage_idx += 1
        cand = -complex(cur[1]) / complex(cur[0])
        r_pol = _polish_root_newton(orig, cand)
        roots.append(r_pol)
        stages.append(
            {
                "stage": stage_idx,
                "degree": 1,
                "iters": 0,
                "raw_root": cand,
                "raw_residual": float(abs(horner_eval(orig, cand)[0])),
                "polished_root": r_pol,
                "polished_residual": float(abs(horner_eval(orig, r_pol)[0])),
                "deflated_quotient": [1.0],
            }
        )

    roots.sort(key=lambda z: (round(z.real, 8), round(z.imag, 8)))
    vieta = vieta_check(orig, roots)
    max_res = float(vieta["max_horner_residual"])
    hist_df = pd.DataFrame(stages)
    return SolverResult(
        np.asarray(roots, dtype=complex),
        True,
        total_iters,
        max_res,
        max_res,
        hist_df,
        warnings,
        {"degree": orig.size - 1, "stages": stages, "vieta": vieta},
        "MullerAllRoots",
    )


def laguerre(
    coeffs: Sequence[float | complex],
    x0: float | complex = 0.0 + 0j,
    tol: float = 1e-12,
    max_iter: int = 100,
    trace: bool = True,
) -> SolverResult:
    """Laguerre's cubically convergent polynomial root finder."""
    c = _clean_poly_coeffs(coeffs)
    n = c.size - 1
    z = complex(x0)
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    converged = False
    err_est = float("inf")
    val = complex(horner_eval(c, z)[0])

    for k in range(1, max_iter + 1):
        val, dval, q = horner_eval(c, z)
        if abs(val) < tol * 1e-2:
            err_est = 0.0
            if trace:
                rows.append({"iter": k, "x": z, "fx": val, "G": 0.0j, "H": 0.0j, "dz": 0.0j, "step_diff": 0.0, "error_est": 0.0, "residual": abs(val)})
            converged = True
            break
        _, ddval_half, _ = horner_eval(q, z) if q.size >= 2 else (0.0, 0.0, np.array([]))
        d2val = 2.0 * ddval_half
        G = dval / val
        H = G * G - d2val / val
        rad = np.sqrt(max(0, n - 1) * (n * H - G * G))
        den1 = G + rad
        den2 = G - rad
        denom = den1 if abs(den1) >= abs(den2) else den2
        if abs(denom) < 1e-15:
            dz = complex(0.37, 0.53)
            warnings.append("Zero Laguerre denominator; applied perturbation.")
        else:
            dz = n / denom
        z_new = z - dz
        err_est = abs(dz)
        val_new = complex(horner_eval(c, z_new)[0])
        if trace:
            rows.append(
                {
                    "iter": k,
                    "x": z_new,
                    "fx": val_new,
                    "G": G,
                    "H": H,
                    "dz": dz,
                    "step_diff": err_est,
                    "error_est": err_est,
                    "residual": abs(val_new),
                }
            )
        z, val = z_new, val_new
        if err_est <= tol or abs(val) <= tol * 1e-2:
            converged = True
            break

    sol: Any = float(z.real) if abs(z.imag) < 1e-12 else z
    hist = _attach_empirical_p(pd.DataFrame(rows)) if trace else None
    return SolverResult(sol, converged, len(rows), float(err_est), float(abs(val)), hist, warnings, {"degree": n}, "Laguerre")


def laguerre_all_roots(
    coeffs: Sequence[float | complex],
    tol: float = 1e-12,
    max_iter: int = 100,
) -> SolverResult:
    """Find all real & complex roots of P(x) via Laguerre + Horner deflation + polishing."""
    orig = _clean_poly_coeffs(coeffs)
    cur = orig.copy()
    roots: list[complex] = []
    stages: list[dict[str, Any]] = []
    total_iters = 0
    warnings: list[str] = []
    stage_idx = 0

    while cur.size - 1 > 2:
        stage_idx += 1
        deg = cur.size - 1
        res = laguerre(cur, x0=0.0 + 0j, tol=tol, max_iter=max_iter, trace=False)
        total_iters += res.iterations
        r_raw = complex(res.solution)
        r_pol = _polish_root_newton(orig, r_raw)
        roots.append(r_pol)
        _, _, cur = horner_eval(cur, r_pol)
        stages.append(
            {
                "stage": stage_idx,
                "degree": deg,
                "iters": res.iterations,
                "raw_root": r_raw,
                "raw_residual": float(abs(horner_eval(orig, r_raw)[0])),
                "polished_root": r_pol,
                "polished_residual": float(abs(horner_eval(orig, r_pol)[0])),
                "deflated_quotient": np.round(cur.real if np.max(np.abs(cur.imag)) < 1e-11 else cur, 6).tolist(),
            }
        )

    if cur.size - 1 == 2:
        stage_idx += 1
        aa, bb, cc = complex(cur[0]), complex(cur[1]), complex(cur[2])
        disc = np.sqrt(bb * bb - 4.0 * aa * cc)
        for cand in ((-bb + disc) / (2.0 * aa), (-bb - disc) / (2.0 * aa)):
            r_pol = _polish_root_newton(orig, cand)
            roots.append(r_pol)
            stages.append(
                {
                    "stage": stage_idx,
                    "degree": 2,
                    "iters": 0,
                    "raw_root": cand,
                    "raw_residual": float(abs(horner_eval(orig, cand)[0])),
                    "polished_root": r_pol,
                    "polished_residual": float(abs(horner_eval(orig, r_pol)[0])),
                    "deflated_quotient": [1.0],
                }
            )
    elif cur.size - 1 == 1:
        stage_idx += 1
        cand = -complex(cur[1]) / complex(cur[0])
        r_pol = _polish_root_newton(orig, cand)
        roots.append(r_pol)
        stages.append(
            {
                "stage": stage_idx,
                "degree": 1,
                "iters": 0,
                "raw_root": cand,
                "raw_residual": float(abs(horner_eval(orig, cand)[0])),
                "polished_root": r_pol,
                "polished_residual": float(abs(horner_eval(orig, r_pol)[0])),
                "deflated_quotient": [1.0],
            }
        )

    roots.sort(key=lambda z: (round(z.real, 8), round(z.imag, 8)))
    vieta = vieta_check(orig, roots)
    max_res = float(vieta["max_horner_residual"])
    hist_df = pd.DataFrame(stages)
    return SolverResult(
        np.asarray(roots, dtype=complex),
        True,
        total_iters,
        max_res,
        max_res,
        hist_df,
        warnings,
        {"degree": orig.size - 1, "stages": stages, "vieta": vieta},
        "LaguerreAllRoots",
    )


def lobachevsky_graeffe(
    coeffs: Sequence[float],
    max_squarings: int = 10,
    tol: float = 1e-8,
    trace: bool = True,
) -> SolverResult:
    """Normalized Lobachevsky / Dandelin-Graeffe root-squaring built completely from scratch."""
    orig = np.asarray(_clean_poly_coeffs(coeffs), dtype=float)
    n = orig.size - 1
    b = orig.copy()
    b /= np.max(np.abs(b))
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    prev_mod: np.ndarray | None = None
    converged = False
    err_est = float("inf")
    moduli = np.zeros(n, dtype=float)

    for s in range(1, max_squarings + 1):
        # Textbook Graeffe explicit double-sum formula:
        # b_next[k] = (-1)^k * (b[k]^2 + 2 * sum_{j=1}^{min(k, n-k)} (-1)^j * b[k-j] * b[k+j])
        b_next = np.zeros(n + 1, dtype=float)
        for k in range(n + 1):
            cross = 0.0
            j_max = min(k, n - k)
            for j in range(1, j_max + 1):
                cross += ((-1.0) ** j) * b[k - j] * b[k + j]
            b_next[k] = ((-1.0) ** k) * (b[k] * b[k] + 2.0 * cross)

        scale = float(np.max(np.abs(b_next)))
        if scale == 0.0:
            warnings.append("Graeffe coefficients vanished; stopped early.")
            break
        b = b_next / scale
        power = 2.0 ** s
        moduli = np.array(
            [abs(b[k] / b[k - 1]) ** (1.0 / power) if abs(b[k - 1]) > 1e-300 else 0.0 for k in range(1, n + 1)],
            dtype=float,
        )
        if prev_mod is not None:
            err_est = float(np.max(np.abs(moduli - prev_mod)))
        prev_mod = moduli.copy()
        if trace:
            rows.append(
                {
                    "iter": s,
                    "power": int(power),
                    "error_est": err_est,
                    "b_coeffs": np.round(b, 6).tolist(),
                    "moduli": moduli.tolist(),
                }
            )
        if s >= 3 and err_est <= tol:
            converged = True
            break

    if n >= 2 and np.any(np.diff(np.sort(moduli)) < 1e-3 * np.maximum(1.0, np.sort(moduli)[1:])):
        warnings.append("Equal/near-equal root moduli detected (possible complex conjugate or multiple roots); raw ratio magnitudes lose sign reliability.")

    signed_roots = []
    residuals = []
    sign_rows = []
    for idx, r in enumerate(moduli, start=1):
        vp = abs(horner_eval(orig, r)[0])
        vm = abs(horner_eval(orig, -r)[0])
        if vp <= vm:
            chosen = float(r)
            sign_label = "+"
            rv = vp
        else:
            chosen = float(-r)
            sign_label = "-"
            rv = vm
        signed_roots.append(chosen)
        residuals.append(rv)
        sign_rows.append(
            {
                "idx": idx,
                "modulus": float(r),
                "P_plus": float(vp),
                "P_minus": float(vm),
                "chosen_sign": sign_label,
                "signed_root": chosen,
                "residual": float(rv),
            }
        )

    hist = pd.DataFrame(rows) if trace else None
    max_res = float(max(residuals)) if residuals else 0.0
    return SolverResult(
        np.asarray(signed_roots, dtype=float),
        converged,
        len(rows),
        float(err_est),
        max_res,
        hist,
        warnings,
        {"moduli": moduli, "sign_table": pd.DataFrame(sign_rows)},
        "LobachevskyGraeffe",
    )


def _bairstow_double_horner(a: np.ndarray, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """Divide descending polynomial a by x^2 + u*x + v twice for remainder and partials."""
    n = a.size - 1
    b = np.zeros(n + 1, dtype=float)
    b[0] = a[0]
    b[1] = a[1] - u * b[0]
    for k in range(2, n + 1):
        b[k] = a[k] - u * b[k - 1] - v * b[k - 2]

    c = np.zeros(n, dtype=float)
    c[0] = b[0]
    if n >= 2:
        c[1] = b[1] - u * c[0]
    for k in range(2, n):
        c[k] = b[k] - u * c[k - 1] - v * c[k - 2]
    return b, c


def bairstow(
    coeffs: Sequence[float],
    u0: float = 0.5,
    v0: float = 0.5,
    tol: float = 1e-10,
    max_iter: int = 200,
    trace: bool = True,
) -> SolverResult:
    """Bairstow's real quadratic-factor extractor for x^2 + u*x + v (Gautschi Sec. 4.8)."""
    a = np.asarray(_clean_poly_coeffs(coeffs), dtype=float)
    a = a / a[0]
    n = a.size - 1
    if n < 2:
        raise ValueError("Bairstow requires polynomial degree >= 2.")
    if n == 2:
        u, v = float(a[1]), float(a[2])
        disc = u * u - 4.0 * v
        r1 = (-u + np.sqrt(complex(disc))) / 2.0
        r2 = (-u - np.sqrt(complex(disc))) / 2.0
        return SolverResult(np.array([r1, r2]), True, 0, 0.0, 0.0, pd.DataFrame(), [], {"u": u, "v": v, "quotient": np.array([1.0])}, "Bairstow")

    u, v = float(u0), float(v0)
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    converged = False
    err_est = float("inf")
    rem_norm = float("inf")
    b = np.zeros(n + 1)

    for k in range(1, max_iter + 1):
        b, c = _bairstow_double_horner(a, u, v)
        b_n1, b_n = float(b[n - 1]), float(b[n])
        rem_norm = math.hypot(b_n1, b_n)
        c_n2 = float(c[n - 2])
        c_n1 = float(c[n - 1])
        c_n3 = float(c[n - 3]) if n >= 3 else 0.0
        det = c_n2 * c_n2 - c_n1 * c_n3

        if abs(det) < 1e-14:
            u += 0.37
            v += 0.53
            warnings.append(f"Near-singular 2x2 Bairstow Jacobian at iter {k}; perturbed (u, v).")
            continue

        du = (b_n1 * c_n2 - b_n * c_n3) / det
        dv = (c_n2 * b_n - c_n1 * b_n1) / det
        u += du
        v += dv
        err_est = math.hypot(du, dv)

        if trace:
            rows.append(
                {
                    "iter": k,
                    "u": u,
                    "v": v,
                    "b_n1": b_n1,
                    "b_n": b_n,
                    "c_n2": c_n2,
                    "c_n1": c_n1,
                    "det_J": det,
                    "du": du,
                    "dv": dv,
                    "step_diff": err_est,
                    "error_est": err_est,
                    "residual": rem_norm,
                }
            )

        if err_est <= tol and rem_norm <= max(tol * 10.0, 1e-12):
            converged = True
            b, _ = _bairstow_double_horner(a, u, v)
            rem_norm = math.hypot(float(b[n - 1]), float(b[n]))
            break

    disc = u * u - 4.0 * v
    sdisc = np.sqrt(complex(disc))
    pair = np.array([(-u + sdisc) / 2.0, (-u - sdisc) / 2.0], dtype=complex)
    hist = _attach_empirical_p(pd.DataFrame(rows)) if trace else None
    meta = {"u": float(u), "v": float(v), "quotient": b[: n - 1].copy()}
    return SolverResult(pair, converged, len(rows), float(err_est), float(rem_norm), hist, warnings, meta, "Bairstow")


def bairstow_all_roots(
    coeffs: Sequence[float],
    tol: float = 1e-10,
    max_iter: int = 200,
) -> SolverResult:
    """Extract all real & complex conjugate polynomial roots purely via real Bairstow steps."""
    orig = np.asarray(_clean_poly_coeffs(coeffs), dtype=float)
    cur = orig / orig[0]
    roots: list[complex] = []
    factors: list[tuple[float, float]] = []
    stages: list[dict[str, Any]] = []
    warnings: list[str] = []
    total_iters = 0
    stage_idx = 0

    while cur.size - 1 >= 3:
        stage_idx += 1
        n = cur.size - 1
        u_init = float(cur[1] / cur[0]) if abs(cur[0]) > 0 else 0.5
        v_init = float(cur[2] / cur[0]) if n >= 2 and abs(cur[0]) > 0 else 0.5
        if abs(u_init) < 1e-6 and abs(v_init) < 1e-6:
            u_init, v_init = 0.5, 0.5
        res = bairstow(cur, u0=u_init, v0=v_init, tol=tol, max_iter=max_iter, trace=False)
        if not res.converged:
            res = bairstow(cur, u0=0.73, v0=-1.17, tol=tol, max_iter=max_iter, trace=False)
        total_iters += res.iterations
        warnings.extend(res.warnings)
        u_f, v_f = res.meta["u"], res.meta["v"]
        factors.append((u_f, v_f))
        raw_pair = [complex(r) for r in res.solution]
        pol_pair = [_polish_root_newton(orig, r) for r in raw_pair]
        roots.extend(pol_pair)
        cur = res.meta["quotient"]
        stages.append(
            {
                "stage": stage_idx,
                "degree": n,
                "u": u_f,
                "v": v_f,
                "discriminant": u_f * u_f - 4.0 * v_f,
                "iters": res.iterations,
                "raw_residual_max": max(abs(horner_eval(orig, r)[0]) for r in raw_pair),
                "polished_residual_max": max(abs(horner_eval(orig, r)[0]) for r in pol_pair),
                "quotient_coeffs": np.round(cur, 6).tolist(),
            }
        )

    if cur.size - 1 == 2:
        stage_idx += 1
        u, v = float(cur[1] / cur[0]), float(cur[2] / cur[0])
        factors.append((u, v))
        sdisc = np.sqrt(complex(u * u - 4.0 * v))
        raw_pair = [(-u + sdisc) / 2.0, (-u - sdisc) / 2.0]
        pol_pair = [_polish_root_newton(orig, r) for r in raw_pair]
        roots.extend(pol_pair)
        stages.append(
            {
                "stage": stage_idx,
                "degree": 2,
                "u": u,
                "v": v,
                "discriminant": u * u - 4.0 * v,
                "iters": 0,
                "raw_residual_max": max(abs(horner_eval(orig, r)[0]) for r in raw_pair),
                "polished_residual_max": max(abs(horner_eval(orig, r)[0]) for r in pol_pair),
                "quotient_coeffs": [1.0],
            }
        )
    elif cur.size - 1 == 1:
        stage_idx += 1
        cand = complex(-cur[1] / cur[0])
        pol = _polish_root_newton(orig, cand)
        roots.append(pol)
        stages.append(
            {
                "stage": stage_idx,
                "degree": 1,
                "u": float(cur[1] / cur[0]),
                "v": 0.0,
                "discriminant": 0.0,
                "iters": 0,
                "raw_residual_max": abs(horner_eval(orig, cand)[0]),
                "polished_residual_max": abs(horner_eval(orig, pol)[0]),
                "quotient_coeffs": [1.0],
            }
        )

    roots.sort(key=lambda z: (round(z.real, 8), round(z.imag, 8)))
    vieta = vieta_check(orig, roots)
    max_res = float(vieta["max_horner_residual"])
    hist_df = pd.DataFrame(stages)
    return SolverResult(
        np.asarray(roots, dtype=complex),
        True,
        total_iters,
        max_res,
        max_res,
        hist_df,
        warnings,
        {"quadratic_factors": factors, "degree": orig.size - 1, "stages": stages, "vieta": vieta},
        "BairstowAllRoots",
    )

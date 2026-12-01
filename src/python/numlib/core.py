"""Core data structures, norms, stopping rules, and 1D extrema helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd


@dataclass
class SolverResult:
    """Standardized return container mirrored by GNU Octave's make_result.m."""

    solution: Any
    converged: bool
    iterations: int
    error_est: float | None = None
    residual: float | None = None
    history: pd.DataFrame | None = None
    warnings: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    method: str = ""

    def _format_solution(self, precision: int) -> str:
        val = self.solution
        if val is None:
            return "None"
        if isinstance(val, (int, float, complex, np.number)):
            if isinstance(val, (complex, np.complexfloating)):
                return f"{val:.{precision}g}"
            return f"{float(val):.{precision}g}"
        arr = np.asarray(val)
        if arr.ndim == 0:
            return f"{float(arr):.{precision}g}"
        if arr.size <= 8:
            return np.array2string(arr, precision=precision, suppress_small=False)
        return f"array(shape={arr.shape}, dtype={arr.dtype})"

    def summary(self, precision: int = 8) -> str:
        """Return a concise, human-readable summary of solver execution."""
        lines = [
            f"=== {self.method or 'SolverResult'} ===",
            f"Status     : {'CONVERGED' if self.converged else 'NOT CONVERGED'}",
            f"Iterations : {self.iterations}",
            f"Solution   : {self._format_solution(precision)}",
        ]
        if self.error_est is not None:
            lines.append(f"Error Est. : {self.error_est:.{precision}e}")
        if self.residual is not None:
            lines.append(f"Residual   : {self.residual:.{precision}e}")
        if self.warnings:
            lines.append("Warnings   :")
            for w in self.warnings:
                lines.append(f"  - {w}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize core fields to a plain dictionary."""
        return {
            "method": self.method,
            "solution": self.solution,
            "converged": self.converged,
            "iterations": self.iterations,
            "error_est": self.error_est,
            "residual": self.residual,
            "warnings": list(self.warnings),
            "meta": dict(self.meta),
        }


def vector_norm(v: Any, ord: int | float = np.inf) -> float:
    """Compute vector norm supporting ord in {1, 2, np.inf}."""
    arr = np.asarray(v, dtype=float).ravel()
    if arr.size == 0:
        return 0.0
    return float(np.linalg.norm(arr, ord=ord))


def matrix_norm(A: Any, ord: int | float | str = np.inf) -> float:
    """Compute matrix norm supporting ord in {1, 2, np.inf, 'fro'}."""
    arr = np.asarray(A, dtype=float)
    if arr.ndim == 1:
        return vector_norm(arr, ord=np.inf if ord == "fro" else ord)
    return float(np.linalg.norm(arr, ord=ord))


def relative_error(
    x_new: Any,
    x_old: Any,
    ord: int | float = np.inf,
    zero_guard: float = 1e-15,
) -> tuple[float, bool]:
    """Compute safeguarded relative step difference ||x_new - x_old|| / ||x_new||.

    Falls back to absolute difference when ||x_new|| < zero_guard to prevent
    division-by-zero or blowup near 0.
    """
    diff = np.asarray(x_new, dtype=float) - np.asarray(x_old, dtype=float)
    num = float(np.linalg.norm(diff.ravel(), ord=ord)) if diff.ndim > 0 else abs(float(diff))
    arr_new = np.asarray(x_new, dtype=float)
    den = float(np.linalg.norm(arr_new.ravel(), ord=ord)) if arr_new.ndim > 0 else abs(float(arr_new))
    if den < zero_guard:
        return num, True
    return num / den, False


def check_stopping(
    err_est: float | None,
    residual: float | None,
    tol: float,
    tol_f: float = 0.0,
) -> bool:
    """Evaluate composite stopping rule combining error estimate and residual."""
    if err_est is not None and err_est <= tol:
        return True
    if tol_f > 0.0 and residual is not None and abs(residual) <= tol_f:
        return True
    return False


def _golden_section_min(
    eval_fn: Callable[[float], float],
    left: float,
    right: float,
    tol: float = 1e-11,
    max_iter: int = 80,
) -> tuple[float, float]:
    """Ground-up 1D Golden-Section minimization on [left, right] (zero SciPy)."""
    a, b = float(left), float(right)
    if a > b:
        a, b = b, a
    if b - a <= tol:
        mid = 0.5 * (a + b)
        return mid, eval_fn(mid)

    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0  # ~0.6180339887498949
    x1 = b - inv_phi * (b - a)
    x2 = a + inv_phi * (b - a)
    f1 = eval_fn(x1)
    f2 = eval_fn(x2)

    for _ in range(max_iter):
        if (b - a) <= tol:
            break
        if f1 <= f2:
            b = x2
            x2 = x1
            f2 = f1
            x1 = b - inv_phi * (b - a)
            f1 = eval_fn(x1)
        else:
            a = x1
            x1 = x2
            f1 = f2
            x2 = a + inv_phi * (b - a)
            f2 = eval_fn(x2)

    if f1 <= f2:
        return x1, f1
    return x2, f2


def estimate_extrema_1d(
    func: Callable[[Any], Any],
    a: float,
    b: float,
    n_grid: int = 2001,
    abs_val: bool = True,
) -> tuple[float, float, float, float]:
    """Estimate global min and max of func (or |func|) on [a, b] from the ground up.

    Scans a dense uniform grid and refines candidate local interior extrema brackets
    using pure Golden-Section Search so interior peaks/troughs are never missed.
    Returns (min_val, max_val, x_min, x_max).
    """
    a, b = float(a), float(b)
    if a > b:
        a, b = b, a
    if a == b:
        val = float(func(a))
        out = abs(val) if abs_val else val
        return out, out, a, a

    grid = np.linspace(a, b, max(int(n_grid), 11))
    try:
        raw = np.asarray(func(grid), dtype=float)
        if raw.shape != grid.shape:
            raise ValueError
    except Exception:
        raw = np.array([float(func(float(xi))) for xi in grid], dtype=float)

    vals = np.abs(raw) if abs_val else raw

    def _eval(x: float) -> float:
        y = float(func(x))
        return abs(y) if abs_val else y

    idx_min = int(np.argmin(vals))
    idx_max = int(np.argmax(vals))
    min_val, x_min = float(vals[idx_min]), float(grid[idx_min])
    max_val, x_max = float(vals[idx_max]), float(grid[idx_max])

    # Gather local min brackets + global min neighbor bracket (up to top 5 candidates)
    local_min_indices = [
        i for i in range(1, len(grid) - 1) if vals[i] <= vals[i - 1] and vals[i] <= vals[i + 1]
    ]
    local_min_indices.sort(key=lambda i: vals[i])
    min_candidates = local_min_indices[:5]
    if 0 < idx_min < len(grid) - 1 and idx_min not in min_candidates:
        min_candidates.insert(0, idx_min)

    for idx in min_candidates:
        cx, cy = _golden_section_min(_eval, float(grid[idx - 1]), float(grid[idx + 1]))
        if cy < min_val:
            min_val, x_min = cy, cx

    # Gather local max brackets + global max neighbor bracket (up to top 5 candidates)
    local_max_indices = [
        i for i in range(1, len(grid) - 1) if vals[i] >= vals[i - 1] and vals[i] >= vals[i + 1]
    ]
    local_max_indices.sort(key=lambda i: vals[i], reverse=True)
    max_candidates = local_max_indices[:5]
    if 0 < idx_max < len(grid) - 1 and idx_max not in max_candidates:
        max_candidates.insert(0, idx_max)

    for idx in max_candidates:
        cx, neg_cy = _golden_section_min(lambda t: -_eval(t), float(grid[idx - 1]), float(grid[idx + 1]))
        cy = -neg_cy
        if cy > max_val:
            max_val, x_max = cy, cx

    return min_val, max_val, x_min, x_max


def empirical_order_sequence(errors: Sequence[float]) -> np.ndarray:
    """Compute per-iteration empirical convergence order p_k = ln(e_{k+1}/e_k) / ln(e_k/e_{k-1})."""
    e = np.asarray(errors, dtype=float).ravel()
    p = np.full(e.size, np.nan, dtype=float)
    for k in range(2, e.size):
        e0, e1, e2 = abs(float(e[k - 2])), abs(float(e[k - 1])), abs(float(e[k]))
        if min(e0, e1, e2) <= 1e-15:
            continue
        r1 = e1 / e0
        r2 = e2 / e1
        if r1 <= 0.0 or r2 <= 0.0 or abs(math.log(r1)) < 1e-12:
            continue
        p[k] = math.log(r2) / math.log(r1)
    return p

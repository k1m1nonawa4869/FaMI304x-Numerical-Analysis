"""Core data structures, norms, stopping rules, and 1D extrema helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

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


def estimate_extrema_1d(
    func: Callable[[Any], Any],
    a: float,
    b: float,
    n_grid: int = 2001,
    abs_val: bool = True,
) -> tuple[float, float, float, float]:
    """Estimate global min and max of func (or |func|) on [a, b].

    Evaluates across a dense grid and refines candidate local extrema using
    bounded Brent optimization so interior peaks/troughs are never missed.
    Returns (min_val, max_val, x_min, x_max).
    """
    if a > b:
        a, b = b, a
    if a == b:
        val = float(func(a))
        out = abs(val) if abs_val else val
        return out, out, float(a), float(a)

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

    from scipy.optimize import minimize_scalar

    idx_min = int(np.argmin(vals))
    idx_max = int(np.argmax(vals))
    min_val, x_min = float(vals[idx_min]), float(grid[idx_min])
    max_val, x_max = float(vals[idx_max]), float(grid[idx_max])

    if 0 < idx_min < len(grid) - 1:
        res_min = minimize_scalar(
            _eval,
            bounds=(float(grid[idx_min - 1]), float(grid[idx_min + 1])),
            method="bounded",
        )
        if res_min.success and float(res_min.fun) < min_val:
            min_val = float(res_min.fun)
            x_min = float(res_min.x)

    if 0 < idx_max < len(grid) - 1:
        res_max = minimize_scalar(
            lambda t: -_eval(t),
            bounds=(float(grid[idx_max - 1]), float(grid[idx_max + 1])),
            method="bounded",
        )
        cand_max = -float(res_max.fun)
        if res_max.success and cand_max > max_val:
            max_val = cand_max
            x_max = float(res_max.x)

    return min_val, max_val, x_min, x_max

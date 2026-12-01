"""Universal real-data loaders, window extraction, and symbolic/FD function builders."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import re
from typing import Any, Callable, Sequence

import numpy as np
import openpyxl
import sympy as sp


def _parse_number(token: Any) -> float | None:
    """Convert a cell or string token (including fractions and comma decimals) to float."""
    if token is None or isinstance(token, bool):
        return None
    if isinstance(token, (int, float, np.number)):
        val = float(token)
        return None if np.isnan(val) else val
    s = str(token).strip()
    if not s:
        return None
    if "/" in s and not any(c.isalpha() for c in s):
        try:
            return float(Fraction(s))
        except Exception:
            pass
    # Handle European decimal comma when no dot is present
    if "," in s and "." not in s:
        s = s.replace(",", ".")
    try:
        val = float(s)
        return None if np.isnan(val) else val
    except ValueError:
        return None


def _sniff_csv_rows(path: Path) -> list[list[str]]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []

    sample = "\n".join(lines[:10])
    delim: str | None = None
    if ";" in sample:
        delim = ";"
    elif "\t" in sample:
        delim = "\t"
    else:
        # Distinguish comma-separated decimals (e.g. "1,2 3,4") vs CSV commas
        first_parts_ws = re.split(r"\s+", lines[0])
        if len(first_parts_ws) >= 2 and all(_parse_number(p) is not None for p in first_parts_ws[:2]):
            delim = None
        elif "," in lines[0]:
            delim = ","

    rows: list[list[str]] = []
    for ln in lines:
        if delim is None:
            rows.append(re.split(r"\s+", ln))
        else:
            rows.append([c.strip() for c in next(csv.reader([ln], delimiter=delim))])
    return rows


def _extract_xy_from_rows(
    rows: list[list[Any]],
    cx: int,
    cy: int,
    start_row: int = 0,
    stop_on_gap: bool = False,
) -> tuple[list[float], list[float], float | None]:
    xs: list[float] = []
    ys: list[float] = []
    query_hint: float | None = None
    started = False

    for r_idx in range(start_row, len(rows)):
        row = rows[r_idx]
        vx_raw = row[cx] if cx < len(row) else None
        vy_raw = row[cy] if cy < len(row) else None
        vx = _parse_number(vx_raw)
        vy = _parse_number(vy_raw)

        if vx is not None and vy is not None:
            xs.append(vx)
            ys.append(vy)
            started = True
        elif not started and vx is None and vy is not None and query_hint is None:
            # e.g. data câu 11.xlsx row 0 has (None, 3.52) as query target hint
            query_hint = vy
        elif started and stop_on_gap:
            break
    return xs, ys, query_hint


def load_xy(
    path: str | Path,
    sheet: str | None = None,
    block: str | None = None,
    cols: tuple[int, int] | None = None,
    sort: bool = True,
    drop_duplicates: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load 2D tabular (x, y) data from CSV, TXT, or multi-block XLSX files.

    Handles European `;`/`,` CSVs (`19data.csv`), leading blank/query-hint rows
    (`data_cau11.xlsx`), and side-by-side named blocks (`data_cau23.xlsx`,
    `block="Câu a"` .. `"Câu d"`).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")

    ext = p.suffix.lower()
    query_hint: float | None = None

    if ext in {".xlsx", ".xlsm"}:
        wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
        try:
            ws = wb[sheet] if sheet else wb.active
            rows = [list(r) for r in ws.iter_rows(values_only=True)]
        finally:
            wb.close()

        if block is not None:
            target = block.strip().lower()
            found: tuple[int, int] | None = None
            for r_i, row in enumerate(rows[:15]):
                for c_i, val in enumerate(row):
                    if isinstance(val, str) and val.strip().lower() == target:
                        found = (r_i, c_i)
                        break
                if found is not None:
                    break
            if found is None:
                raise ValueError(f"Block '{block}' not found in '{p.name}'.")

            r_hdr, c_hdr = found
            # Check if numeric data starts at (c_hdr, c_hdr+1) or (c_hdr+1, c_hdr+2)
            cand_cols: tuple[int, int] | None = None
            for offset in (0, 1):
                for r_probe in range(r_hdr + 1, min(r_hdr + 5, len(rows))):
                    row = rows[r_probe]
                    if c_hdr + offset + 1 < len(row):
                        a = _parse_number(row[c_hdr + offset])
                        b = _parse_number(row[c_hdr + offset + 1])
                        if a is not None and b is not None:
                            cand_cols = (c_hdr + offset, c_hdr + offset + 1)
                            break
                if cand_cols is not None:
                    break
            if cand_cols is None:
                raise ValueError(f"Could not locate numeric columns for block '{block}' in '{p.name}'.")
            xs, ys, query_hint = _extract_xy_from_rows(
                rows, cand_cols[0], cand_cols[1], start_row=r_hdr + 1, stop_on_gap=True
            )
        else:
            cx, cy = cols if cols is not None else (0, 1)
            xs, ys, query_hint = _extract_xy_from_rows(rows, cx, cy, start_row=0, stop_on_gap=False)
    else:
        rows = _sniff_csv_rows(p)
        cx, cy = cols if cols is not None else (0, 1)
        xs, ys, query_hint = _extract_xy_from_rows(rows, cx, cy, start_row=0, stop_on_gap=False)

    if not xs:
        raise ValueError(f"No numeric (x, y) pairs found in '{p}'.")

    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)

    was_sorted = False
    if sort and x_arr.size > 1 and not np.all(np.diff(x_arr) >= 0):
        order = np.argsort(x_arr, kind="mergesort")
        x_arr = x_arr[order]
        y_arr = y_arr[order]
        was_sorted = True

    has_duplicates = bool(x_arr.size > 1 and np.any(np.isclose(np.diff(x_arr), 0.0, atol=1e-15)))
    if drop_duplicates and has_duplicates:
        _, unique_idx = np.unique(x_arr, return_index=True)
        unique_idx.sort()
        x_arr = x_arr[unique_idx]
        y_arr = y_arr[unique_idx]
        has_duplicates = False

    diffs = np.diff(x_arr)
    is_uniform = bool(diffs.size > 0 and np.allclose(diffs, diffs[0], rtol=1e-6, atol=1e-9))
    h = float(np.mean(diffs)) if is_uniform else None

    meta: dict[str, Any] = {
        "source": str(p),
        "n": int(x_arr.size),
        "x_min": float(x_arr.min()),
        "x_max": float(x_arr.max()),
        "is_uniform": is_uniform,
        "h": h,
        "was_sorted": was_sorted,
        "has_duplicates": has_duplicates,
        "has_nonpositive_y": bool(np.any(y_arr <= 0.0)),
        "query_hint": query_hint,
    }
    return x_arr, y_arr, meta


def load_matrix(
    path: str | Path,
    sheet: str | None = None,
    squeeze: bool = False,
) -> np.ndarray:
    """Load a numeric matrix from TXT, CSV, or XLSX (cleanly converting fractions)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Matrix file not found: {p}")

    ext = p.suffix.lower()
    raw_rows: list[list[Any]]
    if ext in {".xlsx", ".xlsm"}:
        wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
        try:
            ws = wb[sheet] if sheet else wb.active
            raw_rows = [list(r) for r in ws.iter_rows(values_only=True)]
        finally:
            wb.close()
    else:
        raw_rows = _sniff_csv_rows(p)

    parsed_rows: list[list[float]] = []
    for row in raw_rows:
        nums = [_parse_number(tok) for tok in row]
        clean = [v for v in nums if v is not None]
        if clean and len(clean) == sum(1 for tok in row if tok is not None and str(tok).strip() != ""):
            parsed_rows.append(clean)

    if not parsed_rows:
        raise ValueError(f"No numeric matrix rows parsed from '{p}'.")

    lengths = {len(r) for r in parsed_rows}
    if len(lengths) != 1:
        raise ValueError(f"Inconsistent row lengths {sorted(lengths)} in '{p}'.")

    mat = np.asarray(parsed_rows, dtype=np.float64)
    if squeeze and (mat.shape[0] == 1 or mat.shape[1] == 1):
        return mat.ravel()
    return mat


def load_linear_system(
    path_A: str | Path,
    path_b: str | Path | None = None,
    augmented: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Load linear system A x = b from separate A, b files or a single augmented [A|b] file."""
    mat_A = load_matrix(path_A)
    if augmented or path_b is None:
        if mat_A.shape[1] < 2:
            raise ValueError("Augmented matrix must have at least 2 columns.")
        return mat_A[:, :-1].copy(), mat_A[:, -1].copy()

    mat_b = load_matrix(path_b)
    if mat_b.shape[0] != mat_A.shape[0]:
        if mat_b.shape[0] == 1 and mat_b.shape[1] == mat_A.shape[0]:
            mat_b = mat_b.T
        else:
            raise ValueError(f"Row mismatch: A has {mat_A.shape[0]} rows, b has {mat_b.shape[0]} rows.")
    b_out = mat_b.ravel() if mat_b.shape[1] == 1 else mat_b
    return mat_A, b_out


def extract_window(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    x_target: float,
    k: int,
    mode: str = "centered",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract k consecutive nodes around x_target (centered, forward, or backward)."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n = x_arr.size
    if x_arr.shape != y_arr.shape:
        raise ValueError("x and y must have identical shapes.")
    if k < 1 or k > n:
        raise ValueError(f"Window size k={k} must be in [1, {n}].")

    if mode == "centered":
        idx = int(np.argmin(np.abs(x_arr - x_target)))
        start = idx - (k - 1) // 2
    elif mode == "forward":
        idx = int(np.searchsorted(x_arr, x_target, side="right")) - 1
        start = idx
    elif mode == "backward":
        idx = int(np.searchsorted(x_arr, x_target, side="left"))
        start = idx - k + 1
    else:
        raise ValueError(f"Unsupported mode '{mode}'. Use 'centered', 'forward', or 'backward'.")

    start = max(0, min(n - k, start))
    end = start + k
    info = {
        "start_idx": int(start),
        "end_idx": int(end - 1),
        "center_local_idx": int((k - 1) // 2),
        "mode": mode,
    }
    return x_arr[start:end].copy(), y_arr[start:end].copy(), info


@dataclass
class FunctionBundle:
    """Unified scalar function bundle with analytical derivatives and Octave handle."""

    f: Callable[[Any], Any]
    df: Callable[[Any], Any]
    d2f: Callable[[Any], Any]
    d3f: Callable[[Any], Any]
    d4f: Callable[[Any], Any]
    sym_expr: sp.Expr | None
    latex: str
    octave_expr: str | None
    var: str = "x"


def make_func(expr_or_fn: str | Callable[[Any], Any], var: str = "x") -> FunctionBundle:
    """Build f, derivatives df..d4f, LaTeX, and Octave anonymous handle from string or callable."""
    if isinstance(expr_or_fn, str):
        x_sym = sp.Symbol(var, real=True)
        expr = sp.sympify(expr_or_fn, locals={var: x_sym})
        d1 = sp.diff(expr, x_sym)
        d2 = sp.diff(d1, x_sym)
        d3 = sp.diff(d2, x_sym)
        d4 = sp.diff(d3, x_sym)

        f = sp.lambdify(x_sym, expr, modules=["numpy"])
        df = sp.lambdify(x_sym, d1, modules=["numpy"])
        d2f = sp.lambdify(x_sym, d2, modules=["numpy"])
        d3f = sp.lambdify(x_sym, d3, modules=["numpy"])
        d4f = sp.lambdify(x_sym, d4, modules=["numpy"])
        oct_body = sp.octave_code(expr)
        return FunctionBundle(
            f=f,
            df=df,
            d2f=d2f,
            d3f=d3f,
            d4f=d4f,
            sym_expr=expr,
            latex=sp.latex(expr),
            octave_expr=f"@({var}) {oct_body}",
            var=var,
        )

    fn = expr_or_fn
    h1 = 1e-6
    h2 = 1e-4

    def df_fd(x: Any) -> Any:
        return (np.asarray(fn(x + h1)) - np.asarray(fn(x - h1))) / (2.0 * h1)

    def d2f_fd(x: Any) -> Any:
        return (np.asarray(fn(x + h2)) - 2.0 * np.asarray(fn(x)) + np.asarray(fn(x - h2))) / (h2**2)

    def d3f_fd(x: Any) -> Any:
        return (
            np.asarray(fn(x + 2 * h2))
            - 2.0 * np.asarray(fn(x + h2))
            + 2.0 * np.asarray(fn(x - h2))
            - np.asarray(fn(x - 2 * h2))
        ) / (2.0 * h2**3)

    def d4f_fd(x: Any) -> Any:
        return (
            np.asarray(fn(x + 2 * h2))
            - 4.0 * np.asarray(fn(x + h2))
            + 6.0 * np.asarray(fn(x))
            - 4.0 * np.asarray(fn(x - h2))
            + np.asarray(fn(x - 2 * h2))
        ) / (h2**4)

    return FunctionBundle(
        f=fn,
        df=df_fd,
        d2f=d2f_fd,
        d3f=d3f_fd,
        d4f=d4f_fd,
        sym_expr=None,
        latex="",
        octave_expr=None,
        var=var,
    )


@dataclass
class SystemBundle:
    """Unified vector-valued system F(X) with analytical/FD Jacobian and Octave code."""

    F: Callable[[Sequence[float]], np.ndarray]
    J: Callable[[Sequence[float]], np.ndarray]
    J_fd: Callable[[Sequence[float]], np.ndarray]
    vars: tuple[str, ...]
    sym_exprs: list[sp.Expr]
    octave_F_expr: str
    octave_J_expr: str


def make_system(exprs: Sequence[str], vars: Sequence[str]) -> SystemBundle:
    """Construct vector function F(X) and exact Jacobian J(X) via SymPy."""
    syms = [sp.Symbol(v, real=True) for v in vars]
    local_map = dict(zip(vars, syms))
    sym_exprs = [sp.sympify(e, locals=local_map) for e in exprs]
    F_mat = sp.Matrix(sym_exprs)
    J_mat = F_mat.jacobian(syms)

    f_funcs = [sp.lambdify(syms, e, modules=["numpy"]) for e in sym_exprs]
    j_func = sp.lambdify(syms, J_mat, modules=["numpy"])

    def F(X: Sequence[float]) -> np.ndarray:
        vals = [float(xi) for xi in X]
        return np.asarray([float(fn(*vals)) for fn in f_funcs], dtype=np.float64)

    def J(X: Sequence[float]) -> np.ndarray:
        vals = [float(xi) for xi in X]
        return np.asarray(j_func(*vals), dtype=np.float64)

    def J_fd(X: Sequence[float], h: float = 1e-7) -> np.ndarray:
        x0 = np.asarray(X, dtype=np.float64)
        n = x0.size
        out = np.zeros((len(f_funcs), n), dtype=np.float64)
        for j in range(n):
            e = np.zeros(n, dtype=np.float64)
            e[j] = h
            out[:, j] = (F(x0 + e) - F(x0 - e)) / (2.0 * h)
        return out

    # Build Octave anonymous handles taking column/row vector X with 1-based indexing
    sub_map = {s: sp.Symbol(f"X({idx + 1})") for idx, s in enumerate(syms)}
    oct_f_elems = [sp.octave_code(e.subs(sub_map)) for e in sym_exprs]
    oct_F = "@(X) [" + "; ".join(oct_f_elems) + "]"

    rows_oct = []
    for r in range(J_mat.rows):
        row_elems = [sp.octave_code(J_mat[r, c].subs(sub_map)) for c in range(J_mat.cols)]
        rows_oct.append(", ".join(row_elems))
    oct_J = "@(X) [" + "; ".join(rows_oct) + "]"

    return SystemBundle(
        F=F,
        J=J,
        J_fd=J_fd,
        vars=tuple(vars),
        sym_exprs=sym_exprs,
        octave_F_expr=oct_F,
        octave_J_expr=oct_J,
    )


def verify_jacobian(
    F: Callable[[Sequence[float]], np.ndarray],
    J: Callable[[Sequence[float]], np.ndarray],
    x0: Sequence[float],
    h: float = 1e-7,
    tol: float = 1e-5,
) -> tuple[bool, float, np.ndarray]:
    """Compare analytical Jacobian J(x0) against central finite differences."""
    x_arr = np.asarray(x0, dtype=np.float64)
    n = x_arr.size
    f0 = np.asarray(F(x_arr), dtype=np.float64)
    m = f0.size
    J_num = np.zeros((m, n), dtype=np.float64)
    for j in range(n):
        step = np.zeros(n, dtype=np.float64)
        step[j] = h
        J_num[:, j] = (np.asarray(F(x_arr + step)) - np.asarray(F(x_arr - step))) / (2.0 * h)

    J_ana = np.asarray(J(x_arr), dtype=np.float64)
    max_diff = float(np.max(np.abs(J_ana - J_num)))
    return max_diff <= tol, max_diff, J_num


def export_xy_csv(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray, path: str | Path) -> Path:
    """Export normalized 2-column (x, y) CSV readable cleanly by both Python and Octave."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    with p.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["x", "y"])
        for xi, yi in zip(x_arr, y_arr):
            writer.writerow([f"{xi:.16g}", f"{yi:.16g}"])
    return p

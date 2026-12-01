"""Phase 0 unit tests for numlib.core, numlib.io, and numlib.octave_bridge."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pytest

import numlib

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"


def test_no_forbidden_math_blackboxes() -> None:
    """Enforce zero outside math black boxes inside algorithm & error-estimation modules."""
    py_dir = REPO_ROOT / "src" / "python" / "numlib"
    py_targets = [
        py_dir / "core.py",
        py_dir / "plotting.py",
        py_dir / "ch01_errors.py",
        py_dir / "ch02_roots_1d.py",
    ]
    forbidden_py = [
        r"\bscipy\.optimize\b",
        r"\bscipy\.linalg\b",
        r"\bscipy\.integrate\b",
        r"\bscipy\.interpolate\b",
        r"\bimport\s+sympy\b",
        r"\bfrom\s+sympy\b",
        r"\bnp\.roots\b",
        r"\bnp\.poly\b",
        r"\bnp\.convolve\b",
        r"\bnp\.polyfit\b",
        r"\bnp\.linalg\.(cond|inv|solve|eig|svd|qr|lstsq)\b",
    ]
    for fp in py_targets:
        src = fp.read_text(encoding="utf-8")
        for pat in forbidden_py:
            assert not re.search(pat, src), f"Forbidden black-box pattern {pat!r} found in {fp.name}"

    oct_dir = REPO_ROOT / "src" / "octave" / "octave_lib"
    oct_targets = (
        list((oct_dir / "core").glob("*.m"))
        + list((oct_dir / "ch01_errors").glob("*.m"))
        + list((oct_dir / "ch02_roots_1d").glob("*.m"))
    )
    forbidden_oct = re.compile(r"\b(polyval|conv|cond|inv|hilb|roots|poly|lu|chol|eig|svd|qr)\s*\(")
    for fp in oct_targets:
        for lineno, line in enumerate(fp.read_text(encoding="utf-8").splitlines(), start=1):
            code = line.split("%", 1)[0]
            assert not forbidden_oct.search(code), f"Forbidden Octave black-box call in {fp.name}:{lineno} -> {line}"


def test_solver_result_summary_and_relative_error() -> None:
    res = numlib.SolverResult(
        solution=1.23456789,
        converged=True,
        iterations=5,
        error_est=1e-7,
        residual=2e-12,
        warnings=["Sample advisory"],
        method="DemoMethod",
    )
    summary = res.summary()
    assert "CONVERGED" in summary
    assert "DemoMethod" in summary
    assert "Sample advisory" in summary

    err_rel, guarded = numlib.relative_error(2.0, 1.5)
    assert not guarded
    assert np.isclose(err_rel, 0.25)

    err_zero, guarded_zero = numlib.relative_error(0.0, 1e-4)
    assert guarded_zero
    assert np.isclose(err_zero, 1e-4)


def test_estimate_extrema_1d_catches_interior_extrema() -> None:
    # Endpoints at -1 and 1 both give f(x)=0, while interior minimum at x=0 has |f(0)|=1.
    f = lambda x: x**2 - 1.0
    m1, M2, x_min, x_max = numlib.estimate_extrema_1d(f, -1.0, 1.0, abs_val=True)
    assert np.isclose(m1, 0.0, atol=1e-5)
    assert np.isclose(M2, 1.0, atol=1e-5)
    assert np.isclose(x_max, 0.0, atol=1e-3)


def test_load_xy_19data_and_cau19_match() -> None:
    x_csv, y_csv, meta_csv = numlib.load_xy(DATA_DIR / "19data.csv")
    assert x_csv.size == 141
    assert np.isclose(x_csv[0], 1.0)
    assert np.isclose(y_csv[0], 1.8881653)
    assert meta_csv["is_uniform"] is True
    assert np.isclose(meta_csv["h"], 0.1)

    x_xl, y_xl, meta_xl = numlib.load_xy(DATA_DIR / "data_cau19.xlsx")
    assert x_xl.size == 141
    assert np.allclose(x_csv, x_xl, atol=1e-10)
    assert np.allclose(y_csv, y_xl, atol=1e-7)


def test_load_xy_cau11_and_extract_window() -> None:
    x, y, meta = numlib.load_xy(DATA_DIR / "data_cau11.xlsx")
    assert x.size == 141
    assert np.isclose(meta["query_hint"], 3.52)
    assert np.isclose(y[0], 1.8834905)

    xw, yw, info = numlib.extract_window(x, y, x_target=7.83, k=9, mode="centered")
    assert xw.size == 9
    assert yw.size == 9
    assert xw[0] < 7.83 < xw[-1]
    assert info["center_local_idx"] == 4
    assert abs(xw[4] - 7.83) <= 0.06

    xf, _, _ = numlib.extract_window(x, y, x_target=1.05, k=5, mode="forward")
    assert np.isclose(xf[0], 1.0)

    xb, _, _ = numlib.extract_window(x, y, x_target=14.95, k=5, mode="backward")
    assert xb.size == 5 and xb[-1] >= 14.9


def test_load_xy_multiblock_cau23() -> None:
    expected_first = {
        "Câu a": (1.0, -1.0021, True),
        "Câu b": (1.0, 1.3869, False),
        "Câu c": (1.0, 2.4815, False),
        "Câu d": (1.0, -1.2568, True),
    }
    for block_name, (x0, y0, has_nonpos) in expected_first.items():
        x, y, meta = numlib.load_xy(DATA_DIR / "data_cau23.xlsx", block=block_name)
        assert x.size >= 50
        assert np.isclose(x[0], x0)
        assert np.isclose(y[0], y0)
        assert meta["has_nonpositive_y"] is has_nonpos


def test_load_matrix_fractions_and_linear_system() -> None:
    M = numlib.load_matrix(DATA_DIR / "matrices" / "sample_fractions.txt")
    assert M.dtype == np.float64
    assert M.shape == (3, 3)
    assert np.isclose(M[0, 1], -1.0 / 3.0)
    assert np.isclose(M[2, 2], 7.0 / 8.0)

    A, b = numlib.load_linear_system(
        DATA_DIR / "matrices" / "sample_spd_4x4.txt",
        DATA_DIR / "matrices" / "sample_b_4x1.txt",
    )
    assert A.shape == (4, 4)
    assert b.shape == (4,)
    assert np.allclose(A, A.T)


def test_make_func_and_verify_jacobian() -> None:
    bundle = numlib.make_func("exp(x) - cos(2*x)")
    assert np.isclose(bundle.f(0.0), 0.0)
    assert np.isclose(bundle.df(0.0), 1.0)
    assert np.isclose(bundle.d2f(0.0), 5.0)
    assert bundle.octave_expr is not None and "@(x)" in bundle.octave_expr

    # Legacy 2x2 system where old notebook had 3 hand-typed Jacobian typos
    sys_b = numlib.make_system(
        ["sin(4*pi*x*y) - 2*x - y", "((4*pi - 1)/(4*pi))*(exp(2*x) - E) + 4*E*y**2 - 2*E*x"],
        ["x", "y"],
    )
    ok, max_diff, _ = numlib.verify_jacobian(sys_b.F, sys_b.J, [0.2, 0.3])
    assert ok and max_diff < 1e-7

    def buggy_J(X):
        x, y = X
        return np.array([
            [4*np.pi*y*np.cos(4*np.pi*y*x) - 1, 4*np.pi*x*np.cos(4*np.pi*x*y) - 2],
            [(4*np.pi - 1)/(4*np.pi)*(2*np.exp(2*x)) - 2*np.exp(1), 8*np.exp(y)*y],
        ])

    ok_buggy, diff_buggy, _ = numlib.verify_jacobian(sys_b.F, buggy_J, [0.2, 0.3])
    assert not ok_buggy and diff_buggy > 0.5

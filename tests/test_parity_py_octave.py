"""Cross-language Python <-> GNU Octave parity tests for Phase 0."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import numlib

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


def test_parity_load_xy_and_extract_window() -> None:
    x_py, y_py, meta_py = numlib.load_xy(DATA_DIR / "19data.csv")
    xw_py, yw_py, _ = numlib.extract_window(x_py, y_py, 7.83, 9, mode="centered")

    oct_res = numlib.run_octave(
        """
        [x_oct, y_oct, meta_oct] = load_xy(filepath);
        [xw_oct, yw_oct, ~] = extract_window(x_oct, y_oct, 7.83, 9, 'centered');
        h_oct = meta_oct.h;
        """,
        inputs={"filepath": str(DATA_DIR / "19data.csv")},
        outputs=["x_oct", "y_oct", "xw_oct", "yw_oct", "h_oct"],
    )
    out = oct_res["outputs"]
    assert np.allclose(x_py, np.asarray(out["x_oct"]).ravel(), rtol=1e-12, atol=1e-12)
    assert np.allclose(y_py, np.asarray(out["y_oct"]).ravel(), rtol=1e-12, atol=1e-12)
    assert np.allclose(xw_py, np.asarray(out["xw_oct"]).ravel(), rtol=1e-12, atol=1e-12)
    assert np.allclose(yw_py, np.asarray(out["yw_oct"]).ravel(), rtol=1e-12, atol=1e-12)
    assert np.isclose(meta_py["h"], float(out["h_oct"]), rtol=1e-12, atol=1e-12)


def test_parity_load_matrix_fractions_and_spd() -> None:
    for fname in ("sample_fractions.txt", "sample_spd_4x4.txt"):
        fpath = DATA_DIR / "matrices" / fname
        M_py = numlib.load_matrix(fpath)
        oct_res = numlib.run_octave(
            "M_oct = load_matrix(filepath);",
            inputs={"filepath": str(fpath)},
            outputs=["M_oct"],
        )
        M_oct = np.asarray(oct_res["outputs"]["M_oct"], dtype=float)
        assert np.allclose(M_py, M_oct, rtol=1e-12, atol=1e-12)


def test_parity_relative_error_and_make_func_octave_expr() -> None:
    e_py1, g_py1 = numlib.relative_error(2.0, 1.5)
    e_py2, g_py2 = numlib.relative_error(0.0, 1e-4)

    bundle = numlib.make_func("exp(x) - cos(2*x)")
    xs = np.linspace(-1.0, 1.0, 11)
    ys_py = np.asarray(bundle.f(xs), dtype=float)

    oct_res = numlib.run_octave(
        f"""
        [e_oct1, g_oct1] = relative_error(2.0, 1.5);
        [e_oct2, g_oct2] = relative_error(0.0, 1e-4);
        f_oct = {bundle.octave_expr};
        ys_oct = f_oct(xs);
        """,
        inputs={"xs": xs},
        outputs=["e_oct1", "g_oct1", "e_oct2", "g_oct2", "ys_oct"],
    )
    out = oct_res["outputs"]
    assert np.isclose(e_py1, float(out["e_oct1"]), rtol=1e-12, atol=1e-12)
    assert bool(g_py1) == bool(out["g_oct1"])
    assert np.isclose(e_py2, float(out["e_oct2"]), rtol=1e-12, atol=1e-12)
    assert bool(g_py2) == bool(out["g_oct2"])
    assert np.allclose(ys_py, np.asarray(out["ys_oct"]).ravel(), rtol=1e-12, atol=1e-12)


def test_parity_headless_plot() -> None:
    res = numlib.run_octave(
        "x = linspace(0, 2*pi, 80); figure; plot(x, sin(x)); title('Test');",
        capture_plots=True,
    )
    assert len(res["plots"]) == 1
    assert len(res["plots"][0]) > 1000
    assert res["plots"][0].startswith(b"\x89PNG")
    assert res["stderr"].strip() == ""


def test_parity_ch01_errors() -> None:
    import math
    from numlib import ch01_errors as ch1

    fwd = ch1.forward_error_propagation("(r**2 / 2) * (x - sin(x))", {"x": (1.65, 0.005), "r": (1.875, 0.0005)})
    H5 = ch1.hilbert_matrix(5)
    cond_py = ch1.condition_number(H5)
    oct_res = numlib.run_octave(
        """
        ep = error_propagation_numeric(@(v) (v(2)^2 / 2) * (v(1) - sin(v(1))), [1.65; 1.875], [0.005; 0.0005]);
        val_oct = ep.value;
        abs_oct = ep.abs_error;
        eps_oct = machine_epsilon_est(false);
        cs = cond_summary(H5);
        cond2_oct = cs.cond_2;
        """,
        inputs={"H5": H5},
        outputs=["val_oct", "abs_oct", "eps_oct", "cond2_oct"],
    )
    out = oct_res["outputs"]
    assert math.isclose(fwd["value"], float(out["val_oct"]), rel_tol=1e-12)
    assert math.isclose(fwd["abs_error"], float(out["abs_oct"]), rel_tol=1e-8)
    assert math.isclose(ch1.machine_epsilon(), float(out["eps_oct"]), rel_tol=1e-15)
    assert math.isclose(cond_py["cond_2"], float(out["cond2_oct"]), rel_tol=1e-8)


def test_parity_ch02_roots_and_bairstow() -> None:
    from numlib import ch02_roots_1d as ch2

    coeffs = np.array([1.0, 1.0, -12.0, 5.0, -7.0, 15.0])
    f = lambda x: np.exp(x) - np.cos(2.0 * x)
    df = lambda x: np.exp(x) + 2.0 * np.sin(2.0 * x)
    d2f = lambda x: np.exp(x) + 4.0 * np.cos(2.0 * x)
    phi = lambda x: (7.0 + np.exp(-x)) / 10.0

    r_bis_py = ch2.bisection(f, -0.6, -0.2, tol=1e-10).solution
    r_ch_py = ch2.chord_method(f, -0.6, -0.2, d2f=d2f, tol=1e-10).solution
    r_ill_py = ch2.regula_falsi(f, -0.6, -0.2, tol=1e-10, variant="illinois").solution
    r_sec_py = ch2.secant(f, -0.6, -0.2, tol=1e-10).solution
    r_new_py = ch2.newton_raphson(f, df, -0.6, tol=1e-11).solution
    r_st_py = ch2.steffensen(phi, 0.7, tol=1e-11).solution
    r_lag_py = ch2.laguerre_all_roots(coeffs, tol=1e-12).solution
    r_bai_py = ch2.bairstow_all_roots(coeffs, tol=1e-11).solution

    oct_res = numlib.run_octave(
        """
        f = @(x) exp(x) - cos(2*x);
        df = @(x) exp(x) + 2*sin(2*x);
        d2f = @(x) exp(x) + 4*cos(2*x);
        phi = @(x) (7.0 + exp(-x)) / 10.0;
        r_bis = bisection(f, -0.6, -0.2, 1e-10).solution;
        r_ch  = chord_method(f, -0.6, -0.2, d2f, 1e-10).solution;
        r_ill = regula_falsi(f, -0.6, -0.2, 1e-10, 'abs', 200, 'illinois').solution;
        r_sec = secant(f, -0.6, -0.2, 1e-10).solution;
        r_new = newton_raphson(f, df, -0.6, 1e-11).solution;
        r_st  = steffensen(phi, 0.7, 1e-11).solution;
        r_lag = laguerre_roots(coeffs, 1e-12).solution;
        r_bai = bairstow_roots(coeffs, 0.5, 0.5, 1e-11).solution;
        """,
        inputs={"coeffs": coeffs},
        outputs=["r_bis", "r_ch", "r_ill", "r_sec", "r_new", "r_st", "r_lag", "r_bai"],
    )
    out = oct_res["outputs"]
    assert np.isclose(r_bis_py, float(out["r_bis"]), atol=1e-9)
    assert np.isclose(r_ch_py, float(out["r_ch"]), atol=1e-9)
    assert np.isclose(r_ill_py, float(out["r_ill"]), atol=1e-9)
    assert np.isclose(r_sec_py, float(out["r_sec"]), atol=1e-9)
    assert np.isclose(r_new_py, float(out["r_new"]), atol=1e-10)
    assert np.isclose(r_st_py, float(out["r_st"]), atol=1e-10)

    r_lag_oct = sorted(np.asarray(out["r_lag"], dtype=complex).ravel(), key=lambda z: (round(z.real, 7), round(z.imag, 7)))
    r_bai_oct = sorted(np.asarray(out["r_bai"], dtype=complex).ravel(), key=lambda z: (round(z.real, 7), round(z.imag, 7)))
    assert np.allclose(r_lag_py, r_lag_oct, rtol=1e-9, atol=1e-9)
    assert np.allclose(r_bai_py, r_bai_oct, rtol=1e-9, atol=1e-9)

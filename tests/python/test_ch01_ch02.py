"""Unit & HUST MI3041 benchmark tests for Chapters 01 and 02."""

from __future__ import annotations

import math

import numpy as np

from numlib import ch01_errors as ch1
from numlib import ch02_roots_1d as ch2


def test_ch01_significant_and_reliable_digits() -> None:
    sig = ch1.count_significant_digits("1.875")
    assert sig["sig_figs"] == 4
    assert sig["decimal_places"] == 3
    assert math.isclose(sig["abs_bound"], 0.0005, rel_tol=1e-12)

    rel = ch1.reliable_digits(3.14159265, 0.0004)
    assert rel["k_strict"] == -3  # 0.0004 <= 0.5 * 10^-3
    assert rel["strict_decimal_places"] == 3
    assert rel["wide_decimal_places"] == 3


def test_ch01_cau1_forward_and_inverse_error_propagation() -> None:
    # MI3041 Cau 1: S = (r^2 / 2) * (x - sin(x)), x = 1.65 rad, r = 1.875 m
    expr = "(r**2 / 2) * (x - sin(x))"
    fwd = ch1.forward_error_propagation(expr, {"x": (1.65, 0.005), "r": (1.875, 0.0005)})
    expected_val = (1.875 ** 2 / 2.0) * (1.65 - math.sin(1.65))
    assert math.isclose(fwd["value"], expected_val, rel_tol=1e-12)
    assert fwd["abs_error"] > 0.0
    assert 0.005 < fwd["rel_error"] < 0.02

    inv = ch1.inverse_error_equal_effects(expr, {"x": 1.65, "r": 1.875}, target_rel_error=0.0005)
    for name in ("x", "r"):
        assert inv["allowed_abs_errors"][name] > 0.0
        assert abs(inv["partials"][name]) * inv["allowed_abs_errors"][name] <= 0.5 * inv["target_abs_error"] + 1e-10
    assert len(fwd["table"]) == 2 and len(inv["table"]) == 2

    # Direct numeric callable interface (zero SymPy, zero strings)
    fwd_num = ch1.forward_error_propagation_numeric(
        lambda v: (v[1] ** 2 / 2.0) * (v[0] - math.sin(v[0])),
        [1.65, 1.875],
        [0.005, 0.0005],
        var_names=["x", "r"],
    )
    assert math.isclose(fwd_num["abs_error"], fwd["abs_error"], rel_tol=1e-11)


def test_ch01_ieee754_eps_and_hilbert_cond() -> None:
    assert math.isclose(ch1.machine_epsilon(np.float64), np.finfo(np.float64).eps, rel_tol=1e-15)
    assert math.isclose(ch1.machine_epsilon(np.float32), np.finfo(np.float32).eps, rel_tol=1e-7)

    bits64 = ch1.ieee754_bits(-12.625, "float64")
    assert bits64["sign"] == 1
    assert bits64["exponent_unbiased"] == 3
    assert len(bits64["mantissa_bits"]) == 52

    H5 = ch1.hilbert_matrix(5)
    x_true = np.ones(5)
    x_hat = ch1.gauss_solve_pp(H5, H5 @ x_true)
    assert np.allclose(x_hat, x_true, atol=1e-10)
    H5_inv = ch1.gauss_jordan_invert(H5)
    assert np.allclose(H5 @ H5_inv, np.eye(5), atol=1e-9)
    cs = ch1.condition_number(H5)
    assert cs["cond_2"] > 4e5


def test_ch02_horner_bounds_and_cau19_isolation() -> None:
    # Cau 19: P(x) = x^5 + x^4 - 12x^3 + 5x^2 - 7x + 15
    coeffs = [1.0, 1.0, -12.0, 5.0, -7.0, 15.0]
    val, dval, q = ch2.horner_eval(coeffs, 2.0)
    assert math.isclose(val, 32 + 16 - 96 + 20 - 14 + 15, rel_tol=1e-12)
    assert q.size == 5

    bounds = ch2.cauchy_root_bounds(coeffs)
    assert bounds["pos_upper"] >= 3.0
    assert bounds["neg_lower"] <= -4.0

    iso = ch2.isolate_polynomial_roots(coeffs)
    assert "sign_table" in iso and "derivative_trace" in iso
    assert len(iso["derivative_trace"]) == 4
    real_roots = [ch2.bisection(lambda z: ch2.horner_eval(coeffs, z)[0], a, b, tol=1e-13).solution for a, b in iso["brackets"]]
    assert len(real_roots) == 3  # 3 real roots + 1 complex conjugate pair
    for r in real_roots:
        assert abs(ch2.horner_eval(coeffs, r)[0]) < 1e-9


def test_ch02_bisection_chord_rf_secant_newton_fixed_point_steffensen() -> None:
    # 5th root of 17 (Cau 4, 9)
    res_bis = ch2.bisection(lambda x: x**5 - 17.0, 1.0, 2.0, tol=1e-9, stop_mode="prior")
    assert res_bis.converged and abs(res_bis.solution - 17.0 ** 0.2) < 1e-8

    # Largest negative root of e^x - cos(2x) = 0 near -0.4535 (Cau 5, 10)
    f = lambda x: np.exp(x) - np.cos(2.0 * x)
    df = lambda x: np.exp(x) + 2.0 * np.sin(2.0 * x)
    d2f = lambda x: np.exp(x) + 4.0 * np.cos(2.0 * x)

    r_chord = ch2.chord_method(f, -0.6, -0.2, d2f=d2f, tol=1e-10, error_mode="residual")
    r_ill = ch2.regula_falsi(f, -0.6, -0.2, tol=1e-10, variant="illinois")
    r_rid = ch2.regula_falsi(f, -0.6, -0.2, tol=1e-10, variant="ridders")
    r_sec = ch2.secant(f, -0.6, -0.2, tol=1e-10)
    r_new = ch2.newton_raphson(f, df, -0.6, d2f=d2f, a=-0.6, b=-0.2, tol=1e-11, error_mode="quadratic")
    for res in (r_chord, r_ill, r_rid, r_sec, r_new):
        assert res.converged
        assert abs(f(res.solution)) < 1e-9

    # Illinois fixes one-sided Regula Falsi stalling on x^10 - 1
    r_rf_std = ch2.regula_falsi(lambda x: x**10 - 1.0, 0.0, 1.3, tol=1e-9, max_iter=150, variant="standard")
    r_rf_ill = ch2.regula_falsi(lambda x: x**10 - 1.0, 0.0, 1.3, tol=1e-9, max_iter=150, variant="illinois")
    assert r_rf_ill.converged and r_rf_ill.iterations < 25
    assert r_rf_ill.iterations < r_rf_std.iterations

    # Multiple root m=3: Modified Newton converges much faster than standard
    r_mult = ch2.newton_raphson(lambda x: (x - 1.5)**3, lambda x: 3.0 * (x - 1.5)**2, 2.5, tol=1e-10, multiplicity=3)
    assert r_mult.converged and r_mult.iterations <= 3 and abs(r_mult.solution - 1.5) < 1e-9

    # Fixed point & Steffensen (Cau 13d: e^{-x} - 10x + 7 = 0 => x = (7 + e^{-x}) / 10)
    phi = lambda x: (7.0 + np.exp(-x)) / 10.0
    dphi = lambda x: -np.exp(-x) / 10.0
    r_fp = ch2.fixed_point(phi, 0.7, dphi=dphi, a=0.5, b=1.0, tol=1e-11)
    r_st = ch2.steffensen(phi, 0.7, tol=1e-11)
    assert r_fp.converged and r_st.converged
    assert abs(r_fp.solution - r_st.solution) < 1e-10
    assert r_st.iterations <= r_fp.iterations

    # Cauchy Cau 14 Archimedes floating sphere: 4/3 * r^3 * rho_S = rho_N * (1/3 * h^2 * (3r - h))?
    # Submerged spherical cap height y = 2r - h (below surface): V_sub = pi*y^2*(3r - y)/3
    # Let's test x^3 - 3x^2 + 4*(201/1000) = 0 -> submergence y in (0, 2)
    r_arch = ch2.bisection(lambda y: y**3 - 3.0 * y**2 + 0.804, 0.0, 1.0, tol=1e-9)
    assert r_arch.converged and 0.5 < r_arch.solution < 0.7


def test_ch02_polynomial_complex_solvers_muller_laguerre_graeffe_bairstow() -> None:
    # Cau 19: x^5 + x^4 - 12x^3 + 5x^2 - 7x + 15 (3 real + 2 complex conjugate roots)
    coeffs = [1.0, 1.0, -12.0, 5.0, -7.0, 15.0]

    r_mul = ch2.muller_polynomial_all_roots(coeffs, tol=1e-11)
    r_lag = ch2.laguerre_all_roots(coeffs, tol=1e-12)
    r_bai = ch2.bairstow_all_roots(coeffs, tol=1e-11)
    for res in (r_mul, r_lag, r_bai):
        assert res.converged
        assert len(res.solution) == 5
        assert res.meta["vieta"]["max_horner_residual"] < 1e-9
        assert res.meta["vieta"]["coeff_max_err"] < 1e-8
        assert "stages" in res.meta and not res.history.empty
    assert np.allclose(r_mul.solution, r_lag.solution, rtol=1e-8, atol=1e-8)
    assert np.allclose(r_bai.solution, r_lag.solution, rtol=1e-8, atol=1e-8)

    # Purely complex + real test: (x^2 + 4)(x - 3)(x + 1) built via ground-up poly_from_roots
    c2 = ch2.poly_from_roots([2j, -2j, 3.0, -1.0])
    r_bai2 = ch2.bairstow_all_roots(c2, tol=1e-11)
    ref2 = sorted([2j, -2j, 3.0, -1.0], key=lambda z: (round(z.real, 7), round(z.imag, 7)))
    assert np.allclose(r_bai2.solution, ref2, rtol=1e-9, atol=1e-9)

    # Distinct real roots for ground-up Lobachevsky-Graeffe: (x-1)(x-2.5)(x+6)
    c3 = ch2.poly_from_roots([1.0, 2.5, -6.0])
    r_gr = ch2.lobachevsky_graeffe(c3, max_squarings=8, tol=1e-9)
    assert np.allclose(sorted(r_gr.solution), [-6.0, 1.0, 2.5], rtol=1e-5, atol=1e-5)
    assert "sign_table" in r_gr.meta and len(r_gr.meta["sign_table"]) == 3

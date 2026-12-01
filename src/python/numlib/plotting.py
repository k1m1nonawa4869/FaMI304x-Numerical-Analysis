"""Standardized diagnostic plotting helpers for MI304x notebooks."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np


def setup_style() -> None:
    """Configure clean, publication-grade matplotlib defaults."""
    plt.rcParams.update(
        {
            "figure.figsize": (8.5, 4.8),
            "figure.dpi": 110,
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
            "legend.framealpha": 0.9,
        }
    )


def plot_convergence(
    histories: Mapping[str, Any],
    error_col: str = "error_est",
    title: str = "Convergence Comparison",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot log10 error vs. iteration for one or more methods."""
    setup_style()
    if ax is None:
        _, ax = plt.subplots()

    for label, hist in histories.items():
        if hasattr(hist, "columns"):
            y = np.asarray(hist[error_col], dtype=float)
            x = np.arange(1, len(y) + 1)
        else:
            y = np.asarray(hist, dtype=float)
            x = np.arange(1, len(y) + 1)
        mask = np.isfinite(y) & (y > 0)
        if np.any(mask):
            ax.semilogy(x[mask], y[mask], marker="o", markersize=4, linewidth=1.8, label=label)

    ax.set_xlabel("Iteration $k$")
    ax.set_ylabel("Error / Residual")
    ax.set_title(title)
    ax.legend()
    return ax


def plot_empirical_order(
    errors: Sequence[float] | np.ndarray,
    expected_order: float | None = None,
    title: str = "Empirical Order of Convergence",
    ax: plt.Axes | None = None,
) -> tuple[plt.Axes, float | None]:
    """Plot log|e_{k+1}| vs log|e_k| and estimate convergence order p."""
    setup_style()
    if ax is None:
        _, ax = plt.subplots()

    errs = np.asarray(errors, dtype=float)
    errs = errs[np.isfinite(errs) & (errs > 1e-15)]
    est_p: float | None = None

    if errs.size >= 3:
        ek = np.log10(errs[:-1])
        ek1 = np.log10(errs[1:])
        ax.scatter(ek, ek1, color="#1f77b4", zorder=3, label="Iterates $(e_k, e_{k+1})$")
        xm = float(np.mean(ek))
        ym = float(np.mean(ek1))
        denom = float(np.sum((ek - xm) ** 2))
        slope = float(np.sum((ek - xm) * (ek1 - ym)) / denom) if denom > 0.0 else 0.0
        intercept = ym - slope * xm
        est_p = float(slope)
        xs = np.linspace(ek.min(), ek.max(), 50)
        ax.plot(xs, slope * xs + intercept, "--", color="#d62728", label=f"Fit slope $p \\approx {est_p:.2f}$")
        if expected_order is not None:
            ref_y = expected_order * (xs - xs.mean()) + ek1.mean()
            ax.plot(xs, ref_y, ":", color="#2ca02c", label=f"Theory $p = {expected_order:g}$")
    else:
        ax.text(0.5, 0.5, "Insufficient non-zero error iterates for slope fit", ha="center", va="center", transform=ax.transAxes)

    ax.set_xlabel(r"$\log_{10}|e_k|$")
    ax.set_ylabel(r"$\log_{10}|e_{k+1}|$")
    ax.set_title(title)
    ax.legend()
    return ax, est_p


def plot_xy_data(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    curves: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None = None,
    window: tuple[Sequence[float], Sequence[float]] | None = None,
    title: str = "Data & Approximation",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Scatter raw (x, y) data with optional approximation curves and highlighted node window."""
    setup_style()
    if ax is None:
        _, ax = plt.subplots()

    ax.scatter(x, y, s=22, color="#333333", alpha=0.8, label="Data $(x_i, y_i)$", zorder=3)
    if window is not None:
        ax.scatter(window[0], window[1], s=58, facecolors="none", edgecolors="#d62728", linewidths=1.8, label="Selected Window", zorder=4)
    if curves:
        for label, (cx, cy) in curves.items():
            ax.plot(cx, cy, linewidth=2.0, label=label)

    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title(title)
    ax.legend()
    return ax


def plot_function_1d(
    f: Callable[[Any], Any],
    a: float,
    b: float,
    roots: Sequence[float] | None = None,
    brackets: Sequence[tuple[float, float]] | None = None,
    title: str = "1D Function Overview",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot scalar function f(x) over [a, b] with optional roots and isolation brackets."""
    setup_style()
    if ax is None:
        _, ax = plt.subplots()

    xs = np.linspace(a, b, 500)
    try:
        ys = np.asarray(f(xs), dtype=float)
    except Exception:
        ys = np.array([float(f(float(t))) for t in xs], dtype=float)

    ax.plot(xs, ys, linewidth=2.0, color="#1f77b4", label="$f(x)$")
    ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.6)

    if brackets:
        for idx, (ba, bb) in enumerate(brackets):
            ax.axvspan(ba, bb, color="#ff7f0e", alpha=0.18, label="Isolation bracket" if idx == 0 else None)
    if roots:
        ry = [float(f(float(r))) for r in roots]
        ax.scatter(roots, ry, color="#d62728", s=60, zorder=5, label="Root(s)")

    ax.set_xlabel("$x$")
    ax.set_ylabel("$f(x)$")
    ax.set_title(title)
    ax.legend()
    return ax

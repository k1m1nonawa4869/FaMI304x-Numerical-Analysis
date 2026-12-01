"""Environment & Python <-> GNU Octave bridge smoke check for FaMI304x v2."""

from __future__ import annotations

import importlib.metadata as md
from pathlib import Path
import sys


REQUIRED_PACKAGES = [
    "numpy",
    "scipy",
    "sympy",
    "pandas",
    "matplotlib",
    "openpyxl",
    "jupyterlab",
    "nbconvert",
    "ipywidgets",
    "pytest",
    "Pillow",
    "numlib",
]


def main() -> int:
    print(f"Python executable : {sys.executable}")
    print(f"Python version    : {sys.version.split()[0]}")
    missing: list[str] = []
    for pkg in REQUIRED_PACKAGES:
        try:
            ver = md.version(pkg)
            print(f"  [OK] {pkg:14s} {ver}")
        except md.PackageNotFoundError:
            print(f"  [MISSING] {pkg}")
            missing.append(pkg)

    if missing:
        print(f"ERROR: Missing packages: {missing}")
        return 1

    import numlib
    import numpy as np

    oct_cli = numlib.find_octave_cli()
    oct_lib = numlib.find_octave_lib()
    print(f"Octave CLI        : {oct_cli}")
    print(f"Octave Lib        : {oct_lib}")

    A = np.array([[4.0, 1.0], [1.0, 3.0]])
    b = np.array([[1.0], [2.0]])
    res = numlib.run_octave(
        "fprintf('GNU Octave %s ready!\\n', version());\nx_oct = A \\ b;",
        inputs={"A": A, "b": b},
        outputs=["x_oct"],
    )
    print(res["stdout"].strip())
    x_oct = np.asarray(res["outputs"]["x_oct"], dtype=float).ravel()
    x_py = np.linalg.solve(A, b).ravel()
    assert np.allclose(x_py, x_oct, rtol=1e-12, atol=1e-12), f"Parity failed: {x_py} vs {x_oct}"
    print(f"Parity check OK   : x_py={x_py.tolist()}, x_oct={x_oct.tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

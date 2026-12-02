"""FaMI304x Numerical Analysis & Numerical Methods (v2) Python Library."""

from __future__ import annotations

import os
from pathlib import Path
import sys

_DLL_DIR_HANDLES: list[object] = []


def _ensure_windows_conda_dll_paths() -> None:
    """Keep active Conda env DLLs ahead of MSYS2/system dirs on Windows PATH."""
    if sys.platform != "win32":
        return

    prefix = Path(sys.prefix)
    candidates = [
        prefix,
        prefix / "Library" / "mingw-w64" / "bin",
        prefix / "Library" / "usr" / "bin",
        prefix / "Library" / "bin",
        prefix / "Scripts",
    ]
    existing = [str(p) for p in candidates if p.exists()]
    if not existing:
        return

    current_parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    seen_lower = {os.path.normcase(p) for p in existing}
    tail = [p for p in current_parts if os.path.normcase(p) not in seen_lower]
    os.environ["PATH"] = os.pathsep.join(existing + tail)

    add_dll_dir = getattr(os, "add_dll_directory", None)
    if add_dll_dir is not None:
        for dll_dir in existing:
            try:
                _DLL_DIR_HANDLES.append(add_dll_dir(dll_dir))
            except OSError:
                pass


_ensure_windows_conda_dll_paths()

from .core import (
    SolverResult,
    check_stopping,
    empirical_order_sequence,
    estimate_extrema_1d,
    matrix_norm,
    relative_error,
    vector_norm,
)
from .io import (
    FunctionBundle,
    SystemBundle,
    export_xy_csv,
    extract_window,
    load_linear_system,
    load_matrix,
    load_xy,
    make_func,
    make_system,
    verify_jacobian,
)
from .octave_bridge import find_octave_cli, find_octave_lib, run_octave
from . import plotting, ch01_errors, ch02_roots_1d

__version__ = "2.1.0"

__all__ = [
    "__version__",
    "plotting",
    "ch01_errors",
    "ch02_roots_1d",
    "SolverResult",
    "FunctionBundle",
    "SystemBundle",
    "check_stopping",
    "empirical_order_sequence",
    "estimate_extrema_1d",
    "matrix_norm",
    "relative_error",
    "vector_norm",
    "export_xy_csv",
    "extract_window",
    "load_linear_system",
    "load_matrix",
    "load_xy",
    "make_func",
    "make_system",
    "verify_jacobian",
    "find_octave_cli",
    "find_octave_lib",
    "run_octave",
]

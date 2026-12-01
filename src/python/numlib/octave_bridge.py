"""Zero-dependency Python <-> GNU Octave bridge and IPython %%octave magic."""

from __future__ import annotations

import glob
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
from typing import Any

import numpy as np
from scipy.io import loadmat, savemat


def find_octave_cli() -> str:
    """Locate the GNU Octave CLI executable on Windows, Linux, or macOS."""
    env_bin = os.environ.get("OCTAVE_EXECUTABLE")
    if env_bin and Path(env_bin).exists():
        return str(Path(env_bin))

    which_bin = shutil.which("octave-cli") or shutil.which("octave")
    if which_bin:
        return which_bin

    patterns = [
        r"C:\msys64\ucrt64\bin\octave-cli.exe",
        r"C:\msys64\mingw64\bin\octave-cli.exe",
        r"C:\Program Files\GNU Octave\*\mingw64\bin\octave-cli.exe",
        r"C:\Program Files\GNU Octave\*\usr\bin\octave-cli.exe",
        r"C:\Octave\*\mingw64\bin\octave-cli.exe",
        str(Path.home() / "AppData" / "Local" / "Programs" / "GNU Octave" / "*" / "mingw64" / "bin" / "octave-cli.exe"),
    ]
    matches: list[str] = []
    for pat in patterns:
        matches.extend(glob.glob(pat))
    if matches:
        matches.sort(reverse=True)
        return matches[0]

    raise FileNotFoundError(
        "GNU Octave (`octave-cli`) not found. Install GNU Octave or set OCTAVE_EXECUTABLE."
    )


def find_octave_lib() -> Path:
    """Return the path to src/octave/octave_lib relative to this package."""
    candidate = Path(__file__).resolve().parents[2] / "octave" / "octave_lib"
    if not candidate.exists():
        raise FileNotFoundError(f"Octave library directory not found at {candidate}")
    return candidate


def _to_mat_compatible(val: Any) -> Any:
    if isinstance(val, (str, bytes)):
        return val
    if isinstance(val, (bool, int, float, complex, np.number)):
        return np.asarray(val)
    arr = np.asarray(val)
    if arr.dtype == object:
        raise TypeError("Object arrays cannot be serialized cleanly to Octave .mat.")
    return arr


def _from_mat_value(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        if val.ndim == 0:
            item = val.item()
            return item
        if val.size == 1 and val.dtype.kind in {"i", "u", "f", "c", "b"}:
            return val.reshape(-1)[0].item()
    return val


def run_octave(
    code: str,
    inputs: dict[str, Any] | None = None,
    outputs: list[str] | tuple[str, ...] | None = None,
    capture_plots: bool = False,
    timeout: int = 120,
    add_lib_path: bool = True,
    cwd: str | Path | None = None,
) -> dict[str, Any]:
    """Execute GNU Octave code headlessly via octave-cli with .mat I/O transfer."""
    octave_cli = find_octave_cli()
    lib_path = find_octave_lib()

    with tempfile.TemporaryDirectory(prefix="numlib_oct_") as tmp_dir:
        tmp = Path(tmp_dir)
        in_mat = tmp / "in_vars.mat"
        out_mat = tmp / "out_vars.mat"
        script_m = tmp / "runner.m"

        script_lines: list[str] = [
            "set(0, 'defaultfigurevisible', 'off');",
        ]
        if capture_plots:
            script_lines.extend(
                [
                    "warning('off', 'Octave:gnuplot-graphics');",
                    "warning('off', 'Octave:fltk-graphics');",
                    "try",
                    "  graphics_toolkit('gnuplot');",
                    "catch",
                    "end",
                ]
            )
        if add_lib_path:
            script_lines.append(f"addpath(genpath('{lib_path.as_posix()}'));")

        if inputs:
            mat_inputs = {k: _to_mat_compatible(v) for k, v in inputs.items()}
            savemat(in_mat, mat_inputs)
            script_lines.append(f"load('{in_mat.as_posix()}');")

        script_lines.append("try")
        for ln in code.splitlines():
            script_lines.append(f"  {ln}")
        script_lines.append("catch __numlib_err")
        script_lines.append("  fprintf(2, 'Octave Error: %s\\n', __numlib_err.message);")
        script_lines.append("  exit(1);")
        script_lines.append("end")

        if capture_plots:
            script_lines.extend(
                [
                    "__figs = get(0, 'children');",
                    "for __fi = 1:length(__figs)",
                    "  try",
                    "    graphics_toolkit(__figs(__fi), 'gnuplot');",
                    "  catch",
                    "  end",
                    f"  __png = sprintf('{tmp.as_posix()}/fig_%02d.png', __fi);",
                    "  print(__figs(__fi), __png, '-dpng', '-r130');",
                    "end",
                ]
            )

        if outputs:
            vars_args = ", ".join(f"'{name}'" for name in outputs)
            script_lines.append(f"save('-v7', '{out_mat.as_posix()}', {vars_args});")

        script_m.write_text("\n".join(script_lines) + "\n", encoding="utf-8")

        env = os.environ.copy()
        octave_bin_dir = str(Path(octave_cli).parent)
        existing_path = env.get("PATH", "")
        env["PATH"] = f"{octave_bin_dir}{os.pathsep}{existing_path}" if existing_path else octave_bin_dir

        proc = subprocess.run(
            [octave_cli, "--no-gui", "--silent", "--norc", script_m.as_posix()],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(cwd) if cwd is not None else None,
            env=env,
        )
        if proc.returncode != 0:
            msg = proc.stderr.strip() or proc.stdout.strip() or f"Exit code {proc.returncode}"
            raise RuntimeError(f"GNU Octave execution failed:\n{msg}")

        parsed_outputs: dict[str, Any] = {}
        if outputs and out_mat.exists():
            raw_mat = loadmat(out_mat, squeeze_me=True, struct_as_record=False)
            for name in outputs:
                if name in raw_mat:
                    parsed_outputs[name] = _from_mat_value(raw_mat[name])

        plots: list[bytes] = []
        if capture_plots:
            for png_path in sorted(tmp.glob("fig_*.png")):
                plots.append(png_path.read_bytes())

        return {
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "outputs": parsed_outputs,
            "plots": plots,
        }


def _parse_magic_args(line: str) -> tuple[list[str], list[str], bool]:
    tokens = shlex.split(line)
    in_vars: list[str] = []
    out_vars: list[str] = []
    capture_plots = False
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "-i" and i + 1 < len(tokens):
            in_vars.extend([v.strip() for v in tokens[i + 1].split(",") if v.strip()])
            i += 2
        elif tok == "-o" and i + 1 < len(tokens):
            out_vars.extend([v.strip() for v in tokens[i + 1].split(",") if v.strip()])
            i += 2
        elif tok in {"--plot", "-p"}:
            capture_plots = True
            i += 1
        else:
            i += 1
    return in_vars, out_vars, capture_plots


def load_ipython_extension(ipython: Any) -> None:
    """Register %octave and %%octave magics in IPython / Jupyter."""
    from IPython.core.magic import register_line_cell_magic
    from IPython.display import Image, display

    def _exec_magic(line: str, cell: str) -> None:
        in_vars, out_vars, capture_plots = _parse_magic_args(line)
        inputs: dict[str, Any] = {}
        for name in in_vars:
            if name not in ipython.user_ns:
                raise KeyError(f"Input variable '{name}' not found in Python namespace.")
            inputs[name] = ipython.user_ns[name]

        res = run_octave(
            cell,
            inputs=inputs or None,
            outputs=out_vars or None,
            capture_plots=capture_plots,
        )
        if res["stdout"].strip():
            print(res["stdout"].rstrip())
        if res["stderr"].strip():
            print(res["stderr"].rstrip())
        for name, val in res["outputs"].items():
            ipython.user_ns[name] = val
        for png_bytes in res["plots"]:
            display(Image(data=png_bytes))

    @register_line_cell_magic
    def octave(line: str, cell: str | None = None) -> None:
        if cell is None:
            _exec_magic("", line)
        else:
            _exec_magic(line, cell)

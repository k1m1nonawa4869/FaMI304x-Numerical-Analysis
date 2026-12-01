"""Reusable nbformat notebook constructor for FaMI304x v2 dual-language notebooks."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable

import nbformat as nbf
from nbformat.validator import normalize


def nav_header(
    prev_link: str,
    overview_link: str,
    next_link: str,
    title: str,
    subtitle: str = "",
) -> nbf.NotebookNode:
    """Create standardized top navigation breadcrumb and title cell."""
    parts = [p for p in (prev_link, overview_link, next_link) if p]
    nav_bar = " · ".join(parts)
    md = f"{nav_bar}\n\n# {title}"
    if subtitle:
        md += f"\n\n_{subtitle}_"
    return nbf.v4.new_markdown_cell(md)


def setup_cell(extra_imports: str = "") -> nbf.NotebookNode:
    """Create standardized Cell 1 initializing numpy, matplotlib, numlib, and %%octave."""
    lines = [
        "import math",
        "import numpy as np",
        "import pandas as pd",
        "import matplotlib.pyplot as plt",
        "import numlib",
    ]
    if extra_imports.strip():
        lines.append(extra_imports.strip())
    lines.extend(
        [
            "",
            "%load_ext numlib.octave_bridge",
            "numlib.plotting.setup_style()",
        ]
    )
    return nbf.v4.new_code_cell("\n".join(lines))


_BAD_ESCAPES = {
    "\a": "\\a",
    "\b": "\\b",
    "\v": "\\v",
    "\f": "\\f",
    "\r": "\\r",
}


def _check_no_control_escapes(text: str, kind: str) -> str:
    for ch, rep in _BAD_ESCAPES.items():
        if ch in text:
            pos = text.index(ch)
            snippet = repr(text[max(0, pos - 20) : pos + 25])
            raise ValueError(f"Accidental Python escape {rep!r} in {kind} cell: {snippet}")
    return text


def _check_no_table_math_pipes(text: str) -> None:
    for line_no, ln in enumerate(text.splitlines(), start=1):
        if ln.lstrip().startswith("|"):
            for m in re.finditer(r"\$[^$]+\$|`[^`]+`", ln):
                if "|" in m.group(0):
                    raise ValueError(
                        f"Literal '|' inside table inline span on line {line_no} ({m.group(0)!r}); "
                        "use \\lvert /\\rvert or \\lVert /\\rVert (with space before letters) or abs()."
                    )
            if re.search(r"\\l(?:vert|Vert)[a-zA-Z]", ln):
                raise ValueError(
                    f"Missing space after \\lvert/\\lVert before identifier on line {line_no}."
                )


def md_cell(text: str) -> nbf.NotebookNode:
    """Create a markdown cell with stripped outer blank lines."""
    clean = _check_no_control_escapes(text.strip(), "markdown")
    _check_no_table_math_pipes(clean)
    return nbf.v4.new_markdown_cell(clean + "\n")


def code_cell(code: str) -> nbf.NotebookNode:
    """Create a Python code cell with stripped outer blank lines."""
    return nbf.v4.new_code_cell(_check_no_control_escapes(code.strip(), "code") + "\n")


def octave_cell(
    code: str,
    inputs: Iterable[str] | None = None,
    outputs: Iterable[str] | None = None,
    plot: bool = False,
) -> nbf.NotebookNode:
    """Create a %%octave magic code cell with -i / -o / --plot flags."""
    flags: list[str] = ["%%octave"]
    if inputs:
        flags.append("-i " + ",".join(inputs))
    if outputs:
        flags.append("-o " + ",".join(outputs))
    if plot:
        flags.append("--plot")
    header = " ".join(flags)
    return nbf.v4.new_code_cell(f"{header}\n{code.strip()}\n")


def write_notebook(cells: list[nbf.NotebookNode], path: str | Path) -> Path:
    """Assemble, assign deterministic IDs, normalize, and write an .ipynb file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for idx, cell in enumerate(cells):
        cell["id"] = f"c{idx:02d}"

    nb = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3 (data-science-env)",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.14",
            },
        },
    )
    _, nb_clean = normalize(nb)
    nbf.write(nb_clean, out_path)
    return out_path

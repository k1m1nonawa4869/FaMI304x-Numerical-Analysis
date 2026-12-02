"""Unified verification runner: MATLAB-compat linter, pytest, Octave tests, and nbconvert."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]


def _conda_subprocess_env() -> dict[str, str]:
    """Return environment with active Conda DLL dirs prepended on Windows."""
    env = os.environ.copy()
    if sys.platform == "win32":
        prefix = Path(sys.prefix)
        candidates = [
            prefix,
            prefix / "Library" / "mingw-w64" / "bin",
            prefix / "Library" / "usr" / "bin",
            prefix / "Library" / "bin",
            prefix / "Scripts",
        ]
        existing = [str(p) for p in candidates if p.exists()]
        if existing:
            seen_lower = {os.path.normcase(p) for p in existing}
            tail = [p for p in env.get("PATH", "").split(os.pathsep) if p and os.path.normcase(p) not in seen_lower]
            env["PATH"] = os.pathsep.join(existing + tail)
    return env


def _strip_matlab_single_quoted_strings(line: str) -> str:
    """Remove single-quoted string literals so '#' or '!=' inside strings aren't flagged."""
    # Simple conservative state machine handling '' escaped quotes and transpose '
    out: list[str] = []
    i = 0
    in_str = False
    while i < len(line):
        ch = line[i]
        if not in_str:
            if ch == "%":
                # Rest of line is a MATLAB comment
                break
            if ch == "'":
                # Transpose if preceded by identifier, digit, ), ], }, or .
                prev = line[i - 1] if i > 0 else ""
                if prev and (prev.isalnum() or prev in ")]}._"):
                    out.append(ch)
                else:
                    in_str = True
            else:
                out.append(ch)
        else:
            if ch == "'":
                if i + 1 < len(line) and line[i + 1] == "'":
                    i += 1
                else:
                    in_str = False
        i += 1
    return "".join(out)


def lint_matlab_compat() -> int:
    """Check all .m files under src/octave/octave_lib and tests/octave for Octave-only syntax."""
    m_files = sorted(
        list((REPO_ROOT / "src" / "octave" / "octave_lib").rglob("*.m"))
        + list((REPO_ROOT / "tests" / "octave").rglob("*.m"))
    )
    if not m_files:
        print("No .m files found to lint.")
        return 1

    rules = [
        (re.compile(r"#"), "Octave '#' comment (use '%')"),
        (re.compile(r"!="), "Octave '!=' operator (use '~=')"),
        (re.compile(r"(\+=|-=|\*=|/=)"), "Octave compound assignment (+=, -=, *=, /=)"),
        (re.compile(r"\b(endfor|endif|endwhile|endfunction|end_try_catch)\b"), "Octave-only block closer (use 'end')"),
        (re.compile(r'"[^"]*"'), "Double-quoted string (prefer '...' for full MATLAB compatibility)"),
    ]

    violations: list[str] = []
    for fp in m_files:
        rel = fp.relative_to(REPO_ROOT)
        for lineno, raw_line in enumerate(fp.read_text(encoding="utf-8").splitlines(), start=1):
            code_part = _strip_matlab_single_quoted_strings(raw_line)
            for pattern, msg in rules:
                if pattern.search(code_part):
                    violations.append(f"{rel}:{lineno}: {msg} -> {raw_line.strip()}")

    if violations:
        print("MATLAB compatibility lint FAILED:")
        for v in violations:
            print(" ", v)
        return 1

    print(f"[OK] MATLAB compatibility lint passed across {len(m_files)} .m file(s).")
    return 0


def run_pytest(targets: list[str] | None = None) -> int:
    cmd = [sys.executable, "-m", "pytest", "-v"] + (targets or [str(REPO_ROOT / "tests")])
    return subprocess.run(cmd, cwd=str(REPO_ROOT), env=_conda_subprocess_env()).returncode


def run_octave_tests() -> int:
    from numlib.octave_bridge import find_octave_cli

    octave_cli = find_octave_cli()
    lib_dir = (REPO_ROOT / "src" / "octave" / "octave_lib").as_posix()
    test_script = (REPO_ROOT / "tests" / "octave" / "run_all_octave_tests.m").as_posix()
    eval_expr = f"addpath(genpath('{lib_dir}')); run('{test_script}');"
    proc = subprocess.run(
        [octave_cli, "--no-gui", "--silent", "--norc", "--eval", eval_expr],
        cwd=str(REPO_ROOT),
    )
    return proc.returncode


def execute_notebooks(nb_filter: str | None = None) -> int:
    nb_files = sorted((REPO_ROOT / "notebooks").rglob("*.ipynb"))
    nb_files = [p for p in nb_files if ".ipynb_checkpoints" not in p.parts]
    if nb_filter:
        nb_files = [p for p in nb_files if nb_filter in p.as_posix()]
    if not nb_files:
        print(f"No notebooks found under notebooks/ matching filter={nb_filter!r}.")
        return 1

    with tempfile.TemporaryDirectory(prefix="numlib_jupyter_", ignore_cleanup_errors=True) as jtmp:
        jroot = Path(jtmp)
        j_env = _conda_subprocess_env()
        for key, sub in (
            ("JUPYTER_DATA_DIR", "data"),
            ("JUPYTER_RUNTIME_DIR", "runtime"),
            ("JUPYTER_CONFIG_DIR", "config"),
            ("IPYTHONDIR", "ipython"),
        ):
            sub_dir = jroot / sub
            sub_dir.mkdir(parents=True, exist_ok=True)
            j_env[key] = str(sub_dir)

        for nb in nb_files:
            rel = nb.relative_to(REPO_ROOT)
            print(f"Executing {rel} ...")
            cmd = [
                sys.executable,
                "-m",
                "jupyter",
                "nbconvert",
                "--to",
                "notebook",
                "--execute",
                "--inplace",
                "--ExecutePreprocessor.timeout=180",
                str(nb),
            ]
            rc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=j_env).returncode
            if rc != 0:
                print(f"[FAIL] Execution failed for {rel}")
                return rc

            import nbformat

            nb_doc = nbformat.read(nb, as_version=4)
            for c_idx, cell in enumerate(nb_doc.cells):
                if cell.get("cell_type") != "code":
                    continue
                for out in cell.get("outputs", []):
                    if out.get("output_type") == "error":
                        print(
                            f"[FAIL] Cell error in {rel} cell[{c_idx}]: "
                            f"{out.get('ename')}: {out.get('evalue')}"
                        )
                        return 1
    print(f"[OK] Executed {len(nb_files)} notebook(s) cleanly.")
    return 0


def lint_notebooks() -> int:
    """Verify every notebook markdown table parses cleanly as HTML <table> and no cell has errors."""
    import nbformat
    from nbconvert.filters.markdown_mistune import markdown2html_mistune

    nb_files = sorted((REPO_ROOT / "notebooks").rglob("*.ipynb"))
    nb_files = [p for p in nb_files if ".ipynb_checkpoints" not in p.parts]
    if not nb_files:
        print("No notebooks found to lint.")
        return 1

    issues: list[str] = []
    for nb_path in nb_files:
        rel = nb_path.relative_to(REPO_ROOT)
        nb_doc = nbformat.read(nb_path, as_version=4)
        for c_idx, cell in enumerate(nb_doc.cells):
            ctype = cell.get("cell_type")
            if ctype == "markdown":
                src = cell.get("source", "")
                n_sep = sum(
                    1
                    for ln in src.splitlines()
                    if ln.lstrip().startswith("|") and "---" in ln
                )
                if n_sep > 0:
                    html = markdown2html_mistune(src)
                    n_tbl = html.count("<table")
                    if n_tbl < n_sep:
                        issues.append(
                            f"{rel} cell[{c_idx}]: expected {n_sep} HTML <table>, got {n_tbl} "
                            "(check for literal '|' inside table math or missing blank line)"
                        )
            elif ctype == "code":
                for out in cell.get("outputs", []):
                    if out.get("output_type") == "error":
                        issues.append(
                            f"{rel} cell[{c_idx}]: cell error {out.get('ename')}: {out.get('evalue')}"
                        )

    if issues:
        print("Notebook lint FAILED:")
        for msg in issues:
            print(" ", msg)
        return 1

    print(f"[OK] Notebook table & output lint passed across {len(nb_files)} notebook(s).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FaMI304x v2 verification checks.")
    parser.add_argument("--lint-matlab", action="store_true")
    parser.add_argument("--lint-notebooks", action="store_true")
    parser.add_argument("--pytest", action="store_true")
    parser.add_argument("--octave", action="store_true")
    parser.add_argument("--execute-notebooks", action="store_true")
    parser.add_argument("--filter", type=str, default=None, help="Substring filter for --execute-notebooks")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    run_any = (
        args.lint_matlab
        or args.lint_notebooks
        or args.pytest
        or args.octave
        or args.execute_notebooks
        or args.all
    )
    if not run_any:
        args.all = True

    steps: list[int] = []
    if args.lint_matlab or args.all:
        steps.append(lint_matlab_compat())
    if args.lint_notebooks or args.all:
        steps.append(lint_notebooks())
    if args.pytest or args.all:
        steps.append(run_pytest())
    if args.octave or args.all:
        steps.append(run_octave_tests())
    if args.execute_notebooks or args.all:
        steps.append(execute_notebooks(args.filter))

    return 0 if all(rc == 0 for rc in steps) else 1


if __name__ == "__main__":
    raise SystemExit(main())

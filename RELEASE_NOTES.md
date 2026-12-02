# Release `v2.0.0-alpha.1` — Core Engine + Chapters 00–02 (Setup & I/O, Error Analysis, 1D Root-Finding)

**Suggested GitHub Tag:** `v2.0.0-alpha.1`  
**Target Branch:** `main` (original `v1` coursework archived on branch `v1`)  
**Scope:** **19 / 91 unified notebooks** (Chapters 00, 01, and 02), dual **Python 3.14 (`numlib`)** + **MATLAB-compatible GNU Octave (`octave_lib`)** libraries, automated tests, and cross-language parity checks.

---

## Highlights — What Changed from `v1` to `v2`

- **1 Chapter = 1 Folder, 1 Algorithm = 1 Unified `.ipynb`**: Split monolithic notebooks into focused, self-contained notebooks with top breadcrumb navigation links (`← Prev · Chapter Overview · Next →`).
- **Textbook-Grade Ground-Up Standard (Zero Math Black Boxes + Full Proofs + Full Step Traces)**:
  - **Full Written Proofs for All 9 Pillars**: Every algorithm notebook writes out complete Theorems and Proofs for existence/uniqueness, convergence, error bounds, asymptotic order $p$ & Ostrowski efficiency $I = p^{1/m}$, conditioning, and FLOP complexity.
  - **100% Ground-Up Algorithms & Error Estimators**: Zero `scipy.optimize`, `np.roots`, `np.poly`, `np.convolve`, `np.polyfit`, `np.linalg.{cond,inv,solve}`, Octave `polyval`/`conv`/`cond`/`inv`/`hilb`, or `sympy` inside algorithms or error estimators — replaced with dense-grid + Golden-Section `estimate_extrema_1d`, 4th-order Richardson central-FD partials, Gauss-PP, Gauss-Jordan $A^{-1}$, Power-Iteration $\lVert A \rVert_2$, double-sum Graeffe, `poly_from_roots` + `vieta_check`, and OLS empirical order estimation (enforced by automated tests!).
  - **Legacy `v1`-Grade Intermediate Step Tables**: Every notebook prints pre-flight diagnostics ($m_1, M_1, M_2, q, N_{\text{prior}}$, Fourier checks, Cauchy bounds, per-variable partial derivative breakdowns) and full step-by-step iteration tables + strict/wide reliable-digit rounding in **both Python and GNU Octave** (`print_history_table`).
- **Zero-Dependency `%%octave` Bridge**: `numlib.octave_bridge` runs `octave-cli` headlessly with `.mat` variable marshaling (`%%octave -i ... -o ...`), inline figure capture (`%%octave --plot`), and automatic Windows Conda vs. MSYS2 DLL isolation so MKL (`numpy`) and OpenBLAS (`octave`) never collide.
- **100% MATLAB-Compatible Octave Library**: Every `.m` file under `src/octave/octave_lib/` is automatically linted for strict MATLAB/Octave intersection syntax (`%` comments, `~=`, `end`, single-quoted strings, one public function per `.m` file).
- **Universal Real-Data Loader**: `numlib.io` and `octave_lib/io_utils/` handle European `;`/`,` CSVs (`19data.csv`), `.xlsx` sheets with leading hints or multiple horizontal blocks (`data_cau11.xlsx`, `data_cau19.xlsx`, `data_cau23.xlsx`), fraction `.txt` matrices (`1/3`), and convenience string-to-callable parsers (`make_func`, `make_system`, `verify_jacobian`).

---

## Included Notebooks (19 Released)

### Chapter 00 — Setup & Universal I/O (`notebooks/00_Setup_and_IO/`)

| # | Notebook | Tag | Highlights |
| :-: | :--- | :---: | :--- |
| 1 | `00_01_Environment_Python_Octave_Bridge.ipynb` | `[Overview]` | Verifies `data-science-env` (Python 3.14), `octave-cli`, `%%octave -i/-o/--plot`, `SolverResult` ↔ `make_result.m`, and MATLAB/Octave syntax contract. |
| 2 | `00_02_Universal_Data_IO_and_Function_Parser.ipynb` | `[Core]` | Live demos of `load_xy`, `load_matrix`, `load_linear_system`, `extract_window`, `make_func`, `make_system`, and `verify_jacobian` across real course datasets. |

### Chapter 01 — Error Analysis (`notebooks/01_Error_Analysis/` · MI3041 Ch. 1)

| # | Notebook | Tag | Highlights |
| :-: | :--- | :---: | :--- |
| 3 | `01_00_Overview_and_Concepts.ipynb` | `[Overview]` | Error taxonomy, strict vs. wide reliable digits (*chữ số đáng tin*), truncation vs. round-off U-curve, and Chapter 01 quick reference. |
| 4 | `01_01_Error_Propagation_Forward_and_Inverse.ipynb` | `[Core]` | Ground-up 4th-order Richardson FD total-differential forward error & Inverse Equal-Effects / Adjusted Equal-Effects Principles on **MI3041 Câu 1** & `v1` Sphere/Cylinder/Circle examples. |
| 5 | `01_02_Machine_Arithmetic_and_Instability.ipynb` | `[Core/Ext]` | IEEE-754 bit anatomy (`float32`/`float64`), empirical $\varepsilon_{\text{mach}}$, catastrophic cancellation ($1-\cos x$ vs. Taylor exact ref & stabilized quadratic formula), and full $n=0..21$ forward vs. backward recurrence blowup. |
| 6 | `01_03_Norms_and_Conditioning.ipynb` | `[Core]` | Ground-up matrix norms ($L_1, L_2\text{ via Power Iter}, L_\infty, L_F$), Gauss-PP solve, Gauss-Jordan $A^{-1}$, condition number $\kappa(A)$, and Hilbert $H_n$ residual-vs-true-error trap. |
| 7 | `01_04_How_to_Approach_Numerical_Algorithms.ipynb` | `[Core]` | Methodological capstone introducing the 9-Pillar framework, convergence order $p$ & unknown-root $\hat{p}_k$, Ostrowski efficiency $I = p^{1/m}$, stopping-rule pitfalls, and conditioning vs. backward stability. |

### Chapter 02 — 1D Root-Finding (`notebooks/02_Root_Finding_1D/` · MI3041 Ch. 2)

| # | Notebook | Tag | Highlights |
| :-: | :--- | :---: | :--- |
| 8 | `02_00_Overview_and_Benchmark.ipynb` | `[Overview]` | Master decision tree, Pillar 9 trade-off table across all 10 solvers, and head-to-head races on $e^x - \cos(2x)=0$ (`Câu 5/10`) and $\sqrt[5]{17}$ (`Câu 4/9`). |
| 9 | `02_01_Root_Isolation_and_Polynomial_Bounds.ipynb` | `[Core]` | Cauchy complex annulus & real bounds + recursive Rolle critical-point partitioning on **MI3041 Câu 15–19** ($x^5+x^4-12x^3+5x^2-7x+15=0$). |
| 10 | `02_02_Bisection.ipynb` | `[Core]` | A priori $N(\varepsilon)$ & a posteriori bounds, zero-guarded relative tolerance, tangent-root & pole failure demos. |
| 11 | `02_03_Chord_Regula_Falsi_and_Illinois.ipynb` | `[Core/Ext]` | HUST Chord (*Dây cung*) with fixed Fourier endpoint & $m_1/M_1$ bounds vs. bracketed Regula Falsi, **Illinois**, and **Ridders** curing $x^{10}-1=0$ stalling. |
| 12 | `02_04_Newton_Raphson.ipynb` | `[Core]` | Fourier proof & validator, dense-grid + Golden-Section $m_1/M_2$ estimation, quadratic & residual bounds, Modified Newton ($m>1$), and safeguarded Newton-Bisection hybrid. |
| 13 | `02_05_Secant.ipynb` | `[Core/Ext]` | True 2-moving-point Secant ($p \approx 1.618$, efficiency $I = 1.618$) with empirical order plot. |
| 14 | `02_06_Fixed_Point_Iteration.ipynb` | `[Core]` | Banach contraction check $q = \max\lvert\varphi'\rvert < 1$, cobweb diagram visualizer on `Câu 13a/13d`, and diverging-rearrangement failure demo. |
| 15 | `02_07_Aitken_and_Steffensen.ipynb` | `[Ext]` | Aitken $\Delta^2$ acceleration & Steffensen quadratic ($p=2$) derivative-free fixed-point solver. |
| 16 | `02_08_Muller_Method.ipynb` | `[Ext]` | Complex quadratic-interpolation solver ($p \approx 1.839$) with Horner deflation + Newton polishing on `Câu 19`. |
| 17 | `02_09_Laguerre_and_Lobachevsky.ipynb` | `[Ext]` | Cubic ($p=3$) Laguerre polynomial solver + normalized Lobachevsky / Dandelin-Graeffe root-squaring. |
| 18 | `02_10_Bairstow_Method.ipynb` | `[Ext]` | Bairstow's real quadratic-factor extraction ($x^2+ux+v$) via double Horner + $2\times 2$ Newton recovering complex conjugate pairs purely in real arithmetic. |
| 19 | `02_11_App_Physics_and_Finance_Roots.ipynb` | `[App]` | **MI3041 Câu 14** Archimedes floating sphere + buoyancy cross-section, Colebrook-White turbulent Moody curves, and savings annuity IRR (`Slide 05 p. 18`). |

---

## Key Mathematical & Code Bug Fixes vs. `v1`

- **Fixed Endpoint-Only $m_1, M_2$ Trap (Zero SciPy Black Boxes)**: `numlib.core.estimate_extrema_1d` and `octave_lib/core/estimate_extrema_1d.m` scan a dense uniform grid refined with ground-up Golden-Section Search instead of calling SciPy/black-box optimizers or checking only `[a, b]`.
- **Fixed Division-by-Zero Stopping Bug**: `relative_error` safely falls back to absolute error when $\lVert x_{\text{new}}\rVert < 10^{-15}$.
- **Separated Chord (*Dây cung*) vs. True Secant**: Distinct implementations with exact Fourier fixed-endpoint selection (`chord_method`) vs. 2-moving-point superlinear `secant`, plus Illinois & Ridders fixes for one-sided Regula Falsi stalling.
- **Fixed Complex Polynomial Solvers (Zero `np.roots`/`np.poly`/`np.convolve`)**: Added ground-up double-sum Lobachevsky-Graeffe root-squaring (preventing `float64` overflow), true quadratic-interpolation Muller, cubic Laguerre, real-arithmetic Bairstow quadratic factorization with singular-Jacobian restarts, original-polynomial Newton polishing, and ground-up `poly_from_roots` + `vieta_check`.

---

## Verification Status (Passing at Release Commit)

| Gate | Command | Result |
| :--- | :--- | :--- |
| **Environment & Bridge Smoke** | `python scripts/setup_check.py` | **Passed** (`data-science-env` Python 3.14.10, all 12 packages OK, GNU Octave `11.3.0`, live parity OK) |
| **MATLAB Compatibility Lint** | `python scripts/run_all_checks.py --lint-matlab` | **Passed** (`30/30` `.m` files clean) |
| **Python & Parity Test Suite** | `python scripts/run_all_checks.py --pytest` | **Passed** (`20/20` tests passed in pytest, covering unit checks + Python ↔ Octave parity) |
| **Standalone Octave Suite** | `python scripts/run_all_checks.py --octave` | **Passed** (`ALL OCTAVE TESTS PASSED.`) |
| **Notebook Execution & Error Scan** | `python scripts/run_all_checks.py --execute-notebooks` | **Passed** (`19/19` notebooks executed end-to-end with saved outputs and 0 error cells) |

---

## Quickstart

```powershell
git clone https://github.com/k1m1nonawa4869/FaMI304x-Numerical-Analysis.git
cd FaMI304x-Numerical-Analysis

conda activate data-science-env
pip install --no-build-isolation --no-deps -e .

# Verify environment, linters, tests, Octave suite, and notebooks
python scripts/setup_check.py
python scripts/run_all_checks.py --all
```

> **Windows Octave Note:** Tested with **GNU Octave `11.3.0`** installed via MSYS2 UCRT64 (`pacman -S mingw-w64-ucrt-x86_64-octave mingw-w64-ucrt-x86_64-gnuplot mingw-w64-ucrt-x86_64-fltk`) or standard GNU Octave Windows installers. `numlib` automatically isolates Conda MKL DLLs from MSYS2 OpenBLAS DLLs.

---

## Branch Guide

- **`main`**: Active `v2` codebase (Chapters 00–02 complete).
- **`v1`**: Archived original `v1` coursework baseline (`ec189c4`).
- **`legacy-v1-wip`**: Snapshot of pre-refactor local `v1` edits (`744638c`).

---

## Roadmap (Remaining 72 Notebooks on `main`)

- **Phase 2 (Ch. 03–04, 22 notebooks)**: Nonlinear Systems (incl. Robot Arm IK) & Direct / Iterative Linear Systems & Matrix Inversion (incl. SOR, CG, Leontief Economy & DC Circuits).
- **Phase 3 (Ch. 05, 8 notebooks)**: Danilevsky (all 3 cases), Power + Deflation, Inverse Power/Rayleigh, Householder + QR, SVD & Image Compression / PCA / PageRank.
- **Phase 4 (Ch. 06–07, 19 notebooks)**: Interpolation, Cubic Splines, Interactive **Bézier Curve Drawing Tool**, Trajectory Planning, & Least Squares + Signal Denoising.
- **Phase 5 (Ch. 08, 10 notebooks)**: Finite-Difference Differentiation, Richardson, Trapezoidal/Simpson/Runge, Romberg, Gauss-Legendre, 2D Quadrature, & Geometry/Probability Apps.
- **Phase 6 (Ch. 09, 13 notebooks)**: IVPs (Euler, Stiff Backward Euler/Trapezoidal, Butcher RK, RKF45, Adams), FDM BVPs & Sturm-Liouville, Shooting, 1D Heat PDE, and **1D & 2D Galerkin Finite Element Method (FEM)**.

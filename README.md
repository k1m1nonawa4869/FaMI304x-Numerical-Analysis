# FaMI304x — Numerical Analysis & Numerical Methods (`v2`)

> **Clean, Dual-Language (Python + GNU Octave/MATLAB) Jupyter Notebook Suite** for **MI3041 (Giải tích số)** & **MI3042 (Phương pháp số)** — Hanoi University of Science and Technology (HUST), Faculty of Mathematics and Informatics (FAMI).
>
> **Latest Milestones:** See [`docs/releases/v2.1.0.md`](docs/releases/v2.1.0.md) for **`v2.1.0` (Stable)** (Chapters 01–02: **17 notebooks**), building on [`docs/releases/v2.0.0.md`](docs/releases/v2.0.0.md) for **`v2.0.0` (Stable)** (Refactor + Chapter 00: **2 notebooks** · **19 / 91 total**).

## What's New in `v2`

- **1 Chapter = 1 Folder, 1 Algorithm = 1 Unified `.ipynb` (91 notebooks)**: Every algorithm lives in its own focused notebook with top-level navigation links, rather than cramming dozens of methods into a giant file.
- **9-Pillar Textbook Theory + Written Proofs + Zero Black Boxes**: Every algorithm notebook includes full mathematical foundations and step-by-step **written Proofs** for all 9 Pillars, builds **100% of solvers and error estimators from the ground up** (zero `scipy.optimize`/`np.roots`/`np.linalg.inv`/`cond`), and prints complete intermediate iteration tables in both Python and GNU Octave.
- **Unified Python (`data-science-env`) + GNU Octave (`%%octave`)**: Run both Python and MATLAB-compatible GNU Octave inside the same notebook with live cross-language parity checks (`|py - oct| < 1e-10`), backed by standalone libraries `src/python/numlib/` and `src/octave/octave_lib/*.m`.
- **One-Line Real-Data Plug-In**: `numlib.io` and `octave_lib/io_utils/` seamlessly load European `;`/`,` CSVs (`19data.csv`), `.xlsx` files with leading hints (`data_cau11.xlsx`), multi-block Excel sheets (`data_cau23.xlsx`), fraction `.txt` matrices, and SymPy/FD function expressions.
- **Real-World Applications**: Includes interactive **Bézier Curve Drawing Tool**, **1D & 2D Galerkin Finite Element Method (FEM)**, **SVD Image Compression / PCA / PageRank**, **Robot Arm Inverse Kinematics**, **Leontief Economy & DC Circuits**, and **Predator-Prey / Lorenz Chaos**.

---

## Quickstart

### Prerequisites
- **Conda environment**: `data-science-env` (`numpy`, `scipy`, `sympy`, `pandas`, `matplotlib`, `openpyxl`, `jupyterlab`, `nbconvert`, `ipywidgets`, `pytest`, `Pillow`)
- **GNU Octave** (`octave-cli` on `PATH`, in `C:\Program Files\GNU Octave\`, or installed on Windows via MSYS2 UCRT64: `pacman -S mingw-w64-ucrt-x86_64-octave mingw-w64-ucrt-x86_64-gnuplot mingw-w64-ucrt-x86_64-fltk`)

### Install & Verify
```powershell
conda activate data-science-env
pip install --no-build-isolation --no-deps -e .
python scripts/setup_check.py
python scripts/run_all_checks.py --all
```

---

## Curriculum Index (91 Notebooks Across 10 Folders · 19 Complete)

| Folder | Course | Notebooks | Status |
| :--- | :---: | :-: | :--- |
| [`notebooks/00_Setup_and_IO/`](notebooks/00_Setup_and_IO/) | Setup | 2 | **Complete** ([`v2.0.0`](docs/releases/v2.0.0.md)) |
| [`notebooks/01_Error_Analysis/`](notebooks/01_Error_Analysis/) | MI3041 Ch. 1 | 5 | **Complete** ([`v2.1.0`](docs/releases/v2.1.0.md)) |
| [`notebooks/02_Root_Finding_1D/`](notebooks/02_Root_Finding_1D/) | MI3041 Ch. 2 | 12 | **Complete** ([`v2.1.0`](docs/releases/v2.1.0.md)) |
| `notebooks/03_Nonlinear_Systems/` | MI3041 Ch. 3 | 6 | Upcoming (Phase 2) |
| `notebooks/04_Linear_Systems_and_Inversion/` | MI3041 Ch. 4 | 16 | Upcoming (Phase 2) |
| `notebooks/05_Eigenvalues_and_SVD/` | MI3041 Ch. 5 | 8 | Upcoming (Phase 3) |
| `notebooks/06_Interpolation_and_Splines/` | MI3042 Ch. 6 | 14 | Upcoming (Phase 4) |
| `notebooks/07_Least_Squares/` | MI3042 Ch. 7 | 5 | Upcoming (Phase 4) |
| `notebooks/08_Differentiation_and_Integration/` | MI3042 Ch. 8 | 10 | Upcoming (Phase 5) |
| `notebooks/09_ODEs_BVPs_and_FEM/` | MI3042 Ch. 9 | 13 | Upcoming (Phase 6) |

---

## Branches

- **`main`**: Active `v2` refactored codebase (Chapters 00–02 complete).
- **`v1`**: Archived original `v1` coursework baseline.
- **`legacy-v1-wip`**: Local pre-refactor snapshot of uncommitted `v1` edits.

---

## Credits & References

- **Original K68 MI Teammates (v1)**: Doan Vinh Nhan, Le Quang Huy, Dang Thi Thuy Duong, Nguyen Thi Hue, Bui Tran Ha Binh, Nguyen Dang Duc, Ta Quang Anh, and contributors.
- **Course Materials & Textbooks**:
  - **Hà Thị Ngọc Yến.** *Slide Giải tích số & Phương pháp số (MI3041 / MI3042).* FAMI, HUST.
  - **Lê Trọng Vinh.** *Giáo trình Giải tích số.* NXB Khoa học và Kỹ thuật.
  - **Lê Trọng Vinh & Trần Minh Toàn.** *Giáo trình Phương pháp tính và Matlab.* NXB Bách Khoa Hà Nội.
  - **Burden, R. L., Faires, D. J., & Burden, A. M.** *Numerical Analysis* (10th ed.).
  - **Kiusalaas, J.** *Numerical Methods in Engineering with MATLAB®* (2nd ed.).
  - **Gautschi, W.** *Numerical Analysis* (2nd ed.).
  - **Bradie, B.** *A Friendly Introduction to Numerical Analysis.*
  - **Dechaumphai, P., & Wansophark, N.** *Numerical Methods in Science and Engineering.*
  - **Atkinson, K., Han, W., & Stewart, D.** *Numerical Solution of Ordinary Differential Equations.*
  - **Bathe, K. J.** *Finite Element Procedures.*

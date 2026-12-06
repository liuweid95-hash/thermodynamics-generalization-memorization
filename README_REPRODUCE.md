# Reproducibility & Build Guide

**Manuscript**: *Finite-Time Nonequilibrium Thermodynamics of Generalization and Memorization*  
**Author**: Weida Liu (Independent Researcher)

---

## 1. Environment & Dependencies

All archived verification logs and derived `.npz` outputs were generated under:
- **Python**: `3.12.16`
- **Core packages**: `numpy` (`2.5.5`), `scipy`, `matplotlib`, `torch` (`2.15.0`)
- **Hardware**: Apple Silicon (`macOS-27.0-arm64`), MPS (`float32` neural estimator) / CPU (`float64` PDE, analytical, and Monte Carlo references).

Install dependencies in a clean Python environment:
```bash
pip install numpy scipy matplotlib torch
```

---

## 2. Running All Verification Scripts (From Repository / Unzipped Root)

All scripts are 100% self-contained within this archive and must be executed from the repository root directory (containing `scripts/` and `paper/`):

1. **Analytical proofs, S1.2 Gaussian midpoint regression test, MP Theorem 4A/4B checks, Regime B two-sided bounds, 2D dynamical SDE breach (GH 21/41/61 + adaptive quad), and 2D saddle PDE fixed-window `[0.88, 18.00]` + `dt=0.00125` checks (~2 min CPU)**:
   ```bash
   python scripts/verify_theorems.py | tee paper/data/verify_theorems.log
   ```
2. **1D scalar 3-level Gaussian OU machine-precision verification (Table S1, ~2 sec CPU)**:
   ```bash
   python scripts/ou_1d_verification.py
   ```
3. **1D double-well thermal annealing PDE (Experiment 1, Fig. S1, ~5 sec CPU)**:
   ```bash
   python scripts/pde_annealing_1d.py
   ```
4. **2D nonlinear saddle PDE standalone multi-grid spatial convergence suite (Tables S2A–S2B, Fig. S2)**:
   ```bash
   python scripts/pde_saddle_convergence.py
   ```
5. **Compact $d=7$ `SiLU` MLP (seed `2027`, exact $\Delta t_{\mathrm{trace}}=0.10$, 500-resample conditional Dirichlet(1) Bayesian bootstrap, paired Brownian-coupling Heun check) + Table S4 OU scaling benchmark (~6 min MPS / ~15 min CPU)**:
   ```bash
   python scripts/mlp_variational_benchmark.py | tee paper/data/mlp_variational_summary.log
   ```
   To run only the paired Brownian-coupling Heun check and the Table S4 OU scaling benchmark (~45 sec):
   ```bash
   python scripts/mlp_variational_benchmark.py --heun-and-scaling | tee paper/data/ou_scaling_summary.log
   ```
   Or run the standalone medium-dimensional ($d = 4, 8, 16, 32$) OU scaling benchmark directly (seed `2028`, exact analytical total EP + 131,072-sample `float64` MC with exact stratified SEs):
   ```bash
   python scripts/ou_scaling_benchmark.py
   ```

---

## 3. Manuscript Source Audit & Compilation

- **Audit citations, labels, cross-references, figure paths, and TeX syntax**:
  ```bash
  python scripts/audit_manuscript.py
  ```
- **Native REVTeX 4.2 LaTeX build (for arXiv / APS PRE submission)**:
  ```bash
  cd paper
  pdflatex main && bibtex main && pdflatex main && pdflatex main
  pdflatex supplement && bibtex supplement && pdflatex supplement && pdflatex supplement
  ```
  *(Note: The included reader PDFs `Manuscript_v4_Main_EN.pdf`, `Manuscript_v4_SM_EN.pdf`, `Manuscript_v4_Complete_EN.pdf` and synchronized `manuscript_complete_en.md` are compiled directly from the shared canonical LaTeX/BibTeX source `paper/main.tex`, `paper/supplement.tex`, and `paper/refs.bib` via `scripts/export_pdf.py` + KaTeX/Chromium on systems without a local TeX Live installation.)*

---

## 4. Key Derived Archives

- `paper/data/verify_theorems.log` — full verification output from `scripts/verify_theorems.py`.
- `paper/data/mlp_variational_summary.log` & `paper/data/ou_scaling_summary.log` — full logs for the $d=7$ `SiLU` MLP, paired Brownian-coupling Heun check, and Table S4 exact stratified SE benchmark.
- `paper/data/mlp_variational_results.npz` — derived snapshot diagnostics, bootstrap intervals, exact-timestamp traces, and paired Heun arrays (seed `2027` / `2104`).
- `paper/data/ou_scaling_results.npz` — derived dimension/sample-size benchmark results, exact analytical total EP, exact stratified MC SEs, and component centers `S_d4..S_d32` (seed `2028`).

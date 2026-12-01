# Reproducibility & Build Guide (v3 Camera-Ready)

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

All scripts are 100% self-contained within this archive and must be executed from the unzipped root directory (containing `lab/`, `paper/`, `docs/`):

1. **Analytical proofs, S1.2 Gaussian midpoint regression test, MP Theorem 4A/4B checks, Regime B two-sided bounds, 2D dynamical SDE breach (GH 21/41/61 + adaptive quad), and Exp 3A fixed-window `[0.88, 18.00]` + `dt=0.00125` PDE checks (~2 min CPU)**:
   ```bash
   python lab/verify_revision_v3.py | tee paper/data/verify_v3.log
   ```
2. **1D scalar 3-level Gaussian OU machine-precision verification (Table S1, ~2 sec CPU)**:
   ```bash
   python lab/verify_3level_ou.py
   ```
3. **1D double-well thermal annealing PDE (Experiment 1, Fig. S1, ~5 sec CPU)**:
   ```bash
   python lab/exp1_nonlinear_fokker_planck.py
   ```
4. **Exp 3C compact $d=7$ `SiLU` MLP (seed `2027`, exact $\Delta t_{\mathrm{trace}}=0.10$, 500-resample conditional Dirichlet(1) Bayesian bootstrap, paired Brownian-coupling Heun check) + Table S4 dimension & sample-size benchmark (seed `2028`, exact analytical total EP + 131,072-sample `float64` MC with exact stratified SEs; ~6 min MPS / ~15 min CPU)**:
   ```bash
   python lab/exp3c_v3_fixed.py | tee paper/data/exp3c_v3_summary.log
   ```
   To run only the paired Brownian-coupling Heun check and Table S4 benchmark (~45 sec):
   ```bash
   python lab/exp3c_v3_fixed.py --only-r3-updates
   ```

---

## 3. Manuscript Source Audit & Compilation

- **Audit citations, labels, cross-references, figure paths, and TeX syntax**:
  ```bash
  python lab/audit_prl_manuscript.py
  ```
- **Native REVTeX 4.2 LaTeX build (for arXiv / APS PRE submission)**:
  ```bash
  cd paper
  pdflatex main && bibtex main && pdflatex main && pdflatex main
  pdflatex supplement && bibtex supplement && pdflatex supplement && pdflatex supplement
  ```
  *(Note: The included reader PDFs `Manuscript_v3_Main_EN.pdf`, `Manuscript_v3_Complete_EN.pdf` and synchronized `manuscript_complete_en.md` are generated directly from the shared canonical LaTeX/BibTeX source `paper/main.tex`, `paper/supplement.tex`, and `paper/refs.bib` via `lab/export_v3_pdf.py` + KaTeX/Chromium on systems without a local TeX Live installation.)*

---

## 4. Key Derived Archives

- `paper/data/verify_v3.log` — full verification output from `lab/verify_revision_v3.py`.
- `paper/data/exp3c_v3_summary.log` & `paper/data/exp3c_r3_updates.log` — full logs for Exp 3C, paired Brownian-coupling Heun check, and Table S4 exact stratified SE benchmark.
- `paper/data/exp3c_v3_results.npz` — derived snapshot diagnostics, bootstrap intervals, exact-timestamp traces, and paired Heun arrays (seed `2027` / `2104`).
- `paper/data/fp_scaling_v3.npz` — derived dimension/sample-size benchmark results, exact analytical total EP, exact stratified MC SEs, and component centers `S_d4..S_d32` (seed `2028`).

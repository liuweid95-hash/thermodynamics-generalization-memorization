# Finite-Time Nonequilibrium Thermodynamics of Generalization and Memorization

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24710464.svg)](https://doi.org/10.5281/zenodo.24710464)

**Author:** Weida Liu (`liuweid95@gmail.com`) — *Independent Researcher*  
**Zenodo Concept DOI (always latest version):** [`10.5281/zenodo.24710464`](https://doi.org/10.5281/zenodo.24710464)  
**Manuscript:** [Complete PDF (Main + Supplemental Material, 18 pp.)](paper/Manuscript_v4_Complete_EN.pdf) · [Main Text (8 pp.)](paper/Manuscript_v4_Main_EN.pdf) · [Supplemental Material (10 pp.)](paper/Manuscript_v4_SM_EN.pdf)  
**Date:** December 6, 2026

---

## Overview

Stochastic learning dissipates entropy, yet total entropy production conflates productive task-aligned generalization with sample-specific memorization. Analyzing the hierarchical three-level learning Markov chain

$$\Theta \longrightarrow S = (Z_1, \dots, Z_n) \longrightarrow W_t$$

under continuous-time overdamped Langevin dynamics, this work develops a finite-time nonequilibrium thermodynamic framework separating marginalized transport, generalization, and memorization channels, and verifies all theoretical relations across conservative Fokker–Planck PDEs, nonlinear neural networks, and high-dimensional random-design regression.

### Principal Results

1. **Hierarchical Orthogonal Decomposition & Local vs. Path Rates (Theorem 1):**
   - Separates total entropy production rate orthogonally into marginalized transport, generalization, and memorization channels: $\dot{\Sigma}_{\mathrm{tot}} = \dot{\Sigma}_{\mathrm{base}} + \dot{\Sigma}_{\mathrm{gen}} + \dot{\Sigma}_{\mathrm{memo}}$.
   - Establishes exact channel second laws ($\dot{I}_c = \dot{Q}_c - \dot{\Sigma}_c$), Fisher-information speed limits ($|\dot{I}_c|^2 \le \dot{\Sigma}_c D \mathcal{J}_c$), and clarifies via an exact solvable OU counterexample why the local one-step Itô start-point rate differs from the adapted Duncan–Kadota–Zakai–Ziv path-space mutual-information rate.
2. **Posterior-SDPI Efficiency Ceiling & Noncommuting Matrix Breach (Theorem 2):**
   - Proves pointwise and global ceilings $\eta_{\mathrm{gen}}(w,t) \le \rho_m^2(S;\Theta \mid W_t=w) \le \eta_{\chi^2}^\star(P_{\Theta|S})$ on data-dependent dissipation allocation under isotropic, scalar, or simultaneously congruently diagonalizable diffusion (saturated identically in a 1D three-level Gaussian OU learner).
   - Proves **universal binary-task immunity** ($|\Theta|=2$) even under arbitrary noncommuting symmetric positive-definite (SPD) diffusion, while constructing explicit static and finite-time 2D dynamical SDE counterexamples showing that multiclass tasks ($|\Theta| \ge 3$) with noncommuting data-dependent diffusion can breach this scalar ceiling both instantaneously and cumulatively.
3. **Generalization-Gap Thermodynamic Accounting Identity & Bias-Flow Work (Theorem 3):**
   - Under isotropic gradient-driven dynamics (and a common Einstein-relation mobility), derives the exact identity
     $$\frac{\mathrm{d}}{\mathrm{d}t}\mathrm{gen}(t) = D(t)\dot{\Sigma}_{\mathrm{memo}}(t) + D(t)\dot{I}_{\mathrm{memo}}(t) + \dot{W}_{\mathrm{bias}}(t),$$
     where $\dot{W}_{\mathrm{bias}} = \mathbb{E}[(F_\Theta - F_\Theta^{\mathrm{pop}})\cdot v_\Theta]$ is an effective force–current pairing between the conditioning-induced selection-bias force and the task-averaged probability current. Because $D\dot{\Sigma}_{\mathrm{memo}} \ge 0$ strictly forbids dissipation from narrowing the generalization gap, a decrease in $\mathrm{gen}(t)$ requires negative information change or negative bias-flow work; whenever $\dot{I}_{\mathrm{memo}} \ge 0$, negative bias-flow work is strictly necessary for gap reduction.
4. **Four-Level Marchenko–Pastur Regression & Hessian-Aligned Diffusion (Theorem 4):**
   - Separates the conditioned-design label-noise channel from the extensive covariate channel via a four-level filtration $\sigma(W_t)\subset\sigma(W_t,\Theta)\subset\sigma(W_t,\Theta,X)\subset\sigma(W_t,\Theta,X,Y)$.
   - Contrasts finite-temperature isotropic null-space thermal flooding (Regime A) against ridgeless minimum-norm double descent (Regime B) and rank-deficient Hessian-aligned diffusion $\mathbf{D}=D_0\hat{H}$, which suppresses null-space flooding while producing a logarithmic dissipation cusp for positive active-mode initialization ratios $r>0$.
5. **Conservative PDE & Variational Neural-Network Benchmarks:**
   - Conservative 2D Chang–Cooper Fokker–Planck PDEs with spatial, temporal, and domain-enlargement convergence studies; direct three-channel variational Fokker–Planck estimation in a compact 2-layer `SiLU` MLP; and a finite-sample dimensional scaling benchmark ($d = 4\text{--}32$) against exact analytical total dissipation.

---

## Repository Structure

```text
├── README.md                              # Project overview
├── README_REPRODUCE.md                    # Exact environment & verification commands
├── CITATION.cff                           # Machine-readable citation metadata
├── LICENSE                                # MIT License (code); CC BY 4.0 (manuscript)
├── paper/
│   ├── Manuscript_v4_Complete_EN.pdf      # Complete 18-page PDF (Main + SM)
│   ├── Manuscript_v4_Main_EN.pdf          # 8-page two-column main text
│   ├── Manuscript_v4_SM_EN.pdf            # 10-page standalone Supplemental Material
│   ├── main.tex                           # REVTeX 4.2 source (Main Text)
│   ├── supplement.tex                     # REVTeX 4.2 source (Supplemental Material)
│   ├── refs.bib                           # Complete 35-entry BibTeX database
│   ├── figures/                           # All 7 publication figures (PDF + PNG)
│   └── data/                              # Archived verification logs & derived .npz outputs
└── scripts/
    ├── verify_theorems.py                 # Analytical, 2D SDE breach, MP & 2D PDE checks
    ├── pde_saddle_convergence.py          # 2D nonlinear saddle PDE multi-grid convergence
    ├── mp_double_descent.py               # Marchenko-Pastur & Hessian-aligned diffusion
    ├── mlp_variational_benchmark.py       # Compact d=7 SiLU MLP variational 3-channel benchmark
    ├── ou_scaling_benchmark.py            # Medium-dimensional (d=4-32) OU scaling benchmark
    ├── ou_1d_verification.py              # 1D Gaussian OU machine-precision check (Table S1)
    ├── pde_annealing_1d.py                # 1D double-well annealing PDE (Fig. S1)
    ├── audit_manuscript.py                # Automated LaTeX/BibTeX/ref/label auditor
    ├── export_pdf.py                      # Single-source LaTeX -> PDF/Markdown compiler
    └── build_submission_packages.py       # Native REVTeX 4.2 arXiv & PRE tarball builder
```

---

## Quick Reproducibility

Install dependencies (`Python >= 3.10`, verified under Python `3.12.16`, NumPy `2.5.5`, PyTorch `2.15.0`):

```bash
pip install numpy scipy matplotlib torch
```

Run the self-contained verification scripts from the repository root (see [`README_REPRODUCE.md`](README_REPRODUCE.md) for full timings and native `revtex4-2` LaTeX build commands):

```bash
# 1. Analytical identities, S1.2 midpoint check, MP Thm 4A/4B, 2D SDE breach & 2D PDE checks (~2 min CPU)
python scripts/verify_theorems.py

# 2. 1D Gaussian OU machine-precision verification (Table S1, ~2 sec CPU)
python scripts/ou_1d_verification.py

# 3. 1D double-well thermal annealing PDE (Experiment 1, ~5 sec CPU)
python scripts/pde_annealing_1d.py

# 4. Medium-dimensional (d = 4-32) OU scaling benchmark (Table S4, ~40 sec)
python scripts/ou_scaling_benchmark.py

# 5. Full compact 2-layer SiLU MLP benchmark (262,144 trajectories, seed 2027) + Table S4 (~6 min MPS / ~15 min CPU)
python scripts/mlp_variational_benchmark.py
```

---

## AI Use Disclosure

The author conceived the research questions, theoretical framework, and study design, and takes full responsibility for the final mathematical arguments, code, data, and all scientific claims. Large language model tools—Google Gemini (Gemini 4.0 Neon via Antigravity) and OpenAI GPT (GPT 6.2 Sol)—were used to assist with symbolic algebra and derivation checks, counterexample search, numerical implementation, technical review, and English manuscript editing. Selected analytical examples, counterexamples, and numerical benchmarks were tested and reproduced using the archived verification scripts, while all mathematical proofs and revisions were reviewed and finalized by the author.

---

## Citation

```bibtex
@misc{liu2026finitetime,
  author    = {Weida Liu},
  title     = {Finite-Time Nonequilibrium Thermodynamics of Generalization and Memorization},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24710464},
  url       = {https://doi.org/10.5281/zenodo.24710464}
}
```

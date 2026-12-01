# Finite-Time Nonequilibrium Thermodynamics of Generalization and Memorization

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24710464.svg)](https://doi.org/10.5281/zenodo.24710464)

**Author:** Weida Liu (`liuweid95@gmail.com`) — *Independent Researcher*  
**Zenodo Concept DOI (always latest version):** [`10.5281/zenodo.24710464`](https://doi.org/10.5281/zenodo.24710464) (v3.0.0 Record: [`10.5281/zenodo.24710465`](https://doi.org/10.5281/zenodo.24710465))  
**Manuscript:** [Complete PDF (Main + Supplemental Material, 18 pp.)](paper/Manuscript_v3_Complete_EN.pdf) · [Main Text (8 pp.)](paper/Manuscript_v3_Main_EN.pdf) · [Supplemental Material (10 pp.)](paper/Manuscript_v3_SM_EN.pdf)  
**Target Venue:** *Physical Review E* (Regular Article) & arXiv (`cond-mat.stat-mech` / `cs.LG`)  
**Date:** December 1, 2026

---

## Overview

Stochastic learning dissipates entropy, yet total entropy production conflates productive generalization with sample-specific memorization. Analyzing the hierarchical three-level learning Markov chain

$$\Theta \longrightarrow S = (Z_1, \dots, Z_n) \longrightarrow W_t$$

under continuous-time overdamped Langevin / SGLD dynamics, this work develops a finite-time nonequilibrium thermodynamic theory separating marginalized transport, generalization, and memorization channels, and benchmarks all theoretical identities and bounds across conservative Fokker–Planck PDEs, nonlinear neural networks, and high-dimensional random-matrix regression.

### Principal Results

1. **Hierarchical Orthogonal Decomposition & Local vs. Path Rates (Theorem 1):**
   - Specializes the midpoint mutual-information framework to decompose total entropy production rate orthogonally into marginalized transport, generalization, and memorization channels: $\dot{\Sigma}_{\mathrm{tot}} = \dot{\Sigma}_{\mathrm{base}} + \dot{\Sigma}_{\mathrm{gen}} + \dot{\Sigma}_{\mathrm{memo}}$.
   - Establishes exact channel second laws ($\dot{I}_c = \dot{Q}_c - \dot{\Sigma}_c$), Fisher-information speed limits ($|\dot{I}_c|^2 \le \dot{\Sigma}_c D \mathcal{J}_c$), and clarifies via an exact solvable OU counterexample why the local one-step Itô start-point rate differs from the adapted Duncan–Kadota–Zakai–Ziv path-space mutual-information rate.
2. **Posterior-SDPI Efficiency Ceiling & Noncommuting Matrix Breach (Theorem 2):**
   - Proves pointwise and global ceilings $\eta_{\mathrm{gen}}(w,t) \le \rho_m^2(S;\Theta \mid W_t=w) \le \eta_{\chi^2}^\star(P_{\Theta|S})$ on data-dependent dissipation allocation under common scalar diffusion (saturated identically in a 1D three-level Gaussian OU learner).
   - Under arbitrary symmetric positive-definite (SPD) data-dependent diffusion $\mathbf{D}_S(w,t)$ with finite energy, proves global invariance under simultaneous congruence and **universal binary-task immunity** ($|\Theta|=2$) even for arbitrary noncommuting SPD diffusion.
   - For multiclass tasks ($|\Theta| \ge 3$) with noncommuting SPD diffusion, constructs explicit static and analytically solvable 2D dynamical SDE counterexamples ($\mathrm{cond}\approx 38.04$) breaching the scalar ceiling both instantaneously ($\eta_{\mathrm{gen}}(0^+) = 0.4534 > \eta_{\chi^2}^\star = 0.4442$, crossing at $t_{\mathrm{inst}} \approx 0.0741$) and cumulatively (crossing at $T_{\mathrm{cum}} \approx 0.1422$).
3. **Generalization-Gap Thermodynamic Accounting Identity (Theorem 3):**
   - Under isotropic gradient-driven dynamics, derives the exact identity
     $$\frac{\mathrm{d}}{\mathrm{d}t}\mathrm{gen}(t) = D(t)\dot{\Sigma}_{\mathrm{memo}}(t) + D(t)\dot{I}_{\mathrm{memo}}(t) + \dot{W}_{\mathrm{bias}}(t),$$
     yielding an exact two-mechanism accounting taxonomy for gap reduction (Mechanism 1: memorization erasure $D\dot{I}_{\mathrm{memo}}<0$; Mechanism 2: anti-aligned bias-flow work $\dot{W}_{\mathrm{bias}}<0$), together with its Riemannian Einstein-relation extension (Theorem 3B).
4. **Four-Level Marchenko–Pastur Regression & Hessian-Aligned Diffusion (Theorem 4):**
   - Separates the conditioned-design label-noise channel from the extensive covariate channel via a four-level filtration $\sigma(W_t)\subset\sigma(W_t,\Theta)\subset\sigma(W_t,\Theta,X)\subset\sigma(W_t,\Theta,X,Y)$.
   - Resolves finite-temperature null-space thermal flooding (Regime A) versus ridgeless minimum-norm double descent (Regime B, with two-sided uniform bounds across $\gamma=1$) and shows how Hessian-aligned diffusion $\mathbf{D}=D_0\hat{H}$ suppresses null-space flooding while generating a logarithmic dissipation cusp $\sim \sqrt{r\sigma^2/\tilde{D}_0}\ln|1-\gamma|^{-1}$ for positive active-mode initialization ratios $r>0$ (finite at $r=0$).
5. **Conservative PDE & Variational Neural-Network Benchmarks:**
   - Fixed-domain 2D conservative Chang–Cooper PDE (`65×85 → 129×169 → 257×337`, independent $\Delta t$ sweep down to `0.00125`, and 7-digit domain-enlargement check): Stage-2 gap drop accounted for by Mechanism 2 ($1.09\%$ grid discrepancy at `257×337`), $\eta_{\mathrm{gen}}$ reaching $95.8\%$ of $\eta_{\chi^2}^\star$.
   - Compact 2-layer `SiLU` MLP ($d=7$, `262,144` SGLD trajectories, seed `2027`) with variational Fokker–Planck velocity estimation, conditional 500-resample Dirichlet(1) Bayesian-bootstrap 95% CIs, paired Brownian-coupling Heun check ($|\Delta\mathrm{gen}| \le 5.6\times 10^{-6}$), and exact-timestamp Theorem 3A tracking ($r = 0.99987$, $0.83\%$ integrated error).
   - Medium-dimensional ($d = 4, 8, 16, 32$) finite-sample benchmark against exact analytical total dissipation and 131,072-sample float64 Monte Carlo references with exact stratified SEs.

---

## Repository Structure

```text
├── README.md                              # Project overview
├── README_REPRODUCE.md                    # Exact environment & verification commands
├── CITATION.cff                           # Machine-readable citation metadata
├── LICENSE                                # MIT License (code); CC BY 4.0 (manuscript)
├── paper/
│   ├── Manuscript_v3_Complete_EN.pdf      # Complete 18-page PDF (Main + SM)
│   ├── Manuscript_v3_Main_EN.pdf          # 8-page PRE Regular Article main text
│   ├── Manuscript_v3_SM_EN.pdf            # 10-page standalone Supplemental Material
│   ├── main.tex                           # REVTeX 4.2 source (Main Text)
│   ├── supplement.tex                     # REVTeX 4.2 source (Supplemental Material)
│   ├── refs.bib                           # Complete 35-entry BibTeX database
│   ├── figures/                           # All 7 publication figures (PDF + PNG)
│   └── data/                              # Archived verification logs & derived .npz outputs
└── lab/
    ├── verify_revision_v3.py              # Analytical, SDE breach, MP & 2D PDE verifications
    ├── exp3c_v3_fixed.py                  # d=7 SiLU MLP, paired Heun & Table S4 benchmark
    ├── verify_3level_ou.py                # 1D Gaussian OU machine-precision check (Table S1)
    ├── exp1_nonlinear_fokker_planck.py    # 1D double-well annealing PDE (Fig. S1)
    ├── sprint31_mp_and_anisotropic_sgd.py # MP & Hessian-aligned diffusion figures
    ├── sprint32_exp3a_convergence.py      # Exp 3A PDE convergence suite
    ├── audit_prl_manuscript.py            # Automated LaTeX/BibTeX/ref/label auditor
    ├── export_v3_pdf.py                   # Single-source LaTeX -> PDF/Markdown compiler
    └── build_submission_packages.py       # Native REVTeX 4.2 arXiv & PRE tarball builder
```

---

## Quick Reproducibility

Install dependencies (`Python >= 3.10`, verified under Python `3.12.16`, NumPy `2.5.5`, PyTorch `2.15.0`):

```bash
pip install numpy scipy matplotlib torch
```

Run the core self-contained verification scripts from the repository root (see [`README_REPRODUCE.md`](README_REPRODUCE.md) for full timings and native `revtex4-2` LaTeX build commands):

```bash
# 1. Analytical identities, S1.2 Gaussian midpoint check, MP Thm 4A/4B, 2D SDE breach, and Exp 3A PDE checks (~2 min CPU)
python lab/verify_revision_v3.py

# 2. 1D Gaussian OU machine-precision verification (Table S1, ~2 sec CPU)
python lab/verify_3level_ou.py

# 3. 1D double-well thermal annealing PDE (Experiment 1, ~5 sec CPU)
python lab/exp1_nonlinear_fokker_planck.py

# 4. Paired Brownian-coupling Heun check + Table S4 stratified SE benchmark (~45 sec)
python lab/exp3c_v3_fixed.py --only-r3-updates

# 5. Full Experiment 3C (d=7 SiLU MLP, 262,144 trajectories, seed 2027) + Table S4 (~6 min MPS / ~15 min CPU)
python lab/exp3c_v3_fixed.py
```

---

## Acknowledgments & AI-Assistance Disclosure

The author conceived the research questions, physical framework, and study design and takes full responsibility for all scientific claims, mathematical derivations, numerical implementations, and conclusions reported in this work. Large language model assistants (Google Gemini and OpenAI GPT) were used as computational and editorial tools to assist with symbolic derivation checks, numerical scripting, independent code auditing, adversarial review of proofs, and English manuscript editing; every theoretical statement, counterexample, and numerical result was independently verified and reproduced via the archived verification suite.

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

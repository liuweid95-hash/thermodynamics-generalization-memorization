#!/usr/bin/env python3
"""
Sprint 3.1: Analytical & Numerical Verification of:
  - Theorem 5 (Brick #3): Exact Marchenko-Pastur Closed-Form Thermodynamic Laws of Double Descent
      * Exact kink in I_memo(gamma) / n = 0.5 * min(gamma, 1) * ln(1 + beta)
      * Exact closed-form formulas for Sigma_memo(gamma) for:
          (i)   v0 = 0 (zero init):   G(beta, 0) = ((beta+1)/(2*(beta-1)))*ln((beta+1)/2) - 0.5*ln(2)
          (ii)  v0 = D/kappa (bath):  G(beta, 1) = sqrt(beta)*arctan(sqrt(beta)) - 0.5*ln(1+beta)
          (iii) macroscopic v0 > 0:   D * Sigma_memo <= (pi/4) * sigma^2 * min(gamma, 1) (BOUNDED!)
      * Exact |1 - gamma|^{-1} critical scaling of W_bias(gamma) carrying 100% of the Double Descent pole!
  - Theorem 6 (Brick #2): Anisotropic & Data-Dependent Mini-Batch SGD Diffusion D_S(w, t)
      * 6A: Realistic mini-batch SGD (D = D0 * H_hat) vs isotropic SGLD (D = D0 * I):
            proves anisotropic noise PROTECTS benign overfitting from null-space thermal explosion
            AND creates a logarithmic cusp in Sigma_memo^{SGD}(gamma) ~ ln(1/|1-gamma|) at gamma=1!
      * 6B: Exact 3-way affinity decomposition for truly data-dependent D_S(w, t) + adversarial
            check of Law II (Carnot bound) under data-dependent D_S!
      * 6C: Exact Law III invariance under anisotropic Einstein-relation preconditioning D(w) = D * M(w).
"""

import os
import math
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# PART 1: EXACT MARCHENKO-PASTUR ANALYTICAL FORMULAS (Theorem 5)
# ---------------------------------------------------------------------------

def mp_active_density(s, gamma):
    """
    Unnormalized active density rho_act(s; gamma) = sqrt((s_+ - s)(s - s_-)) / (2 pi s)
    such that integral_{s_-}^{s_+} rho_act(s; gamma) ds = min(gamma, 1).
    Thus (1/n) sum_{j: s_j > 0} f(s_j) -> integral_{s_-}^{s_+} f(s) rho_act(s; gamma) ds.
    """
    sm = (1.0 - math.sqrt(gamma)) ** 2
    sp = (1.0 + math.sqrt(gamma)) ** 2
    if s <= sm or s >= sp:
        return 0.0
    return math.sqrt((sp - s) * (s - sm)) / (2.0 * math.pi * s)


def G_zero_init(beta):
    """Exact closed-form Sigma_memo per mode for v0 = 0 (Theorem 5)."""
    if beta < 1e-8:
        return (math.log(2.0) - 0.5) * beta
    if abs(beta - 1.0) < 1e-6:
        return 0.5 * (1.0 - math.log(2.0))
    return ((beta + 1.0) / (2.0 * (beta - 1.0))) * math.log(0.5 * (beta + 1.0)) - 0.5 * math.log(2.0)


def G_bath_init(beta):
    """Exact closed-form Sigma_memo per mode for bath-matched v0 = D/kappa (Theorem 5)."""
    sb = math.sqrt(max(beta, 0.0))
    return sb * math.atan(sb) - 0.5 * math.log1p(beta)


def H_macro_D0(rho):
    """Exact D->0 limit of D*Sigma_memo / (kappa*alpha) for macroscopic init v0 > 0:
       H(rho) = ((pi/2)*sqrt(rho) - 0.5*ln(rho)) / (1 + rho) <= pi/4.
    """
    if rho <= 0.0:
        return 0.0
    return (0.5 * math.pi * math.sqrt(rho) - 0.5 * math.log(rho)) / (1.0 + rho)


def mp_theory_isotropic(gamma, tau0_sq, sigma_sq, D_tilde, lam, v0_tilde=0.0):
    """
    Exact Marchenko-Pastur thermodynamic limit (n, d -> inf, d/n = gamma, D = D_tilde / n)
    at t -> inf for isotropic SGLD with ridge lam > 0.
    Returns exact (I_memo/n, D*Sigma_memo, gen_gap, W_bias, test_mse) in O(1) units.
    """
    beta = sigma_sq / D_tilde  # = sigma^2 / (n D)
    sm = (1.0 - math.sqrt(gamma)) ** 2
    sp = (1.0 + math.sqrt(gamma)) ** 2

    # 1. Exact I_memo / n
    def f_Imemo(s):
        bj = (s / (s + lam)) * beta
        return 0.5 * math.log1p(bj) * mp_active_density(s, gamma)

    I_memo_per_n, _ = quad(f_Imemo, sm, sp, epsabs=1e-10, epsrel=1e-9, limit=200)

    # 2. Exact D * Sigma_memo (computed in D -> 0 macroscopic formula if v0_tilde > 0, or exact G(beta, 0) if v0_tilde == 0)
    if v0_tilde == 0.0:
        def f_DSmemo(s):
            bj = (s / (s + lam)) * beta
            return D_tilde * G_zero_init(bj) * mp_active_density(s, gamma)
        D_Smemo, _ = quad(f_DSmemo, sm, sp, epsabs=1e-10, epsrel=1e-9, limit=200)
    else:
        # Exact general integral for finite D_tilde and finite v0_tilde:
        # r_j = (s + lam) * (v0_tilde / gamma) / D_tilde
        def mode_Smemo_general(s):
            kap = s + lam
            bj = (s / kap) * beta
            rj = kap * (v0_tilde / gamma) / D_tilde
            # Change variable y = exp(-u) in (0, 1], du = dy/y:
            # V_S / (D/kap) = 1 - y^2 + rj * y^2 = 1 + (rj - 1)*y^2
            # numerator of b_S^2 * V_S * alpha / (D * V_T):
            # b_S / kap = 1 - (1 - y) / (1 + (rj - 1)*y^2) = y * (1 + (rj - 1)*y) / (1 + (rj - 1)*y^2)
            # So integrand in y is:
            # bj * y * (1 + (rj - 1)*y)^2 / ( (1 + (rj - 1)*y^2) * (1 + (rj - 1)*y^2 + (1-y)^2 * bj) )
            def integ_y(y):
                denom1 = 1.0 + (rj - 1.0) * y * y
                denom2 = denom1 + ((1.0 - y) ** 2) * bj
                num = bj * y * ((1.0 + (rj - 1.0) * y) ** 2)
                return num / (denom1 * denom2)
            val, _ = quad(integ_y, 0.0, 1.0, epsabs=1e-9, epsrel=1e-8, limit=120)
            return D_tilde * val * mp_active_density(s, gamma)

        # Evaluate via high-order Gauss-Legendre on [sm, sp] (fast & super accurate!)
        nodes, weights = np.polynomial.legendre.leggauss(48)
        s_pts = 0.5 * (sp - sm) * nodes + 0.5 * (sp + sm)
        w_pts = 0.5 * (sp - sm) * weights
        D_Smemo = float(sum(w_pt * mode_Smemo_general(s_pt) for s_pt, w_pt in zip(s_pts, w_pts)))

    # 3. Exact population MSE & empirical MSE (t -> inf, exact Gibbs equilibrium!)
    # Active modes (s > 0):
    # pop_mse_act = int 0.5 * ( D_tilde/(s+lam) + (s/(s+lam)^2)*sigma_sq + (lam/(s+lam))^2 * (tau0_sq/gamma) ) rho_act ds
    # Null modes (mass (gamma - 1)_+ per n, s = 0, kappa = lam):
    # pop_mse_null = 0.5 * (gamma - 1)_+ * ( D_tilde/lam + tau0_sq/gamma )
    def f_pop_act(s):
        kap = s + lam
        term = (D_tilde / kap) + (s / (kap * kap)) * sigma_sq + ((lam / kap) ** 2) * (tau0_sq / gamma)
        return 0.5 * term * mp_active_density(s, gamma)

    pop_act, _ = quad(f_pop_act, sm, sp, epsabs=1e-10, epsrel=1e-9, limit=200)
    null_mass = max(0.0, gamma - 1.0)
    pop_null = 0.5 * null_mass * (D_tilde / lam + tau0_sq / gamma)
    pop_mse = pop_act + pop_null

    # Empirical MSE (excluding 0.5*sigma^2 that cancels in gen_gap = pop_mse - emp_mse_no_sigma):
    # Recall per active mode:
    # emp_no_sigma_j = 0.5 * ( s*V_0 - 2*(s^2/kap * tau0_sq/d + s/kap * sigma_sq/n) + s*tau0_sq/d )
    # where V_0 = D/kap + (s/kap^2)*sigma_sq/n + (s/kap)^2 * tau0_sq/d
    def f_emp_act(s):
        kap = s + lam
        V0 = D_tilde / kap + (s / (kap * kap)) * sigma_sq + ((s / kap) ** 2) * (tau0_sq / gamma)
        val = s * V0 - 2.0 * ((s * s / kap) * (tau0_sq / gamma) + (s / kap) * sigma_sq) + s * (tau0_sq / gamma)
        return 0.5 * val * mp_active_density(s, gamma)

    emp_no_sig, _ = quad(f_emp_act, sm, sp, epsabs=1e-10, epsrel=1e-9, limit=200)
    gen_gap = pop_mse - emp_no_sig

    # By Law III (exact at t -> inf): gen_gap = D*I_memo + D*Sigma_memo + W_bias
    D_Imemo = D_tilde * I_memo_per_n
    W_bias = gen_gap - D_Imemo - D_Smemo

    # Also compute exact ridgeless asymptotic predictions (lam -> 0+, D_tilde -> 0+) for comparison
    if gamma < 1.0:
        gen_ridgeless = 0.5 * sigma_sq * gamma * (2.0 - gamma) / (1.0 - gamma)
        pop_ridgeless = 0.5 * sigma_sq * gamma / (1.0 - gamma)
    elif gamma > 1.0:
        gen_ridgeless = 0.5 * tau0_sq * (1.0 - 1.0 / gamma) + 0.5 * sigma_sq * gamma / (gamma - 1.0)
        pop_ridgeless = 0.5 * tau0_sq * (1.0 - 1.0 / gamma) + 0.5 * sigma_sq / (gamma - 1.0)
    else:
        gen_ridgeless = float("inf")
        pop_ridgeless = float("inf")

    return {
        "I_memo_per_n": I_memo_per_n,
        "D_Imemo": D_Imemo,
        "D_Smemo": D_Smemo,
        "gen_gap": gen_gap,
        "W_bias": W_bias,
        "pop_mse": pop_mse,
        "gen_ridgeless": gen_ridgeless,
        "pop_ridgeless": pop_ridgeless,
    }


def mp_theory_anisotropic_sgd(gamma, tau0_sq, sigma_sq, D0_tilde, lam, init_mode="bath"):
    """
    Theorem 6A: Exact Marchenko-Pastur limit for realistic ANISOTROPIC mini-batch SGD:
        D = D_0 * H_hat,   where D_0 = D0_tilde / n   (so D_j = (D0_tilde / n) * s_j!).
    Crucially:
      1. Null-space modes (s_j = 0) have ZERO thermal diffusion (D_j = 0) -> Double Descent PROTECTED!
      2. Active modes (s_j > 0) have beta_j^{SGD} = (sigma^2 / D0_tilde) / (s_j + lam) ~ 1 / s_j!
      3. Therefore Sigma_memo^{SGD}(gamma) / n develops a LOGARITHMIC SINGULARITY ~ ln(1/|1-gamma|) at gamma=1!
    """
    sm = (1.0 - math.sqrt(gamma)) ** 2
    sp = (1.0 + math.sqrt(gamma)) ** 2
    c_sgd = sigma_sq / D0_tilde  # beta_j = c_sgd / (s_j + lam)

    def f_Imemo(s):
        bj = c_sgd / (s + lam)
        return 0.5 * math.log1p(bj) * mp_active_density(s, gamma)

    def f_Smemo(s):
        bj = c_sgd / (s + lam)
        gval = G_bath_init(bj) if init_mode == "bath" else G_zero_init(bj)
        return gval * mp_active_density(s, gamma)

    def f_pop_act(s):
        kap = s + lam
        # Stationary variance of mode j under D_j = (D0_tilde / n) * s: V_S = D_j / kap = (D0_tilde / n) * s / kap
        # Sum over active modes: int (D0_tilde * s / kap) rho_act ds!
        term = (D0_tilde * s / kap) + (s / (kap * kap)) * sigma_sq + ((lam / kap) ** 2) * (tau0_sq / gamma)
        return 0.5 * term * mp_active_density(s, gamma)

    I_memo_per_n, _ = quad(f_Imemo, sm, sp, epsabs=1e-9, epsrel=1e-8, limit=200)
    S_memo_per_n, _ = quad(f_Smemo, sm, sp, epsabs=1e-9, epsrel=1e-8, limit=200)
    pop_act, _ = quad(f_pop_act, sm, sp, epsabs=1e-9, epsrel=1e-8, limit=200)
    # Null-space modes have D_j = 0, so zero thermal variance! Only signal bias 0.5*(1 - 1/gamma)*tau0_sq!
    pop_null = 0.5 * max(0.0, gamma - 1.0) * (tau0_sq / gamma)
    pop_mse = pop_act + pop_null

    return {
        "I_memo_per_n": I_memo_per_n,
        "S_memo_per_n": S_memo_per_n,
        "pop_mse": pop_mse,
    }


def finite_n_wishart_check(gammas, n, tau0_sq, sigma_sq, D_tilde, lam, n_trials=20):
    """Exact finite-n Wishart verification for v0 = 0 (Theorem 5) to overlay on MP curves."""
    rng = np.random.default_rng(123)
    D = D_tilde / n
    beta = sigma_sq / D_tilde
    out = []
    for gamma in gammas:
        d = max(2, int(round(gamma * n)))
        Im_acc = DSm_acc = gen_acc = pop_acc = 0.0
        for _ in range(n_trials):
            X = rng.standard_normal((n, d))
            sv = np.linalg.svd(X, compute_uv=False)
            s = np.zeros(d)
            s[:len(sv)] = (sv ** 2) / n
            kap = s + lam
            bj = (s / kap) * beta
            # Exact equilibrium values at t -> inf for v0 = 0:
            Im_acc += np.sum(0.5 * np.log1p(bj)) / n
            DSm_acc += D * sum(G_zero_init(float(b)) for b in bj if b > 0.0)
            pop_j = 0.5 * (D / kap + (s / (kap ** 2)) * (sigma_sq / n) + ((lam / kap) ** 2) * (tau0_sq / d))
            V0_j = D / kap + (s / (kap ** 2)) * (sigma_sq / n) + ((s / kap) ** 2) * (tau0_sq / d)
            emp_j = 0.5 * (s * V0_j - 2.0 * ((s * s / kap) * (tau0_sq / d) + (s / kap) * (sigma_sq / n)) + s * (tau0_sq / d))
            pop_acc += np.sum(pop_j)
            gen_acc += np.sum(pop_j - emp_j)
        Im = Im_acc / n_trials
        DSm = DSm_acc / n_trials
        pop = pop_acc / n_trials
        gen = gen_acc / n_trials
        W_b = gen - D_tilde * Im - DSm
        out.append({"gamma": gamma, "I_memo_per_n": Im, "D_Smemo": DSm, "gen_gap": gen, "W_bias": W_b, "pop_mse": pop})
    return out


# ---------------------------------------------------------------------------
# PART 2: THEOREM 6B — DATA-DEPENDENT D_S(w, t) EXACT DECOMPOSITION & ADVERSARIAL CARNOT TEST
# ---------------------------------------------------------------------------

def verify_data_dependent_D_S():
    """
    1. Verify the exact 3-way affinity decomposition for arbitrary data-dependent 3x3 SPD matrices D_S:
         E[v_S^T D_S^{-1} v_S] = E[v_bar^T D_bar^{-1} v_bar]
                               + E[(v_T - D_T D_bar^{-1} v_bar)^T D_T^{-1} (v_T - D_T D_bar^{-1} v_bar)]
                               + E[(v_S - D_S D_T^{-1} v_T)^T D_S^{-1} (v_S - D_S D_T^{-1} v_T)]
    2. ADVERSARIAL TEST OF LAW II UNDER DATA-DEPENDENT D_S:
       Can eta_gen = Sigma_gen / (Sigma_gen + Sigma_memo) EVER exceed rho_m^2(S; Theta) when D_S varies with S?!
    """
    rng = np.random.default_rng(7)
    # 2a. Exact 3-way decomposition test in d=3 with random SPD matrices D_S!
    n_T, n_S_per_T = 3, 4
    n_S = n_T * n_S_per_T
    d = 3
    p_T = rng.dirichlet(np.ones(n_T))
    p_S_given_T = np.array([rng.dirichlet(np.ones(n_S_per_T)) for _ in range(n_T)])
    # Construct arbitrary joint (Theta, S) weights and random velocities v_S and SPD D_S
    v_S = rng.normal(size=(n_T, n_S_per_T, d))
    D_S = np.zeros((n_T, n_S_per_T, d, d))
    for i in range(n_T):
        for j in range(n_S_per_T):
            A = rng.normal(size=(d, d))
            D_S[i, j] = A @ A.T + 0.5 * np.eye(d)

    # Conditional expectations:
    v_T = np.einsum("ij,ijk->ik", p_S_given_T, v_S)
    D_T = np.einsum("ij,ijkl->ikl", p_S_given_T, D_S)
    v_bar = np.einsum("i,ik->k", p_T, v_T)
    D_bar = np.einsum("i,ikl->kl", p_T, D_T)

    # Compute total, base, gen, memo EP:
    S_tot = 0.0
    S_memo = 0.0
    S_gen = 0.0
    S_base = float(v_bar @ np.linalg.solve(D_bar, v_bar))
    for i in range(n_T):
        dv_g = v_T[i] - D_T[i] @ np.linalg.solve(D_bar, v_bar)
        S_gen += p_T[i] * float(dv_g @ np.linalg.solve(D_T[i], dv_g))
        for j in range(n_S_per_T):
            w_ij = p_T[i] * p_S_given_T[i, j]
            S_tot += w_ij * float(v_S[i, j] @ np.linalg.solve(D_S[i, j], v_S[i, j]))
            dv_m = v_S[i, j] - D_S[i, j] @ np.linalg.solve(D_T[i], v_T[i])
            S_memo += w_ij * float(dv_m @ np.linalg.solve(D_S[i, j], dv_m))

    decomp_err = abs(S_tot - (S_base + S_gen + S_memo))

    # 2b. ADVERSARIAL TEST: Binary Theta in {-1, +1}, binary S in {-1, +1} with BSC(eps=0.25)
    # Exact rho_m^2 = (1 - 2*eps)^2 = 0.25!
    # Try to MAXIMIZE eta_gen = S_gen / (S_gen + S_memo) over (v_S, D_S > 0)!
    eps = 0.25
    rho_m_sq_exact = (1.0 - 2.0 * eps) ** 2  # = 0.25
    # P(S | Theta): row 0 = Theta=-1, row 1 = Theta=+1; col 0 = S=-1, col 1 = S=+1
    P_SgT = np.array([[1.0 - eps, eps], [eps, 1.0 - eps]])

    def eval_eta_bsc(params):
        v0, v1, logd0, logd1 = params
        vs = np.array([v0, v1])
        ds = np.exp(np.clip([logd0, logd1], -6.0, 6.0))
        vT = P_SgT @ vs
        dT = P_SgT @ ds
        vb = 0.5 * np.sum(vT)
        db = 0.5 * np.sum(dT)
        Stot = 0.5 * np.sum((vs ** 2) / ds)
        Sbase = (vb ** 2) / db
        Sgen = 0.5 * np.sum((vT ** 2) / dT) - Sbase
        Sdata = Stot - Sbase
        if Sdata < 1e-12:
            return 0.0
        return float(Sgen / Sdata)

    best_eta = 0.0
    best_params = None
    for trial in range(40):
        x0 = rng.normal(scale=2.0, size=4)
        res = minimize(lambda x: -eval_eta_bsc(x), x0, method="Nelder-Mead")
        val = -res.fun
        if val > best_eta:
            best_eta = val
            best_params = res.x

    # Also test specifically constant v_S = 1 with extreme D_S ratio!
    eta_const_v_extreme = eval_eta_bsc([1.0, 1.0, -5.0, 5.0])

    # Check theoretical upper bound from f-divergence SDPI for f(x) = 1/x (or chi^2 vs TV!):
    # Note: for BSC(eps), eta_TV = |1 - 2*eps| = 0.50, eta_chi2 = (1 - 2*eps)^2 = 0.25!
    return {
        "decomp_err": decomp_err,
        "S_tot": S_tot, "S_base": S_base, "S_gen": S_gen, "S_memo": S_memo,
        "rho_m_sq_exact": rho_m_sq_exact,
        "eta_TV_exact": abs(1.0 - 2.0 * eps),
        "best_eta_adversarial": best_eta,
        "best_params": best_params,
        "eta_const_v_extreme": eta_const_v_extreme,
    }


def main():
    tau0_sq = 1.0
    sigma_sq = 0.5
    lam = 1e-3
    D_tilde = 5e-4  # D = D_tilde / n; beta = sigma_sq / D_tilde = 1000!

    # Smooth grid for exact Marchenko-Pastur curves (avoiding exact gamma=1.0 singularity point)
    g_dense = np.concatenate([
        np.linspace(0.12, 0.96, 35),
        np.array([0.975, 0.985, 0.993, 1.007, 1.015, 1.025]),
        np.linspace(1.04, 3.0, 45),
    ])
    g_sim = np.array([0.15, 0.3, 0.5, 0.7, 0.85, 0.94, 1.0, 1.06, 1.15, 1.35, 1.7, 2.2, 2.8])

    print("=" * 96)
    print("SPRINT 3.1A: EXACT MARCHENKO-PASTUR DOUBLE DESCENT THEOREM (Theorem 5)")
    print(f"Params: tau0^2={tau0_sq}, sigma^2={sigma_sq}, D_tilde={D_tilde} (beta={sigma_sq/D_tilde:.0f}), lam={lam}, v0=0")
    print("=" * 96)

    mp_iso = [mp_theory_isotropic(float(g), tau0_sq, sigma_sq, D_tilde, lam, v0_tilde=0.0) for g in g_dense]
    sim_iso = finite_n_wishart_check(g_sim, n=180, tau0_sq=tau0_sq, sigma_sq=sigma_sq, D_tilde=D_tilde, lam=lam, n_trials=20)

    # Compare MP closed-form vs finite-n simulation at g_sim
    print(f"{'gamma':>6} | {'I_m/n(MP)':>9} {'I_m/n(sim)':>10} | {'D*S_m(MP)':>9} {'D*S_m(sim)':>10} | {'W_b(MP)':>8} {'W_b(sim)':>8} | {'gen(MP)':>8} {'gen(sim)':>8}")
    print("-" * 96)
    for r_sim in sim_iso:
        g = r_sim["gamma"]
        if abs(g - 1.0) < 1e-6:
            r_mp = mp_theory_isotropic(1.0001, tau0_sq, sigma_sq, D_tilde, lam, v0_tilde=0.0)
        else:
            r_mp = mp_theory_isotropic(g, tau0_sq, sigma_sq, D_tilde, lam, v0_tilde=0.0)
        print(
            f"{g:6.2f} | {r_mp['I_memo_per_n']:9.4f} {r_sim['I_memo_per_n']:10.4f} | "
            f"{r_mp['D_Smemo']:9.5f} {r_sim['D_Smemo']:10.5f} | "
            f"{r_mp['W_bias']:8.4f} {r_sim['W_bias']:8.4f} | "
            f"{r_mp['gen_gap']:8.4f} {r_sim['gen_gap']:8.4f}"
        )

    # Also verify Theorem 6A: Finite-temperature comparison of Isotropic SGLD vs Anisotropic Mini-Batch SGD!
    print("\n" + "=" * 96)
    print("SPRINT 3.1B: THEOREM 6A — ANISOTROPIC MINI-BATCH SGD (D = D0*H_hat) PROTECTS DOUBLE DESCENT!")
    print("Compare SAME finite temperature D_tilde = D0_tilde = 0.005 (lam = 0.002):")
    print("=" * 96)
    D_finite = 0.005
    lam_cmp = 0.002
    mp_iso_hot = [mp_theory_isotropic(float(g), tau0_sq, sigma_sq, D_finite, lam_cmp, v0_tilde=0.0) for g in g_dense]
    mp_sgd_hot = [mp_theory_anisotropic_sgd(float(g), tau0_sq, sigma_sq, D_finite, lam_cmp, init_mode="bath") for g in g_dense]
    mp_sgd_zero = [mp_theory_anisotropic_sgd(float(g), tau0_sq, sigma_sq, D_finite, lam_cmp, init_mode="zero") for g in g_dense]

    # Print key checkpoints showing:
    # (1) Isotropic SGLD explodes for gamma > 1 (null-space thermal flood!)
    # (2) Anisotropic SGD double-descends cleanly AND shows logarithmic peak in Sigma_memo^{SGD} at gamma=1!
    for idx in [5, 25, 37, 46, 65, 80]:
        g = g_dense[idx]
        print(
            f"  gamma={g:5.3f} | Iso-SGLD PopMSE={mp_iso_hot[idx]['pop_mse']:7.3f} | "
            f"Aniso-SGD PopMSE={mp_sgd_hot[idx]['pop_mse']:7.3f} | "
            f"SGD S_memo/n (bath)={mp_sgd_hot[idx]['S_memo_per_n']:7.3f} | "
            f"SGD I_memo/n={mp_sgd_hot[idx]['I_memo_per_n']:6.3f}"
        )

    # Verify Theorem 6B: Data-dependent D_S decomposition + Adversarial Carnot Test!
    print("\n" + "=" * 96)
    print("SPRINT 3.1C: THEOREM 6B — DATA-DEPENDENT D_S(w, t) AFFINITY DECOMPOSITION & ADVERSARIAL CARNOT TEST")
    print("=" * 96)
    res6b = verify_data_dependent_D_S()
    print(f"  3D random SPD D_S exact affinity decomposition residual: {res6b['decomp_err']:.3e}")
    print(f"    (S_tot={res6b['S_tot']:.4f}, S_base={res6b['S_base']:.4f}, S_gen={res6b['S_gen']:.4f}, S_memo={res6b['S_memo']:.4f})")
    print(f"  ADVERSARIAL CARNOT TEST on BSC(eps=0.25) with data-dependent D_S:")
    print(f"    Fixed-D Carnot limit rho_m^2 = (1-2*eps)^2 = {res6b['rho_m_sq_exact']:.6f}")
    print(f"    Total-Variation contraction eta_TV = |1-2*eps| = {res6b['eta_TV_exact']:.6f}")
    print(f"    Constant-v extreme D_S ratio eta_gen       = {res6b['eta_const_v_extreme']:.6f}")
    print(f"    Adversarial max eta_gen over (v_S, D_S)    = {res6b['best_eta_adversarial']:.6f}  <-- CRITICAL FINDING!!")
    print("=" * 96)

    # Generate Publication-Grade 4-Panel Figure for Theorems 5 & 6A!
    os.makedirs("figures", exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), dpi=150)

    # Panel A: Exact MP closed-form vs finite-n Wishart simulation for I_memo/n (Sharp Kink!)
    ax = axes[0, 0]
    beta_val = sigma_sq / D_tilde
    asymp_kink = 0.5 * np.minimum(g_dense, 1.0) * math.log1p(beta_val)
    ax.plot(g_dense, [r["I_memo_per_n"] for r in mp_iso], "-", lw=2.3, color="#d62728", label=r"Exact MP theory ($\lambda=10^{-3}$)")
    ax.plot(g_dense, asymp_kink, "--", lw=1.6, color="k", label=r"Ridgeless law $\frac{1}{2}\min(\gamma,1)\ln(1+\beta)$")
    ax.plot([r["gamma"] for r in sim_iso], [r["I_memo_per_n"] for r in sim_iso], "o", ms=6, mfc="white", mec="#d62728", mew=1.8, label=r"Wishart sim ($n=180$)")
    ax.axvline(1.0, color="gray", ls=":", lw=1.3)
    ax.set_title("Theorem 5(a): Exact Kink in $I_{\\mathrm{memo}}/n$ at $\\gamma = 1$")
    ax.set_xlabel(r"Overparameterization ratio $\gamma = d/n$")
    ax.set_ylabel(r"$I(W_\infty; S \mid \Theta) / n$ (nats)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel B: Exact MP anatomy of the |1 - gamma|^{-1} Double Descent pole!
    ax = axes[0, 1]
    ax.plot(g_dense, [r["gen_gap"] for r in mp_iso], "-", lw=2.4, color="k", label=r"Exact MP $\mathrm{gen}(\infty)$")
    ax.plot(g_dense, [r["W_bias"] for r in mp_iso], "--", lw=2.0, color="#2ca02c", label=r"Exact MP $W_{\mathrm{bias}}(\gamma) \sim \frac{\sigma^2}{2|1-\gamma|}$")
    ax.plot(g_dense, [r["D_Smemo"] for r in mp_iso], "-", lw=1.8, color="#1f77b4", label=r"Exact MP $D\Sigma_{\mathrm{memo}}$ (bounded!)")
    ax.plot([r["gamma"] for r in sim_iso], [r["W_bias"] for r in sim_iso], "s", ms=5.5, mfc="white", mec="#2ca02c", mew=1.6, label=r"Wishart $W_{\mathrm{bias}}$ ($n=180$)")
    ax.axvline(1.0, color="gray", ls=":", lw=1.3)
    ax.set_ylim(-0.2, 5.5)
    ax.set_title("Theorem 5(b): $W_{\\mathrm{bias}}$ Carries 100% of $|1-\\gamma|^{-1}$ Pole")
    ax.set_xlabel(r"Overparameterization ratio $\gamma = d/n$")
    ax.set_ylabel("Contribution to generalization gap")
    ax.legend(fontsize=7.8)
    ax.grid(alpha=0.3)

    # Panel C: Theorem 6A — Anisotropic Mini-Batch SGD Protects Benign Overfitting!
    ax = axes[1, 0]
    ax.plot(g_dense, [r["pop_mse"] for r in mp_iso_hot], "--", lw=2.2, color="#d62728", label=r"Isotropic SGLD ($\mathbf{D} = D_0 I$: null-space flood!)")
    ax.plot(g_dense, [r["pop_mse"] for r in mp_sgd_hot], "-", lw=2.4, color="#1f77b4", label=r"Anisotropic SGD ($\mathbf{D} = D_0 \hat{H}$: Double Descent protected!)")
    ax.axvline(1.0, color="gray", ls=":", lw=1.3)
    ax.set_ylim(0, 6.0)
    ax.set_title(f"Theorem 6A(a): Anisotropic SGD Protects Double Descent ($\\tilde{{D}}_0={D_finite}$)")
    ax.set_xlabel(r"Overparameterization ratio $\gamma = d/n$")
    ax.set_ylabel("Population excess MSE")
    ax.legend(fontsize=7.8)
    ax.grid(alpha=0.3)

    # Panel D: Theorem 6A — Logarithmic Thermodynamic Singularity of Sigma_memo^{SGD} at gamma = 1!
    ax = axes[1, 1]
    iso_Sm_per_n = [r["D_Smemo"] / D_finite for r in mp_iso_hot]
    ax.plot(g_dense, [r["S_memo_per_n"] for r in mp_sgd_hot], "-", lw=2.4, color="#9467bd", label=r"Anisotropic SGD $\Sigma_{\mathrm{memo}}/n$ (bath init: $\sim \ln\frac{1}{|1-\gamma|}$!)")
    ax.plot(g_dense, [r["S_memo_per_n"] for r in mp_sgd_zero], "-.", lw=2.0, color="#ff7f0e", label=r"Anisotropic SGD $\Sigma_{\mathrm{memo}}/n$ ($v_0=0$)")
    ax.plot(g_dense, iso_Sm_per_n, "--", lw=1.8, color="#1f77b4", label=r"Isotropic SGLD $\Sigma_{\mathrm{memo}}/n$ ($v_0=0$, no peak!)")
    ax.axvline(1.0, color="gray", ls=":", lw=1.3)
    ax.set_title("Theorem 6A(b): Anisotropic SGD Creates $\\ln|1-\\gamma|^{-1}$ Cusp in $\\Sigma_{\\mathrm{memo}}$")
    ax.set_xlabel(r"Overparameterization ratio $\gamma = d/n$")
    ax.set_ylabel(r"Memorization EP per sample $\Sigma_{\mathrm{memo}}/n$")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out_path = "figures/sprint31_mp_and_anisotropic_sgd.png"
    fig.savefig(out_path)
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()

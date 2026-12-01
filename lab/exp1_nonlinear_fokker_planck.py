#!/usr/bin/env python3
"""
Experiment 1: Exact Non-Gaussian, Non-Convex 1D Fokker-Planck PDE Verification
of the Four Laws of Generalization Thermodynamics.

Physical Model:
  - True binary law: Theta in {-1, +1}, P(Theta=+1) = 0.5
  - Finite noisy dataset: n i.i.d. binary labels Z_i in {-1, +1} with flip prob eps in (0, 0.5)
    Sufficient statistic: k = number of +1 votes in {0, 1, ..., n}.
  - Exact Global Carnot Limit (Law II):
        eta_carnot = tanh^2( (n/2) * ln((1 - eps)/eps) )
  - Non-convex Double-Well + Logistic Classification Empirical Risk:
        R_hat_k(w) = (k/n)*ln(1 + exp(-beta*w)) + ((n-k)/n)*ln(1 + exp(+beta*w))
                     + (lam4/4)*w^4 - (lam2/2)*w^2
    Population Risk:
        R_Theta(w) = (1-eps)*ln(1 + exp(-beta*Theta*w)) + eps*ln(1 + exp(+beta*Theta*w))
                     + (lam4/4)*w^4 - (lam2/2)*w^2

Protocol:
  - Phase A (t in [0, T_switch]): Low-temperature nonlinear learning (D = D_learn)
    -> Tests Laws I, II (pointwise & global Carnot bound), and III (exact Gen Gap identity).
  - Phase B (t in [T_switch, T_end]): Annealing / Regularization-induced unlearning
    (D raised from D_learn to D_anneal, driving dI_memo/dt < 0 and d(gen)/dt < 0!)
    -> Tests Law IV (Double Thermodynamic Tax & mechanism of generalization gap reduction).

Solver: Conservative Chang-Cooper / Scharfetter-Gummel finite-volume Fokker-Planck
with Crank-Nicolson time stepping (tridiagonal banded solve). Zero Monte Carlo noise.
"""

import math
import os
import numpy as np
from scipy.linalg import solve_banded
from scipy.special import comb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def bernoulli(x):
    """Numerically stable Bernoulli function B(x) = x / (exp(x) - 1)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    small = np.abs(x) < 1e-6
    xs = x[small]
    out[small] = 1.0 - 0.5 * xs + (xs * xs) / 12.0 - (xs ** 4) / 720.0
    xl = x[~small]
    # Handle large positive/negative cleanly
    pos = xl > 50.0
    neg = xl < -50.0
    mid = ~(pos | neg)
    res = np.empty_like(xl)
    res[pos] = xl[pos] * np.exp(-xl[pos])
    res[neg] = -xl[neg]
    xm = xl[mid]
    res[mid] = xm / np.expm1(xm)
    out[~small] = res
    return out


def empirical_risk(w, k, n, beta, lam2, lam4):
    # Numerically stable softplus: log(1 + exp(u)) = max(u, 0) + log1p(exp(-|u|))
    sp_neg = np.maximum(-beta * w, 0.0) + np.log1p(np.exp(-np.abs(beta * w)))
    sp_pos = np.maximum(beta * w, 0.0) + np.log1p(np.exp(-np.abs(beta * w)))
    return (k / n) * sp_neg + ((n - k) / n) * sp_pos + 0.25 * lam4 * (w ** 4) - 0.5 * lam2 * (w ** 2)


def empirical_force(w, k, n, beta, lam2, lam4):
    # F_k(w) = -d R_hat_k / dw
    sig_neg = 1.0 / (1.0 + np.exp(beta * w))   # 1 / (1 + exp(+beta*w)) = sigmoid(-beta*w)
    sig_pos = 1.0 / (1.0 + np.exp(-beta * w))  # sigmoid(+beta*w)
    dR = -(k / n) * beta * sig_neg + ((n - k) / n) * beta * sig_pos + lam4 * (w ** 3) - lam2 * w
    return -dR


def population_risk(w, theta, eps, beta, lam2, lam4):
    sp_same = np.maximum(-beta * theta * w, 0.0) + np.log1p(np.exp(-np.abs(beta * theta * w)))
    sp_opp = np.maximum(beta * theta * w, 0.0) + np.log1p(np.exp(-np.abs(beta * theta * w)))
    return (1.0 - eps) * sp_same + eps * sp_opp + 0.25 * lam4 * (w ** 4) - 0.5 * lam2 * (w ** 2)


def population_force(w, theta, eps, beta, lam2, lam4):
    sig_same = 1.0 / (1.0 + np.exp(beta * theta * w))
    sig_opp = 1.0 / (1.0 + np.exp(-beta * theta * w))
    dR = -(1.0 - eps) * beta * theta * sig_same + eps * beta * theta * sig_opp + lam4 * (w ** 3) - lam2 * w
    return -dR


def build_fp_operator(U_cells, h, D):
    """
    Build tridiagonal Chang-Cooper Fokker-Planck matrix L such that dp/dt = L p.
    Returns (lower, diag, upper) each of length N (lower[0]=0, upper[-1]=0).
    """
    N = len(U_cells)
    dphi = (U_cells[1:] - U_cells[:-1]) / D  # length N-1, at face i+1/2
    Bp = bernoulli(dphi)     # flux coefficient from i to i+1
    Bm = bernoulli(-dphi)    # flux coefficient from i+1 to i
    c = D / (h * h)

    # dp_i/dt = (J_{i-1/2} - J_{i+1/2}) / h
    # J_{i+1/2}/h = c * (Bp[i]*p_i - Bm[i]*p_{i+1})
    diag = np.zeros(N)
    upper = np.zeros(N)
    lower = np.zeros(N)

    # Outflow to right (i -> i+1) and inflow from right (i+1 -> i)
    diag[:-1] -= c * Bp
    upper[:-1] += c * Bm
    # Outflow to left (i+1 -> i) and inflow from left (i -> i+1)
    diag[1:] -= c * Bm
    lower[1:] += c * Bp

    return lower, diag, upper


def crank_nicolson_step(p, lower, diag, upper, dt):
    """Advance p by dt using Crank-Nicolson: (I - 0.5*dt*L) p^{n+1} = (I + 0.5*dt*L) p^n."""
    N = len(p)
    # RHS = p + 0.5*dt * (L p)
    Lp = diag * p
    Lp[:-1] += upper[:-1] * p[1:]
    Lp[1:] += lower[1:] * p[:-1]
    rhs = p + 0.5 * dt * Lp

    # LHS banded matrix ab (3, N) for solve_banded((1, 1), ab, rhs)
    ab = np.zeros((3, N))
    ab[0, 1:] = -0.5 * dt * upper[:-1]
    ab[1, :] = 1.0 - 0.5 * dt * diag
    ab[2, :-1] = -0.5 * dt * lower[1:]

    p_new = solve_banded((1, 1), ab, rhs)
    p_new = np.maximum(p_new, 1e-300)
    return p_new


def run_experiment():
    # Physical & statistical parameters
    n = 5          # sample size
    eps = 0.25     # label noise rate (25%)
    beta = 2.0     # logistic steepness
    lam2 = 1.5     # double-well destabilizer (non-convex!)
    lam4 = 0.6     # quartic confinement
    D_learn = 0.25
    D_anneal = 0.90  # Phase B thermal annealing to trigger unlearning / gap reduction

    eta_carnot = math.tanh(0.5 * n * math.log((1.0 - eps) / eps)) ** 2

    # Grid
    W_max = 4.5
    N = 601
    edges = np.linspace(-W_max, W_max, N + 1)
    h = edges[1] - edges[0]
    w = 0.5 * (edges[:-1] + edges[1:])

    # Prior probabilities over k | Theta
    ks = np.arange(n + 1)
    p_k_given_pos = comb(n, ks) * ((1.0 - eps) ** ks) * (eps ** (n - ks))
    p_k_given_neg = comb(n, ks) * (eps ** ks) * ((1.0 - eps) ** (n - ks))
    p_k = 0.5 * (p_k_given_pos + p_k_given_neg)
    # Posterior P(Theta=+1 | k)
    post_pos_given_k = 0.5 * p_k_given_pos / p_k

    # Precompute risks and forces
    R_k = np.array([empirical_risk(w, k, n, beta, lam2, lam4) for k in ks])       # (n+1, N)
    F_k = np.array([empirical_force(w, k, n, beta, lam2, lam4) for k in ks])      # (n+1, N)
    R_pop = np.array([
        population_risk(w, -1.0, eps, beta, lam2, lam4),
        population_risk(w, +1.0, eps, beta, lam2, lam4),
    ])  # (2, N) -> index 0: Theta=-1, index 1: Theta=+1
    F_pop = np.array([
        population_force(w, -1.0, eps, beta, lam2, lam4),
        population_force(w, +1.0, eps, beta, lam2, lam4),
    ])

    # Initial condition W_0 ~ N(0, sigma0^2) independent of (Theta, S)
    sigma0 = 0.7
    p0 = np.exp(-0.5 * (w / sigma0) ** 2)
    p0 /= np.sum(p0) * h
    p_cond = np.tile(p0, (n + 1, 1))  # shape (n+1, N)

    # Build operators for Phase A and Phase B
    ops_A = [build_fp_operator(R_k[k], h, D_learn) for k in range(n + 1)]
    ops_B = [build_fp_operator(R_k[k], h, D_anneal) for k in range(n + 1)]

    dt = 0.002
    T_switch = 3.0
    T_end = 5.5
    n_steps = int(round(T_end / dt))
    switch_step = int(round(T_switch / dt))

    # Recording arrays
    times = []
    hist = {k: [] for k in [
        "Sigma_tot", "Sigma_base", "Sigma_gen", "Sigma_memo",
        "I_gen", "I_memo", "Q_gen", "Q_memo",
        "J_gen", "J_memo", "I_path_gen", "I_path_memo",
        "Sigma_rev_gen", "Sigma_rev_memo",
        "eta_gen", "max_pointwise_violation", "max_carnot_violation",
        "max_rho_m_sq", "gen_gap", "W_bias", "D", "R_emp", "R_pop"
    ]}

    def grad_log(p_arr):
        """Second-order central difference of ln p; one-sided at boundaries."""
        lp = np.log(np.maximum(p_arr, 1e-300))
        g = np.zeros_like(lp)
        g[..., 1:-1] = (lp[..., 2:] - lp[..., :-2]) / (2.0 * h)
        g[..., 0] = (lp[..., 1] - lp[..., 0]) / h
        g[..., -1] = (lp[..., -1] - lp[..., -2]) / h
        return g

    def measure(t, p_cond_cur, D_cur):
        # Marginals:
        # p_T[0] = p(w | Theta=-1), p_T[1] = p(w | Theta=+1)
        p_T = np.vstack([
            p_k_given_neg @ p_cond_cur,
            p_k_given_pos @ p_cond_cur,
        ])  # (2, N)
        p_marg = 0.5 * (p_T[0] + p_T[1])  # (N,)

        # Velocities v_k = F_k - D * grad ln p_k
        g_k = grad_log(p_cond_cur)
        v_k = F_k - D_cur * g_k  # (n+1, N)

        # Conditional probabilities P(k | w, Theta) and P(Theta | w)
        # p_k_given_w_T[theta_idx, k, i] = p(k|Theta) * p_k(w_i) / p_T(w_i)
        p_k_gT = np.vstack([p_k_given_neg, p_k_given_pos])  # (2, n+1)
        w_k_given_wT = (p_k_gT[:, :, None] * p_cond_cur[None, :, :]) / np.maximum(p_T[:, None, :], 1e-300)  # (2, n+1, N)

        # Conditional velocity v_T = E[v_k | w, Theta] and force F_T = E[F_k | w, Theta]
        v_T = np.sum(w_k_given_wT * v_k[None, :, :], axis=1)  # (2, N)
        F_T = np.sum(w_k_given_wT * F_k[None, :, :], axis=1)  # (2, N)

        # Marginal velocity v_bar = E[v_T | w], F_bar = E[F_T | w]
        w_T_given_w = 0.5 * p_T / np.maximum(p_marg[None, :], 1e-300)  # (2, N)
        v_bar = np.sum(w_T_given_w * v_T, axis=0)  # (N,)
        F_bar = np.sum(w_T_given_w * F_T, axis=0)  # (N,)

        # Scores u_memo = grad ln (p_k / p_T), u_gen = grad ln (p_T / p_marg)
        g_T = grad_log(p_T)
        g_marg = grad_log(p_marg)

        # Joint probabilities on grid: P(Theta, k, w_i) * h = 0.5 * p(k|Theta) * p_k(w_i) * h
        joint_Tkw = 0.5 * p_k_gT[:, :, None] * p_cond_cur[None, :, :] * h  # (2, n+1, N)
        joint_Tw = 0.5 * p_T * h                                           # (2, N)
        joint_w = p_marg * h                                               # (N,)

        # Law I: 3-way orthogonal EP decomposition
        Sigma_tot = np.sum(joint_Tkw * (v_k[None, :, :] ** 2)) / D_cur
        Sigma_base = np.sum(joint_w * (v_bar ** 2)) / D_cur
        dv_gen = v_T - v_bar[None, :]
        Sigma_gen = np.sum(joint_Tw * (dv_gen ** 2)) / D_cur
        dv_memo = v_k[None, :, :] - v_T[:, None, :]
        Sigma_memo = np.sum(joint_Tkw * (dv_memo ** 2)) / D_cur

        # Mutual informations
        I_gen = np.sum(joint_Tw * np.log(np.maximum(p_T, 1e-300) / np.maximum(p_marg[None, :], 1e-300)))
        I_memo = np.sum(joint_Tkw * np.log(np.maximum(p_cond_cur[None, :, :], 1e-300) / np.maximum(p_T[:, None, :], 1e-300)))

        # Relative Fisher informations
        u_gen = g_T - g_marg[None, :]
        u_memo = g_k[None, :, :] - g_T[:, None, :]
        J_gen = np.sum(joint_Tw * (u_gen ** 2))
        J_memo = np.sum(joint_Tkw * (u_memo ** 2))

        # Channel heat rates
        dF_gen = F_T - F_bar[None, :]
        dF_memo = F_k[None, :, :] - F_T[:, None, :]
        Q_gen = np.sum(joint_Tw * (dF_gen * dv_gen)) / D_cur
        Q_memo = np.sum(joint_Tkw * (dF_memo * dv_memo)) / D_cur

        # Path MI rates and reverse-time forgetting deficits
        I_path_gen = np.sum(joint_Tw * (dF_gen ** 2)) / (4.0 * D_cur)
        I_path_memo = np.sum(joint_Tkw * (dF_memo ** 2)) / (4.0 * D_cur)
        Sigma_rev_gen = np.sum(joint_Tw * ((dF_gen - 2.0 * D_cur * u_gen) ** 2)) / (4.0 * D_cur)
        Sigma_rev_memo = np.sum(joint_Tkw * ((dF_memo - 2.0 * D_cur * u_memo) ** 2)) / (4.0 * D_cur)

        # Law II: Pointwise Carnot bound & exact rho_m^2(S; Theta | W_t = w)
        # Local densities sigma_gen(w) and sigma_memo(w)
        sigma_gen_w = np.sum(w_T_given_w * (dv_gen ** 2), axis=0) / D_cur
        # E[(v_k - v_T)^2 | w] = sum_{theta, k} P(theta, k | w) (v_k - v_T)^2
        w_Tk_given_w = (0.5 * p_k_gT[:, :, None] * p_cond_cur[None, :, :]) / np.maximum(p_marg[None, None, :], 1e-300)
        sigma_memo_w = np.sum(w_Tk_given_w * (dv_memo ** 2), axis=(0, 1)) / D_cur

        # Exact rho_m^2(S; Theta | W_t = w) for binary Theta:
        # P(k | w) = p_k * p_cond_cur[k] / p_marg
        w_k_given_w = (p_k[:, None] * p_cond_cur) / np.maximum(p_marg[None, :], 1e-300)  # (n+1, N)
        pbar_w = np.sum(w_k_given_w * post_pos_given_k[:, None], axis=0)
        var_p_w = np.sum(w_k_given_w * ((post_pos_given_k[:, None] - pbar_w[None, :]) ** 2), axis=0)
        rho_m_sq_w = var_p_w / np.maximum(pbar_w * (1.0 - pbar_w), 1e-300)

        # Only check points with non-negligible probability density & data dissipation
        mask = (p_marg > 1e-6) & ((sigma_gen_w + sigma_memo_w) > 1e-8)
        if np.any(mask):
            eta_w = sigma_gen_w[mask] / (sigma_gen_w[mask] + sigma_memo_w[mask])
            max_pw_viol = float(np.max(eta_w - rho_m_sq_w[mask]))
            max_carnot_viol = float(np.max(eta_w - eta_carnot))
            max_rho = float(np.max(rho_m_sq_w[mask]))
        else:
            max_pw_viol = 0.0
            max_carnot_viol = 0.0
            max_rho = 0.0

        eta_gen = Sigma_gen / (Sigma_gen + Sigma_memo) if (Sigma_gen + Sigma_memo) > 1e-14 else np.nan

        # Law III: Generalization gap & bias work
        R_emp_val = float(np.sum(joint_Tkw * R_k[None, :, :]))
        R_pop_val = float(np.sum(joint_Tw * R_pop))
        gen_gap = R_pop_val - R_emp_val
        W_bias = float(np.sum(joint_Tw * ((F_T - F_pop) * v_T)))

        return {
            "Sigma_tot": float(Sigma_tot),
            "Sigma_base": float(Sigma_base),
            "Sigma_gen": float(Sigma_gen),
            "Sigma_memo": float(Sigma_memo),
            "I_gen": float(I_gen),
            "I_memo": float(I_memo),
            "Q_gen": float(Q_gen),
            "Q_memo": float(Q_memo),
            "J_gen": float(J_gen),
            "J_memo": float(J_memo),
            "I_path_gen": float(I_path_gen),
            "I_path_memo": float(I_path_memo),
            "Sigma_rev_gen": float(Sigma_rev_gen),
            "Sigma_rev_memo": float(Sigma_rev_memo),
            "eta_gen": float(eta_gen),
            "max_pointwise_violation": max_pw_viol,
            "max_carnot_violation": max_carnot_viol,
            "max_rho_m_sq": max_rho,
            "gen_gap": float(gen_gap),
            "W_bias": float(W_bias),
            "D": float(D_cur),
            "R_emp": R_emp_val,
            "R_pop": R_pop_val,
        }

    record_every = 2  # every 0.004 time units for sharp time derivatives
    for step in range(n_steps + 1):
        t = step * dt
        D_cur = D_learn if step < switch_step else D_anneal
        ops = ops_A if step < switch_step else ops_B

        if step % record_every == 0:
            m = measure(t, p_cond, D_cur)
            times.append(t)
            for key in hist:
                hist[key].append(m[key])

        if step < n_steps:
            for k in range(n + 1):
                p_cond[k] = crank_nicolson_step(p_cond[k], *ops[k], dt)
                p_cond[k] /= np.sum(p_cond[k]) * h

    times = np.array(times)
    for key in hist:
        hist[key] = np.array(hist[key])

    # Numerical time derivatives (excluding the discontinuity at T_switch)
    dt_rec = record_every * dt
    valid_A = np.where((times >= 0.04) & (times <= T_switch - 0.04))[0]
    valid_B = np.where((times >= T_switch + 0.04) & (times <= T_end - 0.04))[0]
    valid = np.concatenate([valid_A, valid_B])

    dI_gen_dt = np.gradient(hist["I_gen"], dt_rec)
    dI_memo_dt = np.gradient(hist["I_memo"], dt_rec)
    dgen_dt = np.gradient(hist["gen_gap"], dt_rec)

    # Residuals
    res_pyth = np.max(np.abs(hist["Sigma_tot"] - (hist["Sigma_base"] + hist["Sigma_gen"] + hist["Sigma_memo"])))
    res_2nd_gen = np.max(np.abs(dI_gen_dt[valid] - (hist["Q_gen"][valid] - hist["Sigma_gen"][valid])))
    res_2nd_memo = np.max(np.abs(dI_memo_dt[valid] - (hist["Q_memo"][valid] - hist["Sigma_memo"][valid])))
    res_rev_gen = np.max(np.abs((hist["I_path_gen"][valid] - dI_gen_dt[valid]) - hist["Sigma_rev_gen"][valid]))
    res_rev_memo = np.max(np.abs((hist["I_path_memo"][valid] - dI_memo_dt[valid]) - hist["Sigma_rev_memo"][valid]))
    res_gen_gap = np.max(np.abs(
        dgen_dt[valid] - (hist["D"][valid] * hist["Sigma_memo"][valid] + hist["D"][valid] * dI_memo_dt[valid] + hist["W_bias"][valid])
    ))

    # Relative residuals normalized by peak rate
    rel_2nd_gen = res_2nd_gen / np.max(np.abs(dI_gen_dt[valid]))
    rel_2nd_memo = res_2nd_memo / np.max(np.abs(dI_memo_dt[valid]))
    rel_gen_gap = res_gen_gap / np.max(np.abs(dgen_dt[valid]))

    # Speed limit checks
    sl_gen_viol = np.max(dI_gen_dt[valid] ** 2 - hist["Sigma_gen"][valid] * hist["D"][valid] * hist["J_gen"][valid])
    sl_memo_viol = np.max(dI_memo_dt[valid] ** 2 - hist["Sigma_memo"][valid] * hist["D"][valid] * hist["J_memo"][valid])

    # Carnot bound checks
    max_eta_global = float(np.nanmax(hist["eta_gen"]))
    max_pw_viol = float(np.max(hist["max_pointwise_violation"]))
    max_carnot_viol = float(np.max(hist["max_carnot_violation"]))

    # Phase A vs Phase B cumulative thermodynamic integrals (Law IV: Double Tax!)
    mask_A = times < T_switch
    mask_B = times >= T_switch
    Sigma_gen_A = float(np.trapezoid(hist["Sigma_gen"][mask_A], times[mask_A]))
    Sigma_memo_A = float(np.trapezoid(hist["Sigma_memo"][mask_A], times[mask_A]))
    Sigma_gen_B = float(np.trapezoid(hist["Sigma_gen"][mask_B], times[mask_B]))
    Sigma_memo_B = float(np.trapezoid(hist["Sigma_memo"][mask_B], times[mask_B]))

    idx_sw = np.searchsorted(times, T_switch) - 1
    dI_memo_A = hist["I_memo"][idx_sw] - hist["I_memo"][0]
    dI_memo_B = hist["I_memo"][-1] - hist["I_memo"][idx_sw]
    dgen_A = hist["gen_gap"][idx_sw] - hist["gen_gap"][0]
    dgen_B = hist["gen_gap"][-1] - hist["gen_gap"][idx_sw]
    W_bias_A = float(np.trapezoid(hist["W_bias"][mask_A], times[mask_A]))
    W_bias_B = float(np.trapezoid(hist["W_bias"][mask_B], times[mask_B]))

    print("=" * 84)
    print("EXP 1: NON-CONVEX DOUBLE-WELL BINARY CLASSIFIER (EXACT FOKKER-PLANCK PDE)")
    print(f"Parameters: n={n}, eps={eps}, beta={beta}, lam2={lam2}, lam4={lam4}, D_learn={D_learn}, D_anneal={D_anneal}")
    print(f"EXACT GLOBAL CARNOT LIMIT eta_carnot = tanh^2((n/2)ln((1-eps)/eps)) = {eta_carnot:.6f}")
    print("=" * 84)
    print(f"  Law I   Pythagorean EP max abs residual:       {res_pyth:.3e}")
    print(f"  Law I   Gen 2nd-law max abs (rel) residual:    {res_2nd_gen:.3e} ({rel_2nd_gen:.3e})")
    print(f"  Law I   Memo 2nd-law max abs (rel) residual:   {res_2nd_memo:.3e} ({rel_2nd_memo:.3e})")
    print(f"  Law I   Gen reverse-time deficit residual:     {res_rev_gen:.3e}")
    print(f"  Law I   Memo reverse-time deficit residual:    {res_rev_memo:.3e}")
    print(f"  Law I   Max speed-limit violation (gen/memo):  {sl_gen_viol:.3e} / {sl_memo_viol:.3e}")
    print("-" * 84)
    print(f"  Law II  Global eta_gen peak vs Carnot ceiling: {max_eta_global:.6f} <= {eta_carnot:.6f} (ratio {max_eta_global/eta_carnot:.4f})")
    print(f"  Law II  Pointwise max (eta(w,t) - rho_m^2):    {max_pw_viol:+.3e} (MUST BE <= 0)")
    print(f"  Law II  Pointwise max (eta(w,t) - eta_carnot): {max_carnot_viol:+.3e} (MUST BE <= 0)")
    print("-" * 84)
    print(f"  Law III Gen-gap ODE max abs (rel) residual:    {res_gen_gap:.3e} ({rel_gen_gap:.3e})")
    print("-" * 84)
    print("  Law IV  TWO-PHASE LEARNING + ANNEALING (DOUBLE THERMODYNAMIC TAX):")
    print(f"    Phase A (Learn, t in [0, {T_switch}]):  Delta I_memo = {dI_memo_A:+.4f}, Delta gen = {dgen_A:+.4f}")
    print(f"      Sigma_gen_A = {Sigma_gen_A:.4f}, Sigma_memo_A = {Sigma_memo_A:.4f}, W_bias_A = {W_bias_A:+.4f}")
    print(f"    Phase B (Anneal, t in [{T_switch}, {T_end}]): Delta I_memo = {dI_memo_B:+.4f}, Delta gen = {dgen_B:+.4f}")
    print(f"      Sigma_gen_B = {Sigma_gen_B:.4f}, Sigma_memo_B = {Sigma_memo_B:.4f} (> 0 EVEN WHILE FORGETTING!), W_bias_B = {W_bias_B:+.4f}")
    print(f"    Phase B Gen-gap budget: D*Sigma_memo_B = {D_anneal*Sigma_memo_B:+.4f}, D*dI_memo_B = {D_anneal*dI_memo_B:+.4f}, W_bias_B = {W_bias_B:+.4f}")
    print(f"      Sum = {D_anneal*Sigma_memo_B + D_anneal*dI_memo_B + W_bias_B:+.4f} vs exact Delta gen_B = {dgen_B:+.4f}")
    print("=" * 84)

    # Save publication-quality diagnostic figure
    os.makedirs("figures", exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), dpi=150)

    # Panel A: 3-way orthogonal EP decomposition
    ax = axes[0, 0]
    ax.semilogy(times, hist["Sigma_base"] + 1e-12, label=r"$\dot{\Sigma}_{\mathrm{base}}$ (task-agnostic)", lw=2)
    ax.semilogy(times, hist["Sigma_gen"] + 1e-12, label=r"$\dot{\Sigma}_{\mathrm{gen}}$ (generalization)", lw=2)
    ax.semilogy(times, hist["Sigma_memo"] + 1e-12, label=r"$\dot{\Sigma}_{\mathrm{memo}}$ (memorization)", lw=2)
    ax.axvline(T_switch, color="k", ls="--", alpha=0.6, label="Annealing switch")
    ax.set_title("Law I: 3-Way Orthogonal Entropy Production")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Entropy production rate")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel B: Carnot limit of generalization efficiency
    ax = axes[0, 1]
    ax.plot(times, hist["eta_gen"], lw=2.2, color="#1f77b4", label=r"Global $\eta_{\mathrm{gen}}(t)$")
    ax.plot(times, hist["max_rho_m_sq"], lw=1.5, ls="-.", color="#ff7f0e", label=r"$\max_w \rho_m^2(S;\Theta \mid W_t=w)$")
    ax.axhline(eta_carnot, color="#d62728", ls="--", lw=2, label=rf"Carnot ceiling $\eta_{{\chi^2}}^\star = {eta_carnot:.3f}$")
    ax.axvline(T_switch, color="k", ls="--", alpha=0.6)
    ax.set_ylim(0, 1.02)
    ax.set_title("Law II: Carnot Efficiency Limit & Collapse")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"Efficiency $\eta_{\mathrm{gen}}$")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel C: Mutual informations (acquisition vs unlearning)
    ax = axes[1, 0]
    ax.plot(times, hist["I_gen"], lw=2, color="#2ca02c", label=r"$I(W_t; \Theta)$ (generalizable)")
    ax.plot(times, hist["I_memo"], lw=2, color="#d62728", label=r"$I(W_t; S \mid \Theta)$ (memorized noise)")
    ax.plot(times, hist["gen_gap"], lw=2, ls=":", color="#9467bd", label=r"$\mathrm{gen}(t) = \mathbb{E}[R_\Theta - \hat{R}_S]$")
    ax.axvline(T_switch, color="k", ls="--", alpha=0.6)
    ax.set_title("Law IV: Information Acquisition vs. Annealing Erasure")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Nats / Risk gap")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel D: Exact Generalization Gap Rate Budget (Law III)
    ax = axes[1, 1]
    ax.plot(times[valid], dgen_dt[valid], lw=2.5, color="k", label=r"Exact $\frac{d}{dt}\mathrm{gen}(t)$")
    recon = hist["D"] * hist["Sigma_memo"] + hist["D"] * dI_memo_dt + hist["W_bias"]
    ax.plot(times[valid], recon[valid], lw=1.5, ls="--", color="#17becf", label="Sum of 3 thermo terms")
    ax.plot(times[valid], (hist["D"] * hist["Sigma_memo"])[valid], lw=1.5, label=r"$D\dot{\Sigma}_{\mathrm{memo}} \geq 0$")
    ax.plot(times[valid], (hist["D"] * dI_memo_dt)[valid], lw=1.5, label=r"$D\dot{I}_{\mathrm{memo}}$")
    ax.plot(times[valid], hist["W_bias"][valid], lw=1.5, label=r"$\dot{W}_{\mathrm{bias}}$")
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(T_switch, color="k", ls="--", alpha=0.6)
    ax.set_title("Law III: Exact Thermodynamic Budget of $\\dot{\\mathrm{gen}}(t)$")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Rate")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out_path = "figures/exp1_nonlinear_fokker_planck.png"
    fig.savefig(out_path)
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    run_experiment()

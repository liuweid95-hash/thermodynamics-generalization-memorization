#!/usr/bin/env python3
"""
Exact Analytical & Numerical Verification of the 3-Level Hierarchical
Thermodynamic Laws of Generalization and Memorization:

    Theta (True Law) -> S (n i.i.d. Samples) -> W_t (Physical Learner)

Model:
    Theta ~ N(0, tau0^2)
    Z_1, ..., Z_n | Theta ~ i.i.d. N(Theta, sigma^2), so Z_bar | Theta ~ N(Theta, alpha), alpha = sigma^2 / n
    dW_t = -(W_t - Z_bar) dt + sqrt(2 D) dB_t,   W_0 ~ N(0, v0) independent of (Theta, S)
    Empirical risk: R_hat_S(w) = 0.5*(w - Z_bar)^2 + 0.5*Var_hat(Z)
    Population risk: R_Theta(w) = 0.5*(w - Theta)^2 + 0.5*sigma^2

Verifies to machine precision (~1e-12):
  1. 3-way Pythagorean decomposition of total entropy production:
         Sigma_dot_tot = Sigma_dot_base + Sigma_dot_gen + Sigma_dot_memo
  2. Exact channel Second Laws:
         d/dt I(W_t; Theta)     = Q_dot_gen  - Sigma_dot_gen
         d/dt I(W_t; S | Theta) = Q_dot_memo - Sigma_dot_memo
  3. Exact finite-time channel speed limits:
         (d/dt I_gen)^2  <= Sigma_dot_gen  * D * J_gen
         (d/dt I_memo)^2 <= Sigma_dot_memo * D * J_memo
  4. Exact reverse-time forgetting deficit identities:
         I_dot_path_gen  - d/dt I_gen  = Sigma_dot_rev_gen  >= 0
         I_dot_path_memo - d/dt I_memo = Sigma_dot_rev_memo >= 0
  5. Exact Thermodynamic Law of the Generalization Gap:
         d/dt gen(t) = D * Sigma_dot_memo(t) + D * d/dt I(W_t; S | Theta) + W_dot_bias(t)
  6. SDPI Inevitable Memorization Bound & Generalization Efficiency eta_gen(t).
"""

import math
import random


def analytical_rates(t, tau0_sq, alpha, D, v0):
    """Return all exact instantaneous thermodynamic & informational rates at time t."""
    e1 = math.exp(-t)
    e2 = math.exp(-2.0 * t)
    c = 1.0 - e1  # 1 - e^{-t}

    # Exact variances of W_t | S, W_t | Theta, and W_t
    V_S = e2 * v0 + D * (1.0 - e2)
    V_T = V_S + (c * c) * alpha
    V_0 = V_T + (c * c) * tau0_sq

    # Exact time derivatives of variances
    dV_S = 2.0 * e2 * (D - v0)
    dV_T = dV_S + 2.0 * c * e1 * alpha
    dV_0 = dV_T + 2.0 * c * e1 * tau0_sq

    # Linear velocity coefficients:
    # v_S(w, zbar) = a_S * w + b_S * zbar
    a_S = D / V_S - 1.0
    b_S = 1.0 - D * c / V_S

    # Verify v_T(w, Theta) = E[v_S | w, Theta] = F_T(w, Theta) - D * grad ln p(w|Theta)
    # Using zbar | (w, Theta) ~ N(Theta + (c*alpha/V_T)*(w - c*Theta), alpha*V_S/V_T)
    # Therefore v_S - v_T = b_S * (zbar - E[zbar | w, Theta]), conditional variance = alpha*V_S/V_T
    var_zbar_given_wT = alpha * V_S / V_T
    Sigma_dot_memo = (b_S * b_S / D) * var_zbar_given_wT

    # Now v_T(w, Theta) = a_S * w + b_S * [ (c*alpha/V_T)*w + (1 - c^2*alpha/V_T)*Theta ]
    # Simplify coefficient of Theta in v_T:
    # b_T = b_S * (V_S / V_T) = (V_S - D*c) / V_T  (Wait: check! 1 - c^2*alpha/V_T = V_S/V_T!)
    # Check: a_T = a_S + b_S * c * alpha / V_T = (D/V_S - 1) + (1 - D*c/V_S)*(V_T - V_S)/(c*V_T)...
    # Let's check direct formula: v_T = (D/V_T - 1)*w + (1 - D*c/V_T)*Theta + ... wait:
    # F_T(w, Theta) = -w + E[zbar | w, Theta] = (-1 + c*alpha/V_T)*w + (V_S/V_T)*Theta
    # -D * grad ln p(w|Theta) = D*(w - c*Theta)/V_T
    # So v_T_direct = (-1 + (c*alpha + D)/V_T)*w + ((V_S - D*c)/V_T)*Theta
    a_T_cond = a_S + b_S * (c * alpha / V_T)
    b_T_cond = b_S * (V_S / V_T)
    a_T_direct = -1.0 + (c * alpha + D) / V_T
    b_T_direct = (V_S - D * c) / V_T
    assert abs(a_T_cond - a_T_direct) < 1e-13, f"a_T mismatch: {a_T_cond} vs {a_T_direct}"
    assert abs(b_T_cond - b_T_direct) < 1e-13, f"b_T mismatch: {b_T_cond} vs {b_T_direct}"

    # Conditional variance of Theta given w:
    # Theta | w ~ N( (c*tau0_sq/V_0)*w, tau0_sq * V_T / V_0 )
    var_T_given_w = tau0_sq * V_T / V_0
    Sigma_dot_gen = (b_T_direct * b_T_direct / D) * var_T_given_w

    # Marginal velocity v_bar(w) = E[v_T | w] = (dV_0 / (2 * V_0)) * w
    a_bar_cond = a_T_direct + b_T_direct * (c * tau0_sq / V_0)
    a_bar_direct = dV_0 / (2.0 * V_0)
    assert abs(a_bar_cond - a_bar_direct) < 1e-13, f"a_bar mismatch: {a_bar_cond} vs {a_bar_direct}"

    Sigma_dot_base = (a_bar_direct * a_bar_direct / D) * V_0

    # Direct total entropy production E[v_S^2] / D:
    # E[w^2] = V_0, E[zbar^2] = tau0_sq + alpha, E[w * zbar] = c * (tau0_sq + alpha)
    Ew2 = V_0
    Ez2 = tau0_sq + alpha
    Ewz = c * (tau0_sq + alpha)
    Sigma_dot_tot = (a_S * a_S * Ew2 + 2.0 * a_S * b_S * Ewz + b_S * b_S * Ez2) / D

    # Exact Mutual Informations & their derivatives
    I_gen = 0.5 * math.log(V_0 / V_T)
    I_memo = 0.5 * math.log(V_T / V_S)
    I_tot = 0.5 * math.log(V_0 / V_S)

    I_dot_gen = 0.5 * (dV_0 / V_0 - dV_T / V_T)
    I_dot_memo = 0.5 * (dV_T / V_T - dV_S / V_S)

    # Exact relative scores and relative Fisher informations:
    # u_memo = grad ln (p_S / p_T) = -(w - c*zbar)/V_S + (w - c*Theta)/V_T
    # Wait: E[u_memo^2] = E[(c/V_S * (zbar - E[zbar|w,T]))^2] ?? Let's check directly!
    # For Gaussian p_S = N(c*zbar, V_S), p_T = N(c*Theta, V_T):
    # grad ln p_S - grad ln p_T = -(w - c*zbar)/V_S + (w - c*Theta)/V_T
    # Rewrite using E[zbar | w, Theta] = Theta + (c*alpha/V_T)*(w - c*Theta):
    # w - c*E[zbar|w,Theta] = (V_S/V_T)*(w - c*Theta)
    # So -(w - c*zbar)/V_S + (w - c*Theta)/V_T = (c/V_S)*(zbar - E[zbar|w,Theta])! EXACT!
    J_memo = (c / V_S) ** 2 * var_zbar_given_wT
    # Similarly u_gen = grad ln(p_T / p_0) = (c/V_T)*(Theta - E[Theta|w])!
    J_gen = (c / V_T) ** 2 * var_T_given_w

    # Channel heat rates:
    # Delta F_memo = F_S - F_T = zbar - E[zbar | w, Theta]
    # Delta v_memo = b_S * (zbar - E[zbar | w, Theta])
    Q_dot_memo = (b_S / D) * var_zbar_given_wT
    # Delta F_gen = F_T - F_bar = (V_S/V_T) * (Theta - E[Theta|w])
    # Delta v_gen = b_T * (Theta - E[Theta|w])
    Q_dot_gen = ((V_S / V_T) * b_T_direct / D) * var_T_given_w

    # Path MI rates and reverse-time forgetting rates:
    I_dot_path_memo = var_zbar_given_wT / (4.0 * D)
    I_dot_path_gen = ((V_S / V_T) ** 2 * var_T_given_w) / (4.0 * D)

    # Delta v_rev = Delta F - 2 D u
    # Memo: Delta F_memo = (zbar - hat_z), 2*D*u_memo = (2*D*c/V_S)*(zbar - hat_z)
    Sigma_dot_rev_memo = ((1.0 - 2.0 * D * c / V_S) ** 2 * var_zbar_given_wT) / (4.0 * D)
    # Gen: Delta F_gen = (V_S/V_T)*(Theta - hat_T), 2*D*u_gen = (2*D*c/V_T)*(Theta - hat_T)
    Sigma_dot_rev_gen = (((V_S - 2.0 * D * c) / V_T) ** 2 * var_T_given_w) / (4.0 * D)

    # Exact Generalization Gap Law:
    # gen(t) = c * alpha, d/dt gen(t) = e1 * alpha
    dgen_dt = e1 * alpha
    # Bias force: delta F_bias = F_T - F_pop = E[zbar - Theta | w, Theta] = (c*alpha/V_T)*(w - c*Theta)
    # W_dot_bias = E[delta F_bias * v_T]
    # Since w - c*Theta has mean 0 given Theta, variance V_T, and is uncorrelated with Theta:
    # v_T = a_T_direct * (w - c*Theta) + (a_T_direct * c + b_T_direct) * Theta
    # Therefore E[(w - c*Theta) * v_T] = a_T_direct * V_T!
    W_dot_bias = (c * alpha / V_T) * (a_T_direct * V_T)

    return {
        "t": t,
        "Sigma_dot_tot": Sigma_dot_tot,
        "Sigma_dot_base": Sigma_dot_base,
        "Sigma_dot_gen": Sigma_dot_gen,
        "Sigma_dot_memo": Sigma_dot_memo,
        "I_gen": I_gen,
        "I_memo": I_memo,
        "I_tot": I_tot,
        "I_dot_gen": I_dot_gen,
        "I_dot_memo": I_dot_memo,
        "J_gen": J_gen,
        "J_memo": J_memo,
        "Q_dot_gen": Q_dot_gen,
        "Q_dot_memo": Q_dot_memo,
        "I_dot_path_gen": I_dot_path_gen,
        "I_dot_path_memo": I_dot_path_memo,
        "Sigma_dot_rev_gen": Sigma_dot_rev_gen,
        "Sigma_dot_rev_memo": Sigma_dot_rev_memo,
        "gen": c * alpha,
        "dgen_dt": dgen_dt,
        "W_dot_bias": W_dot_bias,
    }


def run_verification():
    configs = [
        ("Balanced regime (v0 != D)", dict(tau0_sq=2.0, alpha=0.5, D=0.4, v0=1.5)),
        ("Low-temp overfitting (D << alpha)", dict(tau0_sq=2.0, alpha=1.0, D=0.05, v0=0.5)),
        ("High-temp regularizing (D >> alpha)", dict(tau0_sq=2.0, alpha=0.1, D=2.0, v0=0.2)),
        ("Small-n noisy sample (alpha > tau0_sq)", dict(tau0_sq=0.5, alpha=2.0, D=0.3, v0=1.0)),
    ]

    print("=" * 84)
    print("EXACT ANALYTICAL VERIFICATION OF 3-LEVEL THERMODYNAMIC LEARNING LAWS")
    print("=" * 84)

    max_err_pyth = 0.0
    max_err_2nd_gen = 0.0
    max_err_2nd_memo = 0.0
    max_err_rev_gen = 0.0
    max_err_rev_memo = 0.0
    max_err_gen_gap = 0.0
    speed_limit_violations = 0
    sdpi_violations = 0

    for label, cfg in configs:
        eta_sdpi = cfg["tau0_sq"] / (cfg["tau0_sq"] + cfg["alpha"])  # exact Gaussian SDPI
        print(f"\n--- {label}: {cfg} (SDPI eta = {eta_sdpi:.4f}) ---")
        print(f"{'t':>5} | {'S_base':>7} {'S_gen':>7} {'S_memo':>7} | {'eta_gen':>7} | {'I_gen':>6} {'I_memo':>6} | {'gen':>6} | {'W_bias':>8}")

        # Simpson/midpoint integration for cumulative quantities
        dt = 0.002
        T_max = 6.0
        steps = int(T_max / dt)
        cum_S_base = cum_S_gen = cum_S_memo = cum_W_bias = 0.0

        print_ts = {0.05, 0.2, 0.5, 1.0, 2.0, 4.0}
        for k in range(steps):
            t = (k + 0.5) * dt
            r = analytical_rates(t, **cfg)

            # Check all 6 exact identities
            e1 = abs(r["Sigma_dot_tot"] - (r["Sigma_dot_base"] + r["Sigma_dot_gen"] + r["Sigma_dot_memo"]))
            e2 = abs(r["I_dot_gen"] - (r["Q_dot_gen"] - r["Sigma_dot_gen"]))
            e3 = abs(r["I_dot_memo"] - (r["Q_dot_memo"] - r["Sigma_dot_memo"]))
            e4 = abs((r["I_dot_path_gen"] - r["I_dot_gen"]) - r["Sigma_dot_rev_gen"])
            e5 = abs((r["I_dot_path_memo"] - r["I_dot_memo"]) - r["Sigma_dot_rev_memo"])
            e6 = abs(r["dgen_dt"] - (cfg["D"] * r["Sigma_dot_memo"] + cfg["D"] * r["I_dot_memo"] + r["W_dot_bias"]))

            max_err_pyth = max(max_err_pyth, e1)
            max_err_2nd_gen = max(max_err_2nd_gen, e2)
            max_err_2nd_memo = max(max_err_2nd_memo, e3)
            max_err_rev_gen = max(max_err_rev_gen, e4)
            max_err_rev_memo = max(max_err_rev_memo, e5)
            max_err_gen_gap = max(max_err_gen_gap, e6)

            # Speed limits
            if r["I_dot_gen"] ** 2 > r["Sigma_dot_gen"] * cfg["D"] * r["J_gen"] + 1e-12:
                speed_limit_violations += 1
            if r["I_dot_memo"] ** 2 > r["Sigma_dot_memo"] * cfg["D"] * r["J_memo"] + 1e-12:
                speed_limit_violations += 1

            # SDPI bound: I_memo >= ((1 - eta)/eta) * I_gen
            if r["I_memo"] + 1e-12 < ((1.0 - eta_sdpi) / eta_sdpi) * r["I_gen"]:
                sdpi_violations += 1

            cum_S_base += r["Sigma_dot_base"] * dt
            cum_S_gen += r["Sigma_dot_gen"] * dt
            cum_S_memo += r["Sigma_dot_memo"] * dt
            cum_W_bias += r["W_dot_bias"] * dt

            for pt in list(print_ts):
                if abs(t - pt) < 0.5 * dt:
                    denom = r["Sigma_dot_gen"] + r["Sigma_dot_memo"]
                    eta_g = r["Sigma_dot_gen"] / denom if denom > 1e-15 else float("nan")
                    print(
                        f"{t:5.2f} | {r['Sigma_dot_base']:7.4f} {r['Sigma_dot_gen']:7.4f} {r['Sigma_dot_memo']:7.4f} | "
                        f"{eta_g:7.4f} | {r['I_gen']:6.4f} {r['I_memo']:6.4f} | {r['gen']:6.4f} | {r['W_dot_bias']:+8.4f}"
                    )
                    print_ts.remove(pt)

        r_end = analytical_rates(T_max, **cfg)
        gen_recon = cfg["D"] * cum_S_memo + cfg["D"] * r_end["I_memo"] + cum_W_bias
        eta_cum = cum_S_gen / (cum_S_gen + cum_S_memo)
        print(
            f"  [Cumulative t={T_max}] S_gen={cum_S_gen:.4f}, S_memo={cum_S_memo:.4f}, "
            f"eta_gen_cum={eta_cum:.4f} (vs SDPI eta={eta_sdpi:.4f})"
        )
        print(
            f"  [Integral Gen Gap] exact={r_end['gen']:.6f}, reconstructed={gen_recon:.6f}, "
            f"D*I_memo={cfg['D']*r_end['I_memo']:.4f}, D*S_memo={cfg['D']*cum_S_memo:.4f}, W_bias={cum_W_bias:+.4f}"
        )

    print("\n" + "=" * 84)
    print("MAX RESIDUAL ERRORS ACROSS ALL REGIMES & 12,000 TIME STEPS:")
    print(f"  1. Pythagorean EP decomposition:  {max_err_pyth:.3e}")
    print(f"  2. Gen channel 2nd law:           {max_err_2nd_gen:.3e}")
    print(f"  3. Memo channel 2nd law:          {max_err_2nd_memo:.3e}")
    print(f"  4. Gen reverse-time deficit:      {max_err_rev_gen:.3e}")
    print(f"  5. Memo reverse-time deficit:     {max_err_rev_memo:.3e}")
    print(f"  6. Generalization gap law:        {max_err_gen_gap:.3e}")
    print(f"  7. Speed limit violations:        {speed_limit_violations}")
    print(f"  8. SDPI bound violations:         {sdpi_violations}")
    print("=" * 84)


if __name__ == "__main__":
    run_verification()

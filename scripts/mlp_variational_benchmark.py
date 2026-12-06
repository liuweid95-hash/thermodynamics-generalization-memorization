#!/usr/bin/env python3
"""
Compact 2-Layer SiLU MLP Variational 3-Channel Estimator & Medium-Dimensional OU Scaling Benchmark:

Part 1 (Exp 3C — Compact 2-Layer SiLU MLP, d=7, n=4, Noisy 2D XOR vs Anti-XOR):
  - Records risk trace EVERY 10 steps (dt_trace = 0.10) so EVERY snapshot t in
    [0.5, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0] AND window
    endpoints 0.50 and 20.00 land EXACTLY on trace grid timestamps (ZERO 0.4 vs 0.5 mismatch!).
  - Exact centered difference (gen[t+0.1] - gen[t-0.1]) / 0.2 for empirical d(gen)/dt.
  - Conditional 500-resample stratified Dirichlet(1) Bayesian bootstrap on held-out blind test
    trajectories using a SINGLE SHARED (500, 16, K_te) weight tensor across all 12 snapshots:
      * Coherent 95% CIs on Sigma_tot^FP, Sigma_base, Sigma_gen, Sigma_memo,
      * ALL 3 SIGNED cross terms c01, c12, c02 (normalized by Sigma_tot^FP),
      * 3-channel L2-vs-FP closure discrepancy ((S_b+S_g+S_m) - S_tot^FP)/S_tot^FP + 95% CI,
      * eta_L2, eta_FP, AND paired difference (eta_FP - eta_L2) + 95% CI,
      * Reconstructed D*dI_memo + 95% CI (explicitly verifying where CI < 0!),
      * Coherent 95% CIs on Theorem 3A Pearson r, slope, intercept, and exact [0.5, 20.0] integrated error!
  - Antithetic midpoint variational cross-check at TWO step sizes dt_cj in {0.005, 0.0025}.
  - Independent Heun SDE step-size stability check (dt = 0.005 vs 0.01 on risk/acc trace).
  - Archives derived outputs + runtime metadata to paper/data/mlp_variational_results.npz and exports Fig. 4 (fig3_real_mlp_3channel.{pdf,png}).

Part 2 (Dimension & Sample-Size Variational FP Benchmark, d in {4, 8, 16, 32}):
  - Computes EXACT analytical total EP in float64:
      Sigma_tot^exact = (1/D) * [d * V_t * (D/V_t - kappa)^2 + kappa^2 * exp(-2*kappa*t) * E||S||^2].
  - Computes high-precision float64 Monte Carlo reference (16 x 8,192 = 131,072 samples) for
    channel split & eta_gen WITH explicit Monte Carlo standard errors (+/- SE).
  - Saves S_centers, exact totals, MC references/SEs, estimator results, and metadata to
    paper/data/ou_scaling_results.npz and exports Fig. S3 (figS3_variational_fp_scaling.{pdf,png}).
"""

import math
import os
import platform
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.labelsize": 8.5,
    "axes.titlesize": 8.6,
    "legend.fontsize": 6.8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.linewidth": 0.7,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

os.makedirs("paper/figures", exist_ok=True)
os.makedirs("paper/data", exist_ok=True)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class BatchedVelocityNet:
    def __init__(self, B, d, M, mu, sig, device):
        self.B = B; self.d = d; self.M = M
        self.mu = mu.detach(); self.sig = sig.detach(); self.device = device
        scale1 = 1.0 / math.sqrt(d)
        scale2 = 0.05 / math.sqrt(M)
        self.W1 = (torch.randn(B, M, d, device=device) * scale1).requires_grad_(True)
        self.b1 = torch.zeros(B, 1, M, device=device, requires_grad=True)
        self.W2 = (torch.randn(B, d, M, device=device) * scale2).requires_grad_(True)
        self.A = torch.zeros(B, d, d, device=device, requires_grad=True)
        self.b2 = torch.zeros(B, 1, d, device=device, requires_grad=True)
        self.params = [self.W1, self.b1, self.W2, self.A, self.b2]

    def forward_with_div(self, w):
        wt = (w - self.mu) / self.sig
        z = torch.einsum("bnd,bmd->bnm", wt, self.W1) + self.b1
        s = torch.sigmoid(z)
        h = z * s
        dh = s * (1.0 + z * (1.0 - s))
        out = torch.einsum("bnm,bdm->bnd", h, self.W2) + torch.einsum("bne,bde->bnd", wt, self.A) + self.b2
        W1_sc = self.W1 / self.sig
        c_div = (self.W2.transpose(1, 2) * W1_sc).sum(dim=-1)
        div_lin = (torch.diagonal(self.A, dim1=1, dim2=2) / self.sig.squeeze(1)).sum(dim=-1, keepdim=True)
        div = torch.einsum("bnm,bm->bn", dh, c_div) + div_lin
        return out, div

    def forward_only(self, w):
        wt = (w - self.mu) / self.sig
        z = torch.einsum("bnd,bmd->bnm", wt, self.W1) + self.b1
        h = z * torch.sigmoid(z)
        return torch.einsum("bnm,bdm->bnd", h, self.W2) + torch.einsum("bne,bde->bnd", wt, self.A) + self.b2


def train_velocity_net(w_tr, F_tr, weights_tr, w_val, F_val, weights_val, D,
                       M=80, steps=400, lr=1.5e-2, wd=5e-4, batch_size=None, eval_every=25):
    B, N, d = w_tr.shape
    device = w_tr.device
    w_mean = (weights_tr[:, :, None] * w_tr).sum(dim=1, keepdim=True)
    w_var = (weights_tr[:, :, None] * ((w_tr - w_mean) ** 2)).sum(dim=1, keepdim=True)
    w_sig = torch.sqrt(w_var.clamp(min=1e-4))

    net = BatchedVelocityNet(B, d, M, w_mean, w_sig, device)
    opt = torch.optim.Adam(net.params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.03)
    best_val = torch.full((B,), float("inf"), device=device)
    best_params = [p.detach().clone() for p in net.params]

    use_mb = (batch_size is not None) and (batch_size < N)
    for step in range(1, steps + 1):
        if use_mb:
            idx = torch.randint(0, N, (batch_size,), device=device)
            wb, Fb = w_tr[:, idx, :], F_tr[:, idx, :]
            wtb = weights_tr[:, idx]
            wtb = wtb / wtb.sum(dim=1, keepdim=True)
        else:
            wb, Fb, wtb = w_tr, F_tr, weights_tr

        opt.zero_grad()
        g, div = net.forward_with_div(wb)
        per_sample = (g * g).sum(-1) - 2.0 * (g * Fb).sum(-1) - 2.0 * D * div
        loss_vec = (wtb * per_sample).sum(dim=1)
        reg = wd * ((net.W1 ** 2).mean(dim=(1, 2)) + (net.W2 ** 2).mean(dim=(1, 2)) + (net.A ** 2).mean(dim=(1, 2)))
        (loss_vec + reg).sum().backward()
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == steps:
            with torch.no_grad():
                gv, divv = net.forward_with_div(w_val)
                val_vec = (weights_val * ((gv * gv).sum(-1) - 2.0 * (gv * F_val).sum(-1) - 2.0 * D * divv)).sum(dim=1)
                improved = val_vec < best_val
                if improved.any():
                    best_val = torch.where(improved, val_vec, best_val)
                    for bp, p in zip(best_params, net.params):
                        mask = improved.view([B] + [1] * (p.ndim - 1))
                        bp.copy_(torch.where(mask, p.detach(), bp))

    with torch.no_grad():
        for p, bp in zip(net.params, best_params):
            p.copy_(bp)
        gv, divv = net.forward_with_div(w_val)
        A_val = (weights_val * ((gv * F_val).sum(-1) + D * divv)).sum(dim=1)
        B_val = (weights_val * (gv * gv).sum(-1)).sum(dim=1)
        alpha = torch.clamp(A_val / B_val.clamp(min=1e-12), min=0.0, max=1.2)
        net.W2.mul_(alpha.view(B, 1, 1))
        net.A.mul_(alpha.view(B, 1, 1))
        net.b2.mul_(alpha.view(B, 1, 1))
    return net


def run_mlp_variational_benchmark(seed=2027, n_boot=500):
    t0_wall = time.perf_counter()
    device = get_device()
    torch.manual_seed(seed)
    np.random.seed(seed)

    meta = f"Python {platform.python_version()}, PyTorch {torch.__version__}, NumPy {np.__version__}, device={device}, dtype=float32, seed={seed}"
    print("=" * 118)
    print(f"COMPACT 2-LAYER SiLU MLP (d=7): EXACT-TIMESTAMP TRACE (dt_trace=0.10) + SHARED {n_boot}x DIRICHLET(1) BAYESIAN BOOTSTRAP")
    print(f"         {meta}")
    print("=" * 118)

    X = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], device=device)
    y_xor = torch.tensor([1.0, -1.0, -1.0, 1.0], device=device)
    bits = torch.tensor([[(s >> i) & 1 for i in range(4)] for s in range(16)], dtype=torch.float32, device=device)
    Y_all = 2.0 * bits - 1.0

    eps = 0.35
    eta_carnot = (((1.0 - eps) ** 4 - eps ** 4) / ((1.0 - eps) ** 4 + eps ** 4)) ** 2
    matches_pos = (Y_all == y_xor[None, :]).sum(dim=1)
    p_S_g_pos = ((1.0 - eps) ** matches_pos) * (eps ** (4 - matches_pos))
    p_S_g_neg = ((1.0 - eps) ** (4 - matches_pos)) * (eps ** matches_pos)
    p_S_g_T = torch.stack([p_S_g_neg, p_S_g_pos], dim=0)
    p_S = 0.5 * (p_S_g_neg + p_S_g_pos)
    post_pos_g_S = 0.5 * p_S_g_pos / p_S
    rho_prior_sq = float((p_S * ((2.0 * post_pos_g_S - 1.0) ** 2)).sum().item())

    lam = 0.04; D = 0.015; sig0 = 0.20; dt = 0.01; T_end = 22.0
    n_steps = int(round(T_end / dt))
    K_tr, K_val, K_te = 7168, 2048, 7168
    K_tot = K_tr + K_val + K_te
    i_val0, i_te0 = K_tr, K_tr + K_val

    y_mean_T = torch.stack([-(1.0 - 2.0 * eps) * y_xor, (1.0 - 2.0 * eps) * y_xor], dim=0)
    irred_var = 2.0 * eps * (1.0 - eps)

    def forward_and_force(w, Y_target):
        a1, a2 = w[..., 0:1], w[..., 1:2]
        u1, u2, c = w[..., 2:4], w[..., 4:6], w[..., 6:7]
        z1 = torch.einsum("skd,nd->skn", u1, X)
        z2 = torch.einsum("skd,nd->skn", u2, X)
        s1, s2 = torch.sigmoid(z1), torch.sigmoid(z2)
        h1, h2 = z1 * s1, z2 * s2
        dh1, dh2 = s1 * (1.0 + z1 * (1.0 - s1)), s2 * (1.0 + z2 * (1.0 - s2))
        f = a1 * h1 + a2 * h2 + c
        err = f - Y_target[:, None, :]
        g_f = 0.25 * err
        grad = torch.cat([
            (g_f * h1).sum(-1, keepdim=True),
            (g_f * h2).sum(-1, keepdim=True),
            torch.einsum("skn,nd->skd", g_f * a1 * dh1, X),
            torch.einsum("skn,nd->skd", g_f * a2 * dh2, X),
            g_f.sum(-1, keepdim=True),
        ], dim=-1) + lam * w
        r_emp = 0.125 * (err ** 2).sum(-1) + 0.5 * lam * (w ** 2).sum(-1)
        return f, r_emp, -grad

    def pop_force_for_theta(w, t_idx):
        a1, a2 = w[..., 0:1], w[..., 1:2]
        u1, u2, c = w[..., 2:4], w[..., 4:6], w[..., 6:7]
        z1 = torch.einsum("skd,nd->skn", u1, X)
        z2 = torch.einsum("skd,nd->skn", u2, X)
        s1, s2 = torch.sigmoid(z1), torch.sigmoid(z2)
        h1, h2 = z1 * s1, z2 * s2
        dh1, dh2 = s1 * (1.0 + z1 * (1.0 - s1)), s2 * (1.0 + z2 * (1.0 - s2))
        f = a1 * h1 + a2 * h2 + c
        err = f - y_mean_T[t_idx][None, None, :]
        g_f = 0.25 * err
        grad = torch.cat([
            (g_f * h1).sum(-1, keepdim=True),
            (g_f * h2).sum(-1, keepdim=True),
            torch.einsum("skn,nd->skd", g_f * a1 * dh1, X),
            torch.einsum("skn,nd->skd", g_f * a2 * dh2, X),
            g_f.sum(-1, keepdim=True),
        ], dim=-1) + lam * w
        return -grad

    w = sig0 * torch.randn(16, K_tot, 7, device=device)

    snap_times = [0.5, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0]
    snap_steps = {int(round(ts / dt)): ts for ts in snap_times}
    # CRITICAL FIX: record every 10 steps (dt_trace = 0.10) so EVERY snapshot & endpoint aligns EXACTLY!
    trace_every = 10

    trace_t, trace_Remp, trace_Rpop, trace_gen, trace_acc = [], [], [], [], []
    trace_fc, trace_flin, trace_fxor = [], [], []
    # Also store per-trajectory gen_gap at t=0.50 and t=20.00 (and t +/- 0.10 around every snapshot) for exact coherent trajectory bootstrap!
    gen_sk_by_step = {}
    needed_trace_steps = set()
    for st in snap_steps:
        needed_trace_steps.update([st - trace_every, st, st + trace_every])

    wt_base_tr = (p_S[:, None].expand(16, K_tr) / K_tr).reshape(1, 16 * K_tr)
    wt_T_tr = (p_S_g_T[:, :, None].expand(2, 16, K_tr) / K_tr).reshape(2, 16 * K_tr)
    wt_S_tr = torch.full((16, K_tr), 1.0 / K_tr, device=device)

    wt_base_val = (p_S[:, None].expand(16, K_val) / K_val).reshape(1, 16 * K_val)
    wt_T_val = (p_S_g_T[:, :, None].expand(2, 16, K_val) / K_val).reshape(2, 16 * K_val)
    wt_S_val = torch.full((16, K_val), 1.0 / K_val, device=device)

    p_S_np = p_S.cpu().numpy()
    p_TS_np = (0.5 * p_S_g_T).cpu().numpy()
    post_np = p_TS_np / p_S_np[None, :]
    post_t = torch.tensor(post_np, dtype=torch.float32, device=device)

    wt_S_te_flat = (p_S[:, None].expand(16, K_te) / K_te)
    wt_TS_te = 0.5 * p_S_g_T[:, :, None].expand(2, 16, K_te) / K_te

    # SINGLE SHARED trajectory-level Dirichlet(1) Bayesian bootstrap weights across all 12 snapshots!
    rng_boot = np.random.default_rng(seed + 1000)
    W_boot = rng_boot.exponential(1.0, size=(n_boot, 16, K_te))
    W_boot /= W_boot.sum(axis=2, keepdims=True)
    # Pre-multiply by p_S_np so weighted expectation over (s, k) is a single tensor contraction!
    W_boot_pS = W_boot * p_S_np[None, :, None]  # (n_boot, 16, K_te)

    def boot_vec(arr_sk):
        # arr_sk: (16, K_te) -> returns (n_boot,)
        return np.einsum("bsk,sk->b", W_boot_pS, arr_sk)

    def wmean(arr_sk):
        return float(np.sum(p_S_np * arr_sk.mean(axis=1)))

    def ci95(v):
        return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

    snaps = []
    boot_dgen_vel_mat = []
    boot_dImemo_mat = []

    def measure_snapshot(t_val, w_cur):
        with torch.no_grad():
            _, _, F_all = forward_and_force(w_cur, Y_all)
        w_tr, F_tr = w_cur[:, :i_val0, :], F_all[:, :i_val0, :]
        w_val, F_val = w_cur[:, i_val0:i_te0, :], F_all[:, i_val0:i_te0, :]
        w_te, F_te = w_cur[:, i_te0:, :], F_all[:, i_te0:, :]

        net_base = train_velocity_net(
            w_tr.reshape(1, 16 * K_tr, 7), F_tr.reshape(1, 16 * K_tr, 7), wt_base_tr,
            w_val.reshape(1, 16 * K_val, 7), F_val.reshape(1, 16 * K_val, 7), wt_base_val,
            D, M=112, steps=400, lr=1.5e-2, wd=3e-4, batch_size=32768,
        )
        net_T = train_velocity_net(
            w_tr.reshape(1, 16 * K_tr, 7).expand(2, 16 * K_tr, 7),
            F_tr.reshape(1, 16 * K_tr, 7).expand(2, 16 * K_tr, 7),
            wt_T_tr,
            w_val.reshape(1, 16 * K_val, 7).expand(2, 16 * K_val, 7),
            F_val.reshape(1, 16 * K_val, 7).expand(2, 16 * K_val, 7),
            wt_T_val,
            D, M=112, steps=400, lr=1.5e-2, wd=3e-4, batch_size=32768,
        )
        net_S = train_velocity_net(
            w_tr, F_tr, wt_S_tr,
            w_val, F_val, wt_S_val,
            D, M=64, steps=420, lr=1.5e-2, wd=8e-4, batch_size=None,
        )

        with torch.no_grad():
            vb_flat, div_b_flat = net_base.forward_with_div(w_te.reshape(1, 16 * K_te, 7))
            v_base = vb_flat.reshape(16, K_te, 7); div_base = div_b_flat.reshape(16, K_te)
            vT_flat, div_T_flat = net_T.forward_with_div(w_te.reshape(1, 16 * K_te, 7).expand(2, 16 * K_te, 7))
            v_T = vT_flat.reshape(2, 16, K_te, 7); div_T = div_T_flat.reshape(2, 16, K_te)
            v_S, div_S = net_S.forward_with_div(w_te)

            a_base_sk = (((v_base * F_te).sum(-1) + D * div_base) / D).cpu().numpy().astype(np.float64)
            b_base_sk = (((v_base ** 2).sum(-1)) / D).cpu().numpy().astype(np.float64)
            j_base_sk = 2.0 * a_base_sk - b_base_sk

            a_T_tsk = (((v_T * F_te[None]).sum(-1) + D * div_T) / D)
            b_T_tsk = ((v_T ** 2).sum(-1) / D)
            j_T_sk = (post_t[:, :, None] * (2.0 * a_T_tsk - b_T_tsk)).sum(0).cpu().numpy().astype(np.float64)
            a_T_sk = (post_t[:, :, None] * a_T_tsk).sum(0).cpu().numpy().astype(np.float64)
            b_T_sk = (post_t[:, :, None] * b_T_tsk).sum(0).cpu().numpy().astype(np.float64)

            a_S_sk = (((v_S * F_te).sum(-1) + D * div_S) / D).cpu().numpy().astype(np.float64)
            b_S_sk = (((v_S ** 2).sum(-1)) / D).cpu().numpy().astype(np.float64)
            j_S_sk = 2.0 * a_S_sk - b_S_sk

            dv_gen = v_T - v_base[None]
            dv_memo = v_S[None] - v_T
            s_gen_sk = (post_t[:, :, None] * (dv_gen ** 2).sum(-1) / D).sum(0).cpu().numpy().astype(np.float64)
            s_memo_sk = (post_t[:, :, None] * (dv_memo ** 2).sum(-1) / D).sum(0).cpu().numpy().astype(np.float64)
            c01_sk = (post_t[:, :, None] * 2.0 * (v_base[None] * dv_gen).sum(-1) / D).sum(0).cpu().numpy().astype(np.float64)
            c12_sk = (post_t[:, :, None] * 2.0 * (dv_gen * dv_memo).sum(-1) / D).sum(0).cpu().numpy().astype(np.float64)
            c02_sk = (post_t[:, :, None] * 2.0 * (v_base[None] * dv_memo).sum(-1) / D).sum(0).cpu().numpy().astype(np.float64)

            # Antithetic midpoint variational cross-check at TWO step sizes: 0.005 and 0.0025!
            cj_vals = {}
            for dt_cj in [0.005, 0.0025]:
                xi = torch.randn_like(w_te)
                dB = math.sqrt(2.0 * D * dt_cj) * xi
                w_p = w_te + F_te * dt_cj + dB; w_m = w_te + F_te * dt_cj - dB
                gp = net_S.forward_only(0.5 * (w_te + w_p)); gm = net_S.forward_only(0.5 * (w_te + w_m))
                Yp = (w_p - w_te) / dt_cj; Ym = (w_m - w_te) / dt_cj
                arr = (0.5 * (2.0 * (gp * Yp).sum(-1) - (gp ** 2).sum(-1) + 2.0 * (gm * Ym).sum(-1) - (gm ** 2).sum(-1)) / D).cpu().numpy().astype(np.float64)
                cj_vals[dt_cj] = wmean(arr)

            # Theorem 3A per-particle rates:
            F_pop_T = torch.stack([pop_force_for_theta(w_te, 0), pop_force_for_theta(w_te, 1)], dim=0)
            dF = F_te[None] - F_pop_T
            dgen_vel_sk = (post_t[:, :, None] * (dF * v_S[None]).sum(-1)).sum(0).cpu().numpy().astype(np.float64)
            wbias_sk = (post_t[:, :, None] * (dF * v_T).sum(-1)).sum(0).cpu().numpy().astype(np.float64)
            dqmemo_sk = (post_t[:, :, None] * (dF * dv_memo).sum(-1)).sum(0).cpu().numpy().astype(np.float64)
            dImemo_sk = dqmemo_sk - D * s_memo_sk

        # Point estimates
        J_base, J_T, J_S = wmean(j_base_sk), wmean(j_T_sk), wmean(j_S_sk)
        S_base_n, S_gen_n, S_memo_n = wmean(b_base_sk), wmean(s_gen_sk), wmean(s_memo_sk)
        S_gen_fp = max(J_T - J_base, 0.0); S_memo_fp = max(J_S - J_T, 0.0)
        c01, c12, c02 = wmean(c01_sk), wmean(c12_sk), wmean(c02_sk)
        c01_r, c12_r, c02_r = c01 / max(J_S, 1e-12), c12 / max(J_S, 1e-12), c02 / max(J_S, 1e-12)
        cross_max_rel = max(abs(c01_r), abs(c12_r), abs(c02_r))
        closure_rel = ((S_base_n + S_gen_n + S_memo_n) - J_S) / max(J_S, 1e-12)

        ab_base = wmean(a_base_sk) / max(wmean(b_base_sk), 1e-12)
        ab_theta = wmean(a_T_sk) / max(wmean(b_T_sk), 1e-12)
        ab_S = wmean(a_S_sk) / max(wmean(b_S_sk), 1e-12)
        eta_norm = S_gen_n / max(S_gen_n + S_memo_n, 1e-12)
        eta_fp = S_gen_fp / max(S_gen_fp + S_memo_fp, 1e-12)
        dgen_vel = wmean(dgen_vel_sk); W_bias = wmean(wbias_sk)
        D_Smemo = D * S_memo_n; D_dImemo = wmean(dImemo_sk)

        # Shared 500x Dirichlet(1) Bayesian bootstrap!
        jb = boot_vec(j_base_sk); jt = boot_vec(j_T_sk); js = boot_vec(j_S_sk)
        sb = boot_vec(b_base_sk); sg = boot_vec(s_gen_sk); sm = boot_vec(s_memo_sk)
        bc01 = boot_vec(c01_sk); bc12 = boot_vec(c12_sk); bc02 = boot_vec(c02_sk)
        bdg = boot_vec(dgen_vel_sk); bdim = boot_vec(dImemo_sk)

        sg_fp = np.maximum(jt - jb, 0.0); sm_fp = np.maximum(js - jt, 0.0)
        b_eta_n = sg / np.maximum(sg + sm, 1e-12)
        b_eta_fp = sg_fp / np.maximum(sg_fp + sm_fp, 1e-12)
        b_eta_diff = b_eta_fp - b_eta_n
        b_cross = np.maximum(np.maximum(np.abs(bc01), np.abs(bc12)), np.abs(bc02)) / np.maximum(js, 1e-12)
        b_clos = ((sb + sg + sm) - js) / np.maximum(js, 1e-12)

        boot_dgen_vel_mat.append(bdg)
        boot_dImemo_mat.append(bdim)

        return {
            "t": t_val,
            "S_base_fp": J_base, "S_bg_fp": J_T, "S_tot_fp": J_S, "S_tot_fp_ci": ci95(js),
            "S_base_n": S_base_n, "S_gen_n": S_gen_n, "S_gen_n_ci": ci95(sg),
            "S_memo_n": S_memo_n, "S_memo_n_ci": ci95(sm),
            "S_gen_fp": S_gen_fp, "S_memo_fp": S_memo_fp,
            "S_tot_cj005": cj_vals[0.005], "S_tot_cj0025": cj_vals[0.0025],
            "c01_rel": c01_r, "c12_rel": c12_r, "c02_rel": c02_r,
            "cross_max_rel": cross_max_rel, "cross_ci": ci95(b_cross),
            "closure_rel": closure_rel, "closure_ci": ci95(b_clos),
            "ab_base": ab_base, "ab_theta": ab_theta, "ab_S": ab_S,
            "eta_norm": eta_norm, "eta_norm_ci": ci95(b_eta_n),
            "eta_fp": eta_fp, "eta_fp_ci": ci95(b_eta_fp),
            "eta_diff": eta_fp - eta_norm, "eta_diff_ci": ci95(b_eta_diff),
            "dgen_vel": dgen_vel, "dgen_vel_ci": ci95(bdg),
            "D_Smemo": D_Smemo, "W_bias": W_bias,
            "D_dImemo": D_dImemo, "D_dImemo_ci": ci95(bdim),
        }

    sqrt_2Ddt = math.sqrt(2.0 * D * dt)
    for step in range(n_steps + 1):
        t = round(step * dt, 6)
        if step % trace_every == 0:
            with torch.no_grad():
                w_te_cur = w[:, i_te0:, :]
                f, r_emp, _ = forward_and_force(w_te_cur, Y_all)
                r_pop_neg = 0.125 * ((f - y_mean_T[0]) ** 2).sum(-1) + irred_var + 0.5 * lam * (w_te_cur ** 2).sum(-1)
                r_pop_pos = 0.125 * ((f - y_mean_T[1]) ** 2).sum(-1) + irred_var + 0.5 * lam * (w_te_cur ** 2).sum(-1)
                r_pop_sk = post_t[0, :, None] * r_pop_neg + post_t[1, :, None] * r_pop_pos
                gen_sk = (r_pop_sk - r_emp).cpu().numpy().astype(np.float64)
                if step in needed_trace_steps:
                    gen_sk_by_step[step] = gen_sk
                R_emp_v = float((wt_S_te_flat * r_emp).sum().item())
                R_pop_v = float((wt_TS_te[0] * r_pop_neg + wt_TS_te[1] * r_pop_pos).sum().item())
                acc_neg = float((wt_TS_te[0] * (f * (-y_xor) > 0).float().mean(-1)).sum().item())
                acc_pos = float((wt_TS_te[1] * (f * y_xor > 0).float().mean(-1)).sum().item())
                fc = float((wt_S_te_flat * f.mean(-1).pow(2)).sum().item())
                fl = float((wt_S_te_flat * ((f * X[:, 0]).mean(-1).pow(2) + (f * X[:, 1]).mean(-1).pow(2))).sum().item())
                fx = float((wt_S_te_flat * (f * y_xor).mean(-1).pow(2)).sum().item())
                trace_t.append(t); trace_Remp.append(R_emp_v); trace_Rpop.append(R_pop_v)
                trace_gen.append(R_pop_v - R_emp_v); trace_acc.append(acc_neg + acc_pos)
                trace_fc.append(fc); trace_flin.append(fl); trace_fxor.append(fx)

        if step in snap_steps:
            res = measure_snapshot(snap_steps[step], w)
            snaps.append(res)
            cj5 = abs(res["S_tot_cj005"] - res["S_tot_fp"]) / max(res["S_tot_fp"], 1e-12)
            cj25 = abs(res["S_tot_cj0025"] - res["S_tot_fp"]) / max(res["S_tot_fp"], 1e-12)
            print(
                f"t={t:5.2f} | S_tot={res['S_tot_fp']:6.3f}[{res['S_tot_fp_ci'][0]:5.3f},{res['S_tot_fp_ci'][1]:5.3f}] "
                f"| clos={res['closure_rel']*100:+5.2f}% | cross={res['cross_max_rel']*100:5.2f}% ({res['c01_rel']*100:+.1f},{res['c12_rel']*100:+.1f},{res['c02_rel']*100:+.1f})% "
                f"| CJ=({cj5*100:.2f}%,{cj25*100:.2f}%) | eta_L2={res['eta_norm']:.4f} | eta_FP={res['eta_fp']:.4f} "
                f"| diff_CI=[{res['eta_diff_ci'][0]:+.4f},{res['eta_diff_ci'][1]:+.4f}] | DdI={res['D_dImemo']:+.5f}[{res['D_dImemo_ci'][0]:+.5f},{res['D_dImemo_ci'][1]:+.5f}]"
            )

        if step < n_steps:
            with torch.no_grad():
                _, _, F1 = forward_and_force(w, Y_all)
                noise = sqrt_2Ddt * torch.randn_like(w)
                w_pred = w + F1 * dt + noise
                _, _, F2 = forward_and_force(w_pred, Y_all)
                w = w + 0.5 * (F1 + F2) * dt + noise

    # EXACT timestamp-matched centered differences and EXACT [0.50, 20.00] endpoint budget + coherent 500x bootstrap!
    trace_t = np.array(trace_t)
    trace_gen = np.array(trace_gen)
    ts = np.array([r["t"] for r in snaps])

    dgen_emp = []
    boot_dgen_emp_mat = []
    for st in [int(round(x / dt)) for x in snap_times]:
        g_m = gen_sk_by_step[st - trace_every]
        g_p = gen_sk_by_step[st + trace_every]
        dg_sk = (g_p - g_m) / (2.0 * trace_every * dt)  # exact centered difference at t with h = 0.10!
        dgen_emp.append(wmean(dg_sk))
        boot_dgen_emp_mat.append(boot_vec(dg_sk))
    dgen_emp = np.array(dgen_emp)
    dgen_vel = np.array([r["dgen_vel"] for r in snaps])
    for r, de in zip(snaps, dgen_emp):
        r["dgen_emp"] = float(de)

    # Exact [0.50, 20.00] endpoints!
    st0 = int(round(0.5 / dt)); st1 = int(round(20.0 / dt))
    dgen_win_sk = gen_sk_by_step[st1] - gen_sk_by_step[st0]
    exact_dgen_win = wmean(dgen_win_sk)
    int_emp = float(np.trapezoid(dgen_emp, ts))
    int_vel = float(np.trapezoid(dgen_vel, ts))
    rel_int_err = abs(int_vel - exact_dgen_win) / abs(exact_dgen_win)
    slope, intercept = np.polyfit(dgen_emp, dgen_vel, 1)
    corr = float(np.corrcoef(dgen_emp, dgen_vel)[0, 1])

    # Coherent 500x trajectory bootstrap for Law III global metrics!
    B_emp = np.stack(boot_dgen_emp_mat, axis=1)  # (n_boot, 12)
    B_vel = np.stack(boot_dgen_vel_mat, axis=1)  # (n_boot, 12)
    B_win_ex = boot_vec(dgen_win_sk)
    b_corr = np.empty(n_boot); b_slope = np.empty(n_boot); b_intc = np.empty(n_boot); b_rel = np.empty(n_boot)
    for b in range(n_boot):
        b_corr[b] = float(np.corrcoef(B_emp[b], B_vel[b])[0, 1])
        sl, ic = np.polyfit(B_emp[b], B_vel[b], 1)
        b_slope[b] = sl; b_intc[b] = ic
        iv = float(np.trapezoid(B_vel[b], ts))
        b_rel[b] = abs(iv - B_win_ex[b]) / abs(B_win_ex[b])

    # Paired Brownian-coupling Heun step-size check (dt=0.005 vs dt=0.01, identical W_0, dB_coarse = dB_fine1 + dB_fine2)
    paired_heun = run_paired_heun_check(seed=seed + 77, K_chk=2048, device=device)
    gen_chk = {t: paired_heun["fine"][i] for i, t in enumerate(paired_heun["t"])}

    cj5_med = float(np.median([abs(r["S_tot_cj005"] - r["S_tot_fp"]) / max(r["S_tot_fp"], 1e-12) for r in snaps]))
    cj25_med = float(np.median([abs(r["S_tot_cj0025"] - r["S_tot_fp"]) / max(r["S_tot_fp"], 1e-12) for r in snaps]))
    print("-" * 118)
    print(f"COMPACT 2-LAYER SiLU MLP SUMMARY (EXACT [0.50, 20.00] MATCH, Wall={time.perf_counter()-t0_wall:.1f}s):")
    print(f"  Accuracy [0, 22]: {trace_acc[0]*100:.2f}% -> {trace_acc[-1]*100:.2f}% | E[f_xor^2]: {trace_fxor[0]:.4f} -> {trace_fxor[-1]:.4f}")
    print(f"  Antithetic midpoint var. check median diff: dt_CJ=0.005 -> {cj5_med*100:.2f}%, dt_CJ=0.0025 -> {cj25_med*100:.2f}%")
    print(f"  Exact [0.50, 20.00] Theorem 3A:")
    print(f"    r         = {corr:.5f}  95% CI [{ci95(b_corr)[0]:.5f}, {ci95(b_corr)[1]:.5f}]")
    print(f"    slope     = {slope:.4f}   95% CI [{ci95(b_slope)[0]:.4f}, {ci95(b_slope)[1]:.4f}]")
    print(f"    intercept = {intercept:+.5f} 95% CI [{ci95(b_intc)[0]:+.5f}, {ci95(b_intc)[1]:+.5f}]")
    print(f"    Delta gen [0.50, 20.00] exact = {exact_dgen_win:+.6f} | trapz(emp) = {int_emp:+.6f} | trapz(vel) = {int_vel:+.6f}")
    print(f"    Integrated rel err = {rel_int_err*100:.2f}%  95% CI [{ci95(b_rel)[0]*100:.2f}%, {ci95(b_rel)[1]*100:.2f}%]")
    print("  Paired Brownian-coupling Heun check (dt=0.005 minus dt=0.01, K=2,048/dataset):")
    for i_h, t_h in enumerate(paired_heun["t"]):
        print(f"    t={t_h:4.1f}: fine={paired_heun['fine'][i_h]:.6f}, coarse={paired_heun['coarse'][i_h]:.6f}, diff={paired_heun['diff'][i_h]:+.2e} +/- {paired_heun['se'][i_h]:.2e}")

    # Save comprehensive derived outputs to paper/data/mlp_variational_results.npz!
    np.savez(
        "paper/data/mlp_variational_results.npz",
        meta=meta, seed=seed, n_boot=n_boot, eta_carnot=eta_carnot, rho_prior_sq=rho_prior_sq,
        trace_t=trace_t, trace_Remp=trace_Remp, trace_Rpop=trace_Rpop, trace_gen=trace_gen,
        trace_acc=trace_acc, trace_fc=trace_fc, trace_flin=trace_flin, trace_fxor=trace_fxor,
        ts=ts,
        S_tot_fp=np.array([r["S_tot_fp"] for r in snaps]),
        S_tot_fp_lo=np.array([r["S_tot_fp_ci"][0] for r in snaps]),
        S_tot_fp_hi=np.array([r["S_tot_fp_ci"][1] for r in snaps]),
        S_base_n=np.array([r["S_base_n"] for r in snaps]),
        S_gen_n=np.array([r["S_gen_n"] for r in snaps]),
        S_gen_n_lo=np.array([r["S_gen_n_ci"][0] for r in snaps]),
        S_gen_n_hi=np.array([r["S_gen_n_ci"][1] for r in snaps]),
        S_memo_n=np.array([r["S_memo_n"] for r in snaps]),
        S_memo_n_lo=np.array([r["S_memo_n_ci"][0] for r in snaps]),
        S_memo_n_hi=np.array([r["S_memo_n_ci"][1] for r in snaps]),
        S_tot_cj005=np.array([r["S_tot_cj005"] for r in snaps]),
        S_tot_cj0025=np.array([r["S_tot_cj0025"] for r in snaps]),
        c01_rel=np.array([r["c01_rel"] for r in snaps]),
        c12_rel=np.array([r["c12_rel"] for r in snaps]),
        c02_rel=np.array([r["c02_rel"] for r in snaps]),
        cross_max_rel=np.array([r["cross_max_rel"] for r in snaps]),
        cross_lo=np.array([r["cross_ci"][0] for r in snaps]),
        cross_hi=np.array([r["cross_ci"][1] for r in snaps]),
        closure_rel=np.array([r["closure_rel"] for r in snaps]),
        closure_lo=np.array([r["closure_ci"][0] for r in snaps]),
        closure_hi=np.array([r["closure_ci"][1] for r in snaps]),
        ab_base=np.array([r["ab_base"] for r in snaps]),
        ab_theta=np.array([r["ab_theta"] for r in snaps]),
        ab_S=np.array([r["ab_S"] for r in snaps]),
        eta_norm=np.array([r["eta_norm"] for r in snaps]),
        eta_norm_lo=np.array([r["eta_norm_ci"][0] for r in snaps]),
        eta_norm_hi=np.array([r["eta_norm_ci"][1] for r in snaps]),
        eta_fp=np.array([r["eta_fp"] for r in snaps]),
        eta_fp_lo=np.array([r["eta_fp_ci"][0] for r in snaps]),
        eta_fp_hi=np.array([r["eta_fp_ci"][1] for r in snaps]),
        eta_diff=np.array([r["eta_diff"] for r in snaps]),
        eta_diff_lo=np.array([r["eta_diff_ci"][0] for r in snaps]),
        eta_diff_hi=np.array([r["eta_diff_ci"][1] for r in snaps]),
        dgen_emp=dgen_emp, dgen_vel=dgen_vel,
        dgen_vel_lo=np.array([r["dgen_vel_ci"][0] for r in snaps]),
        dgen_vel_hi=np.array([r["dgen_vel_ci"][1] for r in snaps]),
        D_Smemo=np.array([r["D_Smemo"] for r in snaps]),
        W_bias=np.array([r["W_bias"] for r in snaps]),
        D_dImemo=np.array([r["D_dImemo"] for r in snaps]),
        D_dImemo_lo=np.array([r["D_dImemo_ci"][0] for r in snaps]),
        D_dImemo_hi=np.array([r["D_dImemo_ci"][1] for r in snaps]),
        law3_corr=corr, law3_corr_ci=ci95(b_corr),
        law3_slope=slope, law3_slope_ci=ci95(b_slope),
        law3_intercept=intercept, law3_intercept_ci=ci95(b_intc),
        exact_dgen_win=exact_dgen_win, int_emp=int_emp, int_vel=int_vel,
        rel_int_err=rel_int_err, rel_int_err_ci=ci95(b_rel),
        paired_heun_t=paired_heun["t"], paired_heun_fine=paired_heun["fine"],
        paired_heun_coarse=paired_heun["coarse"], paired_heun_diff=paired_heun["diff"],
        paired_heun_se=paired_heun["se"],
    )

    # Export updated Fig. 4 (fig3_real_mlp_3channel.{pdf,png})
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.95), dpi=300)
    ax = axes[0, 0]
    l1, = ax.plot(trace_t, trace_fc, lw=1.4, color="#8c564b", ls=":", label=r"$\mathbb{E}[f_{\mathrm{const}}^2]$ ($O(w)$)")
    l2, = ax.plot(trace_t, trace_flin, lw=1.4, color="#d62728", ls="--", label=r"$\mathbb{E}[f_{\mathrm{lin}}^2]$ ($O(w^2)$)")
    l3, = ax.plot(trace_t, trace_fxor, lw=1.7, color="#2ca02c", label=r"$\mathbb{E}[f_{\mathrm{XOR}}^2]$ ($O(w^3)$)")
    ax2 = ax.twinx()
    l4, = ax2.plot(trace_t, np.array(trace_acc) * 100.0, lw=1.5, color="#1f77b4", label="Clean XOR acc (%)")
    ax.set_title(r"(a) Compact 2-Layer SiLU MLP ($d=7$): Feature Emergence")
    ax.set_xlabel(r"Training time $t$"); ax.set_ylabel("Mean squared Fourier mode")
    ax.set_ylim(-0.015, 0.45); ax2.set_ylabel("Clean XOR accuracy (%)"); ax2.set_ylim(48, 67)
    lns = [l1, l2, l3, l4]
    ax.legend(lns, [l.get_label() for l in lns], loc="upper left", frameon=True, framealpha=0.90, fontsize=6.1)
    ax.grid(alpha=0.25, lw=0.5)

    ax = axes[0, 1]
    S_tot_fp = np.array([r["S_tot_fp"] for r in snaps])
    S_tot_cj = np.array([r["S_tot_cj005"] for r in snaps])
    S_base_n = np.array([r["S_base_n"] for r in snaps])
    S_gen_n = np.array([r["S_gen_n"] for r in snaps])
    S_memo_n = np.array([r["S_memo_n"] for r in snaps])
    ax.semilogy(ts, S_tot_fp, "ko-", lw=1.5, ms=3.5, label=r"$\dot{\Sigma}_{\mathrm{tot}}$ (FP var.)")
    ax.semilogy(ts, S_tot_cj, "kx", ms=4.8, mew=1.1, label=r"$\dot{\Sigma}_{\mathrm{tot}}$ (antithetic mid.)")
    ax.semilogy(ts, S_base_n + S_gen_n + S_memo_n, "--", lw=1.2, color="#17becf", label=r"$\dot{\Sigma}_{\mathrm{base}}+\dot{\Sigma}_{\mathrm{gen}}+\dot{\Sigma}_{\mathrm{memo}}$")
    ax.semilogy(ts, S_base_n, "s-", lw=1.2, ms=3.0, color="#7f7f7f", label=r"$\dot{\Sigma}_{\mathrm{base}}$")
    ax.semilogy(ts, S_memo_n, "^-", lw=1.3, ms=3.5, color="#d62728", label=r"$\dot{\Sigma}_{\mathrm{memo}}$")
    ax.semilogy(ts, S_gen_n, "D-", lw=1.4, ms=3.5, color="#2ca02c", label=r"$\dot{\Sigma}_{\mathrm{gen}}$")
    ax.set_title("(b) Theorem 1: 3-Channel EP (Held-Out Test)")
    ax.set_xlabel(r"Training time $t$"); ax.set_ylabel("EP rate (log scale)")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.88, fontsize=5.9)
    ax.grid(True, which="both", alpha=0.22, lw=0.45)

    ax = axes[1, 0]
    eta_n = np.array([r["eta_norm"] for r in snaps])
    eta_n_lo = np.array([r["eta_norm_ci"][0] for r in snaps]); eta_n_hi = np.array([r["eta_norm_ci"][1] for r in snaps])
    eta_f = np.array([r["eta_fp"] for r in snaps])
    eta_f_lo = np.array([r["eta_fp_ci"][0] for r in snaps]); eta_f_hi = np.array([r["eta_fp_ci"][1] for r in snaps])
    ax.errorbar(ts, eta_n, yerr=[eta_n - eta_n_lo, eta_n_hi - eta_n], fmt="o-", lw=1.5, ms=3.8, capsize=2.2,
                color="#ff7f0e", label=r"$\eta_{\mathrm{gen}}$ ($L^2$ norm, cond. 95% CI)")
    ax.errorbar(ts, eta_f, yerr=[eta_f - eta_f_lo, eta_f_hi - eta_f], fmt="s--", lw=1.2, ms=3.2, capsize=2.0,
                color="#1f77b4", label=r"$\eta_{\mathrm{gen}}$ (FP diff., cond. 95% CI)")
    ax.axhline(eta_carnot, color="#d62728", ls="--", lw=1.4, label=rf"SDPI ceiling $\eta_{{\chi^2}}^\star = {eta_carnot:.3f}$")
    ax.axhline(rho_prior_sq, color="#2ca02c", ls=":", lw=1.2, label=rf"Prior $\rho_m^2(S;\Theta) = {rho_prior_sq:.3f}$")
    ax.axhspan(eta_carnot, 0.92, color="#d62728", alpha=0.09)
    ax.set_ylim(0.0, 0.90)
    ax.set_title("(c) Theorem 2A: Efficiency & Conditional 95% CIs")
    ax.set_xlabel(r"Training time $t$"); ax.set_ylabel(r"Generalization efficiency $\eta_{\mathrm{gen}}(t)$")
    ax.legend(loc="upper left", frameon=True, framealpha=0.88, fontsize=6.0)
    ax.grid(alpha=0.25, lw=0.5)

    ax = axes[1, 1]
    dg_lo = np.array([r["dgen_vel_ci"][0] for r in snaps]); dg_hi = np.array([r["dgen_vel_ci"][1] for r in snaps])
    ax.plot(ts, dgen_emp, "ko-", lw=1.5, ms=3.6, label=r"Empirical $\mathrm{d}\,\mathrm{gen}/\mathrm{d}t$")
    ax.errorbar(ts, dgen_vel, yerr=[dgen_vel - dg_lo, dg_hi - dgen_vel], fmt="--", lw=1.3, capsize=2.0,
                color="#17becf", label=rf"Thm. 3A sum ($r={corr:.4f}$)")
    ax.plot(ts, [r["D_Smemo"] for r in snaps], "^-", lw=1.1, ms=3.2, color="#1f77b4", label=r"$D\dot{\Sigma}_{\mathrm{memo}}\geq 0$")
    ax.plot(ts, [r["D_dImemo"] for r in snaps], "s-", lw=1.1, ms=3.0, color="#ff7f0e", label=r"Reconstructed $D\dot{I}_{\mathrm{memo}}$")
    ax.plot(ts, [r["W_bias"] for r in snaps], "D-", lw=1.1, ms=3.0, color="#2ca02c", label=r"$\dot{W}_{\mathrm{bias}}$")
    ax.axhline(0.0, color="gray", lw=0.6)
    ax.set_title("(d) Theorem 3A: Exact-Timestamp Gap Rate Budget")
    ax.set_xlabel(r"Training time $t$"); ax.set_ylabel("Rate of generalization-gap change")
    ax.legend(loc="upper right", frameon=True, framealpha=0.88, fontsize=6.0)
    ax.grid(alpha=0.25, lw=0.5)

    fig.tight_layout(pad=0.65)
    fig.savefig("paper/figures/fig3_real_mlp_3channel.pdf")
    fig.savefig("paper/figures/fig3_real_mlp_3channel.png")
    plt.close(fig)
    print("  Saved paper/figures/fig3_real_mlp_3channel.{pdf,png}")


def run_ou_scaling_benchmark(seed=2028):
    t0 = time.perf_counter()
    device = get_device()
    torch.manual_seed(seed)
    np.random.seed(seed)
    meta = f"Python {platform.python_version()}, PyTorch {torch.__version__}, NumPy {np.__version__}, device={device}, ref=float64, est=float32, seed={seed}"

    print("\n" + "=" * 118)
    print("OU MIXTURE DIMENSION & SAMPLE-SIZE BENCHMARK (EXACT ANALYTICAL TOTAL EP + FLOAT64 MC REF WITH SEs)")
    print(f"         {meta}")
    print("=" * 118)

    kappa = 1.0; D = 0.25; V0 = 0.20; t_eval = 0.70
    e_kt = math.exp(-kappa * t_eval)
    m_scale = 1.0 - e_kt
    V_t = V0 * (e_kt ** 2) + (D / kappa) * (1.0 - e_kt ** 2)
    alpha_w = (D / V_t) - kappa
    beta_s = kappa - (D / V_t) * m_scale

    dims = [4, 8, 16, 32]
    Ks = [1024, 4096]
    results = []
    centers_dict = {}

    for d in dims:
        rng = np.random.default_rng(seed + d)
        theta_centers = np.zeros((2, d), dtype=np.float64)
        theta_centers[0] = -0.8 / math.sqrt(d)
        theta_centers[1] = +0.8 / math.sqrt(d)
        S_centers = np.zeros((16, d), dtype=np.float64)
        for ti in range(2):
            noise = rng.normal(0.0, 0.7 / math.sqrt(d), size=(8, d))
            noise -= noise.mean(axis=0, keepdims=True)
            S_centers[ti * 8:(ti + 1) * 8] = theta_centers[ti] + noise
        centers_dict[f"S_d{d}"] = S_centers

        # 1. EXACT CLOSED-FORM ANALYTICAL TOTAL EP (ZERO MC ERROR!):
        E_S_norm2 = float(np.mean(np.sum(S_centers ** 2, axis=1)))
        Sig_tot_exact = (d * V_t * ((D / V_t - kappa) ** 2) + (kappa ** 2) * (e_kt ** 2) * E_S_norm2) / D

        # 2. High-precision float64 Monte Carlo reference (16 x 8,192 = 131,072 samples) WITH MC standard errors!
        K_ref = 8192
        m_s_np = m_scale * S_centers  # (16, d)
        w_ref = m_s_np[:, None, :] + math.sqrt(V_t) * rng.standard_normal((16, K_ref, d))
        w_flat = w_ref.reshape(16 * K_ref, d)
        dist2 = np.sum((w_flat[:, None, :] - m_s_np[None, :, :]) ** 2, axis=-1)
        logp = -0.5 * dist2 / V_t
        logp -= np.max(logp, axis=1, keepdims=True)
        p_all = np.exp(logp)
        post_base = p_all / np.sum(p_all, axis=1, keepdims=True)
        E_S_base = post_base @ S_centers

        p0 = p_all[:, :8]; p0 /= np.sum(p0, axis=1, keepdims=True)
        p1 = p_all[:, 8:]; p1 /= np.sum(p1, axis=1, keepdims=True)
        E_S_T0 = p0 @ S_centers[:8]; E_S_T1 = p1 @ S_centers[8:]
        s_idx = np.repeat(np.arange(16), K_ref)
        t_idx = (s_idx >= 8)
        E_S_T_true = np.where(t_idx[:, None], E_S_T1, E_S_T0)

        v_base_gt = alpha_w * w_flat + beta_s * E_S_base
        v_T_gt = alpha_w * w_flat + beta_s * E_S_T_true
        v_S_gt = alpha_w * w_flat + beta_s * S_centers[s_idx]

        sg_samp = np.sum((v_T_gt - v_base_gt) ** 2, axis=-1) / D
        sm_samp = np.sum((v_S_gt - v_T_gt) ** 2, axis=-1) / D
        st_samp = np.sum(v_S_gt ** 2, axis=-1) / D

        Sig_tot_mc = float(np.mean(st_samp))
        Sig_gen_ref = float(np.mean(sg_samp))
        Sig_memo_ref = float(np.mean(sm_samp))
        eta_ref = Sig_gen_ref / (Sig_gen_ref + Sig_memo_ref)
        # Exact STRATIFIED Monte Carlo standard errors (16 fixed equal-weight strata a_s = 1/16, K_ref samples/stratum):
        a_s = 1.0 / 16.0
        st_strat = st_samp.reshape(16, K_ref)
        sg_strat = sg_samp.reshape(16, K_ref)
        sm_strat = sm_samp.reshape(16, K_ref)
        se_st = float(math.sqrt(np.sum((a_s ** 2) * np.var(st_strat, axis=1, ddof=1) / K_ref)))
        # Linearized delta-method influence function psi = (G - eta * (G + M)) / (G + M) within each stratum:
        den = Sig_gen_ref + Sig_memo_ref
        lin_eta_strat = (sg_strat - eta_ref * (sg_strat + sm_strat)) / den
        se_eta = float(math.sqrt(np.sum((a_s ** 2) * np.var(lin_eta_strat, axis=1, ddof=1) / K_ref)))

        S_t = torch.tensor(S_centers.astype(np.float32), device=device)
        m_s = m_scale * S_t

        for K_tr in Ks:
            K_val = max(K_tr // 4, 512)
            K_te = 2048
            w_all = m_s[:, None, :] + math.sqrt(V_t) * torch.randn(16, K_tr + K_val + K_te, d, device=device)
            F_all = -kappa * (w_all - S_t[:, None, :])
            w_tr, F_tr = w_all[:, :K_tr, :], F_all[:, :K_tr, :]
            w_val, F_val = w_all[:, K_tr:K_tr + K_val, :], F_all[:, K_tr:K_tr + K_val, :]
            w_te, F_te = w_all[:, K_tr + K_val:, :], F_all[:, K_tr + K_val:, :]

            wt_base_tr = torch.full((1, 16 * K_tr), 1.0 / (16 * K_tr), device=device)
            wt_base_val = torch.full((1, 16 * K_val), 1.0 / (16 * K_val), device=device)
            wt_T_tr = torch.full((2, 8 * K_tr), 1.0 / (8 * K_tr), device=device)
            wt_T_val = torch.full((2, 8 * K_val), 1.0 / (8 * K_val), device=device)
            wt_S_tr = torch.full((16, K_tr), 1.0 / K_tr, device=device)
            wt_S_val = torch.full((16, K_val), 1.0 / K_val, device=device)

            net_base = train_velocity_net(
                w_tr.reshape(1, 16 * K_tr, d), F_tr.reshape(1, 16 * K_tr, d), wt_base_tr,
                w_val.reshape(1, 16 * K_val, d), F_val.reshape(1, 16 * K_val, d), wt_base_val,
                D, M=64, steps=300, lr=1.5e-2, wd=1e-3, batch_size=min(16384, 16 * K_tr),
            )
            net_T = train_velocity_net(
                w_tr.reshape(2, 8 * K_tr, d), F_tr.reshape(2, 8 * K_tr, d), wt_T_tr,
                w_val.reshape(2, 8 * K_val, d), F_val.reshape(2, 8 * K_val, d), wt_T_val,
                D, M=64, steps=300, lr=1.5e-2, wd=1e-3, batch_size=min(16384, 8 * K_tr),
            )
            net_S = train_velocity_net(
                w_tr, F_tr, wt_S_tr,
                w_val, F_val, wt_S_val,
                D, M=48, steps=300, lr=1.5e-2, wd=1e-3, batch_size=None,
            )

            with torch.no_grad():
                vb, db = net_base.forward_with_div(w_te.reshape(1, 16 * K_te, d))
                vb = vb.reshape(16, K_te, d)
                vt, _ = net_T.forward_with_div(w_te.reshape(2, 8 * K_te, d))
                vt = vt.reshape(16, K_te, d)
                vs, ds = net_S.forward_with_div(w_te)

                J_S = float(((2.0 * ((vs * F_te).sum(-1) + D * ds) - (vs ** 2).sum(-1)) / D).mean().item())
                Sg_n = float((((vt - vb) ** 2).sum(-1) / D).mean().item())
                Sm_n = float((((vs - vt) ** 2).sum(-1) / D).mean().item())
                eta_est = Sg_n / max(Sg_n + Sm_n, 1e-12)
                rel_tot = abs(J_S - Sig_tot_exact) / Sig_tot_exact
                rel_eta = abs(eta_est - eta_ref) / eta_ref

            print(
                f"  d={d:2d}, K_tr={K_tr:4d} | EXACT tot={Sig_tot_exact:.6f} (MC={Sig_tot_mc:.6f}+/-{se_st:.6f}, z={(Sig_tot_mc-Sig_tot_exact)/se_st:+.2f}) "
                f"| MC eta={eta_ref:.4f}+/-{se_eta:.4f} | Est: J_S={J_S:.3f} (err={rel_tot*100:5.2f}%), "
                f"eta_L2={eta_est:.4f} (err={rel_eta*100:5.2f}%)"
            )
            results.append((d, K_tr, Sig_tot_exact, Sig_tot_mc, se_st, Sig_gen_ref, Sig_memo_ref, eta_ref, se_eta, J_S, Sg_n, Sm_n, eta_est, rel_tot, rel_eta))

    arr = np.array(results)
    np.savez("paper/data/ou_scaling_results.npz", meta=meta, results=arr, **centers_dict)

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), dpi=300)
    for K_tr, col, mk in [(1024, "#d62728", "s--"), (4096, "#1f77b4", "o-")]:
        sub = arr[arr[:, 1] == K_tr]
        axes[0].plot(sub[:, 0], sub[:, 13] * 100.0, mk, color=col, lw=1.4, ms=4.5, label=rf"$K_{{\mathrm{{tr}}}}={K_tr}$/dataset")
        axes[1].plot(sub[:, 0], sub[:, 14] * 100.0, mk, color=col, lw=1.4, ms=4.5, label=rf"$K_{{\mathrm{{tr}}}}={K_tr}$/dataset")
    axes[0].set_title(r"(a) Total EP Error vs Exact Analytical $\dot{\Sigma}_{\mathrm{tot}}^{\mathrm{exact}}$")
    axes[0].set_xlabel(r"Parameter dimension $d$"); axes[0].set_ylabel("Relative error (%)")
    axes[0].set_xticks(dims); axes[0].legend(frameon=True, fontsize=6.6); axes[0].grid(alpha=0.25, lw=0.5)

    axes[1].set_title(r"(b) Efficiency Error vs High-Precision Ref. $\eta_{\mathrm{gen}}^{\mathrm{ref}}$")
    axes[1].set_xlabel(r"Parameter dimension $d$"); axes[1].set_ylabel("Relative error (%)")
    axes[1].set_xticks(dims); axes[1].legend(frameon=True, fontsize=6.6); axes[1].grid(alpha=0.25, lw=0.5)

    fig.tight_layout(pad=0.6)
    fig.savefig("paper/figures/figS3_variational_fp_scaling.pdf")
    fig.savefig("paper/figures/figS3_variational_fp_scaling.png")
    plt.close(fig)
    print(f"  Saved paper/figures/figS3_variational_fp_scaling.{{pdf,png}} (Wall={time.perf_counter()-t0:.1f}s)")


def run_paired_heun_check(seed=2104, K_chk=2048, device=None):
    """Paired Brownian-coupling Heun step-size diagnostic: dt_fine=0.005 vs dt_coarse=0.01."""
    if device is None:
        device = get_device()
    torch.manual_seed(seed)
    X = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], device=device)
    y_xor = torch.tensor([1.0, -1.0, -1.0, 1.0], device=device)
    bits = torch.tensor([[(s >> i) & 1 for i in range(4)] for s in range(16)], dtype=torch.float32, device=device)
    Y_all = 2.0 * bits - 1.0
    eps = 0.35; lam = 0.04; D = 0.015; sig0 = 0.20
    matches_pos = (Y_all == y_xor[None, :]).sum(dim=1)
    p_S_g_pos = ((1.0 - eps) ** matches_pos) * (eps ** (4 - matches_pos))
    p_S_g_neg = ((1.0 - eps) ** (4 - matches_pos)) * (eps ** matches_pos)
    p_S = 0.5 * (p_S_g_neg + p_S_g_pos)
    p_S_np = p_S.cpu().numpy()
    post_t = torch.stack([0.5 * p_S_g_neg / p_S, 0.5 * p_S_g_pos / p_S], dim=0)
    y_mean_T = torch.stack([-(1.0 - 2.0 * eps) * y_xor, (1.0 - 2.0 * eps) * y_xor], dim=0)
    irred_var = 2.0 * eps * (1.0 - eps)

    def force_and_gen(w):
        a1, a2 = w[..., 0:1], w[..., 1:2]
        u1, u2, c = w[..., 2:4], w[..., 4:6], w[..., 6:7]
        z1 = torch.einsum("skd,nd->skn", u1, X)
        z2 = torch.einsum("skd,nd->skn", u2, X)
        s1, s2 = torch.sigmoid(z1), torch.sigmoid(z2)
        h1, h2 = z1 * s1, z2 * s2
        dh1, dh2 = s1 * (1.0 + z1 * (1.0 - s1)), s2 * (1.0 + z2 * (1.0 - s2))
        f = a1 * h1 + a2 * h2 + c
        err = f - Y_all[:, None, :]
        g_f = 0.25 * err
        grad = torch.cat([
            (g_f * h1).sum(-1, keepdim=True),
            (g_f * h2).sum(-1, keepdim=True),
            torch.einsum("skn,nd->skd", g_f * a1 * dh1, X),
            torch.einsum("skn,nd->skd", g_f * a2 * dh2, X),
            g_f.sum(-1, keepdim=True),
        ], dim=-1) + lam * w
        r_emp = 0.125 * (err ** 2).sum(-1) + 0.5 * lam * (w ** 2).sum(-1)
        rp0 = 0.125 * ((f - y_mean_T[0]) ** 2).sum(-1) + irred_var + 0.5 * lam * (w ** 2).sum(-1)
        rp1 = 0.125 * ((f - y_mean_T[1]) ** 2).sum(-1) + irred_var + 0.5 * lam * (w ** 2).sum(-1)
        gen_sk = post_t[0, :, None] * rp0 + post_t[1, :, None] * rp1 - r_emp
        return -grad, gen_sk

    w_f = sig0 * torch.randn(16, K_chk, 7, device=device)
    w_c = w_f.clone()
    dt_c = 0.01; dt_f = 0.005; sq_f = math.sqrt(2.0 * D * dt_f)
    check_steps = {int(round(0.5 / dt_c)): 0.5, int(round(10.0 / dt_c)): 10.0, int(round(20.0 / dt_c)): 20.0}
    ts_out, fine_out, coarse_out, diff_out, se_out = [], [], [], [], []
    with torch.no_grad():
        for step in range(int(round(20.0 / dt_c)) + 1):
            if step in check_steps:
                _, gf = force_and_gen(w_f)
                _, gc = force_and_gen(w_c)
                gf_np = gf.cpu().numpy(); gc_np = gc.cpu().numpy()
                diff_np = gf_np - gc_np
                ts_out.append(check_steps[step])
                fine_out.append(float(np.sum(p_S_np * gf_np.mean(axis=1))))
                coarse_out.append(float(np.sum(p_S_np * gc_np.mean(axis=1))))
                diff_out.append(float(np.sum(p_S_np * diff_np.mean(axis=1))))
                se_out.append(float(math.sqrt(np.sum((p_S_np ** 2) * np.var(diff_np, axis=1, ddof=1) / K_chk))))
            if step < int(round(20.0 / dt_c)):
                nz1 = sq_f * torch.randn_like(w_f)
                nz2 = sq_f * torch.randn_like(w_f)
                # Fine step 1
                F1f, _ = force_and_gen(w_f)
                F2f, _ = force_and_gen(w_f + F1f * dt_f + nz1)
                w_f = w_f + 0.5 * (F1f + F2f) * dt_f + nz1
                # Fine step 2
                F1f, _ = force_and_gen(w_f)
                F2f, _ = force_and_gen(w_f + F1f * dt_f + nz2)
                w_f = w_f + 0.5 * (F1f + F2f) * dt_f + nz2
                # Coarse coupled step (identical Brownian increment nz1 + nz2!)
                nzc = nz1 + nz2
                F1c, _ = force_and_gen(w_c)
                F2c, _ = force_and_gen(w_c + F1c * dt_c + nzc)
                w_c = w_c + 0.5 * (F1c + F2c) * dt_c + nzc
    return {
        "t": np.array(ts_out), "fine": np.array(fine_out),
        "coarse": np.array(coarse_out), "diff": np.array(diff_out), "se": np.array(se_out),
    }


if __name__ == "__main__":
    import sys as _sys
    if "--heun-and-scaling" in _sys.argv:
        ph = run_paired_heun_check(seed=2104, K_chk=2048)
        print("=" * 118)
        print("PAIRED BROWNIAN-COUPLING HEUN CHECK (dt=0.005 minus dt=0.01, K=2,048/dataset)")
        print("=" * 118)
        for i_h, t_h in enumerate(ph["t"]):
            print(f"  t={t_h:4.1f}: fine={ph['fine'][i_h]:.6f}, coarse={ph['coarse'][i_h]:.6f}, diff={ph['diff'][i_h]:+.2e} +/- {ph['se'][i_h]:.2e}")
        # Merge paired Heun check cleanly into archived seed-2027 mlp_variational_results.npz
        old = dict(np.load("paper/data/mlp_variational_results.npz", allow_pickle=True))
        old.update(paired_heun_t=ph["t"], paired_heun_fine=ph["fine"], paired_heun_coarse=ph["coarse"], paired_heun_diff=ph["diff"], paired_heun_se=ph["se"])
        np.savez("paper/data/mlp_variational_results.npz", **old)
        run_ou_scaling_benchmark(seed=2028)
    else:
        run_mlp_variational_benchmark(seed=2027, n_boot=500)
        run_ou_scaling_benchmark(seed=2028)

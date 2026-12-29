#!/usr/bin/env python3
"""C-family: All-split C-family L[(theta)^{Nf/2}, (pi - theta)^{Nf/2}], unstable to Phi below 48.4 deg.

On this line, every Yukawa pair (psi_j, psi_{N+j}) has phases (theta, pi - theta) with theta in [0, pi/2]:
  - Current-free: cos(theta) + cos(pi - theta) = 0.
  - QED_3 holonomy averages: s_1 = sin(theta), s_2 = sin^2(theta) = s_1^2, so the whole C-family is
    holonomy-stable in QED_3 (stabilized by a_varphi - U mixing for theta > 0).
  - HYQED pairing criterion (eq:hyqed-phi-unstable): cos(theta - (pi - theta)) = -cos(2 theta) > 0.118,
    violated for theta < (1/2) arccos(-0.118) = 48.39 deg.
  - C_pi combined with exchanging psi_j <-> psi_{N+j} preserves the line, sending a -> 1 - a, s -> s, U -> -U.
    Hence F = Q = 0 identically on (a = 1/2, s(x), U = 0) for any s(x), while fluctuations (delta a, delta U) mix
    because s_1 = sin(theta) != 0 breaks CT.

Key speedup (exact lambda-separation):
  The paired background (a = 1/2, s(x), U = 0) is independent of lambda. Therefore the fermion Jacobian blocks
  (J_aa^ferm, J_aU^ferm, J_Ua^ferm, J_UU^ferm) are computed ONCE per angle theta at full NambuFine resolution
  (K = 7), verified against direct finite differences of g.residual at lambda = 10 to < 1e-10, and then combined
  with the exact discrete Maxwell + tree Higgs-gauge terms to evaluate the Schur-complement Hessian
  H_eff = H_aa - H_aU H_UU^{-1} H_Ua across all lambda/y^2 in {0.01, 0.1, 1, 10, 100, inf}.

Computations performed:
  0. Validation of the coupled (a, U) Schur-complement Hessian on L[pi/2] (theta = 90 deg, s = 0, lam = 100),
     verifying that the negative bare holonomy block is stabilized by U-mixing (matching eq:qed-stable).
  1. Spontaneous Higgs profiles s(x) at (a = 1/2, U = 0) across theta in {0, 15, 30, 36, 40} deg (plus stable
     control theta = 60 deg), tracking s(x) -> s_0, onset radius y^2 r_{1/2}(theta), zero-energy reflection matrix
     Z(x) -> Z_P, and integrated flavor charge int dx Q_f(x) vs Levinson/Friedel sum rule -theta/(2 pi).
  2. Exact lambda-separated coupled (a, U) Schur-complement Hessian (K = 7 NambuFine) across
     theta in {0, 15, 30, 36, 40} deg and lam/y^2 in {0.01, 0.1, 1.0, 10.0, 100.0, inf}, plus quart = 1 check
     at theta = 30 deg.
  3. Direct full 3-field (a, s, U) coupled Newton releases from finite (a, U) perturbations at theta in {15, 30, 40}
     deg and lam/y^2 in {1, 100}.
  4. K = 12 NambuFine convergence check at theta = 30 deg.
"""
import os
import signal
signal.alarm(2700)
# 2 worker processes x 1 thread each = at most 2 CPU threads total.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time
from pathlib import Path
import numpy as np
from numpy import pi
from scipy.linalg import eigh, solve

CODE_DIR = Path(__file__).resolve().parent
OUT_DIR = CODE_DIR.parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(CODE_DIR))

import nambu_riccati as nr

S0_EXACT = 0.3135855777
Z_PAIRED = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.complex128)


def c_bc(theta_deg):
    th = np.deg2rad(theta_deg)
    return [(("normal", th, pi - th), 1.0)]


def solve_cfamily_cloud(theta_deg, lam=1.0, quart=0.0, xmin=-8.0, xmax=22.0, h=0.25, K=7,
                        x_guess=4.0, tol=1e-7):
    """Solve (a = 1/2, s(x), U = 0) for L[(theta)^N, (pi - theta)^N]."""
    g = nr.NambuFine(c_bc(theta_deg), w=1, alpha=0.5, lam=lam, quart=quart, M=0.0,
                     xmin=xmin, xmax=xmax, h=h, K=K, pad=9.0, low=23.0, high=8.0)
    Y = np.zeros((3, g.n))
    Y[0] = 0.5
    s_init = S0_EXACT / (1.0 + np.exp(-(g.x - x_guess)))
    s_init -= s_init[0]
    Y[1] = s_init
    J0 = g.jac_coarse(Y, ids=(1,))
    Y_sol, hist, _ = g.newton(Y, ids=(1,), J=J0, tol=tol, maxit=40, verbose=False)
    if hist[-1] > tol:
        # Refresh Broyden Jacobian once at the current iterate for very large onset radii (e.g. theta = 44 deg)
        J1 = g.jac_coarse(Y_sol, ids=(1,))
        Y_sol, hist2, _ = g.newton(Y_sol, ids=(1,), J=J1, tol=tol, maxit=40, verbose=False)
        hist = hist + hist2[1:]
    src, Qf = g.source(Y_sol, return_qf=True)
    R_all = g.residual(Y_sol, src=src)
    return g, Y_sol, hist, R_all, Qf


def tree_maxwell_and_meissner(g, Y):
    """Extract exact discrete Maxwell matrices (at lam=1) and tree Meissner diagonals directly from g.residual."""
    n = g.n
    na, nu = n - 2, n - 1
    zero_src = np.zeros((3, n))
    # Maxwell-only part: set s = 0 and lam = 1
    g_m = nr.NambuGrid(g.pair_bcs, w=g.w, alpha=g.alpha, lam=1.0, quart=0.0, M=0.0,
                       xmin=float(g.x[0]), xmax=float(g.x[-1]), h=g.h, K=3, pad=4.0, low=10.0, high=4.0)
    Y_zero_s = Y.copy()
    Y_zero_s[1] = 0.0
    Y_zero_s[2] = 0.0
    R0_m = g_m.residual(Y_zero_s, src=zero_src)
    M_max_a = np.zeros((na, na))
    for j in range(na):
        T = Y_zero_s.copy()
        T[0, j + 1] += 1.0
        M_max_a[:, j] = g_m.residual(T, src=zero_src)[0, 1:-1] - R0_m[0, 1:-1]
    M_max_u = np.zeros((nu, nu))
    for j in range(nu):
        T = Y_zero_s.copy()
        T[2, j] += 1.0
        M_max_u[:, j] = g_m.residual(T, src=zero_src)[2, :-1] - R0_m[2, :-1]
    # Tree-level Higgs-gauge diagonals at (a=1/2, s(x), U=0):
    #   dR_0/da_tree = +(8 pi / r) s^2
    #   dR_2/dU_tree = -(8 pi / r) s^2  (on interior 1..n-2; 0 at j=0 since R[2,0] is Gauss-law BC)
    M_meiss_a = np.diag((8.0 * pi / g.r[1:-1]) * (Y[1, 1:-1] ** 2))
    meiss_u_diag = np.zeros(nu)
    meiss_u_diag[1:] = -(8.0 * pi / g.r[1:-1]) * (Y[1, 1:-1] ** 2)
    M_meiss_u = np.diag(meiss_u_diag)
    return M_max_a, M_max_u, M_meiss_a, M_meiss_u


def _jac_worker_chunk(args):
    pair_bcs, w, alpha, lam, quart, M, xmin, xmax, h, K, pad, Y, S0, jobs, eps = args
    g = nr.NambuFine(pair_bcs, w=w, alpha=alpha, lam=lam, quart=quart, M=M,
                     xmin=xmin, xmax=xmax, h=h, K=K, pad=pad, low=23.0, high=8.0)
    out = []
    for kind, j in jobs:
        T = Y.copy()
        if kind == "a":
            T[0, j + 1] += eps
        else:
            T[2, j] += eps
        Sp = g.source(T)
        col0 = (Sp[0, 1:-1] - S0[0, 1:-1]) / eps
        col2 = (Sp[2, :-1] - S0[2, :-1]) / eps
        # Row 0 of residual R[2, 0] multiplies Q[0] by 0.5 * h (Gauss-law BC in nambu_riccati.py)
        col2[0] *= 0.5 * h
        s_err = float(np.max(np.abs(Sp[1, 1:-1] - S0[1, 1:-1])) / eps)
        out.append((kind, j, col0, col2, s_err))
    return out


def compute_fermion_aU_jacobian(g, Y, eps=1e-5, pool=None):
    """Compute lambda-independent pure-fermion Jacobian blocks (dF, dQ)/(da, dU) on (a=1/2, s(x), U=0)."""
    n = g.n
    na, nu = n - 2, n - 1
    S0 = g.source(Y)
    Jaa_f = np.empty((na, na))
    Jua_f = np.empty((nu, na))
    Jau_f = np.empty((na, nu))
    Juu_f = np.empty((nu, nu))
    Jsa_max = 0.0
    Jsu_max = 0.0

    jobs = [("a", j) for j in range(na)] + [("u", j) for j in range(nu)]
    if pool is not None:
        chunks = [jobs[0::2], jobs[1::2]]
        payloads = [
            (g.pair_bcs, g.w, g.alpha, g.lam, g.quart, g.M, float(g.x[0]), float(g.x[-1]),
             g.h, g.K, g.pad * g.h, Y, S0, ch, eps)
            for ch in chunks
        ]
        results = list(pool.map(_jac_worker_chunk, payloads))
        all_res = results[0] + results[1]
    else:
        all_res = _jac_worker_chunk((
            g.pair_bcs, g.w, g.alpha, g.lam, g.quart, g.M, float(g.x[0]), float(g.x[-1]),
            g.h, g.K, g.pad * g.h, Y, S0, jobs, eps,
        ))

    for kind, j, col0, col2, s_err in all_res:
        if kind == "a":
            Jaa_f[:, j] = col0
            Jua_f[:, j] = col2
            Jsa_max = max(Jsa_max, s_err)
        else:
            Jau_f[:, j] = col0
            Juu_f[:, j] = col2
            Jsu_max = max(Jsu_max, s_err)

    return Jaa_f, Jau_f, Jua_f, Juu_f, Jsa_max, Jsu_max


def eval_schur_at_lam(g, J_blocks, M_tree, lam_val, margins=(2, 4), include_meissner=True):
    """Evaluate coupled (a, U) Schur-complement Hessian at any lam_val (including np.inf)."""
    Jaa_f, Jau_f, Jua_f, Juu_f, Jsa_max, Jsu_max = J_blocks
    M_max_a, M_max_u, M_meiss_a, M_meiss_u = M_tree
    inv_lam = 0.0 if np.isinf(lam_val) else (1.0 / float(lam_val))
    Jaa = Jaa_f + inv_lam * M_max_a + (M_meiss_a if include_meissner else 0.0)
    Juu = Juu_f + inv_lam * M_max_u + (M_meiss_u if include_meissner else 0.0)
    Jau = Jau_f
    Jua = Jua_f

    # If lam == inf, row 0 of Juu is pure fermion Q[0]; check invertibility of Juu.
    # For lam < inf, row 0 of Juu has the Gauss-law Maxwell boundary condition matching slow_screen.py.
    if np.isinf(lam_val):
        # At lam = inf, use interior U (1..n-2) only (no Maxwell Gauss BC at j=0)
        Juu_sub = Juu[1:, 1:]
        Jau_sub = Jau[:, 1:]
        Jua_sub = Jua[1:, :]
        Jeff_full = Jaa - Jau_sub @ solve(Juu_sub, Jua_sub)
    else:
        Jeff_full = Jaa - Jau @ solve(Juu, Jua)

    x, h, n = g.x, g.h, g.n
    na = n - 2
    # Electric operator (-Juu) on interior U (1..n-2)
    u_int = x[1:-1]
    Au = (-Juu[1:, 1:]) * np.exp(0.5 * (u_int[None, :] - u_int[:, None]))
    ev_u = eigh(0.5 * (Au + Au.T), eigvals_only=True)

    # Check anti-symmetry of a-U mixing in conformal measure:
    # e^{-x_i} J_{aU}(i, j) = + e^{-x_j} J_{Ua}(j, i) (because R_2 = +dE/dU, R_0 = +dE/da, wait: check sign!)
    A_au = Jau[:, 1:] * np.exp(0.5 * (u_int[None, :] - u_int[:, None]))
    A_ua = Jua[1:, :] * np.exp(0.5 * (u_int[None, :] - u_int[:, None]))
    au_norm = max(float(np.max(np.abs(A_au))), 1e-12)
    au_sym_err = float(np.max(np.abs(A_au - A_ua.T)) / au_norm)

    out = dict(
        lam=None if np.isinf(lam_val) else float(lam_val),
        max_Jsa=Jsa_max,
        max_Jsu=Jsu_max,
        mixing_norm=float(np.max(np.abs(Jau))),
        au_var_sym_err=au_sym_err,
        lowest_K_electric=[float(v / (2.0 * pi)) for v in ev_u[:3]],
    )
    for mg in margins:
        n_cut = int(round(mg / h))
        idx = np.arange(0, max(1, na - n_cut))
        u = x[1 + idx]
        sc = np.exp(0.5 * (u[None, :] - u[:, None]))
        Abare = Jaa[np.ix_(idx, idx)] * sc
        Aeff = Jeff_full[np.ix_(idx, idx)] * sc
        ev_bare = eigh(0.5 * (Abare + Abare.T), eigvals_only=True)
        ev_eff, vec_eff = eigh(0.5 * (Aeff + Aeff.T))
        mode_a = np.zeros(n)
        v0 = vec_eff[:, 0]
        v0_field = v0 * np.exp(0.5 * u)
        v0_field /= max(float(np.max(np.abs(v0_field))), 1e-12)
        mode_a[1 + idx] = v0_field
        out[f"m{mg}"] = dict(
            lowest_K_bare=[float(v / (2.0 * pi)) for v in ev_bare[:3]],
            lowest_K_eff=[float(v / (2.0 * pi)) for v in ev_eff[:3]],
            peak_x_eff=float(u[int(np.argmax(np.abs(vec_eff[:, 0])))]),
            asym_eff=float(np.max(np.abs(Aeff - Aeff.T)) / max(np.max(np.abs(Aeff)), 1e-12)),
            mode_a=mode_a,
        )
    return out


def verify_lam_separation(g, Y, J_blocks, M_tree, lam_test=10.0, eps=1e-5):
    """Cross-check lambda-separated (a, U) Jacobian against direct FD of g.residual at lam_test."""
    g_chk = nr.NambuFine(g.pair_bcs, w=g.w, alpha=g.alpha, lam=lam_test, quart=g.quart, M=g.M,
                         xmin=float(g.x[0]), xmax=float(g.x[-1]), h=g.h, K=g.K, pad=g.pad * g.h, low=23.0, high=8.0)
    Jaa_f, Jau_f, Jua_f, Juu_f, _, _ = J_blocks
    M_max_a, M_max_u, M_meiss_a, M_meiss_u = M_tree
    Jaa = Jaa_f + M_max_a / lam_test + M_meiss_a
    Juu = Juu_f + M_max_u / lam_test + M_meiss_u
    R0 = g_chk.residual(Y)
    max_err = 0.0
    for j in (5, g.n // 2, g.n - 8):
        Ta = Y.copy(); Ta[0, j + 1] += eps
        Ra = g_chk.residual(Ta)
        max_err = max(max_err, float(np.max(np.abs((Ra[0, 1:-1] - R0[0, 1:-1]) / eps - Jaa[:, j]))))
        max_err = max(max_err, float(np.max(np.abs((Ra[2, :-1] - R0[2, :-1]) / eps - Jua_f[:, j]))))
        Tu = Y.copy(); Tu[2, j] += eps
        Ru = g_chk.residual(Tu)
        max_err = max(max_err, float(np.max(np.abs((Ru[0, 1:-1] - R0[0, 1:-1]) / eps - Jau_f[:, j]))))
        max_err = max(max_err, float(np.max(np.abs((Ru[2, :-1] - R0[2, :-1]) / eps - Juu[:, j]))))
    return max_err


def pairing_hessian_only(g, Y, eps=1e-5, margin=4):
    x, h, n = g.x, g.h, g.n
    n_int = n - 2
    R0 = g.residual(Y)[1, 1:-1]
    J = np.empty((n_int, n_int))
    for j in range(n_int):
        T = Y.copy()
        T[1, j + 1] += eps
        J[:, j] = (g.residual(T)[1, 1:-1] - R0) / eps
    n_cut = int(round(margin / h))
    idx = np.arange(0, max(1, n_int - n_cut))
    u = x[1 + idx]
    A = J[np.ix_(idx, idx)] * np.exp(0.5 * (u[None, :] - u[:, None]))
    ev = eigh(0.5 * (A + A.T), eigvals_only=True)
    return [float(v / (2.0 * pi)) for v in ev[:3]]


def strip_modes(sh_dict):
    d = {k: v for k, v in sh_dict.items()}
    for mg_k in ("m2", "m4"):
        if mg_k in d:
            d[mg_k] = {k: v for k, v in d[mg_k].items() if k != "mode_a"}
    return d


def main():
    t0 = time.time()
    out_file = OUT_DIR / "hy2_cfamily.json"
    prof_file = OUT_DIR / "hy2_cfamily_profiles.npz"
    profiles = {}
    pool = ProcessPoolExecutor(max_workers=2)

    # 0. Sanity check: L[pi/2] (theta = 90 deg, s = 0, lam = 100) Schur-complement stabilization (K = 7)!
    print("=== 0. Sanity check: L[pi/2] (theta=90 deg, s=0, K=7) Schur-complement (a, U) ===", flush=True)
    ts0 = time.time()
    g90 = nr.NambuFine(c_bc(90.0), w=1, alpha=0.5, lam=100.0, quart=0.0, M=0.0,
                       xmin=-8.0, xmax=14.0, h=0.25, K=7, pad=9.0, low=23.0, high=8.0)
    Y90 = np.zeros((3, g90.n))
    Y90[0] = 0.5
    J90 = compute_fermion_aU_jacobian(g90, Y90, pool=pool)
    M90 = tree_maxwell_and_meissner(g90, Y90)
    chk90_100 = strip_modes(eval_schur_at_lam(g90, J90, M90, 100.0))
    chk90_inf = strip_modes(eval_schur_at_lam(g90, J90, M90, np.inf))
    print(f"  L[pi/2] ({time.time()-ts0:.1f}s): lam=100 bare={chk90_100['m4']['lowest_K_bare'][0]:+.5f} (<0), "
          f"eff={chk90_100['m4']['lowest_K_eff'][0]:+.5f} (>0), elec={chk90_100['lowest_K_electric'][0]:+.5f}, "
          f"au_sym={chk90_100['au_var_sym_err']:.2e}; lam=inf eff={chk90_inf['m4']['lowest_K_eff'][0]:+.5f}", flush=True)

    # 1. Spontaneous Higgs profiles on the unstable C-family theta in {0, 15, 30, 36, 40} deg (+ control 60 deg)
    print("\n=== 1. All-split C-family spontaneous Higgs flows (a=1/2, U=0, quart=0, K=7) ===", flush=True)
    theta_specs = [
        (0.0, 20.0, 3.5),
        (15.0, 20.0, 4.0),
        (30.0, 22.0, 5.5),
        (36.0, 24.0, 7.0),
        (40.0, 26.0, 9.0),
        (60.0, 20.0, 4.0),  # stable control (> 48.39 deg): should collapse to s = 0!
    ]
    c_flows = []
    solved_cache = {}
    for th_deg, xmax, xg in theta_specs:
        ts = time.time()
        g, Y, hist, R_all, Qf = solve_cfamily_cloud(th_deg, lam=1.0, xmin=-8.0, xmax=xmax, h=0.25, K=7, x_guess=xg)
        s = Y[1]
        s_end = float(s[-1])
        s_max = float(np.max(np.abs(s)))
        half_r = None
        if s_max > 0.5 * S0_EXACT:
            k_h = int(np.argmax(s >= 0.5 * S0_EXACT))
            x_h = float(np.interp(0.5 * S0_EXACT, s[k_h - 1:k_h + 1], g.x[k_h - 1:k_h + 1]))
            half_r = float(np.exp(x_h))
        Zs = g.zero_energy_Z(Y, kbar=0.0)
        err_P = float(np.linalg.norm(Zs[-1] - Z_PAIRED))
        err_P_neg = float(np.linalg.norm(Zs[-1] + Z_PAIRED))
        dist_ZP = min(err_P, err_P_neg)
        diag_end = float(max(abs(Zs[-1, 0, 0]), abs(Zs[-1, 1, 1])))
        off_end = float(min(abs(Zs[-1, 0, 1]), abs(Zs[-1, 1, 0])))
        K_s = pairing_hessian_only(g, Y, margin=4)
        # Exact 2D integrated flavor charge per flavor: int d^2x rho_f(r) = int dx Q_f(x) (dimensionless!)
        # By the Levinson/Friedel sum rule for Z: -e^{i theta} I_2 -> Z_P, Delta Q_f = (1/(4 pi i)) Delta log det Z = -theta / (2 pi).
        qf_int = float(np.trapezoid(Qf, g.x))
        kappa_uv = float(th_deg / 180.0 - 0.5)
        friedel_pred = -float(np.deg2rad(th_deg) / (2.0 * pi))

        rec = dict(
            theta_deg=th_deg,
            cos_delta_theta=float(-np.cos(2.0 * np.deg2rad(th_deg))),
            kappa_j_uv=kappa_uv,
            friedel_pred_neg_theta_over_2pi=friedel_pred,
            xmax=xmax,
            res_max=float(hist[-1]),
            F_res_max=float(np.max(np.abs(R_all[0]))),
            Q_res_max=float(np.max(np.abs(R_all[2]))),
            Qf_max=float(np.max(np.abs(Qf))),
            Qf_integral=qf_int,
            friedel_abs_err=float(abs(qf_int - friedel_pred)) if half_r else None,
            s_max=s_max,
            s_end=s_end,
            y2_r_half=half_r,
            Z_end_dist_to_ZP=dist_ZP,
            Z_end_diag_max=diag_end,
            Z_end_offdiag_min=off_end,
            K_s_m4=K_s,
            runtime_s=time.time() - ts,
        )
        c_flows.append(rec)
        solved_cache[th_deg] = (g, Y)
        profiles[f"c_th{int(th_deg)}_x"] = g.x
        profiles[f"c_th{int(th_deg)}_Y"] = Y
        profiles[f"c_th{int(th_deg)}_Qf"] = Qf
        print(
            f"  theta={th_deg:4.1f} deg (cos={rec['cos_delta_theta']:+.4f}): res={rec['res_max']:.1e}, "
            f"F_res={rec['F_res_max']:.1e}, Q_res={rec['Q_res_max']:.1e}, s_end={s_end:.6f}, "
            f"y2_r_half={str(round(half_r, 2)) if half_r else 'None':>10s}, "
            f"|Z-Z_P|={dist_ZP:.2e}, intQf={qf_int:+.5f} (kappa={kappa_uv:+.4f}), K_s={K_s[0]:+.4f}",
            flush=True,
        )

    # 2. Exact lambda-separated coupled (a, U) Schur-complement Hessian across theta in {0, 15, 30, 36, 40} (K=7 Fine)!
    print("\n=== 2. Lambda-separated coupled (a, U) Schur-complement Hessian (K=7 NambuFine) ===", flush=True)
    lam_list = [0.01, 0.1, 1.0, 10.0, 100.0, np.inf]
    stability_by_theta = []
    unstable_candidates = []
    for th_deg in [0.0, 15.0, 30.0, 36.0, 40.0]:
        ts = time.time()
        g_b, Y_b = solved_cache[th_deg]
        J_b = compute_fermion_aU_jacobian(g_b, Y_b, pool=pool)
        M_b = tree_maxwell_and_meissner(g_b, Y_b)
        sep_err = verify_lam_separation(g_b, Y_b, J_b, M_b, lam_test=10.0)
        dt_jac = time.time() - ts
        scan = []
        print(f"  theta={th_deg:4.1f} deg (K=7 Fine, n={g_b.n}, jac_time={dt_jac:.1f}s, lam-sep err={sep_err:.2e}):", flush=True)
        for lv in lam_list:
            sh = eval_schur_at_lam(g_b, J_b, M_b, lv, margins=(2, 4))
            sh_nom = eval_schur_at_lam(g_b, J_b, M_b, lv, margins=(4,), include_meissner=False)
            rec = strip_modes(sh)
            rec["K_eff_no_meissner_m4"] = sh_nom["m4"]["lowest_K_eff"][0]
            scan.append(rec)
            print(
                f"    lam={str(lv):>6s}: K_bare={rec['m4']['lowest_K_bare'][0]:+.5f}, "
                f"K_eff={rec['m4']['lowest_K_eff'][0]:+.5f} (no-Meiss {rec['K_eff_no_meissner_m4']:+.5f}, "
                f"x={rec['m4']['peak_x_eff']:+.1f}, asym={rec['m4']['asym_eff']:.1e}), "
                f"K_elec={rec['lowest_K_electric'][0]:+.5f}, au_sym={rec['au_var_sym_err']:.1e}",
                flush=True,
            )
            if rec["m4"]["lowest_K_eff"][0] < 0 and not np.isinf(lv):
                unstable_candidates.append((th_deg, lv, sh["m4"]["mode_a"]))
        stability_by_theta.append(dict(
            theta_deg=th_deg, K=7, n=g_b.n, jac_runtime_s=dt_jac, lam_sep_err=sep_err, scan=scan,
        ))

    # Also quart = 1 check at theta = 30 deg
    print("\n=== 2b. quart = 1 check at theta = 30 deg (K = 7 NambuFine) ===", flush=True)
    ts_q1 = time.time()
    g30q1, Y30q1, h30q1, _, Qf30q1 = solve_cfamily_cloud(30.0, lam=1.0, quart=1.0, xmin=-8.0, xmax=22.0, h=0.25, K=7, x_guess=5.5)
    kh_q1 = int(np.argmax(Y30q1[1] >= 0.5 * S0_EXACT))
    xh_q1 = float(np.interp(0.5 * S0_EXACT, Y30q1[1, kh_q1 - 1:kh_q1 + 1], g30q1.x[kh_q1 - 1:kh_q1 + 1]))
    J30q1 = compute_fermion_aU_jacobian(g30q1, Y30q1, pool=pool)
    M30q1 = tree_maxwell_and_meissner(g30q1, Y30q1)
    q1_scan = [strip_modes(eval_schur_at_lam(g30q1, J30q1, M30q1, lv, margins=(4,))) for lv in (1.0, 10.0, 100.0, np.inf)]
    quart1_check = dict(
        theta_deg=30.0, quart=1.0, res_max=float(h30q1[-1]), y2_r_half=float(np.exp(xh_q1)),
        s_end=float(Y30q1[1, -1]), Qf_integral=float(np.trapezoid(Qf30q1, g30q1.x)),
        scan=q1_scan, runtime_s=time.time() - ts_q1,
    )
    print(f"  quart=1 theta=30 ({quart1_check['runtime_s']:.1f}s): y2*r_1/2={quart1_check['y2_r_half']:.2f}, "
          f"K_eff(lam=1,10,100,inf)={[round(r['m4']['lowest_K_eff'][0], 5) for r in q1_scan]}", flush=True)

    # Save checkpoint before 3-field releases & K=12 check!
    out_file.write_text(json.dumps(dict(
        sanity_Lhalf=dict(lam100=chk90_100, lam_inf=chk90_inf),
        c_family_flows=c_flows,
        coupled_stability=stability_by_theta,
        quart1_check_th30=quart1_check,
        status="checkpoint_2",
    ), indent=2) + "\n")

    # 3. Direct full 3-field (a, s, U) coupled Newton releases at theta in {15, 30, 40} deg, lam in {1, 100}!
    print("\n=== 3. Full 3-field (a, s, U) coupled Newton release tests ===", flush=True)
    release_tests = []
    rel_specs = [
        (15.0, 1.0, 20.0, 4.0),
        (15.0, 100.0, 20.0, 4.0),
        (30.0, 1.0, 22.0, 5.5),
        (30.0, 100.0, 22.0, 5.5),
        (40.0, 100.0, 26.0, 9.0),
    ]
    for th_deg, lam, xmax, xg in rel_specs:
        ts = time.time()
        g_rel = nr.NambuFine(c_bc(th_deg), w=1, alpha=0.5, lam=lam, quart=0.0, M=0.0,
                             xmin=-8.0, xmax=xmax, h=0.25, K=7, pad=9.0, low=23.0, high=8.0)
        Y_base = solved_cache[th_deg][1]
        Y0 = Y_base.copy()
        Y0[0] -= 0.04 * np.exp(-((g_rel.x - xg) / 3.0) ** 2)
        Y0[0, 0] = 0.5
        Y0[2] += 0.03 * np.exp(-((g_rel.x - xg) / 3.0) ** 2)
        J0 = g_rel.jac_coarse(Y0, ids=(0, 1, 2))
        Y_fin, hist, _ = g_rel.newton(Y0, ids=(0, 1, 2), J=J0, tol=1e-7, maxit=25, verbose=False)
        rec = dict(
            theta_deg=th_deg, lam=lam, res_max=float(hist[-1]),
            max_da_from_half=float(np.max(np.abs(Y_fin[0] - 0.5))),
            max_U=float(np.max(np.abs(Y_fin[2]))),
            max_ds_from_base=float(np.max(np.abs(Y_fin[1] - Y_base[1]))),
            s_end=float(Y_fin[1, -1]),
            runtime_s=time.time() - ts,
        )
        release_tests.append(rec)
        print(f"  3-field release theta={th_deg:4.1f}, lam={lam:5.1f} ({rec['runtime_s']:.1f}s): res={rec['res_max']:.1e}, "
              f"max|a-1/2|={rec['max_da_from_half']:.2e}, max|U|={rec['max_U']:.2e}, max|ds|={rec['max_ds_from_base']:.2e}", flush=True)

    # 4. K = 12 NambuFine convergence check at theta = 30 deg!
    print("\n=== 4. K = 12 NambuFine convergence check at theta = 30 deg ===", flush=True)
    ts12 = time.time()
    g30_12, Y30_12, h30_12, _, Qf30_12 = solve_cfamily_cloud(30.0, lam=1.0, xmin=-8.0, xmax=22.0, h=0.25, K=12, x_guess=5.5)
    kh12 = int(np.argmax(Y30_12[1] >= 0.5 * S0_EXACT))
    xh12 = float(np.interp(0.5 * S0_EXACT, Y30_12[1, kh12 - 1:kh12 + 1], g30_12.x[kh12 - 1:kh12 + 1]))
    J30_12 = compute_fermion_aU_jacobian(g30_12, Y30_12, pool=pool)
    M30_12 = tree_maxwell_and_meissner(g30_12, Y30_12)
    k12_scan = [strip_modes(eval_schur_at_lam(g30_12, J30_12, M30_12, lv, margins=(4,))) for lv in (1.0, 10.0, 100.0, np.inf)]
    k12_check = dict(
        theta_deg=30.0, K=12, res_max=float(h30_12[-1]), y2_r_half=float(np.exp(xh12)),
        s_end=float(Y30_12[1, -1]), Qf_integral=float(np.trapezoid(Qf30_12, g30_12.x)),
        scan=k12_scan, runtime_s=time.time() - ts12,
    )
    print(f"  K=12 theta=30 ({k12_check['runtime_s']:.1f}s): y2*r_1/2={k12_check['y2_r_half']:.3f}, "
          f"s_end={k12_check['s_end']:.6f}, intQf={k12_check['Qf_integral']:+.5f}, "
          f"K_eff(lam=1,10,100,inf)={[round(r['m4']['lowest_K_eff'][0], 5) for r in k12_scan]}", flush=True)

    pool.shutdown(wait=True)
    out = dict(
        description="C-family: All-split C-family L[(theta)^{Nf/2}, (pi-theta)^{Nf/2}] flows and coupled (a, s, U) stability.",
        sanity_Lhalf=dict(lam100=chk90_100, lam_inf=chk90_inf),
        c_family_flows=c_flows,
        coupled_stability=stability_by_theta,
        quart1_check_th30=quart1_check,
        full_3field_releases=release_tests,
        k12_check_th30=k12_check,
        unstable_candidates_count=len(unstable_candidates),
        runtime_s=time.time() - t0,
    )
    out_file.write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(prof_file, **profiles)
    print(f"\nSaved {out_file} & {prof_file} in {out['runtime_s']:.1f}s")


if __name__ == "__main__":
    main()

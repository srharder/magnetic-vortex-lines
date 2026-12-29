#!/usr/bin/env python3
"""T-family: All-split T-family line L[(pi/2)^{Nf/2}, (-pi/2)^{Nf/2}] with dynamical holonomy a(x) and pairing s(x).

On this line, every Yukawa pair (psi_j, psi_{N+j}) has phases (theta_j, theta_{N+j}) = (pi/2, -pi/2).
Symmetries:
  - CT (combined with psi_j <-> psi_{N+j}) preserves a(x) and s(x) and reverses U(x) -> -U(x), so Q = U = 0
    identically for any coupled profile (a(x), s(x)) (verified numerically to < 1e-14).
  - C_pi maps a -> 1 - a, s -> s, U -> -U, so the paired branch (a = 1/2, s -> s_0) is C_pi-symmetric,
    while any screened branch (a -> 0 or a -> 1) comes in a C_pi-exchanged TQM_2 pair.

Exploiting exact lambda-separation on fixed-tube paired saddles:
  On (a = 1/2, s_pair(x), U = 0) at fixed tube x_min = -8, s_pair(x) and the fermion + Meissner Jacobian
  dF/da + (8 pi/r) s^2 are completely independent of lam = lambda/y^2; adding the exact discrete Maxwell matrix
  (1/lam) * M_Max_a reproduces the full finite-difference Jacobian to < 1e-7 (checked explicitly) and lets us
  scan lam/y^2 continuously to pinpoint the exact critical threshold (lam/y^2)_c^pair.

Computations performed (M = 0, y^2 = 1, x = log(y^2 r)):
  1. Paired branch (a = 1/2, s(x) -> s_0) at fixed tube y^2 eps = e^-8 (quart = 0 and quart = 1) and UV-scaled tube
     x_min = -8 - max(0, log(lam/y^2)) for lam/y^2 in {10, 100}. Pinpoints (lam/y^2)_c^pair.
  2. Screened TQM_2 branch (a(x) -> 0, s = 0, 'turn' saddle of QED_3) for lam/y^2 in
     {0.1, 0.3, 0.5, 1, 2, 3, 5, 10, 30, 100} with pairing (w=1) Hessian at all points and holonomy (a) + w=0
     Hessians at {0.1, 1, 10, 100}. Pinpoints (lam/y^2)_c^screen where s = 0 becomes stable on the screened branch.
  3. Dynamical coupled (a, s) release tests across all three regimes (lam = 0.1, 1, 3, 10, 100 + UV-scaled 100),
     plus full characterization of the Morse-index-1 mountain-pass (sphaleron) saddle at lam/y^2 = 10:
     coupled (a, s) Hessian eigenvalues, barrier height above E_pair, and +/- eigenmode releases to both basins.
  4. Exact energy-per-unit-length difference Delta E / (N_f y^2) = (E_screen - E_pair) / (N_f y^2) via 2-path
     line integration (with path-independence check) at lam/y^2 in {0.3, 1, 2, 3, 5, 10, 100}, finding the
     first-order crossing (lam/y^2)_*.
  5. Convergence checks at K = 12 (lam = 1, 10, 100, and Delta E at lam = 1).
"""
import os
import signal
signal.alarm(2700)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

import json
import sys
import time
from pathlib import Path
import numpy as np
from numpy import pi
from scipy.linalg import eigh, solve
from scipy.optimize import brentq

CODE_DIR = Path(__file__).resolve().parent
OUT_DIR = CODE_DIR.parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(CODE_DIR))

import nambu_riccati as nr

T_BC = [(("normal", 0.5 * pi, -0.5 * pi), 1.0)]
S0_EXACT = 0.3135855777


def maxwell_a_matrix(g):
    """Exact matrix M_a such that R_0_maxwell[1:-1] = (1/lam) * (M_a @ a[1:-1]) (Dirichlet a[0]=0, Neumann a[-1]=a[-2])."""
    n_int = g.n - 2
    r, h = g.r[1:-1], g.h
    M = np.zeros((n_int, n_int))
    c = -2.0 * pi / (r * h * h)
    for k in range(n_int):
        M[k, k] = c[k] * (-2.0 * np.cosh(h))
        if k > 0:
            M[k, k - 1] = c[k] * np.exp(h)
        if k < n_int - 1:
            M[k, k + 1] = c[k] * np.exp(-h)
    M[-1, -1] += c[-1] * np.exp(-h)
    return M


def grid_bounds(lam, uv_scaled=False):
    if uv_scaled:
        xmin = 0.25 * np.floor((-8.0 - max(0.0, float(np.log(lam)))) / 0.25)
        xmax = 0.25 * np.ceil((20.0 + max(0.0, float(-np.log(lam)))) / 0.25)
    else:
        xmin = -8.0
        xmax = 20.0 if lam >= 0.45 else 24.0
    return float(xmin), float(xmax)


def solve_paired_branch(lam=1.0, quart=0.0, xmin=-8.0, xmax=20.0, h=0.25, K=7, tol=1e-7):
    g = nr.NambuFine(T_BC, w=1, alpha=0.5, lam=lam, quart=quart, M=0.0,
                     xmin=xmin, xmax=xmax, h=h, K=K, pad=9.0, low=23.0, high=8.0)
    Y = np.zeros((3, g.n))
    Y[0] = 0.5
    s_init = S0_EXACT / (1.0 + np.exp(-(g.x - 3.5)))
    s_init -= s_init[0]
    Y[1] = s_init
    J0 = g.jac_coarse(Y, ids=(1,))
    Y_sol, hist, _ = g.newton(Y, ids=(1,), J=J0, tol=tol, maxit=30, verbose=False)
    R_all = g.residual(Y_sol)
    return g, Y_sol, hist, float(np.max(np.abs(R_all[0]))), float(np.max(np.abs(R_all[2])))


def solve_screened_branch(lam, quart=0.0, xmin=-8.0, xmax=20.0, h=0.25, K=7, tol=1e-7):
    g = nr.NambuFine(T_BC, w=1, alpha=0.5, lam=lam, quart=quart, M=0.0,
                     xmin=xmin, xmax=xmax, h=h, K=K, pad=9.0, low=23.0, high=8.0)
    x_s = float(np.log(137.0 / lam))
    Y = np.zeros((3, g.n))
    a_init = 0.5 / (1.0 + np.exp(0.8 * (g.x - x_s)))
    a_init[0] = 0.5
    Y[0] = a_init
    J0 = g.jac_coarse(Y, ids=(0,))
    Y_sol, hist, _ = g.newton(Y, ids=(0,), J=J0, tol=tol, maxit=35, verbose=False)
    R_all = g.residual(Y_sol)
    return g, Y_sol, hist, float(np.max(np.abs(R_all[1]))), float(np.max(np.abs(R_all[2])))


def eval_hessian_from_J(g, J, margins=(2, 4)):
    x, h, n = g.x, g.h, g.n
    n_int = n - 2
    out = {}
    for mg in margins:
        n_cut = int(round(mg / h))
        idx = np.arange(0, max(1, n_int - n_cut))
        u = x[1 + idx]
        A = J[np.ix_(idx, idx)] * np.exp(0.5 * (u[None, :] - u[:, None]))
        asym = float(np.max(np.abs(A - A.T)) / max(np.max(np.abs(A)), 1e-12))
        ev, vec = eigh(0.5 * (A + A.T))
        v0 = vec[:, 0]
        dy_full = np.zeros(n)
        dy_full[1 + idx] = v0 * np.exp(0.5 * u)
        dy_full /= max(float(np.max(np.abs(dy_full))), 1e-12)
        out[str(mg)] = dict(
            lowest_K=[float(v / (2.0 * pi)) for v in ev[:4]],
            peak_x_psi=float(u[int(np.argmax(np.abs(v0)))]),
            asym=asym,
            mode_field=dy_full,
        )
    return out


def compute_J_single(g, Y, field_id, eps=1e-5, fermion_only=False):
    n_int = g.n - 2
    base = g.source(Y)[field_id, 1:-1] if fermion_only else g.residual(Y)[field_id, 1:-1]
    J = np.empty((n_int, n_int))
    for j in range(n_int):
        T = Y.copy()
        T[field_id, j + 1] += eps
        val = g.source(T)[field_id, 1:-1] if fermion_only else g.residual(T)[field_id, 1:-1]
        J[:, j] = (val - base) / eps
    return J


def coupled_as_hessian(g, Y, eps=1e-5, margin=4):
    """Full coupled 2-field (a, s) Hessian in conformal L^2(H^2) measure."""
    x, h, n = g.x, g.h, g.n
    n_int = n - 2
    R0 = g.residual(Y)
    J = np.empty((2 * n_int, 2 * n_int))
    for f_in in (0, 1):
        for j in range(n_int):
            T = Y.copy()
            T[f_in, j + 1] += eps
            Rp = g.residual(T)
            J[:n_int, f_in * n_int + j] = (Rp[0, 1:-1] - R0[0, 1:-1]) / eps
            J[n_int:, f_in * n_int + j] = (Rp[1, 1:-1] - R0[1, 1:-1]) / eps
    n_cut = int(round(margin / h))
    idx = np.arange(0, max(1, n_int - n_cut))
    m = len(idx)
    u = x[1 + idx]
    sc = np.exp(0.5 * (u[None, :] - u[:, None]))
    A = np.empty((2 * m, 2 * m))
    A[:m, :m] = J[np.ix_(idx, idx)] * sc
    A[:m, m:] = J[np.ix_(idx, n_int + idx)] * sc
    A[m:, :m] = J[np.ix_(n_int + idx, idx)] * sc
    A[m:, m:] = J[np.ix_(n_int + idx, n_int + idx)] * sc
    asym = float(np.max(np.abs(A - A.T)) / max(np.max(np.abs(A)), 1e-12))
    ev, vec = eigh(0.5 * (A + A.T))
    v0 = vec[:, 0]
    mode = np.zeros((3, n))
    mode[0, 1 + idx] = v0[:m] * np.exp(0.5 * u)
    mode[1, 1 + idx] = v0[m:] * np.exp(0.5 * u)
    mode /= max(float(np.max(np.abs(mode[:2]))), 1e-12)
    return dict(
        lowest_K=[float(v / (2.0 * pi)) for v in ev[:6]],
        n_negative=int(np.sum(ev < 0.0)),
        asym=asym,
        mode=mode,
    )


def implicit_relax_and_newton(g, Y_start, n_relax=120, dt=0.08, tol=1e-7, verbose=True):
    Y = Y_start.copy()
    x, r, h = g.x, g.r, g.h
    n_int = g.n - 2
    La = maxwell_a_matrix(g) / g.lam
    Ls = np.zeros((n_int, n_int))
    c_s = -2.0 * pi / (r[1:-1] * h * h)
    for k in range(n_int):
        Ls[k, k] = c_s[k] * (-2.0)
        if k > 0:
            Ls[k, k - 1] = c_s[k] * np.exp(h)
        if k < n_int - 1:
            Ls[k, k + 1] = c_s[k] * np.exp(-h)
    Ls[-1, -1] += c_s[-1] * np.exp(-h)

    Ma = np.eye(n_int) + dt * La
    Ms = np.eye(n_int) + dt * Ls

    g_rel = nr.NambuGrid(T_BC, w=1, alpha=0.5, lam=g.lam, quart=g.quart, M=0.0,
                         xmin=x[0], xmax=x[-1], h=h, K=4, pad=9.0, low=23.0, high=8.0)
    traj = []
    for step in range(n_relax):
        R = g_rel.residual(Y)
        da = solve(Ma, -dt * R[0, 1:-1])
        ds = solve(Ms, -dt * R[1, 1:-1])
        mx = max(float(np.max(np.abs(da))), float(np.max(np.abs(ds))), 1e-12)
        if mx > 0.05:
            da *= 0.05 / mx
            ds *= 0.05 / mx
        Y[0, 1:-1] += da
        Y[1, 1:-1] += ds
        Y[0, -1] = Y[0, -2]
        Y[1, -1] = Y[1, -2]
        if step % 15 == 0 or step == n_relax - 1:
            rn = float(np.max(np.abs(R[:2])))
            traj.append(dict(step=step, max_R=rn, a_end=float(Y[0, -1]), s_end=float(Y[1, -1]),
                             max_s=float(np.max(np.abs(Y[1]))), min_a=float(np.min(Y[0]))))
            if verbose and step % 30 == 0:
                print(f"    relax {step:3d}: max|R|={rn:.2e}, a_end={Y[0,-1]:.4f}, max|s|={np.max(np.abs(Y[1])):.4f}", flush=True)
            if rn < 2e-3:
                break

    J0 = g.jac_coarse(Y, ids=(0, 1))
    Y_sol, hist, _ = g.newton(Y, ids=(0, 1), J=J0, tol=tol, maxit=30, verbose=False)
    R_fin = g.residual(Y_sol)
    return Y_sol, hist, traj, float(np.max(np.abs(R_fin[2])))


def action_difference_line_integral(g, Y_start, Y_end, n_quad=10):
    """Exact straight-line energy-per-unit-length difference (E(Y_end) - E(Y_start)) / (N_f y^2)
    via 2-path Gauss-Legendre line integration of delta(E / N_f) = int dx e^{-x} (R_0 da + R_1 ds).
    """
    from numpy.polynomial.legendre import leggauss
    t_gl, w_gl = leggauss(n_quad)
    ts = 0.5 * (t_gl + 1.0)
    ws = 0.5 * w_gl
    wx = g.h * np.exp(-g.x)
    wx[0] *= 0.5
    wx[-1] *= 0.5

    def integrate_path(path_fn):
        tot = 0.0
        for t, wt in zip(ts, ws):
            Yt, dYt = path_fn(t)
            Rt = g.residual(Yt)
            tot += wt * float(np.sum(wx * (Rt[0] * dYt[0] + Rt[1] * dYt[1])))
        return float(tot)

    dE1 = integrate_path(lambda t: ((1.0 - t) * Y_start + t * Y_end, Y_end - Y_start))

    def path2(t):
        Yt = Y_start.copy()
        dYt = np.zeros_like(Y_start)
        fa, dfa = t * t, 2.0 * t
        fs, dfs = 1.0 - (1.0 - t) ** 2, 2.0 * (1.0 - t)
        Yt[0] = (1.0 - fa) * Y_start[0] + fa * Y_end[0]
        dYt[0] = dfa * (Y_end[0] - Y_start[0])
        Yt[1] = (1.0 - fs) * Y_start[1] + fs * Y_end[1]
        dYt[1] = dfs * (Y_end[1] - Y_start[1])
        return Yt, dYt

    dE2 = integrate_path(path2)
    return dE1, dE2, abs(dE1 - dE2)


def classify_endpoint(Y_fin, Yp_r, Ys_r):
    d_pair = float(np.max(np.abs(Y_fin[:2] - Yp_r[:2])))
    d_scr0 = float(np.max(np.abs(Y_fin[:2] - Ys_r[:2])))
    Ys_ref = Ys_r.copy(); Ys_ref[0] = 1.0 - Ys_r[0]
    d_scr1 = float(np.max(np.abs(Y_fin[:2] - Ys_ref[:2])))
    ep = ("paired (L_e/L_m)" if d_pair < 1e-4 else
          ("screened a->0 (TQM_2)" if d_scr0 < 1e-4 else
           ("screened a->1 (TQM_2)" if d_scr1 < 1e-4 else "other/hybrid")))
    return ep, d_pair, d_scr0, d_scr1


def main():
    t0 = time.time()
    out_file = OUT_DIR / "hy2_tfamily.json"
    prof_file = OUT_DIR / "hy2_tfamily_profiles.npz"
    profiles = {}

    # 1. Fixed-tube paired branch (independent of lam!): compute ONCE and scan lam continuously!
    print("=== 1. Paired branch (a=1/2, s->s_0) & exact lam-scan (fixed tube x_min=-8) ===", flush=True)
    gp, Yp, hp, rF_p, rQ_p = solve_paired_branch(lam=1.0, quart=0.0, xmin=-8.0, xmax=20.0, K=7)
    k_half = int(np.argmax(Yp[1] >= 0.5 * S0_EXACT))
    x_half_p = float(np.interp(0.5 * S0_EXACT, Yp[1, k_half - 1:k_half + 1], gp.x[k_half - 1:k_half + 1]))
    Jaa_ferm = compute_J_single(gp, Yp, field_id=0, fermion_only=True)
    Jaa_meiss = np.diag((8.0 * pi / gp.r[1:-1]) * (Yp[1, 1:-1] ** 2))
    M_max = maxwell_a_matrix(gp)

    # Self-check against direct finite-difference Jacobian of residual at lam = 10.0
    gp_chk = nr.NambuFine(T_BC, w=1, alpha=0.5, lam=10.0, quart=0.0, M=0.0,
                          xmin=-8.0, xmax=20.0, h=0.25, K=7, pad=9.0, low=23.0, high=8.0)
    J_comb_10 = Jaa_ferm + Jaa_meiss + M_max / 10.0
    max_sep_err = 0.0
    R0_10 = gp_chk.residual(Yp)[0, 1:-1]
    for j_c in (10, 40, 80):
        T = Yp.copy(); T[0, j_c + 1] += 1e-5
        col = (gp_chk.residual(T)[0, 1:-1] - R0_10) / 1e-5
        max_sep_err = max(max_sep_err, float(np.max(np.abs(col - J_comb_10[:, j_c]))))
    print(f"  Paired branch: res={hp[-1]:.2e}, y2*r_1/2={np.exp(x_half_p):.3f}, s_end={Yp[1,-1]:.6f}, "
          f"F_res={rF_p:.1e}, Q_res={rQ_p:.1e}, lam-sep check err={max_sep_err:.2e}", flush=True)

    Jss_p = compute_J_single(gp, Yp, field_id=1)
    hs_p = eval_hessian_from_J(gp, Jss_p, margins=(4,))
    print(f"  Paired branch pairing Hessian K_s = {hs_p['4']['lowest_K'][0]:+.5f}", flush=True)

    def pair_Ka(lam_v, include_meissner=True, mg="4"):
        J = Jaa_ferm + (Jaa_meiss if include_meissner else 0.0) + (0.0 if np.isinf(lam_v) else M_max / lam_v)
        h_ev = eval_hessian_from_J(gp, J, margins=(2, 4))
        return h_ev[mg]["lowest_K"][0], h_ev[mg]["peak_x_psi"], h_ev[mg]["mode_field"]

    lam_grid = [0.01, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0, np.inf]
    paired_lam_scan = []
    for lv in lam_grid:
        k4, pk4, _ = pair_Ka(lv, True, "4")
        k2, _, _ = pair_Ka(lv, True, "2")
        k4_nom, _, _ = pair_Ka(lv, False, "4")
        paired_lam_scan.append(dict(lam=None if np.isinf(lv) else lv, K_a_m4=k4, K_a_m2=k2,
                                    K_a_no_meissner_m4=k4_nom, peak_x=pk4))
        print(f"  lam={str(lv):>6s}: K_a(m4)={k4:+.6f} (no-Meissner {k4_nom:+.6f}), K_a(m2)={k2:+.6f}, peak_x={pk4:+.2f}", flush=True)

    lam_c_pair = float(brentq(lambda l: pair_Ka(l)[0], 0.1, 100.0, xtol=1e-4))
    lam_c_pair_nom = float(brentq(lambda l: pair_Ka(l, False)[0], 0.1, 100.0, xtol=1e-4))
    print(f"  >>> CRITICAL (lam/y^2)_c^pair (fixed tube x_min=-8, quart=0) = {lam_c_pair:.4f} (without Meissner: {lam_c_pair_nom:.4f})", flush=True)

    # 1b. quart = 1
    print("\n=== 1b. Paired branch with quart = 1 (fixed tube x_min=-8) ===", flush=True)
    gp_q1, Yp_q1, hp_q1, _, _ = solve_paired_branch(lam=1.0, quart=1.0, xmin=-8.0, xmax=20.0, K=7)
    k_hq1 = int(np.argmax(Yp_q1[1] >= 0.5 * S0_EXACT))
    x_hq1 = float(np.interp(0.5 * S0_EXACT, Yp_q1[1, k_hq1 - 1:k_hq1 + 1], gp_q1.x[k_hq1 - 1:k_hq1 + 1]))
    Jaa_q1_f = compute_J_single(gp_q1, Yp_q1, field_id=0, fermion_only=True)
    Jaa_q1_m = np.diag((8.0 * pi / gp_q1.r[1:-1]) * (Yp_q1[1, 1:-1] ** 2))
    lam_c_pair_q1 = float(brentq(lambda l: eval_hessian_from_J(gp_q1, Jaa_q1_f + Jaa_q1_m + M_max / l, (4,))["4"]["lowest_K"][0], 0.1, 100.0, xtol=1e-4))
    print(f"  quart=1: y2*r_1/2={np.exp(x_hq1):.3f}, (lam/y^2)_c^pair={lam_c_pair_q1:.4f}", flush=True)

    # 1c. UV-scaled tube
    print("\n=== 1c. Paired branch with UV-scaled tube x_min = -8 - log(lam) (lam = 10, 100) ===", flush=True)
    paired_uv = []
    for lv in [10.0, 100.0]:
        xm, xp = grid_bounds(lv, uv_scaled=True)
        gu, Yu, hu, _, _ = solve_paired_branch(lam=lv, quart=0.0, xmin=xm, xmax=xp, K=7)
        kh = int(np.argmax(Yu[1] >= 0.5 * S0_EXACT))
        xh = float(np.interp(0.5 * S0_EXACT, Yu[1, kh - 1:kh + 1], gu.x[kh - 1:kh + 1]))
        Ja = compute_J_single(gu, Yu, field_id=0)
        ha = eval_hessian_from_J(gu, Ja, margins=(2, 4))
        paired_uv.append(dict(lam=lv, x_range=[xm, xp], y2_r_half=float(np.exp(xh)),
                              K_a_m4=ha["4"]["lowest_K"][:3], peak_x=ha["4"]["peak_x_psi"]))
        profiles[f"pair_uv_lam{int(lv)}_x"] = gu.x
        profiles[f"pair_uv_lam{int(lv)}_Y"] = Yu
        print(f"  UV-scaled lam={lv:5.1f} (x_min={xm:.2f}): y2*r_1/2={np.exp(xh):.3f}, K_a(m4)={ha['4']['lowest_K'][0]:+.6f} (peak x={ha['4']['peak_x_psi']:+.2f})", flush=True)

    # 2. Screened TQM_2 branch (a->0, s=0) stability over lam/y^2 (streamlined: Ja_s and Js_w0 at {0.1, 1, 10, 100})
    print("\n=== 2. Screened TQM_2 branch (a->0, s=0) stability over lam/y^2 ===", flush=True)
    screen_scan = []
    screen_cache = {}
    for lv in [0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0]:
        ts = time.time()
        xm, xp = grid_bounds(lv, uv_scaled=False)
        gs, Ys, hs_hist, rG_s, rQ_s = solve_screened_branch(lam=lv, xmin=xm, xmax=xp, K=7)
        ia = int(np.argmax(Ys[0] < 0.25))
        xa = float(np.interp(0.25, Ys[0, ia - 1:ia + 1][::-1], gs.x[ia - 1:ia + 1][::-1]))
        Js_w1 = compute_J_single(gs, Ys, field_id=1)
        hs_w1 = eval_hessian_from_J(gs, Js_w1, margins=(2, 4))
        K_a_m4 = None
        K_s_w0_m4 = None
        if lv in (0.1, 1.0, 10.0, 100.0):
            Ja_s = compute_J_single(gs, Ys, field_id=0)
            K_a_m4 = eval_hessian_from_J(gs, Ja_s, margins=(4,))["4"]["lowest_K"][:2]
            gs_w0 = nr.NambuFine(T_BC, w=0, alpha=0.5, lam=lv, quart=0.0, M=0.0,
                                 xmin=xm, xmax=xp, h=0.25, K=7, pad=9.0, low=23.0, high=8.0)
            Js_w0 = compute_J_single(gs_w0, Ys, field_id=1)
            K_s_w0_m4 = eval_hessian_from_J(gs_w0, Js_w0, margins=(4,))["4"]["lowest_K"][:2]
        rec = dict(
            lam=lv, x_range=[xm, xp], res_max=float(hs_hist[-1]), G_res=rG_s, Q_res=rQ_s,
            lam_r_s=float(lv * np.exp(xa)), y2_r_s=float(np.exp(xa)), a_end=float(Ys[0, -1]),
            K_a_m4=K_a_m4,
            K_s_w1_m4=hs_w1["4"]["lowest_K"][:3], K_s_w1_m2=hs_w1["2"]["lowest_K"][:3],
            K_s_w1_peak_x=hs_w1["4"]["peak_x_psi"],
            K_s_w0_m4=K_s_w0_m4,
            runtime_s=time.time() - ts,
        )
        screen_scan.append(rec)
        screen_cache[lv] = (gs, Ys, hs_w1["4"]["mode_field"])
        if lv in (1.0, 10.0, 100.0):
            profiles[f"screen_lam{int(lv)}_x"] = gs.x
            profiles[f"screen_lam{int(lv)}_Y"] = Ys
        ka_str = f"{K_a_m4[0]:+.5f}" if K_a_m4 else "   —    "
        w0_str = f"{K_s_w0_m4[0]:+.5f}" if K_s_w0_m4 else "   —    "
        print(
            f"  lam={lv:6.2f} ({rec['runtime_s']:.1f}s): lam*rs={rec['lam_r_s']:5.1f}, "
            f"K_a={ka_str}, K_s(w1)={rec['K_s_w1_m4'][0]:+.6f} (x={rec['K_s_w1_peak_x']:+.1f}), K_s(w0)={w0_str}",
            flush=True,
        )

    # Pinpoint (lam/y^2)_c^screen by log-linear interpolation between bracketing points + direct check!
    lams_s = [r["lam"] for r in screen_scan]
    ks_s = [r["K_s_w1_m4"][0] for r in screen_scan]
    lam_c_screen_est = None
    for i in range(len(lams_s) - 1):
        if ks_s[i] < 0 and ks_s[i + 1] > 0:
            t_lin = -ks_s[i] / (ks_s[i + 1] - ks_s[i])
            lam_c_screen_est = float(np.exp(np.log(lams_s[i]) + t_lin * (np.log(lams_s[i + 1]) - np.log(lams_s[i]))))
            break
    # Evaluate directly at lam_c_screen_est to refine to < 0.01
    lam_c_screen_check = None
    if lam_c_screen_est is not None:
        xm_c, xp_c = grid_bounds(lam_c_screen_est, uv_scaled=False)
        gs_c, Ys_c, _, _, _ = solve_screened_branch(lam=lam_c_screen_est, xmin=xm_c, xmax=xp_c, K=7)
        ks_c = eval_hessian_from_J(gs_c, compute_J_single(gs_c, Ys_c, field_id=1), (4,))["4"]["lowest_K"][0]
        lam_c_screen_check = dict(lam=lam_c_screen_est, K_s_w1_m4=ks_c)
        print(f"  >>> CRITICAL (lam/y^2)_c^screen bracketed near {lam_c_screen_est:.4f} (K_s(w1) = {ks_c:+.6f})", flush=True)

    profiles["pair_fixed_x"] = gp.x
    profiles["pair_fixed_Y"] = Yp
    out_file.write_text(json.dumps(dict(
        paired_lam_scan=paired_lam_scan, lam_c_pair=lam_c_pair, lam_c_pair_nom=lam_c_pair_nom,
        lam_c_pair_q1=lam_c_pair_q1, paired_uv=paired_uv, screen_scan=screen_scan,
        lam_c_screen_est=lam_c_screen_est, lam_c_screen_check=lam_c_screen_check, status="checkpoint_2",
    ), indent=2) + "\n")

    # 3. Dynamical coupled (a, s) release tests across all regimes + sphaleron characterization at lam = 10!
    print("\n=== 3. Dynamical coupled (a, s) release tests ===", flush=True)
    releases = []
    release_specs = [
        ("rel_lam0p1_from_screen", 0.1, False, "screen_eig", 0.05),
        ("rel_lam1_from_pair", 1.0, False, "pair_eig", 0.05),
        ("rel_lam1_from_screen", 1.0, False, "screen_eig", 0.05),
        ("rel_lam3_from_pair", 3.0, False, "pair_eig", 0.05),
        ("rel_lam3_from_screen", 3.0, False, "screen_eig", 0.05),
        ("rel_lam10_from_pair_small", 10.0, False, "pair_eig", 0.01),
        ("rel_lam10_from_pair_med", 10.0, False, "pair_eig", 0.05),
        ("rel_lam10_from_pair_large", 10.0, False, "pair_eig", 0.15),
        ("rel_lam10_from_zero_mix", 10.0, False, "zero_mix", 0.02),
        ("rel_lam100_from_pair", 100.0, False, "pair_eig", 0.05),
        ("rel_lam100_uv_from_pair", 100.0, True, "pair_eig", 0.05),
    ]
    sphaleron_Y = None
    sphaleron_g = None
    for tag, lv, uv_flag, skind, amp in release_specs:
        ts = time.time()
        xm, xp = grid_bounds(lv, uv_scaled=uv_flag)
        if not uv_flag and lv in screen_cache and xm == -8.0 and xp == 20.0:
            gp_r = nr.NambuFine(T_BC, w=1, alpha=0.5, lam=lv, quart=0.0, M=0.0,
                                xmin=xm, xmax=xp, h=0.25, K=7, pad=9.0, low=23.0, high=8.0)
            Yp_r = Yp
            gs_r, Ys_r, mode_s = screen_cache[lv]
            _, _, mode_a = pair_Ka(lv, True, "4")
        elif not uv_flag and lv in screen_cache:
            gp_r, Yp_r, _, _, _ = solve_paired_branch(lam=lv, xmin=xm, xmax=xp, K=7)
            gs_r, Ys_r, mode_s = screen_cache[lv]
            mode_a = np.zeros(gp_r.n)
        else:
            gp_r, Yp_r, _, _, _ = solve_paired_branch(lam=lv, xmin=xm, xmax=xp, K=7)
            gs_r, Ys_r, _, _, _ = solve_screened_branch(lam=lv, xmin=xm, xmax=xp, K=7)
            Ja = compute_J_single(gp_r, Yp_r, field_id=0)
            mode_a = eval_hessian_from_J(gp_r, Ja, (4,))["4"]["mode_field"]
            mode_s = np.ones(gp_r.n) * 0.05
            mode_s[0] = 0.0

        if skind == "pair_eig":
            da = mode_a.copy()
            if np.sum(da) > 0:
                da = -da
            Y0 = Yp_r.copy()
            Y0[0] += amp * da
            Y0[0, 0] = 0.5
        elif skind == "screen_eig":
            ds = np.abs(mode_s)
            Y0 = Ys_r.copy()
            Y0[1] += amp * ds
            Y0[1, 0] = 0.0
        else:
            Y0 = np.zeros_like(Yp_r)
            Y0[0] = 0.5 - amp / (1.0 + np.exp(-(gp_r.x - 1.0)))
            Y0[0, 0] = 0.5
            Y0[1] = amp / (1.0 + np.exp(-(gp_r.x - 1.0)))
            Y0[1, 0] = 0.0

        print(f"  Running {tag} (lam={lv}, uv={uv_flag}, seed={skind}, amp={amp})...", flush=True)
        Y_fin, hist, traj, q_res = implicit_relax_and_newton(gp_r, Y0, n_relax=120, dt=0.08, verbose=False)
        ep, d_pair, d_scr0, d_scr1 = classify_endpoint(Y_fin, Yp_r, Ys_r)
        rec = dict(
            tag=tag, lam=lv, uv_scaled=uv_flag, seed=skind, amp=amp,
            res_max=float(hist[-1]), Q_res=q_res,
            a_end=float(Y_fin[0, -1]), min_a=float(np.min(Y_fin[0])),
            s_end=float(Y_fin[1, -1]), max_s=float(np.max(np.abs(Y_fin[1]))),
            dist_to_paired=d_pair, dist_to_screen0=d_scr0, dist_to_screen1=d_scr1,
            endpoint=ep, runtime_s=time.time() - ts,
        )
        releases.append(rec)
        profiles[f"{tag}_Y"] = Y_fin
        print(f"  -> {tag}: endpoint={ep}, res={rec['res_max']:.2e}, min_a={rec['min_a']:.5f}, a_end={rec['a_end']:.5f}, max|s|={rec['max_s']:.5f}", flush=True)
        if ep == "other/hybrid" and lv == 10.0 and sphaleron_Y is None:
            sphaleron_Y = Y_fin.copy()
            sphaleron_g = gp_r

    # 3b. Full characterization of the Morse-index-1 mountain-pass (sphaleron) saddle at lam = 10!
    sphaleron_info = None
    if sphaleron_Y is not None:
        print("\n=== 3b. Mountain-pass (sphaleron) saddle characterization at lam = 10 ===", flush=True)
        ts_sp = time.time()
        h_sp = coupled_as_hessian(sphaleron_g, sphaleron_Y, margin=4)
        dE_sp1, dE_sp2, diff_sp = action_difference_line_integral(sphaleron_g, Yp, sphaleron_Y, n_quad=10)
        # Release along +/- unstable eigenmode!
        v_un = h_sp["mode"]
        _, Ys_10, _ = screen_cache[10.0]
        ep_plus, ep_minus = {}, {}
        for sgn, dst in [(+1.0, ep_plus), (-1.0, ep_minus)]:
            Y0_s = sphaleron_Y.copy()
            Y0_s[:2] += sgn * 0.02 * v_un[:2]
            Y0_s[0, 0] = 0.5
            Y0_s[1, 0] = 0.0
            Yf_s, hf_s, _, _ = implicit_relax_and_newton(sphaleron_g, Y0_s, n_relax=120, dt=0.08, verbose=False)
            ep_s, dp_s, ds0_s, ds1_s = classify_endpoint(Yf_s, Yp, Ys_10)
            dst.update(endpoint=ep_s, res_max=float(hf_s[-1]), a_end=float(Yf_s[0, -1]), max_s=float(np.max(np.abs(Yf_s[1]))))
        sphaleron_info = dict(
            lam=10.0,
            max_da_from_half=float(np.max(np.abs(sphaleron_Y[0] - 0.5))),
            min_a=float(np.min(sphaleron_Y[0])),
            peak_da_x=float(sphaleron_g.x[int(np.argmax(np.abs(sphaleron_Y[0] - 0.5)))]),
            lowest_coupled_K=h_sp["lowest_K"],
            morse_index=h_sp["n_negative"],
            hessian_asym=h_sp["asym"],
            dE_sph_minus_pair_path1=dE_sp1,
            dE_sph_minus_pair_path2=dE_sp2,
            dE_path_diff=diff_sp,
            release_plus=ep_plus,
            release_minus=ep_minus,
            runtime_s=time.time() - ts_sp,
        )
        profiles["sphaleron_lam10_Y"] = sphaleron_Y
        print(f"  Sphaleron (lam=10): min_a={sphaleron_info['min_a']:.5f} at x={sphaleron_info['peak_da_x']:+.2f}, "
              f"Morse index={sphaleron_info['morse_index']}, K_coupled[:4]={[round(v, 5) for v in h_sp['lowest_K'][:4]]}, "
              f"asym={h_sp['asym']:.2e}", flush=True)
        print(f"  Barrier (E_sph - E_pair)/(N_f y^2) = {dE_sp1:+.6e} (path diff {diff_sp:.2e}); "
              f"releases: + -> {ep_plus['endpoint']}, - -> {ep_minus['endpoint']}", flush=True)

    # 4. Exact energy-per-unit-length difference (E_screen - E_pair)/(N_f y^2) (2-path check!)
    print("\n=== 4. Energy-per-unit-length comparison (E_screen - E_pair)/(N_f y^2) ===", flush=True)
    fe_table = []
    for lv in [0.3, 1.0, 2.0, 3.0, 5.0, 10.0, 100.0]:
        xm, xp = grid_bounds(lv, uv_scaled=False)
        gp_f = nr.NambuFine(T_BC, w=1, alpha=0.5, lam=lv, quart=0.0, M=0.0,
                            xmin=xm, xmax=xp, h=0.25, K=7, pad=9.0, low=23.0, high=8.0)
        if xm == -8.0 and xp == 20.0:
            Yp_f = Yp
        else:
            _, Yp_f, _, _, _ = solve_paired_branch(lam=lv, xmin=xm, xmax=xp, K=7)
        _, Ys_f, _ = screen_cache[lv]
        dE1, dE2, diff = action_difference_line_integral(gp_f, Yp_f, Ys_f, n_quad=10)
        winner = "paired (L_e/L_m) lower" if dE1 > 0 else "screened (TQM_2) lower"
        fe_table.append(dict(lam=lv, dE_path1=dE1, dE_path2=dE2, path_diff=diff, preferred=winner))
        print(f"  lam={lv:6.2f}: (E_scr - E_pair)/(N_f y^2) = {dE1:+.6e} (path2={dE2:+.6e}, diff={diff:.2e}) -> {winner}", flush=True)

    # Estimate exact crossing (lam/y^2)_* by linear interpolation between lam = 1 and lam = 2
    dE_1 = next(r["dE_path1"] for r in fe_table if r["lam"] == 1.0)
    dE_2 = next(r["dE_path1"] for r in fe_table if r["lam"] == 2.0)
    lam_star_energy = float(1.0 + dE_1 / (dE_1 - dE_2)) if (dE_1 > 0 and dE_2 < 0) else None
    print(f"  >>> FIRST-ORDER ENERGY CROSSING (lam/y^2)_* = {lam_star_energy:.4f}", flush=True)

    # 5. K=12 convergence check on (lam/y^2)_c^pair, screened K_s at lam = 1, 10, 100, and Delta E at lam = 1
    print("\n=== 5. K=12 convergence check ===", flush=True)
    gp12, Yp12, hp12, _, _ = solve_paired_branch(lam=1.0, xmin=-8.0, xmax=20.0, K=12)
    Jaa12_f = compute_J_single(gp12, Yp12, field_id=0, fermion_only=True)
    Jaa12_m = np.diag((8.0 * pi / gp12.r[1:-1]) * (Yp12[1, 1:-1] ** 2))
    lam_c_pair_K12 = float(brentq(lambda l: eval_hessian_from_J(gp12, Jaa12_f + Jaa12_m + M_max / l, (4,))["4"]["lowest_K"][0], 0.1, 100.0, xtol=1e-4))
    k12_checks = dict(lam_c_pair_K12=lam_c_pair_K12, paired_res=float(hp12[-1]), points=[])
    for lv in [1.0, 10.0, 100.0]:
        ka12 = eval_hessian_from_J(gp12, Jaa12_f + Jaa12_m + M_max / lv, (4,))["4"]["lowest_K"][0]
        gs12, Ys12, _, _, _ = solve_screened_branch(lam=lv, xmin=-8.0, xmax=20.0, K=12)
        ks12 = eval_hessian_from_J(gs12, compute_J_single(gs12, Ys12, field_id=1), (4,))["4"]["lowest_K"][0]
        pt = dict(lam=lv, paired_K_a=ka12, screened_K_s_w1=ks12)
        if lv == 1.0:
            dE12_1, dE12_2, diff12 = action_difference_line_integral(gp12, Yp12, Ys12, n_quad=10)
            pt.update(dE_path1=dE12_1, dE_path2=dE12_2, dE_path_diff=diff12)
            print(f"  K=12 lam={lv:5.1f}: paired K_a={ka12:+.6f}, screened K_s(w1)={ks12:+.6f}, dE={dE12_1:+.6e} (diff={diff12:.2e})", flush=True)
        else:
            print(f"  K=12 lam={lv:5.1f}: paired K_a={ka12:+.6f}, screened K_s(w1)={ks12:+.6f}", flush=True)
        k12_checks["points"].append(pt)
    print(f"  K=12 (lam/y^2)_c^pair = {lam_c_pair_K12:.4f} (vs K=7: {lam_c_pair:.4f})", flush=True)

    out = dict(
        description="T-family: All-split T-family L[(pi/2)^{Nf/2}, (-pi/2)^{Nf/2}] dynamical holonomy + pairing.",
        paired_fixed_tube=dict(
            xmin=-8.0, xmax=20.0, K=7, res_max=float(hp[-1]), y2_r_half=float(np.exp(x_half_p)),
            s_end=float(Yp[1, -1]), F_res=rF_p, Q_res=rQ_p, lam_sep_check_err=max_sep_err,
            K_s_m4=hs_p["4"]["lowest_K"][:3],
            lam_scan=paired_lam_scan,
            lam_c_pair=lam_c_pair,
            lam_c_pair_no_meissner=lam_c_pair_nom,
        ),
        paired_quart1=dict(
            y2_r_half=float(np.exp(x_hq1)), res_max=float(hp_q1[-1]), lam_c_pair=lam_c_pair_q1,
        ),
        paired_uv_scaled=paired_uv,
        screened_scan=screen_scan,
        lam_c_screen_est=lam_c_screen_est,
        lam_c_screen_check=lam_c_screen_check,
        releases=releases,
        sphaleron_lam10=sphaleron_info,
        energy_difference_per_Nf_y2=fe_table,
        lam_star_energy_crossing=lam_star_energy,
        k12_checks=k12_checks,
        runtime_s=time.time() - t0,
    )
    out_file.write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(prof_file, **profiles)
    print(f"\nSaved {out_file} & {prof_file} in {out['runtime_s']:.1f}s")


if __name__ == "__main__":
    main()

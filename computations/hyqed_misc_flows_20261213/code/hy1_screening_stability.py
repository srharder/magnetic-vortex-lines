#!/usr/bin/env python3
"""Stability of Phi = 0 along the screening flow of L[pi] (holonomy 1/2 -> 0) for lam/y^2 in {1e-2, 1, 1e2}.

Backgrounds:
  Loaded from computations/qedgn_radial_flows_20261213/data/profiles/hi_screen_{0.01,1.0,100.0}_0.0_0.5_0.0_0.npz
  (and h=0.20 refinement screen_1.0_0.0_0.5_0.0_1.npz). At S = U = 0 these are the leading-order QED_3 screening
  profiles of L[pi]; we independently verify each profile's Ampere residual in NambuFine.

Fluctuation sectors:
  Around an axisymmetric holonomy profile a(x), a single-valued charge-2 fluctuation decomposes into fixed integer
  winding sectors delta_Phi(r, varphi) = (delta_s_w(x) / r) exp(i w varphi), w in Z, with local covariant winding
  c_loc(x) = w - 2 a(x). As a(x) screens continuously from 1/2 to 0, no fixed integer w has c_loc = 0 everywhere:
    - w = 1 has c_loc = 0 at the UV pi-flux end (a = 1/2) and c_loc = +1 at the IR trivial-line end (a = 0);
    - w = 0 has c_loc = -1 at the UV pi-flux end (a = 1/2) and c_loc = 0 at the IR trivial-line end (a = 0);
    - w = -1, +2 have |c_loc| >= 1 everywhere.
  We compute:
    1. Exact constant-a conformal pairing kernel K_const^(w)(a) and finite-box K_ferm^(w)(a) for a in [0, 1/2], w in {0, 1}.
    2. Full static radial fluctuation Hessian H_Phi^(w) (fermion + scalar kinetic term with (w - 2a(x))^2) and pure
       fermion Hessian H_ferm^(w) along the screening flows for lam/y^2 in {0.01, 1.0, 100.0}, w in {1, 0, -1, 2},
       using extrapolated NambuFine derivatives (no coarse-preconditioner approximation).
    3. Sensitivity checks: angular cutoff K in {7, 12}, outer clamped strip margin in {2, 4, 7} log units,
       finite-difference step eps in {1e-5, 1e-6}, h = 0.25 vs 0.20, and exact zero-mixing check dF/ds = dQ/ds = 0.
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
from scipy.linalg import eigh
from scipy.special import digamma, polygamma

CODE_DIR = Path(__file__).resolve().parent
REPO = CODE_DIR.parents[2]
OUT_DIR = CODE_DIR.parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PROF_DIR = REPO / "computations/qedgn_radial_flows_20261213/data/profiles"
sys.path.insert(0, str(CODE_DIR))

import nambu_riccati as nr


def _f(m):
    return (m * digamma(1.0 + m) - 0.5) / pi


def _fp(m):
    return (digamma(1.0 + m) + m * polygamma(1, 1.0 + m)) / pi


def analytic_constant_a_K_const(a, w, J=10000):
    """Exact analytic 2*pi*K_const^(w)(a) = lim_{s->0+} G(s)/s on the standard branch of L[pi] at constant a in [0, 0.5).

    Note: for a in [0, 0.5), EVERY fermion mode is massive (no singular mode) and L[pi] connects smoothly to
    the unique standard quantization branch.
    """
    delta = 0.5 * w - a  # = 1/2 - a for w=1, -a for w=0
    if w % 2 != 0:
        # kbar in Z
        # kbar = 0: m_+ = s + delta, m_- = s - delta (for delta > 0, m_- < 0 as s->0+ => contribution is f'(delta))
        if abs(delta) < 1e-12:
            # At a = 1/2, w = 1 (delta = 0), L[pi] has normal BC (zero_image = +1 -> standard massive limit is NOT L[pi],
            # wait: for L[pi], the singular mode j=1/2 has c=0 pairing kernel K_const = 0.05066? Let's return None at a=0.5!)
            return None
        term0 = _fp(abs(delta))
        n = np.arange(1, J + 1, dtype=float)
        # For n >= 1, both n + delta and n - delta are positive (since |delta| <= 1/2 < 1)!
        # (Wait: for general w with |delta| >= 1, handle sign properly!)
        sp = n + delta
        sm = n - delta
        def c_f(v):
            return np.where(np.abs(v) < 1e-14, 0.0, np.sign(v) * _f(np.abs(v)))
        t_pos = np.sum((c_f(sp) + c_f(sm)) / n)
        sub = 2.0 * np.sum(_f(n) / n) - (1.0 + np.euler_gamma) / pi
        tail = (delta * delta) / (pi * (J + 0.5))
        return float((term0 + t_pos - sub + tail) / (2.0 * pi))
    else:
        # kbar in Z + 1/2
        k = np.arange(0, J, dtype=float) + 0.5
        sp = k + delta
        sm = k - delta
        def c_f(v):
            return np.where(np.abs(v) < 1e-14, 0.0, np.sign(v) * _f(np.abs(v)))
        t_all = np.sum((c_f(sp) + c_f(sm)) / k)
        sub = 2.0 * np.sum(_f(k) / k)
        tail = (delta * delta) / (pi * J)
        return float((t_all - sub + tail) / (2.0 * pi))


def compute_pairing_hessian(g, Y, eps=1e-5, margins=(2, 4, 7)):
    """Compute exact pairing Hessian dR_1/ds and pure-fermion dG/ds around Y (with Y[1] = 0).

    Because Y[1] = 0 and the effective action is even in s, R_1(s) is odd in s, so the one-sided difference
    (R_1(+eps e_j) - R_1(0)) / eps equals the central derivative up to O(eps^2) (verified explicitly on a column).
    Similarity transform A_ij = exp((x_j - x_i)/2) J_ij implements the conformal measure int dx e^{-x} ds^2,
    matching qedgn_radial_flows_20261213/code/slow_screen.py. Eigenvalues are divided by 2*pi so that they are
    directly comparable to H^2 pairing kernels K(nu) (where K_vac(0) = 0.02856, K_{L[pi]}(0) = 0.07018).
    """
    x = g.x
    h = g.h
    n = g.n
    src0 = g.source(Y)
    res0 = g.residual(Y, src=src0)
    # Verify exact zero source at s = 0 and check symmetry + zero mixing on mid column
    max_G0 = float(np.max(np.abs(src0[1])))

    # Perturb interior sites j = 1 .. n-2
    n_int = n - 2
    Jg = np.empty((n_int, n_int))
    Jr = np.empty((n_int, n_int))
    max_mix_F = 0.0
    max_mix_Q = 0.0
    for j in range(n_int):
        T = Y.copy()
        T[1, j + 1] = eps
        src_p = g.source(T)
        res_p = g.residual(T, src=src_p)
        Jg[:, j] = (src_p[1, 1:-1] - src0[1, 1:-1]) / eps
        Jr[:, j] = (res_p[1, 1:-1] - res0[1, 1:-1]) / eps
        if j in (n_int // 4, n_int // 2, 3 * n_int // 4):
            max_mix_F = max(max_mix_F, float(np.max(np.abs(src_p[0] - src0[0])) / eps))
            max_mix_Q = max(max_mix_Q, float(np.max(np.abs(src_p[2] - src0[2])) / eps))

    # Central-difference check on one column to verify oddness in s
    j_chk = n_int // 2
    Tm = Y.copy()
    Tm[1, j_chk + 1] = -eps
    src_m = g.source(Tm)
    col_m = (src0[1, 1:-1] - src_m[1, 1:-1]) / eps
    odd_err = float(np.max(np.abs(Jg[:, j_chk] - col_m)) / max(np.max(np.abs(Jg[:, j_chk])), 1e-12))

    # Evaluate lowest eigenvalues for each outer clamped margin (in log units)
    by_margin = {}
    for mg in margins:
        n_cut = int(round(mg / h))
        idx = np.arange(0, max(1, n_int - n_cut))
        u = x[1 + idx]
        # Similarity transform for conformal L^2(H^2) measure int dx e^{-x} ds^2
        # Check: in discrete sum sum_i h e^{-x_i} s_i (J s)_i, symmetric matrix is S_ij = e^{(x_j - x_i)/2} J_ij!
        scale = np.exp(0.5 * (u[None, :] - u[:, None]))
        Ag = Jg[np.ix_(idx, idx)] * scale
        Ar = Jr[np.ix_(idx, idx)] * scale
        asym_g = float(np.max(np.abs(Ag - Ag.T)) / np.max(np.abs(Ag)))
        asym_r = float(np.max(np.abs(Ar - Ar.T)) / np.max(np.abs(Ar)))

        ev_g, vec_g = eigh(0.5 * (Ag + Ag.T))
        ev_r, vec_r = eigh(0.5 * (Ar + Ar.T))

        # Eigenvalues in K units (divided by 2*pi) and in raw conformal units (unscaled = 2*pi*K)
        # Peak location of lowest mode in action measure (psi = e^{-x/2} ds) and in ds itself
        peak_g_psi = float(u[int(np.argmax(np.abs(vec_g[:, 0])))])
        peak_r_psi = float(u[int(np.argmax(np.abs(vec_r[:, 0])))])
        ds_r = vec_r[:, 0] * np.exp(0.5 * u)
        peak_r_ds = float(u[int(np.argmax(np.abs(ds_r)))])

        by_margin[str(mg)] = dict(
            margin_log=float(mg),
            x_active_range=[float(u[0]), float(u[-1])],
            n_active=int(len(idx)),
            asym_ferm=asym_g,
            asym_full=asym_r,
            lowest_K_ferm=[float(v / (2.0 * pi)) for v in ev_g[:4]],
            lowest_K_full=[float(v / (2.0 * pi)) for v in ev_r[:4]],
            lowest_raw_ferm=[float(v) for v in ev_g[:4]],
            lowest_raw_full=[float(v) for v in ev_r[:4]],
            peak_x_ferm_psi=peak_g_psi,
            peak_x_full_psi=peak_r_psi,
            peak_x_full_ds=peak_r_ds,
            a_at_peak_full=float(np.interp(peak_r_psi, x, Y[0])),
            lowest_mode_full_x=u.tolist(),
            lowest_mode_full_psi=(vec_r[:, 0] / np.max(np.abs(vec_r[:, 0]))).tolist(),
        )

    return dict(
        max_G0=max_G0,
        max_mix_F=max_mix_F,
        max_mix_Q=max_mix_Q,
        odd_check_rel=odd_err,
        by_margin=by_margin,
    )


def main():
    t0 = time.time()

    # 1. Exact constant-a conformal K_const^(w)(a) scan for a in [0, 0.5)
    print("=== 1. Analytic constant-a conformal K_const^(w)(a) on L[pi] standard branch ===")
    a_vals = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.49, 0.499]
    const_a_table = []
    for av in a_vals:
        row = dict(a=av)
        for w in (1, 0, -1, 2):
            row[f"K_const_w{w}"] = analytic_constant_a_K_const(av, w)
        const_a_table.append(row)
        print(f"  a={av:.3f}: K_const(w=1)={row['K_const_w1']:+.6f}, K_const(w=0)={row['K_const_w0']:+.6f}, "
              f"K_const(w=-1)={row['K_const_w-1']:+.6f}, K_const(w=2)={row['K_const_w2']:+.6f}", flush=True)

    # Also compute finite-box constant-a K_ferm(nu_min) at a = 0, 0.125, 0.25, 0.375, 0.5 for w=1, 0
    print("\n=== 2. Finite-box constant-a check (x in [-8, 16], h=0.25, K=7) ===")
    const_box = []
    for av in (0.0, 0.125, 0.25, 0.375, 0.5):
        for w in (1, 0):
            g = nr.NambuFine([(("normal", pi, pi), 1.0)], w=w, alpha=av, lam=1.0,
                             xmin=-8.0, xmax=16.0, h=0.25, K=7, pad=8.0, low=23.0, high=5.0)
            Y = np.zeros((3, g.n))
            Y[0] = av
            res = compute_pairing_hessian(g, Y, eps=1e-5, margins=(2,))
            m2 = res["by_margin"]["2"]
            const_box.append(dict(a=av, w=w, K_ferm_min=m2["lowest_K_ferm"][0], K_full_min=m2["lowest_K_full"][0],
                                  K_const_exact=analytic_constant_a_K_const(av, w) if av < 0.5 else None,
                                  asym_ferm=m2["asym_ferm"]))
            print(f"  a={av:.3f}, w={w}: K_ferm_min={m2['lowest_K_ferm'][0]:+.6f}, "
                  f"K_full_min={m2['lowest_K_full'][0]:+.6f}, asym={m2['asym_ferm']:.2e}", flush=True)

    # 3. Main scan: full screening profiles for lam/y^2 in {0.01, 1.0, 100.0}, w in {1, 0, -1, 2}
    print("\n=== 3. Main scan on QED3 screening profiles (NambuFine, K=7, high=8, pad=9) ===")
    screen_runs = []
    for lam_val, fname in [
        (0.01, "hi_screen_0.01_0.0_0.5_0.0_0.npz"),
        (1.0, "hi_screen_1.0_0.0_0.5_0.0_0.npz"),
        (100.0, "hi_screen_100.0_0.0_0.5_0.0_0.npz"),
    ]:
        z = np.load(PROF_DIR / fname)
        x = z["x"]
        Y = z["Y"].copy()
        Y[1] = 0.0
        Y[2] = 0.0
        h_v = float(x[1] - x[0])
        # Find screening radius lambda * r_s where a = 1/4
        i_half = int(np.argmax(Y[0] < 0.25))
        x_s = float(np.interp(0.25, Y[0, i_half - 1:i_half + 1][::-1], x[i_half - 1:i_half + 1][::-1]))
        lam_rs = float(lam_val * np.exp(x_s))

        for w in (1, 0, -1, 2):
            ts = time.time()
            g = nr.NambuFine([(("normal", pi, pi), 1.0)], w=w, alpha=0.5, lam=lam_val,
                             xmin=float(x[0]), xmax=float(x[-1]), h=h_v, K=7, pad=9.0, low=23.0, high=8.0)
            # Check Ampere residual of the loaded screening background!
            res_bg = g.residual(Y)
            amp_res = float(np.max(np.abs(res_bg[0])))
            hres = compute_pairing_hessian(g, Y, eps=1e-5, margins=(2, 4, 7))
            dt = time.time() - ts
            m4 = hres["by_margin"]["4"]
            rec = dict(
                lam=lam_val,
                w=w,
                profile_file=fname,
                K=7,
                h=h_v,
                x_range=[float(x[0]), float(x[-1])],
                x_screen_half=x_s,
                lam_r_s=lam_rs,
                ampere_bg_res_max=amp_res,
                runtime_s=dt,
                **hres,
            )
            screen_runs.append(rec)
            print(
                f"  lam={lam_val:6.2f}, w={w:+d} (amp_res={amp_res:.1e}, {dt:.1f}s): "
                f"K_ferm[0]={m4['lowest_K_ferm'][0]:+.6f} (peak x={m4['peak_x_ferm_psi']:+.2f}), "
                f"K_full[0]={m4['lowest_K_full'][0]:+.6f} (peak x={m4['peak_x_full_psi']:+.2f}, a={m4['a_at_peak_full']:.4f}), "
                f"asym={m4['asym_full']:.2e}",
                flush=True,
            )

    # 4. Convergence & sensitivity checks on w = 1 and w = 0:
    #    - K = 12 at lam = 0.01 and lam = 1.0
    #    - eps = 1e-6 at lam = 0.01, w = 1
    #    - h = 0.20 profile screen_1.0_0.0_0.5_0.0_1.npz at lam = 1.0, w = 1 and w = 0
    print("\n=== 4. Convergence & sensitivity checks (K=12, h=0.20, eps=1e-6) ===")
    conv_runs = []
    for tag, lam_val, fname, w, K_v, eps_v in [
        ("K12_lam0.01_w1", 0.01, "hi_screen_0.01_0.0_0.5_0.0_0.npz", 1, 12, 1e-5),
        ("K12_lam0.01_w0", 0.01, "hi_screen_0.01_0.0_0.5_0.0_0.npz", 0, 12, 1e-5),
        ("K12_lam1.0_w1", 1.0, "hi_screen_1.0_0.0_0.5_0.0_0.npz", 1, 12, 1e-5),
        ("K12_lam1.0_w0", 1.0, "hi_screen_1.0_0.0_0.5_0.0_0.npz", 0, 12, 1e-5),
        ("K12_lam100_w1", 100.0, "hi_screen_100.0_0.0_0.5_0.0_0.npz", 1, 12, 1e-5),
        ("K12_lam100_w0", 100.0, "hi_screen_100.0_0.0_0.5_0.0_0.npz", 0, 12, 1e-5),
        ("eps1e-6_lam0.01_w1", 0.01, "hi_screen_0.01_0.0_0.5_0.0_0.npz", 1, 7, 1e-6),
        ("h0.20_lam1.0_w1", 1.0, "screen_1.0_0.0_0.5_0.0_1.npz", 1, 7, 1e-5),
        ("h0.20_lam1.0_w0", 1.0, "screen_1.0_0.0_0.5_0.0_1.npz", 0, 7, 1e-5),
    ]:
        z = np.load(PROF_DIR / fname)
        x = z["x"]
        Y = z["Y"].copy()
        Y[1] = 0.0
        Y[2] = 0.0
        h_v = float(x[1] - x[0])
        ts = time.time()
        g = nr.NambuFine([(("normal", pi, pi), 1.0)], w=w, alpha=0.5, lam=lam_val,
                         xmin=float(x[0]), xmax=float(x[-1]), h=h_v, K=K_v, pad=9.0, low=23.0, high=8.0)
        hres = compute_pairing_hessian(g, Y, eps=eps_v, margins=(2, 4, 7))
        dt = time.time() - ts
        m4 = hres["by_margin"]["4"]
        rec = dict(tag=tag, lam=lam_val, w=w, K=K_v, h=h_v, eps=eps_v, profile_file=fname, runtime_s=dt, **hres)
        conv_runs.append(rec)
        print(
            f"  {tag:20s} ({dt:.1f}s): K_ferm[0]={m4['lowest_K_ferm'][0]:+.6f}, "
            f"K_full[0]={m4['lowest_K_full'][0]:+.6f} (peak x={m4['peak_x_full_psi']:+.2f}, a={m4['a_at_peak_full']:.4f})",
            flush=True,
        )

    out = dict(
        description="Charge-two pairing fluctuation kernel along QED_3 screening flow of L[pi] for lam/y^2 in {0.01, 1, 100}.",
        normalization="Eigenvalues divided by 2*pi match H^2 pairing kernel units (K_vac(nu=0) = 0.02856, K_{L[pi]}(nu=0, w=1) = 0.07018).",
        constant_a_analytic=const_a_table,
        constant_a_box=const_box,
        screening_runs=screen_runs,
        convergence_runs=conv_runs,
        runtime_s=time.time() - t0,
    )
    out_path = OUT_DIR / "hy1_screening_stability.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path} in {out['runtime_s']:.1f}s")


if __name__ == "__main__":
    main()

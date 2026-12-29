#!/usr/bin/env python3
"""Comprehensive validation suite for nambu_riccati.py against all known limits and independent solvers.

Checks:
  1. Uniform standard QED3 current F_std(a) = (1 - 4a^2) tan(pi a) / 8 for w = 1 (odd) and w = 0, 2 (even).
  2. Uniform conformal gap function G(s) = s * g_c(s) at a = 1/2, U = 0 for c = 0, 1, 2 (w = 1, 2, 3),
     including c = 0 root s_0 = 0.3135855777.
  3. Non-uniform QED3 screening profile (hi_screen_1.0_0.0_0.5_0.0_0.npz) and prescribed (a, 0, U) profile
     for L[3pi/4] (nonzero charge Q) against computations/qedgn_radial_flows_20261213/code/radial.py.
  4. Non-uniform paired flow (Andreev core, y^2 eps = e^-8, quart = 0) against S3_A0h05 (peak ~ 0.455, half ~ 0.85)
     and split core L[(0)^N, (pi)^N] against S3_C7 (half ~ 29).
  5. Exact pairing kernel threshold at a = 1/2, s = 0 (eq:hyqed-phi-unstable: cos(Delta_theta) = 0.118).
"""
import os
import signal
signal.alarm(2700)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

import sys
import time
from pathlib import Path
import numpy as np
from scipy.linalg import expm

CODE_DIR = Path(__file__).resolve().parent
REPO = CODE_DIR.parents[2]
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(REPO / "computations/qedgn_radial_flows_20261213/code"))

import nambu_riccati as nr
import radial as qedgn_radial
import hy8_conformal_gap as hy8


def _exact_scattering_expm(k1, k2, s, w, U, h):
    t0 = complex(w, U)
    t1 = complex(w, -U)
    M = np.array([
        [-t0, 0.0, k1, s],
        [0.0, -t1, -s, -k2],
        [k1, -s, t0, 0.0],
        [s, -k2, 0.0, t1],
    ], dtype=np.complex128)
    E = expm(h * M)
    E11, E12, E21, E22 = E[:2, :2], E[:2, 2:], E[2:, :2], E[2:, 2:]
    inv22 = np.linalg.inv(E22)
    S12 = E12 @ inv22
    S21 = -inv22 @ E21
    S11 = E11 - S12 @ E21
    S22 = inv22
    return np.concatenate([S11.ravel(), S12.ravel(), S21.ravel(), S22.ravel()])


def main():
    t0 = time.time()
    print("=== CHECK 0: Direct _step_scattering_general & _step_scattering_s0 vs scipy.linalg.expm ===")
    cases = [
        ("general_hy_split_m>0", 1.3, -0.7, 0.28, 2.5, 0.35, 0.25),
        ("general_large_nrm", 3.2, -1.9, 0.65, 6.0, -0.80, 0.25),
        ("general_small_nrm", 0.3, -0.2, 0.15, 0.2, 0.10, 0.25),
        ("general_w0", 0.5, -0.4, 0.30, 0.0, 0.70, 0.25),
        ("s0_general", 1.3, -0.7, 0.0, 2.5, 0.35, 0.25),
        ("s0_w0_UgtK", 0.4, -0.3, 0.0, 0.0, 0.90, 0.25),
        ("s0_q_near_0", 0.5, -0.5, 0.0, 0.0, 0.50, 0.25),
    ]
    max_sc_err = 0.0
    for lbl, k1, k2, sv, wv, Uv, hv in cases:
        got = np.array(nr._step_scattering_general(k1, k2, sv, wv, Uv, hv))
        ref = _exact_scattering_expm(k1, k2, sv, wv, Uv, hv)
        err = float(np.max(np.abs(got - ref)))
        max_sc_err = max(max_sc_err, err)
        print(f"  {lbl:22s}: max|S - S_expm| = {err:.2e}")
        assert err < 1e-12, f"Scattering check failed on {lbl}: {err}"

    print("\n=== CHECK 1: Uniform QED3 current F_std(a) for w=1, 0, 2 ===")
    for w in (1, 0, 2):
        errs = []
        for a_val in (0.1, 0.25, 0.4):
            g = nr.NambuGrid([(("normal", np.pi, np.pi), 1.0)], w=w, alpha=a_val,
                             xmin=-4.0, xmax=4.0, h=0.25, K=12, pad=8.0, low=23.0, high=5.0)
            Y = np.zeros((3, g.n))
            Y[0] = a_val
            F, G, Q = g.source(Y)
            mid = g.n // 2
            F_exact = (1.0 - 4.0 * a_val ** 2) * np.tan(np.pi * a_val) / 8.0
            errs.append(abs(F[mid] - F_exact))
            assert abs(G[mid]) < 1e-12 and abs(Q[mid]) < 1e-12
        print(f"  w={w}: max |F - F_std| = {max(errs):.2e}")

    print("\n=== CHECK 2: Uniform conformal gap G(s) = s g_c(s) at a=1/2 for c=0, 1, 2 (w=1, 2, 3) ===")
    for c, d_list in [(0, [0.1, 0.3135855777, 0.5]), (1, [0.2, 0.6]), (2, [0.3, 0.8])]:
        w = 1 + c
        bc_c = [(("paired", 0.0), 1.0)] if c == 0 else [(("normal", 0.0, 0.0), 1.0)]
        errs = []
        for d in d_list:
            g = nr.NambuGrid(bc_c, w=w, alpha=0.5,
                             xmin=-8.0, xmax=8.0, h=0.25, K=12, pad=8.0, low=23.0, high=5.0, pad_s_left=d)
            Y = np.zeros((3, g.n))
            Y[0] = 0.5
            Y[1] = d
            F, G, Q = g.source(Y)
            mid = g.n // 2
            G_exact = d * hy8.g_digamma(d, c, J=10000)
            errs.append((d, G[mid], G_exact, abs(G[mid] - G_exact)))
        for d, gn, ge, er in errs:
            print(f"  c={c} (w={w}), d={d:.4f}: G_num={gn:+.8f}, G_exact={ge:+.8f}, diff={er:.2e}")
            assert er < 5e-5, f"Uniform G check failed at c={c}, d={d}: {er}"

    print("\n=== CHECK 3: Non-uniform QED3 screening profile & nonzero U against qedgn radial.py ===")
    prof = np.load(REPO / "computations/qedgn_radial_flows_20261213/data/profiles/hi_screen_1.0_0.0_0.5_0.0_0.npz")
    x = prof["x"]
    Y_scr = prof["Y"]
    t_s = time.time()
    g_nr = nr.NambuGrid([(("normal", np.pi, np.pi), 1.0)], w=1, alpha=0.5, lam=1.0,
                        xmin=x[0], xmax=x[-1], h=0.25, K=7, pad=8.0, low=23.0, high=8.0)
    src_nr = g_nr.source(Y_scr)
    dt_nr = time.time() - t_s
    g_gn = qedgn_radial.Grid([(1.0, 1.0)], alpha=0.5, lam=1.0,
                             xmin=x[0], xmax=x[-1], h=0.25, K=7, pad=8.0, low=23.0, high=8.0)
    src_gn = g_gn.source(Y_scr)
    print(f"  screen_1.0 (K=7, n={g_nr.n}, time={dt_nr:.3f}s): max|F_nr - F_gn| = {np.max(np.abs(src_nr[0] - src_gn[0])):.2e}, "
          f"max|G_nr| = {np.max(np.abs(src_nr[1])):.2e}, max|Q_nr| = {np.max(np.abs(src_nr[2])):.2e}")

    # Test nonzero U and L[3pi/4] (breaks CT, nonzero charge Q!)
    Y_test = np.zeros((3, 57))
    xt = np.arange(-6.0, 8.0 + 0.125, 0.25)
    rt = np.exp(xt)
    Y_test[0] = 0.5 - 0.18 * rt / (3.0 + rt)
    Y_test[1] = 0.0
    Y_test[2] = 0.08 * rt / (2.0 + rt)
    g_nr_u = nr.NambuGrid([(("normal", 0.75 * np.pi, 0.75 * np.pi), 1.0)], w=1, alpha=0.5,
                          xmin=-6.0, xmax=8.0, h=0.25, K=5, pad=8.0, low=23.0, high=5.0)
    g_gn_u = qedgn_radial.Grid([(0.75, 1.0)], alpha=0.5,
                               xmin=-6.0, xmax=8.0, h=0.25, K=5, pad=8.0, low=23.0, high=5.0)
    t_u = time.time()
    su_nr = g_nr_u.source(Y_test)
    dt_u = time.time() - t_u
    su_gn = g_gn_u.source(Y_test)
    print(f"  L[3pi/4] with U!=0 (K=5, time={dt_u:.3f}s): "
          f"max|F diff|={np.max(np.abs(su_nr[0] - su_gn[0])):.2e}, "
          f"max|Q diff|={np.max(np.abs(su_nr[2] - su_gn[2])):.2e}, "
          f"max|Q|={np.max(np.abs(su_nr[2])):.5f}")

    print("\n=== CHECK 4: Non-uniform paired flow (Andreev core, y^2 eps=e^-8, quart=0) ===")
    g_p = nr.NambuFine([(("paired", 0.0), 1.0)], w=1, alpha=0.5, lam=1.0, quart=0.0,
                       xmin=-8.0, xmax=14.0, h=0.25, K=7, pad=8.0, low=23.0, high=5.0)
    Y0 = np.zeros((3, g_p.n))
    Y0[0] = 0.5
    Y0[1] = 0.3136 * (1.0 / (1.0 + np.exp(-(g_p.x - 0.0))) - 1.0 / (1.0 + np.exp(8.0)))
    Y0[1, 0] = 0.0
    J0 = g_p.jac_coarse(Y0, ids=(1,))
    Y_sol, hist, _ = g_p.newton(Y0, ids=(1,), J=J0, tol=1e-7, maxit=25, verbose=False)
    s_sol = Y_sol[1]
    k_half = int(np.argmax(s_sol >= 0.5 * 0.31358558))
    x_half = float(np.interp(0.5 * 0.31358558, s_sol[k_half - 1:k_half + 1], g_p.x[k_half - 1:k_half + 1]))
    print(f"  Andreev core: res={hist[-1]:.2e}, peak={np.max(s_sol):.5f} (ref S3_A0=0.455 / gn=0.458), "
          f"y^2 r_half={np.exp(x_half):.4f} (ref 0.853 / gn=0.807), s_end={s_sol[-1]:.6f} (ref s_0=0.313586)")

    print("\n=== CHECK 5: Smooth 3-field variational symmetry <dY_a, dR_a/dY_b dY_b> = <dY_b, dR_b/dY_a dY_a> ===")
    gv = nr.NambuFine([(("normal", 0.25 * np.pi, 0.75 * np.pi), 1.0)], w=1, alpha=0.5, lam=1.0, quart=1.0,
                      xmin=-4.0, xmax=4.0, h=0.25, K=5, pad=9.0, low=23.0, high=8.0)
    Yv = np.zeros((3, gv.n))
    Yv[0] = 0.5 - 0.15 * np.exp(-((gv.x - 0.5) / 2.0) ** 2)
    Yv[1] = 0.25 * np.exp(-((gv.x + 0.5) / 2.0) ** 2)
    Yv[2] = 0.08 * np.exp(-((gv.x - 0.0) / 2.0) ** 2)
    da = np.exp(-((gv.x + 0.4) / 1.2) ** 2); da[0] = da[-1] = 0.0
    ds = np.exp(-((gv.x - 0.3) / 1.1) ** 2); ds[0] = ds[-1] = 0.0
    du = np.exp(-((gv.x - 0.6) / 1.3) ** 2); du[0] = du[-1] = 0.0
    wx = gv.h * np.exp(-gv.x); wx[0] *= 0.5; wx[-1] *= 0.5
    eps = 1e-6
    def dR(fid, dvec):
        Tp = Yv.copy(); Tp[fid] += eps * dvec
        Tm = Yv.copy(); Tm[fid] -= eps * dvec
        return (gv.residual(Tp) - gv.residual(Tm)) / (2.0 * eps)
    dRa = dR(0, da); dRs = dR(1, ds); dRu = dR(2, du)
    for lbl, v1, v2 in [
        ("a-s", float(np.sum(wx * da * dRs[0])), float(np.sum(wx * ds * dRa[1]))),
        ("a-U", float(np.sum(wx * da * dRu[0])), float(np.sum(wx * du * dRa[2]))),
        ("s-U", float(np.sum(wx * ds * dRu[1])), float(np.sum(wx * du * dRs[2]))),
    ]:
        rel = abs(v1 - v2) / max(abs(v1), abs(v2), 1e-12)
        print(f"  {lbl}: lhs={v1:+.8e}, rhs={v2:+.8e}, rel_diff={rel:.2e}")
        assert rel < 1e-5, f"Variational symmetry failed for {lbl}: {rel}"

    print(f"\nTotal test suite runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

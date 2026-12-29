#!/usr/bin/env python3
"""Radial flows starting from a Higgs island with relative winding c = +-1, +-2 at frozen alpha = 1/2.

Solves eq:hyqed-gap with relative winding c = w - 1 (centrifugal term +c^2 s in (2 pi / (y^2 r)) [...]) at frozen
holonomy a_varphi = 1/2, U = 0, critical bulk M = 0, units y^2 = 1 (x = log(y^2 r)):
  G[s](x) + (2 pi / r) [ -(D - 1)^2 s + c^2 s + 2 (lambda_4 / y^2) s^3 ] = 0.

Two independent island realizations are tested:
  Model A (pinned smooth core island): x in [-10, xmax], smooth vortex core s(x) = s_core * exp((|w|+1)(x - x_isl))
          on x <= x_isl = -4 (peaking at s_core in {1, 3, 5}), bulk s(x) solved dynamically on x > x_isl.
  Model B (dynamical core potential well): s(x) dynamical everywhere on [-10, xmax] with s(-10) = 0, driven by a
          localized negative mass-squared well M_well(x) = -mu0^2 * 0.5*(1 - tanh((x - x_isl)/0.25)) + quartic lam4=1
          inside x < x_isl = -4 (M_well < 1e-10 for x > -1).

Outputs:
  - Bulk profile s(x), UV and IR decay exponents (checked against 1 - |c| and 1 - Delta_hat_|c| from hyqed_pairing.py).
  - Zero-energy 2x2 reflection matrix Z(x) in both singular channels (j1 = 1/2 at kbar = -c/2, j2 = 1/2 at kbar = +c/2):
    off-diagonal pairing amplitude |Z_01|, |Z_10|, diagonal amplitude |Z_00|, |Z_11|, and normal phases theta_1(x), theta_2(x).
  - Convergence checks in K, h, xmax and c <-> -c symmetry checks.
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
from scipy.linalg import solve
from scipy.optimize import brentq

CODE_DIR = Path(__file__).resolve().parent
REPO = CODE_DIR.parents[2]
OUT_DIR = CODE_DIR.parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(REPO / "src"))

import nambu_riccati as nr
from adar_piflux.hyqed_pairing import kernel_scan, dimension_kernel


def conformal_dim_c(c, zero_image):
    """Exact conformal defect dimension Delta_hat of the charge-2 winding-c operator on the normal line."""
    ac = abs(int(c))
    sc = kernel_scan(smin=0.002, smax=24.0, radial_order=180, spinor_order=320, tail=22.0,
                     max_angular=ac, nu=[0.0], zero_image=zero_image)
    # First root above 1 (below the 2-fermion threshold 1 + ac)
    lo = 1.001
    hi = 0.999 + ac
    f_lo = dimension_kernel(sc, lo, angular=ac)
    f_hi = dimension_kernel(sc, hi, angular=ac)
    if f_lo * f_hi < 0:
        return float(brentq(lambda dim: dimension_kernel(sc, dim, angular=ac), lo, hi, xtol=1e-7))
    return None


def solve_model_A(c, pair_bc, s_core=3.0, quart=0.0, x_isl=-4.0, xmin=-10.0, xmax=14.0,
                  h=0.25, K=7, use_fine=True, tol=1e-8):
    """Solve Model A: smooth core island on x <= x_isl, bulk gap equation on x > x_isl."""
    w = 1 + int(c)
    GridCls = nr.NambuFine if use_fine else nr.NambuGrid
    g = GridCls([(pair_bc, 1.0)], w=w, alpha=0.5, lam=1.0, quart=quart, M=0.0,
                xmin=xmin, xmax=xmax, h=h, K=K, pad=8.0, low=23.0, high=5.0)
    x = g.x
    r = g.r
    i_isl = int(np.argmin(np.abs(x - x_isl)))
    assert abs(x[i_isl] - x_isl) < 1e-12

    # Smooth vortex core inside x <= x_isl: |Phi| ~ r^|w| => s = r |Phi| ~ r^(|w|+1)
    p_in = max(abs(w), 1) + 1
    s_in = s_core * np.exp(p_in * (x[:i_isl + 1] - x_isl))
    # Initial guess in bulk: decaying exponentially in x
    decay = max(abs(c) - 0.5, 0.5)
    s_guess = s_core * np.exp(-decay * (x[i_isl + 1:] - x_isl))
    Y = np.zeros((3, g.n))
    Y[0] = 0.5
    Y[1, :i_isl + 1] = s_in
    Y[1, i_isl + 1:] = s_guess

    # Solve bulk unknowns s[i_isl+1 : ] with outer BC Ds = 0 (s[-1] = s[-2]) or decay BC
    n_bulk = g.n - (i_isl + 1)

    def bulk_res(s_bulk, grid=g):
        Yt = Y.copy()
        Yt[1, i_isl + 1:] = s_bulk
        F, G, Q = grid.source(Yt)
        s = Yt[1]
        lap = (np.exp(-h) * s[2:] + np.exp(h) * s[:-2] - 2.0 * s[1:-1]) / (h * h)
        c_loc = w - 2.0 * Yt[0, 1:-1]
        R_all = np.empty(g.n)
        R_all[1:-1] = G[1:-1] + 2.0 * pi * (-lap + (c_loc ** 2) * s[1:-1] + 2.0 * quart * s[1:-1] ** 3) / r[1:-1]
        R_all[0] = 0.0
        # Outer BC: power-law extrapolation or Ds = 0 (at x=14..18, s is tiny, Ds=0 vs s=0 differs negligibly)
        R_all[-1] = s[-1] - s[-2]
        return R_all[i_isl + 1:]

    # Build coarse Jacobian on K_c = min(max(3, abs(w)//2 + 2), K)
    kc = min(max(3, abs(w) // 2 + 2), K)
    g_coarse = nr.NambuGrid([(pair_bc, 1.0)], w=w, alpha=0.5, lam=1.0, quart=quart, M=0.0,
                            xmin=xmin, xmax=xmax, h=h, K=kc, pad=8.0, low=23.0, high=5.0)
    sb = Y[1, i_isl + 1:].copy()
    R0 = bulk_res(sb, g_coarse)
    J = np.empty((n_bulk, n_bulk))
    eps = 1e-6
    for j in range(n_bulk):
        sp = sb.copy()
        sp[j] += eps
        J[:, j] = (bulk_res(sp, g_coarse) - R0) / eps

    # Newton with Broyden updates
    R = bulk_res(sb, g)
    hist = [float(np.max(np.abs(R)))]
    for it in range(30):
        if hist[-1] < tol:
            break
        ds = solve(J, -R)
        step = min(1.0, 0.5 / max(float(np.max(np.abs(ds))), 1e-12))
        for _ in range(10):
            st = sb + step * ds
            # Keep s >= 0? No, allow arbitrary sign so we don't bias the flow!
            Rt = bulk_res(st, g)
            if np.linalg.norm(Rt) < np.linalg.norm(R):
                break
            step *= 0.5
        else:
            break
        J = J + np.outer(Rt - R - step * (J @ ds), ds) / (step * (ds @ ds))
        sb, R = st, Rt
        hist.append(float(np.max(np.abs(R))))
    Y[1, i_isl + 1:] = sb
    return g, Y, hist, i_isl


def solve_model_B(c, pair_bc, mu0_sq=120.0, quart=1.0, x_isl=-4.0, xmin=-10.0, xmax=14.0,
                  h=0.25, K=7, use_fine=True, tol=1e-8):
    """Solve Model B: fully dynamical s(x) on [xmin, xmax] with localized core potential well M_well(x)."""
    w = 1 + int(c)
    GridCls = nr.NambuFine if use_fine else nr.NambuGrid
    g = GridCls([(pair_bc, 1.0)], w=w, alpha=0.5, lam=1.0, quart=quart, M=0.0,
                xmin=xmin, xmax=xmax, h=h, K=K, pad=8.0, low=23.0, high=5.0)
    x = g.x
    r = g.r
    # Localized potential well in flat units: V_well = -(mu0^2 / (2 y^2)) * W(r) * |Phi|^2
    # In gap equation (multiply by r^3 / r? Wait: mass term is 2 pi M r s with M = m^2/y^2;
    # here well has scale ~ 1/r_isl so M_well(r) = -mu0^2 * r_isl^{-1} * ... better: in dimensionless conformal
    # units inside the 2 pi / r bracket: -(mu0^2) * W(x) * s! That corresponds to m_well^2(r) = -mu0^2 / r^2 inside r < r_isl,
    # giving equilibrium s_eq = sqrt((mu0^2 - c^2) / (2 quart)) inside the island!)
    # Smooth cutoff: W(x) = 0.5 * (1 - tanh((x - x_isl) / 0.25)) * 0.5 * (1 + tanh((x - (xmin + 2.0)) / 0.35))
    # (turns off near xmin so s -> 0 smoothly at r -> 0, and turns off sharply at x_isl = -4!)
    W_well = 0.5 * (1.0 - np.tanh((x - x_isl) / 0.25)) * 0.5 * (1.0 + np.tanh((x - (xmin + 2.0)) / 0.35))
    s_eq = np.sqrt(max(mu0_sq - c * c, 1.0) / (2.0 * quart))

    Y = np.zeros((3, g.n))
    Y[0] = 0.5
    Y[1] = s_eq * W_well + 0.05 * np.exp(-max(abs(c), 1) * np.maximum(x - x_isl, 0.0))
    Y[1, 0] = 0.0

    def full_res(s_vec, grid=g):
        Yt = Y.copy()
        Yt[1] = s_vec
        F, G, Q = grid.source(Yt)
        lap = (np.exp(-h) * s_vec[2:] + np.exp(h) * s_vec[:-2] - 2.0 * s_vec[1:-1]) / (h * h)
        c_loc = w - 2.0 * Yt[0, 1:-1]
        R_all = np.empty(g.n)
        R_all[1:-1] = G[1:-1] + 2.0 * pi * (
            -lap + (c_loc ** 2 - mu0_sq * W_well[1:-1]) * s_vec[1:-1] + 2.0 * quart * s_vec[1:-1] ** 3
        ) / r[1:-1]
        R_all[0] = s_vec[0]
        R_all[-1] = s_vec[-1] - s_vec[-2]
        return R_all

    kc = min(max(3, abs(w) // 2 + 2), K)
    g_coarse = nr.NambuGrid([(pair_bc, 1.0)], w=w, alpha=0.5, lam=1.0, quart=quart, M=0.0,
                            xmin=xmin, xmax=xmax, h=h, K=kc, pad=8.0, low=23.0, high=5.0)
    sv = Y[1].copy()
    R0 = full_res(sv, g_coarse)
    J = np.empty((g.n, g.n))
    eps = 1e-6
    for j in range(g.n):
        sp = sv.copy()
        sp[j] += eps
        J[:, j] = (full_res(sp, g_coarse) - R0) / eps

    R = full_res(sv, g)
    hist = [float(np.max(np.abs(R)))]
    for it in range(35):
        if hist[-1] < tol:
            break
        ds = solve(J, -R)
        step = min(1.0, 0.5 / max(float(np.max(np.abs(ds))), 1e-12))
        for _ in range(10):
            st = sv + step * ds
            Rt = full_res(st, g)
            if np.linalg.norm(Rt) < np.linalg.norm(R):
                break
            step *= 0.5
        else:
            break
        J = J + np.outer(Rt - R - step * (J @ ds), ds) / (step * (ds @ ds))
        sv, R = st, Rt
        hist.append(float(np.max(np.abs(R))))
    Y[1] = sv
    return g, Y, hist, W_well


def analyze_flow(tag, c, g, Y, hist, x_isl=-4.0):
    """Extract decay exponents, zero-energy reflection matrix Z(x), and normal-line IR data."""
    x = g.x
    s = Y[1]
    # Zero-energy Z(x) in both singular channels:
    # j1 = 1/2 => kbar = -c/2 (component 0 is singular, component 1 has kappa_2 = c)
    # j2 = 1/2 => kbar = +c/2 (component 1 is singular, component 0 has kappa_1 = c)
    Z_s1 = g.zero_energy_Z(Y, kbar=-0.5 * c)
    Z_s2 = g.zero_energy_Z(Y, kbar=+0.5 * c)

    # Extract off-diagonal (pairing) amplitudes and diagonal singular-mode phases
    off1 = np.maximum(np.abs(Z_s1[:, 0, 1]), np.abs(Z_s1[:, 1, 0]))
    off2 = np.maximum(np.abs(Z_s2[:, 0, 1]), np.abs(Z_s2[:, 1, 0]))
    z1_diag = Z_s1[:, 0, 0]
    z2_diag = Z_s2[:, 1, 1]
    # Normal phases: z1 = -exp(i theta_1) => theta_1 = arg(-z1); z2 = +exp(-i theta_2) => theta_2 = -arg(z2)
    th1 = np.mod(np.angle(-z1_diag), 2.0 * pi)
    th2 = np.mod(-np.angle(z2_diag), 2.0 * pi)

    def wrap_diff(a, b):
        return float(((a - b + pi) % (2.0 * pi)) - pi)

    # Fit UV decay exponent of s(x) on [-3.0, -1.5] and IR decay exponent on [6.0, 11.0] (where s > 1e-12)
    def fit_slope(xlo, xhi):
        sel = (x >= xlo) & (x <= xhi) & (np.abs(s) > 1e-13)
        if np.sum(sel) < 4:
            return None
        coef = np.polyfit(x[sel], np.log(np.abs(s[sel])), 1)
        return float(coef[0])

    slope_uv = fit_slope(-3.25, -1.5)
    slope_ir = fit_slope(5.0, 11.0)
    slope_ir_late = fit_slope(8.0, 12.0)

    # Off-diagonal decay slope in bulk x in [-2, 6]
    sel_off = (x >= -2.0) & (x <= 6.0) & (off1 > 1e-13)
    slope_off1 = float(np.polyfit(x[sel_off], np.log(off1[sel_off]), 1)[0]) if np.sum(sel_off) >= 4 else None

    i_isl = int(np.argmin(np.abs(x - x_isl)))
    i_ir = int(np.argmin(np.abs(x - 12.0)))
    i_ir2 = int(np.argmin(np.abs(x - 8.0)))

    rec = dict(
        tag=tag,
        c=int(c),
        w=int(1 + c),
        res_max=float(hist[-1]),
        n_iter=len(hist) - 1,
        s_peak=float(np.max(np.abs(s))),
        s_at_isl=float(s[i_isl]),
        s_at_x0=float(np.interp(0.0, x, s)),
        s_at_x6=float(np.interp(6.0, x, s)),
        s_at_x12=float(s[i_ir]),
        s_end=float(s[-1]),
        slope_uv=slope_uv,
        slope_ir_5_11=slope_ir,
        slope_ir_8_12=slope_ir_late,
        offdiag_s1_max=float(np.max(off1)),
        offdiag_s1_x12=float(off1[i_ir]),
        offdiag_s2_max=float(np.max(off2)),
        offdiag_s2_x12=float(off2[i_ir]),
        slope_offdiag_s1=slope_off1,
        abs_z1_x12=float(np.abs(z1_diag[i_ir])),
        abs_z2_x12=float(np.abs(z2_diag[i_ir])),
        theta1_uv_rad=float(th1[0]),
        theta1_ir_rad=float(th1[i_ir]),
        theta1_shift_rad=wrap_diff(th1[i_ir], th1[0]),
        theta1_drift_8_to_12=abs(wrap_diff(th1[i_ir], th1[i_ir2])),
        theta2_uv_rad=float(th2[0]),
        theta2_ir_rad=float(th2[i_ir]),
        theta2_shift_rad=wrap_diff(th2[i_ir], th2[0]),
        theta2_drift_8_to_12=abs(wrap_diff(th2[i_ir], th2[i_ir2])),
    )
    return rec, dict(x=x, s=s, off1=off1, off2=off2, th1=th1, th2=th2)


def main():
    t0 = time.time()
    print("=== Computing conformal decay dimensions Delta_hat_|c| from hyqed_pairing.py ===")
    conf_dims = {}
    for ac in (1, 2):
        for name, zi in [("L[0] (zi=-1)", -1.0), ("L[pi/2] (zi=0)", 0.0), ("L[pi] (zi=+1)", +1.0)]:
            dim = conformal_dim_c(ac, zi)
            conf_dims[f"c={ac}_{name}"] = dim
            print(f"  |c|={ac}, {name}: Delta_hat = {dim}, 1 - Delta_hat = {None if dim is None else 1.0 - dim}")

    results = []
    profiles = {}

    # 1. Model A main sweep: c in {+1, -1, +2, -2} for L[pi], L[pi/2], L[(0),(pi)]
    print("\n=== Model A: Pinned smooth core island (s_core=3.0, quart=0, h=0.25, K=7) ===")
    cases_A = [
        ("A_c+1_Lpi_s3", +1, ("normal", pi, pi), 3.0, 0.0),
        ("A_c-1_Lpi_s3", -1, ("normal", pi, pi), 3.0, 0.0),
        ("A_c+2_Lpi_s3", +2, ("normal", pi, pi), 3.0, 0.0),
        ("A_c-2_Lpi_s3", -2, ("normal", pi, pi), 3.0, 0.0),
        ("A_c+1_Lhalf_s3", +1, ("normal", pi / 2, pi / 2), 3.0, 0.0),
        ("A_c-1_Lhalf_s3", -1, ("normal", pi / 2, pi / 2), 3.0, 0.0),
        ("A_c+2_Lhalf_s3", +2, ("normal", pi / 2, pi / 2), 3.0, 0.0),
        ("A_c-2_Lhalf_s3", -2, ("normal", pi / 2, pi / 2), 3.0, 0.0),
        ("A_c+1_L0pi_s3", +1, ("normal", 0.0, pi), 3.0, 0.0),
        ("A_c+2_L0pi_s3", +2, ("normal", 0.0, pi), 3.0, 0.0),
        # Vary s_core and quartic
        ("A_c+1_Lhalf_s1", +1, ("normal", pi / 2, pi / 2), 1.0, 0.0),
        ("A_c+1_Lhalf_s5", +1, ("normal", pi / 2, pi / 2), 5.0, 0.0),
        ("A_c+2_Lhalf_s5", +2, ("normal", pi / 2, pi / 2), 5.0, 0.0),
        ("A_c+1_Lhalf_s3_q1", +1, ("normal", pi / 2, pi / 2), 3.0, 1.0),
        ("A_c+2_Lhalf_s3_q1", +2, ("normal", pi / 2, pi / 2), 3.0, 1.0),
    ]
    for tag, c, bc, sc_val, qv in cases_A:
        g, Y, hist, _ = solve_model_A(c, bc, s_core=sc_val, quart=qv, h=0.25, K=7, xmax=14.0)
        rec, prof = analyze_flow(tag, c, g, Y, hist)
        rec["model"] = "A"
        rec["s_core"] = sc_val
        rec["quart"] = qv
        rec["bc"] = str(bc)
        results.append(rec)
        for k_p, v_p in prof.items():
            profiles[f"{tag}_{k_p}"] = v_p
        print(
            f"  {tag:18s}: res={rec['res_max']:.1e}, s(0)={rec['s_at_x0']:.4f}, s(12)={rec['s_at_x12']:.2e}, "
            f"ir_slope={rec['slope_ir_5_11']}, off1(max->x12)={rec['offdiag_s1_max']:.3f}->{rec['offdiag_s1_x12']:.1e}, "
            f"dth1={rec['theta1_shift_rad']:+.4f}, dth2={rec['theta2_shift_rad']:+.4f}",
            flush=True,
        )

    # 2. Model B: fully dynamical core potential well for c = +1, -1, +2, -2 on L[pi/2] and L[pi]
    print("\n=== Model B: Fully dynamical core potential well (mu0^2=30, quart=1, h=0.25, K=7) ===")
    cases_B = [
        ("B_c+1_Lpi", +1, ("normal", pi, pi), 30.0, 1.0),
        ("B_c-1_Lpi", -1, ("normal", pi, pi), 30.0, 1.0),
        ("B_c+2_Lpi", +2, ("normal", pi, pi), 30.0, 1.0),
        ("B_c-2_Lpi", -2, ("normal", pi, pi), 30.0, 1.0),
        ("B_c+1_Lhalf", +1, ("normal", pi / 2, pi / 2), 30.0, 1.0),
        ("B_c+2_Lhalf", +2, ("normal", pi / 2, pi / 2), 30.0, 1.0),
    ]
    for tag, c, bc, mu0, qv in cases_B:
        g, Y, hist, _ = solve_model_B(c, bc, mu0_sq=mu0, quart=qv, h=0.25, K=7, xmax=14.0)
        rec, prof = analyze_flow(tag, c, g, Y, hist)
        rec["model"] = "B"
        rec["mu0_sq"] = mu0
        rec["quart"] = qv
        rec["bc"] = str(bc)
        results.append(rec)
        for k_p, v_p in prof.items():
            profiles[f"{tag}_{k_p}"] = v_p
        print(
            f"  {tag:18s}: res={rec['res_max']:.1e}, peak={rec['s_peak']:.3f}, s(0)={rec['s_at_x0']:.4f}, "
            f"s(12)={rec['s_at_x12']:.2e}, off1(max->x12)={rec['offdiag_s1_max']:.3f}->{rec['offdiag_s1_x12']:.1e}, "
            f"dth1={rec['theta1_shift_rad']:+.4f}, dth2={rec['theta2_shift_rad']:+.4f}",
            flush=True,
        )

    # 3. Convergence checks: K=12, h=0.125, xmax=18 on A_c+1_Lhalf_s3 and A_c+2_Lhalf_s3
    print("\n=== Convergence checks (K=12, h=0.125, xmax=18) ===")
    conv = []
    for c in (+1, +2):
        for ctag, K_v, h_v, xm_v in [
            (f"conv_c+{c}_K12", 12, 0.25, 14.0),
            (f"conv_c+{c}_xmax18", 7, 0.25, 18.0),
            (f"conv_c+{c}_h0125", 7, 0.125, 14.0),
        ]:
            g, Y, hist, _ = solve_model_A(c, ("normal", pi / 2, pi / 2), s_core=3.0, quart=0.0,
                                          h=h_v, K=K_v, xmax=xm_v)
            rec, _ = analyze_flow(ctag, c, g, Y, hist)
            rec["K"] = K_v
            rec["h"] = h_v
            rec["xmax"] = xm_v
            conv.append(rec)
            print(
                f"  {ctag:18s}: res={rec['res_max']:.1e}, s(0)={rec['s_at_x0']:.5f}, "
                f"s(6)={rec['s_at_x6']:.5f}, s(12)={rec['s_at_x12']:.3e}, "
                f"dth1={rec['theta1_shift_rad']:+.5f}, ir_slope={rec['slope_ir_5_11']}",
                flush=True,
            )

    out = dict(
        description="Radial flows from a Higgs island with c = +-1, +-2 at frozen alpha = 1/2, U = 0, M = 0.",
        conformal_dimensions=conf_dims,
        results=results,
        convergence=conv,
        runtime_s=time.time() - t0,
    )
    (OUT_DIR / "hy8_island_flows.json").write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(OUT_DIR / "hy8_island_profiles.npz", **profiles)
    print(f"\nSaved hy8_island_flows.json & hy8_island_profiles.npz in {out['runtime_s']:.1f}s")


if __name__ == "__main__":
    main()

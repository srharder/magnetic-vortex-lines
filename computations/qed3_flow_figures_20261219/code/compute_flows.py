#!/usr/bin/env python3
"""Compute the leading-order QED3 radial flows for Figures 9, 10(b), and 16(c),
verify solver accuracy and convergence (grid h, substeps, angular cutoff K, box
extent xmax, frequency cutoffs low/high, tube radius xmin), check stability of
the current-free lines (including Gauss's law, by a Schur complement).

Usage:
  python compute_flows.py [--part all|fig9|fig10b|stability|conv]

Outputs (relative to the parent folder of code/):
  data/qed3_fig9_fig16c_flows.npz
  data/qed3_fig10b_flows.npz
  data/flows_checks.json
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

CODE_DIR = Path(__file__).resolve().parent
TOPIC_DIR = CODE_DIR.parent
REPO_DIR = TOPIC_DIR.parents[1]
DATA_DIR = TOPIC_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(CODE_DIR))
from qed3_solver import QED3Fine


# Exact leading-order constant-profile current F_std or F_alt from eq:qed-CJ.
def exact_F_const(alpha, is_std=True):
    a = alpha if is_std else (1.0 - alpha)
    if abs(a - 0.5) < 1e-12:
        val = 1.0 / (2.0 * np.pi)
    else:
        val = (1.0 - 4.0 * a ** 2) * np.tan(np.pi * a) / 8.0
    return val if is_std else -val


# Find lambda * r_s where a_phi(r_s) = 1/4 (section 5.2, line 857) by cubic spline root-finding.
def find_lambda_rs(x, a, target=0.25):
    cs = CubicSpline(x, a - target)
    idx = np.where((a[:-1] - target) * (a[1:] - target) <= 0.0)[0]
    if len(idx) == 0:
        return float("nan")
    i0 = int(idx[0])
    xs = brentq(cs, float(x[i0]), float(x[i0 + 1]), xtol=1e-13)
    return float(np.exp(xs))


# Run constant-profile verification against eq:qed-CJ and cross-check against improved.Fine.
def run_solver_validation():
    t0 = time.time()
    const_rows = []
    for th, is_std, label in [(1.0, True, "std"), (0.0, False, "alt")]:
        for av in (0.02, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98):
            g = QED3Fine([(th, 1.0)], alpha=av, xmin=-4.0, xmax=12.0, h=0.25, K=12, sub=2)
            F = g.source_F(np.full(g.n, av))
            Fe = exact_F_const(av, is_std=is_std)
            const_rows.append(
                dict(
                    branch=label,
                    alpha=av,
                    F_exact=Fe,
                    max_abs_err=float(np.max(np.abs(F - Fe))),
                    ptp_spread=float(np.ptp(F)),
                )
            )
    # Cross-check against improved.Fine from qedgn_radial_flows_20261213
    orig_dir = str(REPO_DIR / "computations" / "qedgn_radial_flows_20261213" / "code")
    sys.path.insert(0, orig_dir)
    try:
        from improved import Fine as OrigFine

        g_orig = OrigFine([(1.0, 1.0)], alpha=0.5, xmin=-4.0, xmax=16.0, h=0.25, K=6, sub=2, pad=8.0)
        g_ours = QED3Fine([(1.0, 1.0)], alpha=0.5, xmin=-4.0, xmax=16.0, h=0.25, K=6, sub=2)
        a_init = 0.5 / (1.0 + g_orig.r / 21.7)
        a_init[0] = 0.5
        Y0 = np.zeros((3, g_orig.n))
        Y0[0] = a_init
        Y_orig, h_orig, _ = g_orig.newton(Y0, [0], tol=1e-8)
        a_ours, h_ours = g_ours.newton_a(a_init, tol=1e-8)
        rs_orig = find_lambda_rs(g_orig.x, Y_orig[0])
        rs_ours = find_lambda_rs(g_ours.x, a_ours)
        cross_check = dict(
            grid="h=0.25, K=6, sub=2, xmin=-4, xmax=16",
            orig_lam_rs=rs_orig,
            ours_lam_rs=rs_ours,
            diff_lam_rs=float(rs_ours - rs_orig),
            max_abs_da_profile=float(np.max(np.abs(a_ours - Y_orig[0]))),
            orig_res=float(h_orig[-1]),
            ours_res=float(h_ours[-1]),
        )
    finally:
        if orig_dir in sys.path:
            sys.path.remove(orig_dir)

    print(f"[validation] done in {time.time() - t0:.1f}s; max const err={max(r['max_abs_err'] for r in const_rows):.2e}; OrigFine diff={cross_check['max_abs_da_profile']:.2e}", flush=True)
    return dict(runtime_s=time.time() - t0, constant_profile_K12_sub2=const_rows, vs_orig_improved_Fine=cross_check)


# Solve the five lines of Figure 9 (and Figure 16c) at production resolution h=0.125, K=12, sub=2.
def run_fig9_and_16c():
    t0 = time.time()
    h, K, sub, xmin, xmax, low, high = 0.125, 12, 2, -4.0, 20.0, 23.0, 5.0

    # 1. L[pi]
    g_pi = QED3Fine([(1.0, 1.0)], alpha=0.5, xmin=xmin, xmax=xmax, h=h, K=K, low=low, high=high, sub=sub)
    a0 = 0.5 / (1.0 + g_pi.r / 21.7)
    a0[0] = 0.5
    a_pi, hist_pi = g_pi.newton_a(a0, tol=1e-9)
    F_pi, Q_pi = g_pi.source_FQ(a_pi)
    rs_pi = find_lambda_rs(g_pi.x, a_pi)

    # 2. L[0] solved independently (not just 1 - a_pi) to verify exact C_pi symmetry
    g_0 = QED3Fine([(0.0, 1.0)], alpha=0.5, xmin=xmin, xmax=xmax, h=h, K=K, low=low, high=high, sub=sub)
    a_0, hist_0 = g_0.newton_a(1.0 - a0, tol=1e-9)
    F_0, Q_0 = g_0.source_FQ(a_0)
    rs_0 = find_lambda_rs(g_0.x, a_0, target=0.75)
    cpi_sym_pi0 = float(np.max(np.abs(a_pi + a_0 - 1.0)))

    # 3 & 4. Stable current-free lines: verify F = Q = 0 at constant a = 1/2
    cf_checks = {}
    for name, ph in [
        ("L_0_pi_balanced", [(0.0, 0.5), (1.0, 0.5)]),
        ("L_plus_pi_over_2", [(0.5, 1.0)]),
        ("L_minus_pi_over_2", [(-0.5, 1.0)]),
        ("L_pm_pi_over_2_balanced", [(0.5, 0.5), (-0.5, 0.5)]),
    ]:
        g_cf = QED3Fine(ph, alpha=0.5, xmin=xmin, xmax=xmax, h=h, K=K, low=low, high=high, sub=sub)
        a_half = np.full(g_cf.n, 0.5)
        F_cf, Q_cf = g_cf.source_FQ(a_half)
        R_cf = g_cf.residual_a(a_half, F=F_cf)
        cf_checks[name] = dict(
            max_abs_F=float(np.max(np.abs(F_cf))),
            max_abs_Q=float(np.max(np.abs(Q_cf))),
            max_abs_residual=float(np.max(np.abs(R_cf))),
        )

    # 5. Unstable line L[(pi/2)^{N_f/2}, (-pi/2)^{N_f/2}]: solve BOTH C_pi-image flows independently
    g_un = QED3Fine([(0.5, 0.5), (-0.5, 0.5)], alpha=0.5, xmin=xmin, xmax=xmax, h=h, K=K, low=low, high=high, sub=sub)
    a_seed = 0.5 / (1.0 + np.exp((g_un.x - 4.7) * 0.65))
    a_seed[0] = 0.5
    a_un_dn, hist_un_dn = g_un.newton_a(a_seed, tol=1e-9)
    a_un_up, hist_un_up = g_un.newton_a(1.0 - a_seed, tol=1e-9)
    F_un_dn, Q_un_dn = g_un.source_FQ(a_un_dn)
    F_un_up, Q_un_up = g_un.source_FQ(a_un_up)
    rs_un_dn = find_lambda_rs(g_un.x, a_un_dn, target=0.25)
    rs_un_up = find_lambda_rs(g_un.x, a_un_up, target=0.75)
    cpi_sym_un = float(np.max(np.abs(a_un_dn + a_un_up - 1.0)))

    # Check UV slope eq:methods-aO near tube (x in [-4, -1]) and IR 1/(lambda r) decay for L[pi]
    # eq:methods-aO: a(r) = 1/2 - (1/(4*pi^2)) * (lambda*r - lambda*eps) + O((lambda r)^2)
    uv_idx = np.argmin(np.abs(g_pi.x - (-2.5)))
    a_uv_pred = 0.5 - (g_pi.r[uv_idx] - g_pi.r[0]) / (4.0 * np.pi ** 2)
    ir_slope_pi = float(np.polyfit(g_pi.x[(g_pi.x >= 7.0) & (g_pi.x <= 11.0)],
                                   np.log(a_pi[(g_pi.x >= 7.0) & (g_pi.x <= 11.0)]), 1)[0])

    # Save curated Fig 9 / Fig 16(c) curves
    np.savez_compressed(
        DATA_DIR / "qed3_fig9_fig16c_flows.npz",
        x=g_pi.x,
        a_Lpi=a_pi,
        a_L0=a_0,
        a_stable=np.full(g_pi.n, 0.5),
        a_unstable_down=a_un_dn,
        a_unstable_up=a_un_up,
        F_Lpi=F_pi,
        F_L0=F_0,
        F_unstable_down=F_un_dn,
        F_unstable_up=F_un_up,
        lam_rs=np.array(rs_pi),
        params=np.array([h, K, sub, xmin, xmax, low, high]),
    )

    out = dict(
        runtime_s=time.time() - t0,
        settings=dict(h=h, K=K, sub=sub, xmin=xmin, xmax=xmax, low=low, high=high, far_bc="Neumann a[-1]=a[-2] + semi-inf discrete p(a[-1])"),
        L_pi=dict(
            iters=len(hist_pi) - 1,
            residual=float(hist_pi[-1]),
            max_abs_Q=float(np.max(np.abs(Q_pi))),
            lam_rs=rs_pi,
            a_at_16=float(CubicSpline(g_pi.x, a_pi)(16.0)),
            a_at_20=float(a_pi[-1]),
            uv_check_at_x_minus2p5=dict(computed=float(a_pi[uv_idx]), eq_methods_aO=float(a_uv_pred), diff=float(a_pi[uv_idx] - a_uv_pred)),
            ir_log_slope_7_to_11=ir_slope_pi,
        ),
        L_0=dict(
            iters=len(hist_0) - 1,
            residual=float(hist_0[-1]),
            max_abs_Q=float(np.max(np.abs(Q_0))),
            lam_rs_0p75=rs_0,
            a_at_16=float(CubicSpline(g_0.x, a_0)(16.0)),
            a_at_20=float(a_0[-1]),
            Cpi_symmetry_max_abs_sum_minus_1=cpi_sym_pi0,
        ),
        current_free_constant_half_checks=cf_checks,
        unstable_line=dict(
            down=dict(
                iters=len(hist_un_dn) - 1,
                residual=float(hist_un_dn[-1]),
                max_abs_Q=float(np.max(np.abs(Q_un_dn))),
                lam_r_0p25=rs_un_dn,
                a_at_16=float(CubicSpline(g_un.x, a_un_dn)(16.0)),
                a_at_20=float(a_un_dn[-1]),
            ),
            up=dict(
                iters=len(hist_un_up) - 1,
                residual=float(hist_un_up[-1]),
                max_abs_Q=float(np.max(np.abs(Q_un_up))),
                lam_r_0p75=rs_un_up,
                a_at_16=float(CubicSpline(g_un.x, a_un_up)(16.0)),
                a_at_20=float(a_un_up[-1]),
            ),
            Cpi_symmetry_max_abs_sum_minus_1=cpi_sym_un,
        ),
    )
    print(f"[fig9+16c] done in {out['runtime_s']:.1f}s | lam*r_s={rs_pi:.5f}", flush=True)
    return out


# Check static stability (fixed-U vs Gauss-law Schur-complement Hessian) for the current-free lines
# and the screened saddle of the unstable line (appendix C.3).
def run_stability_checks():
    t0 = time.time()
    h, K, sub, xmin, xmax = 0.25, 6, 1, -4.0, 16.0
    results = {}
    for name, ph in [
        ("L_0_pi_balanced", [(0.0, 0.5), (1.0, 0.5)]),
        ("L_plus_pi_over_2", [(0.5, 1.0)]),
        ("L_minus_pi_over_2", [(-0.5, 1.0)]),
        ("L_pm_pi_over_2_balanced_at_half", [(0.5, 0.5), (-0.5, 0.5)]),
    ]:
        g = QED3Fine(ph, alpha=0.5, xmin=xmin, xmax=xmax, h=h, K=K, sub=sub)
        a_half = np.full(g.n, 0.5)
        results[name] = g.stability_eigenvalues(a_half, cut=2.0, eps=1e-4, use_fine=False)
        print(f"  [stability] {name}: fixed_U={results[name]['lowest_fixed_U'][0]:+.4f}, schur_gauss={results[name]['lowest_schur_gauss'][0]:+.4f}", flush=True)

    # Screened saddle of unstable line
    g_un = QED3Fine([(0.5, 0.5), (-0.5, 0.5)], alpha=0.5, xmin=xmin, xmax=xmax, h=h, K=K, sub=sub)
    a_seed = 0.5 / (1.0 + np.exp((g_un.x - 4.7) * 0.65))
    a_seed[0] = 0.5
    a_dn, _ = g_un.newton_a(a_seed, tol=1e-8)
    results["L_pm_pi_over_2_balanced_screened_down"] = g_un.stability_eigenvalues(a_dn, cut=2.0, eps=1e-4, use_fine=False)
    print(f"  [stability] unstable screened down: fixed_U={results['L_pm_pi_over_2_balanced_screened_down']['lowest_fixed_U'][0]:+.4f}, schur_gauss={results['L_pm_pi_over_2_balanced_screened_down']['lowest_schur_gauss'][0]:+.4f}", flush=True)

    return dict(runtime_s=time.time() - t0, settings=dict(h=h, K=K, sub=sub, xmin=xmin, xmax=xmax, cut=2.0), lines=results)


# Solve all 10 CT-preserving flows of Figure 10(b) on extended box [-4, 26] at h=0.125, K=12, sub=2.
def run_fig10b():
    t0 = time.time()

    # Starting points (alpha_UV, k/N_f); far=True: still far from the minimum at log(lambda r) = 20 (open circle).
    cases = [
        dict(idx=0, alpha_uv=0.30, f_alt=0.000, far=False),
        dict(idx=1, alpha_uv=0.50, f_alt=0.000, far=False),
        dict(idx=2, alpha_uv=0.30, f_alt=0.200, far=True),
        dict(idx=3, alpha_uv=0.50, f_alt=0.250, far=True),
        dict(idx=4, alpha_uv=0.50, f_alt=0.375, far=False),
        dict(idx=5, alpha_uv=0.15, f_alt=0.400, far=False),
        dict(idx=6, alpha_uv=0.45, f_alt=0.400, far=False),
        dict(idx=7, alpha_uv=0.50, f_alt=0.400, far=False),
        dict(idx=8, alpha_uv=0.30, f_alt=0.600, far=False),
        dict(idx=9, alpha_uv=0.50, f_alt=1.000, far=False),
    ]

    h, K, sub, xmin, xmax, low, high = 0.125, 12, 2, -4.0, 26.0, 23.0, 5.0
    profiles = []
    rows = []
    x_grid = None

    for c in cases:
        a_uv = c["alpha_uv"]
        f_alt = c["f_alt"]
        alpha_ir = float(np.clip(2.0 * f_alt - 0.5, 0.0, 1.0))
        if f_alt == 0.0:
            phases = [(1.0, 1.0)]
            lo_b, hi_b = -0.05, 1.05
        elif f_alt == 1.0:
            phases = [(0.0, 1.0)]
            lo_b, hi_b = -0.05, 1.05
        else:
            phases = [(1.0, 1.0 - f_alt), (0.0, f_alt)]
            lo_b, hi_b = 1e-6, 1.0 - 1e-6

        g = QED3Fine(phases, alpha=a_uv, xmin=xmin, xmax=xmax, h=h, K=K, low=low, high=high, sub=sub)
        x_grid = g.x
        a_tgt = np.clip(2.0 * f_alt - 0.5, 0.04 if f_alt > 0 else 0.0, 0.96 if f_alt < 1 else 1.0)
        a_init = a_tgt + (a_uv - a_tgt) / (1.0 + g.r / 20.0)
        a_init[0] = a_uv
        sol, hist = g.newton_a(a_init, tol=1e-9, lo_bound=lo_b, hi_bound=hi_b)
        cs = CubicSpline(g.x, sol)
        a_20 = float(cs(20.0))
        a_26 = float(sol[-1])
        da_dx_20 = float(cs(20.0, 1))
        gap_20 = float(a_20 - alpha_ir)

        # Asymptotic diagnostics
        asymp = {}
        if 0.25 < f_alt < 0.75:
            # Estimate effective dimension Delta_hat = 1 - d log |a - alpha_IR| / dx on [14, 20]
            msk = (g.x >= 14.0) & (g.x <= 20.0)
            vals = np.abs(sol[msk] - alpha_ir)
            if np.all(vals > 1e-6):
                slope = float(np.polyfit(g.x[msk], np.log(vals), 1)[0])
                asymp["Delta_hat_fit_14_20"] = 1.0 - slope
        elif 0.0 < f_alt <= 0.25:
            # Check da/dx / (-a^3) on [14, 20] (section 5.2: da/dlog r propto -a^3)
            xs_chk = np.array([14.0, 16.0, 18.0, 20.0, 22.0])
            ratio = [-float(cs(xv, 1)) / (float(cs(xv)) ** 3) for xv in xs_chk]
            asymp["minus_da_dx_over_a3_at_14_16_18_20_22"] = ratio

        profiles.append(sol)
        row = dict(
            idx=c["idx"],
            alpha_uv=a_uv,
            f_alt=f_alt,
            alpha_ir_exact=alpha_ir,
            far_from_minimum=c["far"],
            iters=len(hist) - 1,
            residual=float(hist[-1]),
            a_at_20=a_20,
            a_at_26=a_26,
            da_dx_at_20=da_dx_20,
            gap_from_alpha_ir_at_20=gap_20,
            asymptotics=asymp,
        )
        rows.append(row)
        print(
            f"  [fig10b] #{c['idx']} ({a_uv:.2f}, {f_alt:.3f}): res={hist[-1]:.1e} a(20)={a_20:.5f} "
            f"|gap|={abs(gap_20):.4f} da/dx={da_dx_20:+.2e}",
            flush=True,
        )

    np.savez_compressed(
        DATA_DIR / "qed3_fig10b_flows.npz",
        x=x_grid,
        alpha_uv=np.array([r["alpha_uv"] for r in rows]),
        f_alt=np.array([r["f_alt"] for r in rows]),
        alpha_ir_exact=np.array([r["alpha_ir_exact"] for r in rows]),
        a_at_20=np.array([r["a_at_20"] for r in rows]),
        da_dx_at_20=np.array([r["da_dx_at_20"] for r in rows]),
        is_open=np.array([r["far_from_minimum"] for r in rows]),
        profiles=np.array(profiles),
        params=np.array([h, K, sub, xmin, xmax, low, high]),
    )
    return dict(
        runtime_s=time.time() - t0,
        settings=dict(h=h, K=K, sub=sub, xmin=xmin, xmax=xmax, low=low, high=high, far_bc="Neumann a[-1]=a[-2] at xmax=26, read off at interior x=20"),
        flows=rows,
    )


# Run convergence studies for L[pi], the unstable line, and representative Fig 10(b) flows.
def run_convergence():
    t0 = time.time()

    # 1. L[pi] convergence in (h, K, sub, xmax, low, high, xmin)
    print("[conv] L[pi] convergence...", flush=True)
    lpi_cfgs = [
        ("h0.25_K6_sub1", 0.25, 6, 1, -4.0, 20.0, 23.0, 5.0),
        ("h0.25_K6_sub2", 0.25, 6, 2, -4.0, 20.0, 23.0, 5.0),
        ("h0.125_K6_sub1", 0.125, 6, 1, -4.0, 20.0, 23.0, 5.0),
        ("h0.125_K6_sub2", 0.125, 6, 2, -4.0, 20.0, 23.0, 5.0),
        ("h0.125_K12_sub2_prod", 0.125, 12, 2, -4.0, 20.0, 23.0, 5.0),
        ("h0.125_K20_sub2", 0.125, 20, 2, -4.0, 20.0, 23.0, 5.0),
        ("h0.125_K32_sub2", 0.125, 32, 2, -4.0, 20.0, 23.0, 5.0),
        ("h0.0625_K12_sub2", 0.0625, 12, 2, -4.0, 20.0, 23.0, 5.0),
        ("xmax16", 0.125, 12, 2, -4.0, 16.0, 23.0, 5.0),
        ("xmax24", 0.125, 12, 2, -4.0, 24.0, 23.0, 5.0),
        ("low28", 0.125, 12, 2, -4.0, 20.0, 28.0, 5.0),
        ("high8", 0.125, 12, 2, -4.0, 20.0, 23.0, 8.0),
        ("xmin_m4p5", 0.125, 12, 2, -4.5, 20.0, 23.0, 5.0),
    ]
    lpi_rows = []
    ref_cs = None
    ref_x = np.linspace(-4.0, 16.0, 161)
    for tag, h, K, sub, xmin, xmax, low, high in lpi_cfgs:
        ts = time.time()
        g = QED3Fine([(1.0, 1.0)], alpha=0.5, xmin=xmin, xmax=xmax, h=h, K=K, low=low, high=high, sub=sub)
        a0 = 0.5 / (1.0 + g.r / 21.7) if ref_cs is None else np.clip(ref_cs(np.clip(g.x, -4.0, 20.0)), 0.0, 0.5)
        a0[0] = 0.5
        a, hist = g.newton_a(a0, tol=1e-9)
        rs = find_lambda_rs(g.x, a)
        cs = CubicSpline(g.x, a)
        if tag == "h0.125_K12_sub2_prod":
            ref_cs = cs
        row = dict(
            tag=tag, h=h, K=K, sub=sub, xmin=xmin, xmax=xmax, low=low, high=high,
            lam_rs=rs, a_at_16=float(cs(16.0)), residual=float(hist[-1]), runtime_s=time.time() - ts,
        )
        lpi_rows.append(row)
        print(f"  L[pi] {tag:22s}: lam*r_s={rs:.5f}, a(16)={row['a_at_16']:.2e}, res={row['residual']:.1e} ({row['runtime_s']:.1f}s)", flush=True)
    # Add max profile difference relative to finest (h=0.0625, K=12, sub=2) or prod on [-4, 16]
    # Recompute max diff vs h0.125_K12_sub2_prod on [-4, 16] for the key runs? Already captured via lam*r_s; let's add profile diff for K=20 & h=0.0625.
    prod_rs = next(r["lam_rs"] for r in lpi_rows if r["tag"] == "h0.125_K12_sub2_prod")
    for r in lpi_rows:
        r["delta_lam_rs_vs_prod"] = float(r["lam_rs"] - prod_rs)

    # 2. Unstable line convergence
    print("[conv] Unstable line convergence...", flush=True)
    un_cfgs = [
        ("h0.25_K6_sub2", 0.25, 6, 2, -4.0, 20.0, 23.0, 5.0),
        ("h0.125_K12_sub2_prod", 0.125, 12, 2, -4.0, 20.0, 23.0, 5.0),
        ("h0.125_K20_sub2", 0.125, 20, 2, -4.0, 20.0, 23.0, 5.0),
        ("h0.0625_K12_sub2", 0.0625, 12, 2, -4.0, 20.0, 23.0, 5.0),
        ("xmax16", 0.125, 12, 2, -4.0, 16.0, 23.0, 5.0),
        ("xmax24", 0.125, 12, 2, -4.0, 24.0, 23.0, 5.0),
        ("high8", 0.125, 12, 2, -4.0, 20.0, 23.0, 8.0),
    ]
    un_rows = []
    un_prod_cs = None
    for tag, h, K, sub, xmin, xmax, low, high in un_cfgs:
        ts = time.time()
        g = QED3Fine([(0.5, 0.5), (-0.5, 0.5)], alpha=0.5, xmin=xmin, xmax=xmax, h=h, K=K, low=low, high=high, sub=sub)
        a0 = 0.5 / (1.0 + np.exp((g.x - 4.7) * 0.65)) if un_prod_cs is None else np.clip(un_prod_cs(np.clip(g.x, -4.0, 20.0)), 0.0, 0.5)
        a0[0] = 0.5
        a, hist = g.newton_a(a0, tol=1e-9)
        cs = CubicSpline(g.x, a)
        if tag == "h0.125_K12_sub2_prod":
            un_prod_cs = cs
        diff_prod = float(np.max(np.abs(cs(ref_x) - un_prod_cs(ref_x)))) if un_prod_cs is not None else 0.0
        row = dict(
            tag=tag, h=h, K=K, sub=sub, xmax=xmax, low=low, high=high,
            lam_r_0p25=find_lambda_rs(g.x, a, 0.25),
            a_at_5=float(cs(5.0)),
            a_at_16=float(cs(16.0)),
            max_abs_da_vs_prod_m4_16=diff_prod,
            residual=float(hist[-1]),
            runtime_s=time.time() - ts,
        )
        un_rows.append(row)
        print(f"  Unstable {tag:22s}: lam*r(1/4)={row['lam_r_0p25']:.4f}, a(5)={row['a_at_5']:.5f}, max|da vs prod|={diff_prod:.2e} ({row['runtime_s']:.1f}s)", flush=True)
    # Fill first row diff against prod
    g0 = QED3Fine([(0.5, 0.5), (-0.5, 0.5)], alpha=0.5, xmin=-4.0, xmax=20.0, h=0.25, K=6, sub=2)
    a0 = 0.5 / (1.0 + np.exp((g0.x - 4.7) * 0.65)); a0[0] = 0.5
    a_c, _ = g0.newton_a(a0, tol=1e-9)
    un_rows[0]["max_abs_da_vs_prod_m4_16"] = float(np.max(np.abs(CubicSpline(g0.x, a_c)(ref_x) - un_prod_cs(ref_x))))

    # 3. Fig 10(b) convergence on representative flows: (0.30, 0.20), (0.50, 0.25), (0.15, 0.40), (0.50, 0.40)
    print("[conv] Fig 10(b) representative flow convergence...", flush=True)
    f10_conv = {}
    for a_uv, f_alt in [(0.30, 0.20), (0.50, 0.25), (0.15, 0.40), (0.50, 0.40)]:
        key = f"a{a_uv:.2f}_f{f_alt:.2f}"
        phases = [(1.0, 1.0 - f_alt), (0.0, f_alt)]
        cfgs = [
            ("xmax20_h0.125_K12_sub2", 0.125, 12, 2, -4.0, 20.0, 23.0, 5.0),
            ("xmax26_h0.25_K6_sub1", 0.25, 6, 1, -4.0, 26.0, 23.0, 5.0),
            ("xmax26_h0.25_K12_sub2", 0.25, 12, 2, -4.0, 26.0, 23.0, 5.0),
            ("xmax26_h0.125_K12_sub2_prod", 0.125, 12, 2, -4.0, 26.0, 23.0, 5.0),
            ("xmax26_h0.125_K16_sub2", 0.125, 16, 2, -4.0, 26.0, 23.0, 5.0),
            ("xmax30_h0.125_K12_sub2", 0.125, 12, 2, -4.0, 30.0, 23.0, 5.0),
            ("xmax26_low28", 0.125, 12, 2, -4.0, 26.0, 28.0, 5.0),
            ("xmax26_high8", 0.125, 12, 2, -4.0, 26.0, 23.0, 8.0),
            ("xmin_m8_xmax26", 0.125, 12, 2, -8.0, 26.0, 23.0, 5.0),
        ]
        crows = []
        for tag, h, K, sub, xmin, xmax, low, high in cfgs:
            ts = time.time()
            g = QED3Fine(phases, alpha=a_uv, xmin=xmin, xmax=xmax, h=h, K=K, low=low, high=high, sub=sub)
            a_tgt = np.clip(2.0 * f_alt - 0.5, 0.04, 0.96)
            a_init = a_tgt + (a_uv - a_tgt) / (1.0 + g.r / 20.0)
            a_init[0] = a_uv
            sol, hist = g.newton_a(a_init, tol=1e-9, lo_bound=1e-6, hi_bound=1.0 - 1e-6)
            a20 = float(CubicSpline(g.x, sol)(20.0))
            crows.append(
                dict(
                    tag=tag, h=h, K=K, sub=sub, xmin=xmin, xmax=xmax, low=low, high=high,
                    a_at_20=a20, a_at_xmax=float(sol[-1]), residual=float(hist[-1]), runtime_s=time.time() - ts,
                )
            )
            print(f"  10b {key} {tag:28s}: a(20)={a20:.6f} ({crows[-1]['runtime_s']:.1f}s)", flush=True)
        f10_conv[key] = crows

    return dict(runtime_s=time.time() - t0, L_pi=lpi_rows, unstable=un_rows, fig10b=f10_conv)


# Merge partial or full results into data/flows_checks.json.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("all", "fig9", "fig10b", "stability", "conv"), default="all")
    args = parser.parse_args()

    t_all = time.time()
    summary_path = DATA_DIR / "flows_checks.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    if args.part in ("all", "fig9"):
        summary["validation"] = run_solver_validation()
        summary["fig9_and_16c"] = run_fig9_and_16c()
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    if args.part in ("all", "stability"):
        summary["stability"] = run_stability_checks()
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    if args.part in ("all", "fig10b"):
        summary["fig10b"] = run_fig10b()
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    if args.part in ("all", "conv"):
        summary["convergence"] = run_convergence()
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    summary["last_run_part"] = args.part
    summary["last_run_s"] = time.time() - t_all
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Done (--part {args.part}) complete in {summary['last_run_s']:.1f}s -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()

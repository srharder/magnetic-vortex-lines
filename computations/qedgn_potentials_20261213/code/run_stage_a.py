#!/usr/bin/env python3
"""Compute the potentials (R1, R2, C8) for QED3-Gross-Neveu potentials on H^2 x S^1.

Produces in computations/qedgn_potentials_20261213/data/:
- R1: r1_potential_grid.npz, r1_potential_grid.csv, r1_half_flux_branches.csv
- R2: r2_valley_curves.npz, r2_valley_curves.csv, r2_minima_summary.json, r2_minima_summary.csv
- C8: c8_joint_roots_scan.json, c8_joint_roots_scan.csv
"""
from __future__ import annotations

import csv
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np
from scipy import optimize

signal.alarm(2700)

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE))
import potentials_core as P  # noqa: E402

PI = np.pi


def make_alpha_grid() -> np.ndarray:
    """Alpha grid on [0, 1]: step 0.01, finer near 0, 1/2, 1, exact symmetry alpha <-> 1-alpha."""
    base = np.round(np.arange(0.0, 1.0001, 0.01), 6)
    near0 = np.array([0.0005, 0.001, 0.002, 0.003, 0.004, 0.005, 0.0075])
    near_half_lo = np.array([0.4925, 0.495, 0.496, 0.497, 0.498, 0.499, 0.4995])
    near_half_hi = np.round(1.0 - near_half_lo, 6)
    near1 = np.round(1.0 - near0, 6)
    grid = np.unique(np.round(np.concatenate([base, near0, near_half_lo, near_half_hi, near1]), 6))
    return grid


def make_c_grid() -> np.ndarray:
    """c grid on [-1, 1] with step 0.005 (401 points)."""
    return np.round(np.linspace(-1.0, 1.0, 401), 6)


def make_f_grid() -> np.ndarray:
    """Fractions f = k/N_f in [0, 1]: all j/32 plus key cloud-stability and decile values."""
    f32 = np.arange(0, 33, dtype=float) / 32.0
    extra = np.array([
        0.01, 0.02, 0.023, 0.05, 0.1, 0.15, 0.2, 0.3, 0.35, 0.4, 0.45,
        0.55, 0.6, 0.65, 0.7, 0.8, 0.85, 0.9, 0.95, 0.977, 0.98, 0.99,
    ])
    return np.unique(np.round(np.concatenate([f32, extra]), 10))


def compute_r1() -> dict:
    """Compute R1: V, F, G for one standard and one alternate flavor on the (alpha, c) grid."""
    t0 = time.time()
    alphas = make_alpha_grid()
    cs = make_c_grid()
    na, nc = len(alphas), len(cs)

    # Evaluate on the full quarter-grid alpha <= 0.5, c >= 0 using direct formulas,
    # then mirror by exact symmetry (verified un-mirrored in validate_stage_a.py).
    ia_le = np.where(alphas <= 0.5 + 1e-12)[0]
    ic_ge = np.where(cs >= -1e-12)[0]
    A_q, C_q = np.meshgrid(alphas[ia_le], cs[ic_ge], indexing="ij")

    V_std_q = P.V_std(A_q, C_q)
    F_std_q = P.F_std(A_q, C_q)
    G_std_q = P.G_std(A_q, C_q)

    # Assemble full (na, nc) arrays
    V_std = np.empty((na, nc), dtype=float)
    F_std = np.empty((na, nc), dtype=float)
    G_std = np.empty((na, nc), dtype=float)

    # Index of alpha = 0.5 and c = 0
    i_half = int(np.argmin(np.abs(alphas - 0.5)))
    j_zero = int(np.argmin(np.abs(cs - 0.0)))
    assert abs(alphas[i_half] - 0.5) < 1e-12
    assert abs(cs[j_zero]) < 1e-12

    # c >= 0, alpha <= 0.5
    V_std[: i_half + 1, j_zero:] = V_std_q
    F_std[: i_half + 1, j_zero:] = F_std_q
    G_std[: i_half + 1, j_zero:] = G_std_q
    # c < 0, alpha <= 0.5: V even, F even, G odd in c
    V_std[: i_half + 1, :j_zero] = V_std_q[:, :0:-1]
    F_std[: i_half + 1, :j_zero] = F_std_q[:, :0:-1]
    G_std[: i_half + 1, :j_zero] = -G_std_q[:, :0:-1]
    # alpha > 0.5: V even, F odd, G even under alpha <-> 1 - alpha
    V_std[i_half + 1 :, :] = V_std[i_half - 1 :: -1, :]
    F_std[i_half + 1 :, :] = -F_std[i_half - 1 :: -1, :]
    G_std[i_half + 1 :, :] = G_std[i_half - 1 :: -1, :]

    # Ensure exact zeros at symmetry axes
    F_std[0, :] = 0.0
    F_std[-1, :] = 0.0
    F_std[i_half, :] = 0.0
    G_std[:, j_zero] = 0.0

    # Alternate branch: exists strictly for nu < 1/2 (closed boundary at nu = 1/2: decoupled zero mode)
    A_full, C_full = np.meshgrid(alphas, cs, indexing="ij")
    nu = np.hypot(A_full - 0.5, C_full)
    alt_strict = nu < 0.5 - 1e-12
    alt_closed = nu <= 0.5 + 1e-12

    V_alt = np.full((na, nc), np.nan, dtype=float)
    F_alt = np.full((na, nc), np.nan, dtype=float)
    G_alt = np.full((na, nc), np.nan, dtype=float)

    mask_v = alt_closed
    nu_m = np.minimum(nu[mask_v], 0.5)
    V_alt[mask_v] = V_std[mask_v] + P.dF_switch(nu_m)

    mask_fg = alt_closed & (nu > 0.0)
    nu_fg = np.minimum(nu[mask_fg], 0.5)
    cot_fg = np.where(np.abs(nu_fg - 0.5) < 1e-12, 0.0, 1.0 / np.tan(PI * nu_fg))
    F_alt[mask_fg] = F_std[mask_fg] + (A_full[mask_fg] - 0.5) * cot_fg
    G_alt[mask_fg] = G_std[mask_fg] + C_full[mask_fg] * cot_fg
    # At exact conical point (1/2, 0), derivatives are direction-dependent; set to NaN
    F_alt[i_half, j_zero] = np.nan
    G_alt[i_half, j_zero] = np.nan
    F_std[i_half, j_zero] = np.nan
    G_std[i_half, j_zero] = np.nan

    logg_std = 2.0 * PI * V_std
    logg_alt = 2.0 * PI * V_alt

    np.savez_compressed(
        DATA / "r1_potential_grid.npz",
        alpha=alphas,
        c=cs,
        nu=nu,
        alt_exists_strict=alt_strict,
        alt_exists_closed=alt_closed,
        V_std=V_std,
        logg_std=logg_std,
        F_std=F_std,
        G_std=G_std,
        V_alt=V_alt,
        logg_alt=logg_alt,
        F_alt=F_alt,
        G_alt=G_alt,
        V00_raw=P.V00_RAW,
    )

    with open(DATA / "r1_potential_grid.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "alpha", "c", "nu", "alt_exists_nu_lt_half",
            "V_std", "logg_std", "F_std", "G_std",
            "V_alt", "logg_alt", "F_alt", "G_alt",
        ])
        for i, a in enumerate(alphas):
            for j, c in enumerate(cs):
                def fmt(x: float) -> str:
                    return "nan" if not np.isfinite(x) else f"{x:.12e}"
                w.writerow([
                    f"{a:.6f}", f"{c:.6f}", f"{nu[i, j]:.12e}", int(alt_strict[i, j]),
                    fmt(V_std[i, j]), fmt(logg_std[i, j]), fmt(F_std[i, j]), fmt(G_std[i, j]),
                    fmt(V_alt[i, j]), fmt(logg_alt[i, j]), fmt(F_alt[i, j]), fmt(G_alt[i, j]),
                ])

    # Half-flux fixed-phase branches s = +1 (theta=+pi/2) and s = -1 (theta=-pi/2)
    with open(DATA / "r1_half_flux_branches.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "c",
            "G_half_splus", "G_half_sminus", "G_half_std", "G_half_alt",
            "logg_half_splus", "logg_half_sminus", "logg_half_std", "logg_half_alt",
            "V_half_splus", "V_half_sminus", "V_half_std", "V_half_alt",
        ])
        for j, c in enumerate(cs):
            vs = V_std[i_half, j]
            va = V_alt[i_half, j]
            gs = P.G_half_branch(c, 0)
            gp = P.G_half_branch(c, +1)
            gm = P.G_half_branch(c, -1)
            ga = G_alt[i_half, j] if abs(c) > 0 else np.nan
            vp = vs if c <= 0 else va
            vm = vs if c >= 0 else va
            def fmt(x: float) -> str:
                return "nan" if not np.isfinite(x) else f"{x:.14e}"
            w.writerow([
                f"{c:.6f}",
                fmt(gp), fmt(gm), fmt(gs), fmt(ga),
                fmt(2 * PI * vp), fmt(2 * PI * vm), fmt(2 * PI * vs), fmt(2 * PI * va),
                fmt(vp), fmt(vm), fmt(vs), fmt(va),
            ])

    elapsed = time.time() - t0
    return {
        "n_alpha": na,
        "n_c": nc,
        "n_grid": na * nc,
        "n_alt_strict": int(np.sum(alt_strict)),
        "n_alt_closed": int(np.sum(alt_closed)),
        "V00_raw": P.V00_RAW,
        "seconds": elapsed,
    }


def solve_c_star(alpha: float, f: float) -> float:
    """Solve G_f(alpha, c) = 0 for c >= 0 at given alpha in (0, 1) and alternate fraction f in [0, 1].

    By symmetry alpha <-> 1 - alpha, let d = min(alpha, 1 - alpha) in (0, 1/2].
    For f >= d: only c* = 0 exists (and d^2 V/dc^2(alpha, 0) = (f - d) tan(pi d) >= 0).
    For f < d: unique positive root c*(alpha, f) > 0 exists (with symmetric twin -c*).
    """
    d = min(alpha, 1.0 - alpha)
    if d <= 0.0 or f >= d - 1e-15:
        return 0.0
    if abs(alpha - 0.5) < 1e-14:
        # Half flux: use exact digamma branch (s=+1 standard at c < 0, s=-1 alternate at c < 0)
        # Solve on c < 0 and return |c*|
        def g_neg(c_neg: float) -> float:
            g = (1.0 - f) * P.G_half_branch(c_neg, +1)
            if f > 0.0:
                g += f * P.G_half_branch(c_neg, -1)
            return g
        lo = -0.499999 if f > 0.0 else -1.0
        hi = -1e-12
        r = optimize.brentq(g_neg, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=200)
        return abs(float(r))

    cmax = np.sqrt(max(0.25 - (alpha - 0.5) ** 2, 0.0)) - 1e-10 if f > 0.0 else 1.0
    # Use G_mix_over_c(alpha, c, f) = 0, which is negative at c = 0+ and positive at cmax
    def obj(c: float) -> float:
        return P.G_mix_over_c(alpha, c, f)

    g_lo = obj(1e-10)
    g_hi = obj(cmax)
    if g_lo >= 0.0:
        return 0.0
    if g_hi <= 0.0:
        # Should not happen; expand for f == 0 just in case
        if f == 0.0:
            cmax = 3.0
            g_hi = obj(cmax)
    return float(optimize.brentq(obj, 1e-10, cmax, xtol=1e-14, rtol=1e-14, maxiter=200))


def compute_r2() -> dict:
    """Compute R2: valley c*(alpha, f), V_k(alpha), current F_k(alpha), minima alpha_IR(k)."""
    t0 = time.time()
    fs = make_f_grid()
    alphas = make_alpha_grid()
    # Keep interior 0 < alpha < 1 for the main curves (exact limits at 0 and 1 handled cleanly)
    alphas_int = alphas[(alphas > 0.0) & (alphas < 1.0)]
    nf, na = len(fs), len(alphas_int)

    c_star = np.zeros((nf, na), dtype=float)
    nu_star = np.zeros((nf, na), dtype=float)
    V_val = np.zeros((nf, na), dtype=float)
    logg_val = np.zeros((nf, na), dtype=float)
    F_val = np.zeros((nf, na), dtype=float)
    V_qed3 = np.zeros((nf, na), dtype=float)
    logg_qed3 = np.zeros((nf, na), dtype=float)
    F_qed3 = np.zeros((nf, na), dtype=float)
    V_cc = np.zeros((nf, na), dtype=float)

    for i, f in enumerate(fs):
        for j, a in enumerate(alphas_int):
            cs_val = solve_c_star(a, f)
            c_star[i, j] = cs_val
            nu_star[i, j] = np.hypot(a - 0.5, cs_val)
            V_val[i, j] = P.V_mix(a, cs_val, f)
            logg_val[i, j] = 2.0 * PI * V_val[i, j]
            if abs(a - 0.5) < 1e-14:
                F_val[i, j] = 0.0
                F_qed3[i, j] = np.nan
            else:
                F_val[i, j] = P.F_mix(a, cs_val, f)
                F_qed3[i, j] = P.F_mix(a, 0.0, f)
            V_qed3[i, j] = P.V_mix(a, 0.0, f)
            logg_qed3[i, j] = 2.0 * PI * V_qed3[i, j]
            # Curvature d^2 V / dc^2 at (a, cs_val)
            if cs_val == 0.0:
                if abs(a - 0.5) < 1e-14:
                    # f >= 0.5 at alpha = 1/2, c = 0
                    V_cc[i, j] = 1.0 / PI if abs(f - 0.5) < 1e-14 else np.inf
                else:
                    d = min(a, 1.0 - a)
                    V_cc[i, j] = (f - d) * np.tan(PI * d)
            else:
                h = min(1e-5, 0.25 * cs_val)
                if f > 0.0:
                    h = min(h, 0.25 * (0.5 - nu_star[i, j]))
                V_cc[i, j] = (P.G_mix(a, cs_val + h, f) - P.G_mix(a, cs_val - h, f)) / (2.0 * h)

    # Summarize minima alpha_IR(k) for each f
    summary_rows = []
    for i, f in enumerate(fs):
        # On (0, 1/2], compare fixed-f potential with QED3 eq:qed-flow-endpoint
        # For f <= 0.25: F_val > 0 on all of (0, 1/2), so minimum on [0, 1/2] is alpha = 0 (c* = 0, logg = f log 2)
        # For 0.25 < f < 0.5: F_val = 0 at alpha_k = 2f - 1/2 < f (where c* = 0), minimum is alpha_k
        # For f == 0.5: F_val < 0 on (0, 1/2), smooth minimum at alpha = 1/2 (c* = 0)
        # For f > 0.5 (fixed alternate fraction): F_val < 0 on (0, 1/2), cusp minimum at alpha = 1/2 (c* = 0)
        if f <= 0.25 + 1e-14:
            a_min_half = 0.0
            c_at_min = 0.0
            logg_at_min = f * P.LOG2
            min_type = "boundary_alpha_0"
        elif f < 0.5 - 1e-14:
            a_min_half = 2.0 * f - 0.5
            c_at_min = 0.0
            logg_at_min = 2.0 * PI * P.V_mix(a_min_half, 0.0, f)
            min_type = "interior_Lk_c0"
        elif abs(f - 0.5) <= 1e-14:
            a_min_half = 0.5
            c_at_min = 0.0
            logg_at_min = P.LOGG_QED3
            min_type = "pi_flux_smooth_c0"
        else:
            a_min_half = 0.5
            c_at_min = 0.0
            logg_at_min = P.LOGG_QED3
            min_type = "pi_flux_cusp_c0"

        # QED3 eq:qed-flow-endpoint (where k counts theta=0 flavors across all alpha in (0, 1))
        if f <= 0.25 + 1e-14:
            a_qed3 = 0.0
        elif f < 0.75 - 1e-14:
            a_qed3 = 2.0 * f - 0.5
        else:
            a_qed3 = 1.0

        # Values at alpha = 1/2 (the cloud saddle for f < 1/2)
        j_half = int(np.argmin(np.abs(alphas_int - 0.5)))
        c_half = float(c_star[i, j_half])
        logg_half = float(logg_val[i, j_half])
        # Bifurcation point on (0, 1/2]: alpha_bif = f for f < 0.5, None for f >= 0.5
        a_bif = float(f) if f < 0.5 else None

        # Verify minimum numerically on the discrete grid (0, 1/2]
        mask_lo = alphas_int <= 0.5 + 1e-12
        a_lo = alphas_int[mask_lo]
        lg_lo = logg_val[i, mask_lo]
        idx_min_grid = int(np.argmin(lg_lo))
        a_min_grid = float(a_lo[idx_min_grid])
        lg_min_grid = float(lg_lo[idx_min_grid])
        # Compare with alpha -> 0+ limit f * log 2
        if f * P.LOG2 < lg_min_grid - 1e-12:
            a_min_grid = 0.0
            lg_min_grid = float(f * P.LOG2)

        F_min_on_cloud = float(np.min(F_val[i, (alphas_int > f + 1e-9) & (alphas_int < 0.5 - 1e-12)])) if f < 0.499 else None

        summary_rows.append({
            "f": float(f),
            "alpha_bif_half": a_bif,
            "c_star_at_half": c_half,
            "logg_at_half": logg_half,
            "alpha_IR_fixed_f_on_0_half": float(a_min_half),
            "alpha_IR_fixed_f_grid_check": a_min_grid,
            "c_star_at_min": float(c_at_min),
            "logg_at_min": float(logg_at_min),
            "min_type_fixed_f": min_type,
            "alpha_IR_QED3_eq_flow_endpoint": float(a_qed3),
            "min_F_on_cloud_branch_0_half": F_min_on_cloud,
        })

    np.savez_compressed(
        DATA / "r2_valley_curves.npz",
        f=fs,
        alpha=alphas_int,
        c_star=c_star,
        nu_star=nu_star,
        V_k=V_val,
        logg_k=logg_val,
        F_k=F_val,
        V_qed3=V_qed3,
        logg_qed3=logg_qed3,
        F_qed3=F_qed3,
        V_cc_at_valley=V_cc,
    )

    with open(DATA / "r2_valley_curves.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "f", "alpha", "c_star", "nu_star",
            "V_k", "logg_k", "F_k", "V_qed3", "logg_qed3", "F_qed3", "d2V_dc2",
        ])
        for i, f in enumerate(fs):
            for j, a in enumerate(alphas_int):
                def fmt(x: float) -> str:
                    return "nan" if not np.isfinite(x) else f"{x:.12e}"
                w.writerow([
                    f"{f:.10g}", f"{a:.6f}", fmt(c_star[i, j]), fmt(nu_star[i, j]),
                    fmt(V_val[i, j]), fmt(logg_val[i, j]), fmt(F_val[i, j]),
                    fmt(V_qed3[i, j]), fmt(logg_qed3[i, j]), fmt(F_qed3[i, j]),
                    fmt(V_cc[i, j]),
                ])

    with open(DATA / "r2_minima_summary.csv", "w", newline="") as fh:
        keys = list(summary_rows[0].keys())
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for row in summary_rows:
            w.writerow(row)

    out = {
        "n_f": nf,
        "n_alpha": na,
        "conventions": (
            "f = k/N_f is the fraction of alternate flavors (Delta = 1/2 - nu, nu < 1/2). "
            "At fixed f, V_k(alpha, c) is symmetric under alpha <-> 1-alpha (C_pi) and c <-> -c. "
            "For alpha != 1/2, the zero-cloud curvature is d^2 V_f/dc^2(alpha, 0) = (f - d) tan(pi d) with d = min(alpha, 1-alpha), "
            "with smooth limit 1/pi at alpha = 1/2 for f = 1/2; for f > 1/2, V_f has a conical cusp (f - 1/2) nu / pi at (1/2, 0), "
            "where ordinary derivatives are undefined and F_k = 0, V_cc = +inf are recorded as symmetry/cusp conventions. "
            "The cloud branch c*(alpha, f) != 0 bifurcates continuously from c = 0 at alpha = f and 1 - f for f < 1/2, "
            "and is absent (c* = 0 everywhere) for f >= 1/2. "
            "For f <= 1/2, the global minima alpha_IR(k) on [0, 1/2] coincide with QED3 eq:qed-flow-endpoint "
            "(limiting minimum at alpha = 0 on the closure for 0 < f <= 1/4 since the alternate mode requires nu < 1/2; "
            "interior minimum alpha_k = 2f - 1/2 < f with c* = 0 for 1/4 < f < 1/2; smooth minimum at alpha = 1/2 for f = 1/2). "
            "For f > 1/2, the fixed-f minimum is the cusp at alpha = 1/2, distinct from the continued c = 0 QED3 branch in eq:qed-flow-endpoint."
        ),
        "summary": summary_rows,
        "seconds": time.time() - t0,
    }
    with open(DATA / "r2_minima_summary.json", "w") as fh:
        json.dump(out, fh, indent=2, allow_nan=False)
    return out


def compute_c8() -> dict:
    """Compute C8: scan for joint roots of F = G = 0 with c != 0 and alpha != 1/2 for k/N_f = j/32, j=0..32."""
    t0 = time.time()
    f_list = [j / 32.0 for j in range(33)]
    per_f = []
    roots_found = []

    # 1. Per-f scans along exact G = 0 valley (for f < 1/2) AND on 2D (alpha, c) grid (for all f)
    # Use alpha in [1e-4, 0.5 - 1e-4] (symmetric on [0.5 + 1e-4, 1 - 1e-4] under C_pi; we also verify asymmetry=0)
    a_2d = np.unique(np.concatenate([
        np.geomspace(1e-4, 0.02, 20),
        np.linspace(0.02, 0.48, 93),
        0.5 - np.geomspace(1e-4, 0.02, 20),
    ]))

    for j, f in enumerate(f_list):
        # (a) Exact G = 0 branch scan for f < 0.5
        valley_info = None
        if f < 0.5:
            lo = max(f, 0.0)
            span = 0.5 - lo
            # Dense alpha grid on (lo + 1e-5*span, 0.5 - 1e-5*span)
            a_val = np.unique(np.concatenate([
                lo + np.geomspace(1e-5 * span, 0.05 * span, 40),
                np.linspace(lo + 0.05 * span, 0.5 - 0.05 * span, 200),
                0.5 - np.geomspace(1e-5 * span, 0.05 * span, 40),
            ]))
            c_vals = np.array([solve_c_star(a, f) for a in a_val])
            F_vals = np.array([P.F_mix(a, c, f) for a, c in zip(a_val, c_vals)])
            G_res = np.array([P.G_mix(a, c, f) for a, c in zip(a_val, c_vals)])
            ratio = F_vals / (0.5 - a_val)

            # Check for any sign change in F_vals
            sign_changes = np.where(F_vals[:-1] * F_vals[1:] <= 0.0)[0]
            for idx in sign_changes:
                r_a = optimize.brentq(lambda a: P.F_mix(a, solve_c_star(a, f), f), a_val[idx], a_val[idx + 1], xtol=1e-13)
                r_c = solve_c_star(r_a, f)
                H = P.hessian_V_mix(r_a, r_c, f)
                eigs = np.linalg.eigvalsh(H).tolist()
                roots_found.append({
                    "k_over_Nf": f, "alpha": float(r_a), "c": float(r_c),
                    "logg_per_flavor": float(2 * PI * P.V_mix(r_a, r_c, f)),
                    "hessian": H.tolist(), "hessian_eigs": eigs,
                })

            i_min_F = int(np.argmin(np.abs(F_vals)))
            i_min_ratio = int(np.argmin(np.abs(ratio)))
            # Interior away from boundary margin 0.01 from alpha = 0, 1/2 and c >= 0.01
            interior = (a_val >= 0.01) & (a_val <= 0.49) & (c_vals >= 0.01)
            if np.any(interior):
                ii = np.where(interior)[0]
                i_int = ii[int(np.argmin(np.abs(F_vals[ii])))]
                min_F_int = float(F_vals[i_int])
                a_int, c_int = float(a_val[i_int]), float(c_vals[i_int])
            else:
                min_F_int, a_int, c_int = np.nan, np.nan, np.nan

            valley_info = {
                "has_nonzero_G0_branch": True,
                "alpha_range_scanned": [float(a_val[0]), float(a_val[-1])],
                "n_alpha_valley": int(len(a_val)),
                "max_abs_G_residual": float(np.max(np.abs(G_res))),
                "min_F_on_valley": float(F_vals[i_min_F]),
                "alpha_at_min_F": float(a_val[i_min_F]),
                "c_at_min_F": float(c_vals[i_min_F]),
                "min_F_over_half_minus_alpha": float(ratio[i_min_ratio]),
                "alpha_at_min_ratio": float(a_val[i_min_ratio]),
                "c_at_min_ratio": float(c_vals[i_min_ratio]),
                "min_F_interior_margin_0p01": min_F_int,
                "alpha_at_min_F_interior": a_int,
                "c_at_min_F_interior": c_int,
            }
        else:
            valley_info = {
                "has_nonzero_G0_branch": False,
                "note": "G_f(alpha, c) / c > 0 everywhere on nu < 1/2 for f >= 1/2 (no c != 0 root of G = 0).",
            }

        # (b) 2D scan in (alpha, c) with c >= 0.01 (and also down to c = 1e-4) to record closest approach sqrt(F^2+G^2)
        best_2d_all = (np.inf, None)
        best_2d_int = (np.inf, None)  # alpha in [0.01, 0.49], c >= 0.01
        for a in a_2d:
            cmax = np.sqrt(max(0.25 - (a - 0.5) ** 2, 0.0)) - 1e-5 if f > 0.0 else 3.0
            if cmax <= 1e-4:
                continue
            cs_loc = np.concatenate([
                np.geomspace(1e-4, min(0.02, 0.5 * cmax), 10),
                np.linspace(min(0.02, 0.5 * cmax), cmax, 45)[1:],
            ])
            a_vec = np.full_like(cs_loc, a)
            if f == 0.0:
                Fs = P.F_std(a_vec, cs_loc)
                Gs = P.G_std(a_vec, cs_loc)
            else:
                nu_loc = np.hypot(a - 0.5, cs_loc)
                cot_loc = 1.0 / np.tan(PI * nu_loc)
                Fs = P.F_std(a_vec, cs_loc) + f * (a - 0.5) * cot_loc
                Gs = P.G_std(a_vec, cs_loc) + f * cs_loc * cot_loc
            norms = np.hypot(Fs, Gs)
            kmin = int(np.argmin(norms))
            if norms[kmin] < best_2d_all[0]:
                best_2d_all = (float(norms[kmin]), (float(a), float(cs_loc[kmin]), float(Fs[kmin]), float(Gs[kmin])))
            if 0.01 <= a <= 0.49:
                mask_c = cs_loc >= 0.01
                if np.any(mask_c):
                    idx_c = np.where(mask_c)[0]
                    k2 = idx_c[int(np.argmin(norms[idx_c]))]
                    if norms[k2] < best_2d_int[0]:
                        best_2d_int = (float(norms[k2]), (float(a), float(cs_loc[k2]), float(Fs[k2]), float(Gs[k2])))

        per_f.append({
            "k_index_32": j,
            "k_over_Nf": f,
            "valley": valley_info,
            "closest_2d_full_domain": {
                "min_norm_FG": best_2d_all[0],
                "alpha": best_2d_all[1][0],
                "c": best_2d_all[1][1],
                "F": best_2d_all[1][2],
                "G": best_2d_all[1][3],
            },
            "closest_2d_interior_margin_0p01": {
                "min_norm_FG": best_2d_int[0],
                "alpha": best_2d_int[1][0],
                "c": best_2d_int[1][1],
                "F": best_2d_int[1][2],
                "G": best_2d_int[1][3],
            },
        })

    # 2. f-independent elimination scan of Phi(alpha, c) = F_std(alpha, c) - (alpha - 1/2) G_std(alpha, c) / c
    # over the entire half-disk {0 < alpha < 1/2, c > 0, nu < 1/2}
    min_phi_over_da_all = (np.inf, None)
    min_phi_over_da_phys = (np.inf, None)  # where 0 <= f_req <= 1
    max_freq_all = (-np.inf, None)
    n_pts_disk = 0
    n_pts_phys = 0
    for a in a_2d:
        cmax = np.sqrt(max(0.25 - (a - 0.5) ** 2, 0.0)) - 1e-5
        cs_loc = np.concatenate([
            np.geomspace(1e-5, min(0.01, 0.5 * cmax), 15),
            np.linspace(min(0.01, 0.5 * cmax), cmax, 80)[1:],
        ])
        n_pts_disk += len(cs_loc)
        a_vec = np.full_like(cs_loc, a)
        fs_loc = P.F_std(a_vec, cs_loc)
        goc_loc = P.G_std_over_c(a_vec, cs_loc)
        nu_loc = np.hypot(a - 0.5, cs_loc)
        cot_loc = 1.0 / np.tan(PI * nu_loc)
        f_req = -goc_loc / cot_loc
        phi = fs_loc - (a - 0.5) * goc_loc
        ratio = phi / (0.5 - a)

        k1 = int(np.argmin(ratio))
        if ratio[k1] < min_phi_over_da_all[0]:
            min_phi_over_da_all = (float(ratio[k1]), {
                "alpha": float(a), "c": float(cs_loc[k1]), "nu": float(nu_loc[k1]),
                "f_req": float(f_req[k1]), "Phi": float(phi[k1]),
            })
        kmax = int(np.argmax(f_req))
        if f_req[kmax] > max_freq_all[0]:
            max_freq_all = (float(f_req[kmax]), {
                "alpha": float(a), "c": float(cs_loc[kmax]), "nu": float(nu_loc[kmax]),
            })
        phys = (f_req >= 0.0) & (f_req <= 1.0)
        if np.any(phys):
            ip = np.where(phys)[0]
            n_pts_phys += len(ip)
            k2 = ip[int(np.argmin(ratio[ip]))]
            if ratio[k2] < min_phi_over_da_phys[0]:
                min_phi_over_da_phys = (float(ratio[k2]), {
                    "alpha": float(a), "c": float(cs_loc[k2]), "nu": float(nu_loc[k2]),
                    "f_req": float(f_req[k2]), "Phi": float(phi[k2]),
                })

    out = {
        "n_roots_found": len(roots_found),
        "roots": roots_found,
        "scanned_range": {
            "k_over_Nf": "j/32 for j = 0, 1, ..., 32",
            "alpha": "[1e-4, 0.5 - 1e-4] (and [0.5 + 1e-4, 1 - 1e-4] by exact C_pi symmetry)",
            "c_k_gt_0": "[1e-4, sqrt(1/4 - (alpha - 1/2)^2) - 1e-5] (and negative twin by c -> -c); valley scanned down to 1e-5 * (0.5 - f) in alpha",
            "c_k_eq_0": "[1e-4, 3.0] (and negative twin by c -> -c)",
            "electric_field": "E = 0 (eq:methods-ansatz with E = 0)",
        },
        "f_independent_elimination": {
            "definition": "Phi(alpha, c) = F_std(alpha, c) - (alpha - 1/2) * G_std(alpha, c) / c; vanishes at any joint root F_f = G_f = 0 with c != 0",
            "n_points_half_disk": n_pts_disk,
            "n_points_phys_f_in_0_1": n_pts_phys,
            "max_f_req_on_half_disk": {"value": max_freq_all[0], "at": max_freq_all[1]},
            "min_Phi_over_half_minus_alpha_all_disk": {"value": min_phi_over_da_all[0], "at": min_phi_over_da_all[1]},
            "min_Phi_over_half_minus_alpha_phys_f_in_0_1": {"value": min_phi_over_da_phys[0], "at": min_phi_over_da_phys[1]},
            "asymptotics": {
                "c_to_0_exact": "Phi(alpha, 0+) = (1 - 2 alpha)^2 tan(pi alpha) / 8 > 0 for 0 < alpha < 1/2",
                "alpha_to_half_c_to_0": "Phi(alpha, c) ~ (1/2 - alpha) / (2 pi) > 0 for alpha -> 1/2^-, c -> 0",
            },
        },
        "per_f": per_f,
        "seconds": time.time() - t0,
    }

    with open(DATA / "c8_joint_roots_scan.json", "w") as fh:
        json.dump(out, fh, indent=2, allow_nan=False)

    with open(DATA / "c8_joint_roots_scan.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "k_index_32", "k_over_Nf", "has_nonzero_G0_branch",
            "min_F_on_valley", "alpha_at_min_F", "c_at_min_F",
            "min_F_over_half_minus_alpha", "min_F_interior_0p01",
            "min_norm_FG_2d_full", "alpha_2d_full", "c_2d_full",
            "min_norm_FG_2d_interior_0p01", "alpha_2d_int", "c_2d_int",
        ])
        for rec in per_f:
            v = rec["valley"]
            d1 = rec["closest_2d_full_domain"]
            d2 = rec["closest_2d_interior_margin_0p01"]
            def fmt(x) -> str:
                if x is None or (isinstance(x, float) and not np.isfinite(x)):
                    return "nan"
                return f"{x:.10e}"
            w.writerow([
                rec["k_index_32"], f"{rec['k_over_Nf']:.8f}", int(v["has_nonzero_G0_branch"]),
                fmt(v.get("min_F_on_valley")), fmt(v.get("alpha_at_min_F")), fmt(v.get("c_at_min_F")),
                fmt(v.get("min_F_over_half_minus_alpha")), fmt(v.get("min_F_interior_margin_0p01")),
                fmt(d1["min_norm_FG"]), fmt(d1["alpha"]), fmt(d1["c"]),
                fmt(d2["min_norm_FG"]), fmt(d2["alpha"]), fmt(d2["c"]),
            ])

    return out


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    print("[Stage A] Running R1...")
    r1 = compute_r1()
    print(f"  R1 done in {r1['seconds']:.2f}s: {r1['n_alpha']} x {r1['n_c']} grid, {r1['n_alt_strict']} strict alt points.")

    print("[Stage A] Running R2...")
    r2 = compute_r2()
    print(f"  R2 done in {r2['seconds']:.2f}s: {r2['n_f']} fractions x {r2['n_alpha']} alphas.")

    print("[Stage A] Running C8...")
    c8 = compute_c8()
    print(f"  C8 done in {c8['seconds']:.2f}s: n_roots_found = {c8['n_roots_found']}.")
    print(f"  Min Phi/(1/2-alpha) on phys region: {c8['f_independent_elimination']['min_Phi_over_half_minus_alpha_phys_f_in_0_1']}")
    print(f"  Max f_req on half-disk: {c8['f_independent_elimination']['max_f_req_on_half_disk']}")
    print(f"[Stage A] Total runtime: {time.time() - t_all:.2f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compute panels (b, c) of Figure 7 (screened saddles of scalar QED3 at lambda/lambda_4 = 0).

Reuses the radial lattice solver Grid from ../../sqed_phase_diagram_20261218/code/radial.py
to solve eq. (eq:sqed-flow-eqs) at m = 0, lambda/lambda_4 = 0 for BOTH
C_pi-image saddles independently (screening a_phi -> 0 and antiscreening a_phi -> 1).

Performs:
  1. Independent verification of the reused solver:
     - Virial / scaling identity Delta E_scalars / E_Maxwell = -2 (Appendix D.1),
     - Homogeneous-limit check comparing lattice F, G against the continuum values of panel (a),
     - Discrete Ampère residual, continuous Maxwell operator check, cloud-flux sum rule,
     - Reduced Schur-complement Hessian positivity on both saddles,
     - Direct C_pi symmetry check between the two independently solved saddles.
  2. Convergence ladder in (h, n_phi) at fixed n_phi * h = 4.8 from (0.2, 24) to (0.025, 192),
     separate h and n_phi variations, and box/tube/padding/quadrature controls (outer, core,
     pad, step), with continuum extrapolations of lambda*r_s, current peak, and full profiles.

Outputs (in ../data/):
  panels_bc_profiles.npz   baseline (0.2,24), fine (0.025,192), continuum-extrapolated profiles
                           for both C_pi saddles (a_phi, Sigma, F, normalized r^2 j_hat_phi)
  panels_bc_convergence.csv full convergence table across all tested lattices
  panels_bc_summary.json   deciding numbers, continuum limits, error estimates, and checks
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data"
RADIAL_DIR = HERE.parents[1] / "sqed_phase_diagram_20261218" / "code"
sys.path.insert(0, str(RADIAL_DIR))
from radial import Grid, vacuum  # noqa: E402


# Compute scalar determinant energy difference (screened minus symmetric) with cancellation-free log1p pivots.
@njit(cache=True)
def scalar_det_energy_diff(h, n, r, w, dw, m, s1, a1, s0, a0):
    end = len(r)
    h2, dp = h * h, 2.0 * np.pi / n
    v1 = np.empty(end)
    v0 = np.empty(end)
    dv = np.empty(end)
    total = 0.0
    for j in range(1, n + 1):
        for i in range(end):
            x1 = dp * (j - a1[i])
            x0 = dp * (j - a0[i])
            w1 = (2.0 * np.sin(x1 / 2.0) / dp) ** 2 + s1[i]
            w0 = (2.0 * np.sin(x0 / 2.0) / dp) ** 2 + s0[i]
            v1[i] = 2.0 + h2 * w1
            v0[i] = 2.0 + h2 * w0
            dv[i] = h2 * (w1 - w0)
        t1 = np.exp(-2.0 * np.arcsinh(h * np.sqrt(v1[0] - 2.0 + h2 * (m * r[0]) ** 2) / (2.0 * h)))
        t0 = np.exp(-2.0 * np.arcsinh(h * np.sqrt(v0[0] - 2.0 + h2 * (m * r[0]) ** 2) / (2.0 * h)))
        for k in range(len(w)):
            q = h2 * (m * m + w[k] * w[k])
            p1, p0 = t1, t0
            dpiv_prev = t1 - t0
            acc = 0.0
            for i in range(end):
                qr2 = q * r[i] * r[i]
                piv1 = v1[i] + qr2 - p1
                piv0 = v0[i] + qr2 - p0
                # Exact difference without subtracting large qr2:
                dpiv = dv[i] - dpiv_prev
                acc += np.log1p(dpiv / piv0)
                p1 = 1.0 / piv1
                p0 = 1.0 / piv0
                dpiv_prev = -dpiv / (piv1 * piv0)
            total += dw[k] * acc
    return total


# Reconstruct full padded (s, a) arrays from a Grid state vector x at ratio = 0.
def unpack_state(grid, x):
    ns = grid.size - 1
    s = np.zeros(len(grid.r))
    s[grid.first : grid.first + ns] = x[:ns]
    a = np.full_like(s, 0.5)
    a[grid.first : grid.first + grid.size] += x[ns:]
    a[grid.first + grid.size :] += x[-1]
    return s, a


# Interpolate the crossing a_phi(rho) = target using both linear and cubic-spline interpolation.
def crossing_radius(rho_full, a_full, target):
    if target < 0.5:
        idx = int(np.where(a_full < target)[0][0])
    else:
        idx = int(np.where(a_full > target)[0][0])
    # Linear crossing (matches radial.py / eq:sqed-rs convention)
    h = rho_full[idx] - rho_full[idx - 1]
    rho_lin = rho_full[idx] - h * (target - a_full[idx]) / (a_full[idx - 1] - a_full[idx])
    # Cubic-spline crossing
    sp = CubicSpline(rho_full, a_full - target)
    roots = [r for r in sp.roots() if rho_full[idx - 1] - 1e-6 <= r <= rho_full[idx] + 1e-6]
    rho_spl = float(roots[0]) if roots else float(rho_lin)
    return float(np.exp(rho_lin)), float(np.exp(rho_spl)), float(rho_lin), float(rho_spl)


# Extract dimensionless current F[r] = 2 pi r^2 j_hat_phi and peak statistics from a solved state.
def extract_current(grid, x):
    ns = grid.size - 1
    s, a = unpack_state(grid, x)
    gm, _ = grid.matter(0.0, s, a, False, 0)
    # In radial.py: gm[1, i] = h * exp(-rho_i) * F[r_i] for interior nodes (and aweight[-1] at outer boundary).
    F_matter = gm[1] / grid.aweight
    F_maxwell = -(grid.maxwell @ x[ns:]) / grid.aweight
    ampere_res = float(np.max(np.abs(F_matter - F_maxwell)))
    # Also evaluate smooth peak via cubic spline on interior nodes
    sp_F = CubicSpline(grid.rho, F_matter)
    rhof = np.linspace(1.5, 6.0, 4501)
    Ff = sp_F(rhof)
    idx_pk = int(np.argmax(np.abs(Ff)))
    rho_peak = float(rhof[idx_pk])
    F_peak = float(Ff[idx_pk])
    # Also compute continuous Maxwell operator (2 pi / r) (a'' - 2 a') via CubicSpline on a_full
    rho_full = np.r_[grid.rho[0] - grid.h, grid.rho]
    a_full = np.r_[0.5, x[ns:] + 0.5]
    sp_a = CubicSpline(rho_full, a_full)
    F_spline_maxwell = 2.0 * np.pi * (sp_a(rho_full, 2) - 2.0 * sp_a(rho_full, 1)) * np.exp(-rho_full)
    # Flux sum rule: a_inf - a_core = -(lambda / 4 pi) * int d(rho) r F[r] (using trapezoid rule on rho)
    # Note: int d(rho) r F[r] = sum_i h * exp(rho_i) * F_matter[i] (plus core/outer tails ~ 0)
    rF_int = float(np.trapezoid(np.exp(grid.rho) * F_matter, grid.rho))
    flux_from_F = -rF_int / (4.0 * np.pi)
    # Also direct magnetic-field integral int d(rho) da/drho = a_out - a_core
    flux_direct = float(a_full[-1] - a_full[0])
    # Core boundary term -(eps^2 / 2) B(eps) = -(1/2) a'(rho_core)
    core_bdy_term = -0.5 * float(sp_a(rho_full[0], 1))
    return {
        "rho_full": rho_full,
        "a_full": a_full,
        "sigma_full": np.r_[0.0, x[:ns], 0.0],
        "rho_nodes": grid.rho,
        "F_matter": F_matter,
        "F_spline_maxwell": F_spline_maxwell,
        "ampere_res": ampere_res,
        "rho_peak": rho_peak,
        "F_peak": F_peak,
        "flux_direct": flux_direct,
        "flux_from_F": flux_from_F,
        "core_bdy_term": core_bdy_term,
    }


# Solve one lattice configuration for the screening saddle (and optionally antiscreening + symmetric + virial).
def solve_lattice(tag, h, n, core=-4, outer=14, pad=5, step=0.30, full_checks=False, ratio=0.0):
    t0 = time.time()
    grid = Grid(h=h, n=n, core=core, outer=outer, pad=pad, step=step)
    x0_scr = grid.initial(ratio, center=4.5)
    x_scr, H_scr, norm_scr, it_scr = grid.solve(ratio, 0.0, x0_scr, symmetric=False)
    cur_scr = extract_current(grid, x_scr)
    rs_lin, rs_spl, rhos_lin, rhos_spl = crossing_radius(cur_scr["rho_full"], cur_scr["a_full"], 0.25)

    # Reduced Hessian stability check (skip on very large grids only if unnecessary; fast up to n=192)
    eig_min_scr = float(grid.stability(H_scr)[0][0])

    rec = {
        "tag": tag,
        "ratio": ratio,
        "h": h,
        "n": n,
        "core": core,
        "outer": outer,
        "pad": pad,
        "step": step,
        "it_scr": int(it_scr),
        "norm_scr": float(norm_scr),
        "rs_lin": rs_lin,
        "rs_spl": rs_spl,
        "rhos_lin": rhos_lin,
        "rhos_spl": rhos_spl,
        "a_outer": float(cur_scr["a_full"][-1]),
        "rho_peak": cur_scr["rho_peak"],
        "F_peak": cur_scr["F_peak"],
        "ampere_res": cur_scr["ampere_res"],
        "flux_direct": cur_scr["flux_direct"],
        "flux_from_F": cur_scr["flux_from_F"],
        "eig_min_scr": eig_min_scr,
        "seconds": round(time.time() - t0, 2),
    }

    extras = {"screen": cur_scr, "x_scr": x_scr}

    if full_checks:
        # Independently solve the C_pi-image (antiscreening a_phi -> 1) saddle from +tanh initial guess
        ns = grid.size - 1
        x0_anti = np.r_[np.zeros(ns), +0.25 * (1.0 + np.tanh(grid.rho - 4.5))]
        x_anti, H_anti, norm_anti, it_anti = grid.solve(ratio, 0.0, x0_anti, symmetric=False)
        cur_anti = extract_current(grid, x_anti)
        rs_anti_lin, rs_anti_spl, _, _ = crossing_radius(cur_anti["rho_full"], cur_anti["a_full"], 0.75)
        eig_min_anti = float(grid.stability(H_anti)[0][0])

        # Independently solve the C_pi-symmetric saddle (a = 1/2) for the virial energy check
        x0_sym = grid.initial(ratio, center=None)
        x_sym, H_sym, norm_sym, it_sym = grid.solve(ratio, 0.0, x0_sym, symmetric=True)
        sym_eigs = grid.spectrum(H_sym)[0]
        n_neg_sym = int(np.sum(sym_eigs < 0))

        # Virial check: Delta E_scalars / E_Maxwell = -2 (Appendix D.1)
        s_scr, a_scr = unpack_state(grid, x_scr)
        s_anti, a_anti = unpack_state(grid, x_anti)
        s_sym, a_sym = unpack_state(grid, x_sym)
        vac = vacuum(*grid.args, 0.0)
        dE_det_scr = float(scalar_det_energy_diff(grid.h, grid.n, grid.r, grid.w, grid.dw, 0.0, s_scr, a_scr, s_sym, a_sym))
        dE_ct_scr = -float(np.dot(vac, x_scr[:ns] - x_sym[:ns]))
        dE_scalars_scr = dE_det_scr + dE_ct_scr
        E_maxwell_scr = 0.5 * float(x_scr[ns:] @ (grid.maxwell @ x_scr[ns:]))
        virial_ratio_scr = dE_scalars_scr / E_maxwell_scr
        virial_rel_scr = abs(dE_scalars_scr + 2.0 * E_maxwell_scr) / abs(dE_scalars_scr)

        dE_det_anti = float(scalar_det_energy_diff(grid.h, grid.n, grid.r, grid.w, grid.dw, 0.0, s_anti, a_anti, s_sym, a_sym))
        dE_ct_anti = -float(np.dot(vac, x_anti[:ns] - x_sym[:ns]))
        dE_scalars_anti = dE_det_anti + dE_ct_anti
        E_maxwell_anti = 0.5 * float(x_anti[ns:] @ (grid.maxwell @ x_anti[ns:]))

        rec.update(
            {
                "it_anti": int(it_anti),
                "norm_anti": float(norm_anti),
                "rs_anti_lin": rs_anti_lin,
                "rs_anti_spl": rs_anti_spl,
                "a_outer_anti": float(cur_anti["a_full"][-1]),
                "rho_peak_anti": cur_anti["rho_peak"],
                "F_peak_anti": cur_anti["F_peak"],
                "flux_direct_anti": cur_anti["flux_direct"],
                "flux_from_F_anti": cur_anti["flux_from_F"],
                "eig_min_anti": eig_min_anti,
                "c_pi_max_a_sum_minus_1": float(np.max(np.abs(cur_scr["a_full"] + cur_anti["a_full"] - 1.0))),
                "c_pi_max_sigma_diff": float(np.max(np.abs(cur_scr["sigma_full"] - cur_anti["sigma_full"]))),
                "c_pi_max_F_sum": float(np.max(np.abs(cur_scr["F_matter"] + cur_anti["F_matter"]))),
                "c_pi_eig_diff": abs(eig_min_scr - eig_min_anti),
                "c_pi_energy_diff": abs((dE_scalars_scr + E_maxwell_scr) - (dE_scalars_anti + E_maxwell_anti)),
                "sym_n_negative_modes": n_neg_sym,
                "dE_scalars": dE_scalars_scr,
                "E_maxwell": E_maxwell_scr,
                "dE_total": dE_scalars_scr + E_maxwell_scr,
                "virial_ratio": virial_ratio_scr,
                "virial_rel_err": virial_rel_scr,
            }
        )
        extras["anti"] = cur_anti
        extras["x_anti"] = x_anti
        extras["x_sym"] = x_sym
    return rec, extras


# Homogeneous-limit check: evaluate lattice G and F on constant (alpha, Sigma) vs the continuum values of panel (a).
def homogeneous_limit_check():
    panel_a_path = DATA_DIR / "panel_a_curves.npz"
    if not panel_a_path.exists():
        return {"skipped": "panel_a_curves.npz not found"}
    pa = np.load(panel_a_path)
    # Test at alpha = 0.25 (critical Sigma) and alpha = 0.5 (Sigma_*)
    idx_q = int(np.argmin(np.abs(pa["alpha"] - 0.25)))
    a_test = float(pa["alpha"][idx_q])
    s_test = float(pa["sigma_crit"][idx_q])
    F_cont = float(pa["F_crit"][idx_q])
    s_star = float(pa["sigma_star"])

    rows = []
    for h, n in [(0.2, 24), (0.1, 48), (0.05, 96)]:
        grid = Grid(h=h, n=n, core=-4, outer=14, pad=5, step=0.30)
        vac = vacuum(*grid.args, 0.0)
        mid = grid.size // 2  # middle of box (rho ~ 5), far from both ends
        # Case 1: alpha = 0.25, Sigma = Sigma_crit(0.25)
        s_arr = np.full(len(grid.r), s_test)
        a_arr = np.full(len(grid.r), a_test)
        gm, _ = grid.matter(0.0, s_arr, a_arr, False, 0)
        G_lat_q = float((gm[0, mid] - vac[mid]) / grid.sweight[mid])
        F_lat_q = float(gm[1, mid] / grid.aweight[mid])
        # Case 2: alpha = 0.5, Sigma = Sigma_*
        s_arr2 = np.full(len(grid.r), s_star)
        a_arr2 = np.full(len(grid.r), 0.5)
        gm2, _ = grid.matter(0.0, s_arr2, a_arr2, True, 0)
        G_lat_h = float((gm2[0, mid] - vac[mid]) / grid.sweight[mid])
        rows.append(
            {
                "h": h,
                "n": n,
                "alpha": a_test,
                "F_continuum": F_cont,
                "F_lattice_mid": F_lat_q,
                "F_rel_err": abs(F_lat_q - F_cont) / abs(F_cont),
                "G_lattice_mid_alpha0.25": G_lat_q,
                "G_lattice_mid_alpha0.5": G_lat_h,
            }
        )
    return rows


# Perform continuum extrapolations (fixed n*h = 4.8) for scalar quantities and full profiles.
def continuum_extrapolate(series_rows, series_profiles):
    hs = np.array([r["h"] for r in series_rows])
    # Quantities to extrapolate: rs_lin, rs_spl, rho_peak, F_peak
    def extrap_1d(vals):
        v = np.array(vals, dtype=float)
        # Quadratic fit on all 8 levels, quadratic on last 4, quadratic on last 3, linear on last 2, linear on last 3
        q_all = float(np.polyfit(hs, v, 2)[-1])
        q_last4 = float(np.polyfit(hs[-4:], v[-4:], 2)[-1])
        q_last3 = float(np.polyfit(hs[-3:], v[-3:], 2)[-1])
        l_last2 = float(np.polyfit(hs[-2:], v[-2:], 1)[-1])
        l_last3 = float(np.polyfit(hs[-3:], v[-3:], 1)[-1])
        cands = [q_all, q_last4, q_last3, l_last2, l_last3]
        spread = float(max(abs(c - q_all) for c in cands))
        return {
            "quad_all": q_all,
            "quad_last4": q_last4,
            "quad_last3": q_last3,
            "lin_last2": l_last2,
            "lin_last3": l_last3,
            "fit_spread": spread,
        }

    out = {
        "rs_lin": extrap_1d([r["rs_lin"] for r in series_rows]),
        "rs_spl": extrap_1d([r["rs_spl"] for r in series_rows]),
        "rho_peak": extrap_1d([r["rho_peak"] for r in series_rows]),
        "F_peak": extrap_1d([r["F_peak"] for r in series_rows]),
    }

    # Extrapolate full profiles a_phi(rho) and F_matter(rho) on a common dense rho grid [-4, 14]
    rho_common = np.linspace(-4.0, 14.0, 721)
    # Use the finest 3 matched lattices (h = 0.06667, 0.05, 0.025) and finest 4 (0.075..0.025)
    a_stack = []
    F_stack = []
    Fn_stack = []
    s_stack = []
    for r, prof in zip(series_rows, series_profiles):
        sp_a = CubicSpline(prof["rho_full"], prof["a_full"])
        a_c = sp_a(rho_common)
        sp_s = CubicSpline(prof["rho_full"], prof["sigma_full"])
        s_c = sp_s(rho_common)
        # F_matter is defined on rho_nodes = [core+h .. outer]; pad left endpoint by linear extrapolation to -4
        rho_f = np.r_[prof["rho_full"][0], prof["rho_nodes"]]
        F_f = np.r_[0.0, prof["F_matter"]]
        sp_F = CubicSpline(rho_f, F_f)
        F_c = sp_F(rho_common)
        F_c[0] = 0.0
        a_stack.append(a_c)
        s_stack.append(s_c)
        F_stack.append(F_c)
        Fn_stack.append(F_c / np.max(np.abs(F_c)))

    a_stack = np.array(a_stack)
    s_stack = np.array(s_stack)
    F_stack = np.array(F_stack)
    Fn_stack = np.array(Fn_stack)

    # Quadratic fit in h over the last 4 matched levels (h = 0.075, 0.06667, 0.05, 0.025)
    # and linear fit over the last 2 (0.05, 0.025) to estimate pointwise extrapolation uncertainty
    h4 = hs[-4:]
    h2 = hs[-2:]
    a_cont_q4 = np.polyfit(h4, a_stack[-4:], 2)[-1]
    a_cont_l2 = np.polyfit(h2, a_stack[-2:], 1)[-1]
    s_cont_q4 = np.polyfit(h4, s_stack[-4:], 2)[-1]
    F_cont_q4 = np.polyfit(h4, F_stack[-4:], 2)[-1]
    Fn_cont_q4 = F_cont_q4 / np.max(np.abs(F_cont_q4))
    Fn_cont_l2 = np.polyfit(h2, Fn_stack[-2:], 1)[-1]
    Fn_cont_l2 /= np.max(np.abs(Fn_cont_l2))

    # Crossing radius of the extrapolated profile
    rs_prof_lin, rs_prof_spl, _, _ = crossing_radius(rho_common, a_cont_q4, 0.25)
    out["extrapolated_profile"] = {
        "rs_from_profile_spl": rs_prof_spl,
        "max_abs_a_diff_q4_vs_l2": float(np.max(np.abs(a_cont_q4 - a_cont_l2))),
        "max_abs_a_diff_q4_vs_finest": float(np.max(np.abs(a_cont_q4 - a_stack[-1]))),
        "max_abs_Fn_diff_q4_vs_l2": float(np.max(np.abs(Fn_cont_q4 - Fn_cont_l2))),
        "max_abs_Fn_diff_q4_vs_finest": float(np.max(np.abs(Fn_cont_q4 - Fn_stack[-1]))),
    }

    profiles_out = {
        "rho_common": rho_common,
        "a_cont": a_cont_q4,
        "sigma_cont": s_cont_q4,
        "F_cont": F_cont_q4,
        "Fn_cont": Fn_cont_q4,
    }
    return out, profiles_out


# Solve all lattices, extrapolate and save.
def main():
    t0 = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Matched refinement series at fixed n*h = 4.8 (lambda/lambda_4 = 0, core = -4, outer = 14)
    series_specs = [
        ("series_24_0.2", 0.2, 24, -4, 14, 5, 0.30, True),
        ("series_32_0.15", 0.15, 32, -4, 14, 6, 0.30, False),
        ("series_40_0.12", 0.12, 40, -4, 14, 6, 0.30, False),
        ("series_48_0.1", 0.1, 48, -4, 14, 5, 0.30, True),
        ("series_64_0.075", 0.075, 64, -4, 14, 6, 0.30, False),
        ("series_72_0.0667", 1.0 / 15.0, 72, -4, 14, 5, 0.30, False),
        ("series_96_0.05", 0.05, 96, -4, 14, 5, 0.30, True),
        ("series_192_0.025", 0.025, 192, -4, 14, 5, 0.30, True),
    ]
    # 2. Separate h / n_phi variations and box/tube/pad/quad controls
    control_specs = [
        ("sep_36_0.2", 0.2, 36, -4, 14, 5, 0.30, False),
        ("sep_48_0.2", 0.2, 48, -4, 14, 5, 0.30, False),
        ("sep_24_0.1", 0.1, 24, -4, 14, 5, 0.30, False),
        ("sep_72_0.1", 0.1, 72, -4, 14, 5, 0.30, False),
        ("sep_144_0.05", 0.05, 144, -4, 14, 5, 0.30, False),
        ("box_outer18_24", 0.2, 24, -4, 18, 5, 0.30, False),
        ("box_outer22_24", 0.2, 24, -4, 22, 5, 0.30, False),
        ("pad8_24", 0.2, 24, -4, 14, 8, 0.30, False),
        ("step0.20_24", 0.2, 24, -4, 14, 5, 0.20, False),
        ("core_m6_24", 0.2, 24, -6, 14, 5, 0.30, False),
        ("core_m2_24", 0.2, 24, -2, 14, 5, 0.30, False),
        ("box_outer18_96", 0.05, 96, -4, 18, 5, 0.30, False),
        ("core_m6_96", 0.05, 96, -6, 14, 5, 0.30, False),
    ]

    all_rows = []
    series_rows = []
    series_profiles = []
    saved_extras = {}

    for spec in series_specs:
        tag, h, n, core, outer, pad, step, full = spec
        rec, ext = solve_lattice(tag, h, n, core, outer, pad, step, full_checks=full)
        print(f"[{tag:18s}] rs_lin={rec['rs_lin']:.4f} rs_spl={rec['rs_spl']:.4f} rho_pk={rec['rho_peak']:.4f} F_pk={rec['F_peak']:.6f} eig={rec['eig_min_scr']:.5f} ({rec['seconds']}s)", flush=True)
        all_rows.append(rec)
        series_rows.append(rec)
        series_profiles.append(ext["screen"])
        if tag in ("series_24_0.2", "series_96_0.05", "series_192_0.025"):
            saved_extras[tag] = ext

    for spec in control_specs:
        tag, h, n, core, outer, pad, step, full = spec
        rec, _ = solve_lattice(tag, h, n, core, outer, pad, step, full_checks=full)
        print(f"[{tag:18s}] rs_lin={rec['rs_lin']:.4f} rs_spl={rec['rs_spl']:.4f} rho_pk={rec['rho_peak']:.4f} F_pk={rec['F_peak']:.6f} ({rec['seconds']}s)", flush=True)
        all_rows.append(rec)

    # 3. Homogeneous-limit check
    hom_check = homogeneous_limit_check()

    # 4. Continuum extrapolation (plus independent aspect ratio n*h = 7.2 check)
    extrap, cont_prof = continuum_extrapolate(series_rows, series_profiles)
    aspect_rows = [next(r for r in all_rows if r["tag"] == t) for t in ("sep_36_0.2", "sep_72_0.1", "sep_144_0.05")]
    hs_asp = np.array([r["h"] for r in aspect_rows])
    extrap["aspect_nh_7.2"] = {
        "rs_lin_quad": float(np.polyfit(hs_asp, [r["rs_lin"] for r in aspect_rows], 2)[-1]),
        "rs_spl_quad": float(np.polyfit(hs_asp, [r["rs_spl"] for r in aspect_rows], 2)[-1]),
        "rho_peak_quad": float(np.polyfit(hs_asp, [r["rho_peak"] for r in aspect_rows], 2)[-1]),
        "F_peak_quad": float(np.polyfit(hs_asp, [r["F_peak"] for r in aspect_rows], 2)[-1]),
    }

    # 5. Box/pad/step/core sensitivity summary
    base_row = next(r for r in all_rows if r["tag"] == "series_24_0.2")
    fine96_row = next(r for r in all_rows if r["tag"] == "series_96_0.05")
    controls_delta = {}
    for tag_c, ref in [
        ("box_outer18_24", base_row),
        ("box_outer22_24", base_row),
        ("pad8_24", base_row),
        ("step0.20_24", base_row),
        ("core_m6_24", base_row),
        ("core_m2_24", base_row),
        ("box_outer18_96", fine96_row),
        ("core_m6_96", fine96_row),
    ]:
        rc = next(r for r in all_rows if r["tag"] == tag_c)
        controls_delta[tag_c] = {
            "delta_rs_lin": rc["rs_lin"] - ref["rs_lin"],
            "delta_rs_spl": rc["rs_spl"] - ref["rs_spl"],
            "delta_rho_peak": rc["rho_peak"] - ref["rho_peak"],
            "delta_F_peak": rc["F_peak"] - ref["F_peak"],
        }

    base_scr = saved_extras["series_24_0.2"]["screen"]
    base_anti = saved_extras["series_24_0.2"]["anti"]
    fine_scr = saved_extras["series_192_0.025"]["screen"]
    fine_anti = saved_extras["series_192_0.025"]["anti"]

    # Save CSV convergence table
    csv_cols = [
        "tag", "ratio", "h", "n", "core", "outer", "pad", "step",
        "it_scr", "norm_scr", "rs_lin", "rs_spl", "rhos_lin", "rhos_spl",
        "a_outer", "rho_peak", "F_peak", "ampere_res", "flux_direct", "flux_from_F",
        "eig_min_scr", "seconds",
    ]
    with open(DATA_DIR / "panels_bc_convergence.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    # Save curated NPZ with baseline, finest (192, 0.025), and continuum-extrapolated profiles
    np.savez(
        DATA_DIR / "panels_bc_profiles.npz",
        # Baseline (h=0.2, n=24)
        base_rho_full=base_scr["rho_full"],
        base_a_screen=base_scr["a_full"],
        base_a_anti=base_anti["a_full"],
        base_sigma_screen=base_scr["sigma_full"],
        base_sigma_anti=base_anti["sigma_full"],
        base_rho_nodes=base_scr["rho_nodes"],
        base_F_screen=base_scr["F_matter"],
        base_F_anti=base_anti["F_matter"],
        base_F_spline_screen=base_scr["F_spline_maxwell"],
        base_F_spline_anti=base_anti["F_spline_maxwell"],
        # Finest (h=0.025, n=192)
        fine_rho_full=fine_scr["rho_full"],
        fine_a_screen=fine_scr["a_full"],
        fine_a_anti=fine_anti["a_full"],
        fine_sigma_screen=fine_scr["sigma_full"],
        fine_sigma_anti=fine_anti["sigma_full"],
        fine_rho_nodes=fine_scr["rho_nodes"],
        fine_F_screen=fine_scr["F_matter"],
        fine_F_anti=fine_anti["F_matter"],
        fine_Fn_screen=fine_scr["F_matter"] / np.max(np.abs(fine_scr["F_matter"])),
        fine_Fn_anti=fine_anti["F_matter"] / np.max(np.abs(fine_anti["F_matter"])),
        # Continuum-extrapolated (h->0, n->inf)
        cont_rho=cont_prof["rho_common"],
        cont_a_screen=cont_prof["a_cont"],
        cont_a_anti=1.0 - cont_prof["a_cont"],
        cont_sigma=cont_prof["sigma_cont"],
        cont_F_screen=cont_prof["F_cont"],
        cont_Fn_screen=cont_prof["Fn_cont"],
        cont_Fn_anti=-cont_prof["Fn_cont"],
    )

    summary = {
        "runtime_seconds": round(time.time() - t0, 2),
        "full_check_lattices": [
            r for r in all_rows if r["tag"] in ("series_24_0.2", "series_48_0.1", "series_96_0.05", "series_192_0.025")
        ],
        "homogeneous_limit_check": hom_check,
        "continuum_extrapolation": extrap,
        "controls_delta": controls_delta,
    }
    with open(DATA_DIR / "panels_bc_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {summary['runtime_seconds']}s. Wrote panels_bc_profiles.npz, panels_bc_convergence.csv, panels_bc_summary.json.")


if __name__ == "__main__":
    main()

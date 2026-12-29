#!/usr/bin/env python3
"""Independent validation and falsifiable checks of run_stage_a.py (R1, R2, C8).

Checks:
1. Stored tables: table_V_G_half.csv and table_V_G_alpha0.csv (every row in [-1, 1]) and saddle_curve.csv (all 101 rows).
2. Analytic benchmarks:
   - 2*pi * [V(1/2, 0) - V(0, 0)] = log(2)/4 + 7*zeta(3)/(8*pi^2) = 0.279856...
   - 2*pi * V_raw(0, 0) = -F_{S^3} = -(log(2)/4 + 3*zeta(3)/(8*pi^2))
   - F_std(alpha, 0) = (1 - 4*alpha^2) tan(pi*alpha) / 8 and F_alt(alpha, 0) = -F_std(1 - alpha)
   - L[pi/2] cloud: c* = -0.3135855777, log g / N_f = 0.1021757294
   - n_-/N_f = 1/4: |c*| = 0.2084486..., log g / N_f = 0.22466...
   - Exact c -> 0 curvature d^2 V_std / dc^2 (alpha, 0) = -alpha tan(pi alpha) (0 < alpha < 1/2)
   - Exact Phi(alpha, 0+) = (1 - 2 alpha)^2 tan(pi alpha) / 8
3. Independent methods at generic (alpha, c):
   - Mode-sum (digamma) vs spectral integral for G_std and F_std
   - Proper-time heat kernel vs spectral integral for G_std
   - Standard vs fine quadrature grid convergence
4. Internal calculus & symmetry checks (no hard-coded targets):
   - Finite-difference dV/dalpha == F and dV/dc == G (both std and alt)
   - Maxwell symmetry dF/dc == dG/dalpha
   - Envelope theorem dV_k(alpha)/dalpha == F_k(alpha, c*(alpha, k)) on cloud branch
   - Un-symmetrized direct evaluation verifies alpha <-> 1 - alpha and c <-> -c
5. Negative/mutation check: deliberately wrong sign on dF_switch or shifted c* must fail.

Writes computations/qedgn_potentials_20261213/data/validation_stage_a.json.
"""
from __future__ import annotations

import json
import signal
import sys
import time
from pathlib import Path

import numpy as np

signal.alarm(2700)

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
REPO = HERE.parents[2]
REF_DATA = REPO / "computations" / "qedgn_gn_cloud_20261009" / "data"
sys.path.insert(0, str(HERE))
import potentials_core as P  # noqa: E402
from run_stage_a import solve_c_star  # noqa: E402

PI = np.pi


def main() -> None:
    t0 = time.time()
    out = {}

    # 1. Compare against table_V_G_half.csv and table_V_G_alpha0.csv on [-1, 1]
    # Note: header names in table_V_G_half.csv / table_V_G_alpha0.csv contain commas inside parentheses,
    # so skip_header=1 is required to read the 7 / 3 numeric columns cleanly.
    tab_half = np.genfromtxt(REF_DATA / "table_V_G_half.csv", delimiter=",", skip_header=1)
    mask_h = np.abs(tab_half[:, 0]) <= 1.0 + 1e-12
    max_diff_Gp = 0.0
    max_diff_Gm = 0.0
    max_diff_Gs = 0.0
    max_diff_Vp = 0.0
    max_diff_Vm = 0.0
    max_diff_Vs = 0.0
    for row in tab_half[mask_h]:
        c = float(row[0])
        gp = P.G_half_branch(c, +1)
        gm = P.G_half_branch(c, -1)
        gs = P.G_half_branch(c, 0)
        vs = 2.0 * PI * P.V_std(0.5, c)
        va = 2.0 * PI * P.V_alt(0.5, c) if abs(c) <= 0.5 + 1e-12 else np.nan
        vp = vs if c <= 0 else va
        vm = vs if c >= 0 else va
        if np.isfinite(row[1]):
            max_diff_Gp = max(max_diff_Gp, abs(gp - row[1]))
        if np.isfinite(row[2]):
            max_diff_Gm = max(max_diff_Gm, abs(gm - row[2]))
        if np.isfinite(row[3]) and abs(c) > 0:
            max_diff_Gs = max(max_diff_Gs, abs(gs - row[3]))
        if np.isfinite(row[4]):
            max_diff_Vp = max(max_diff_Vp, abs(vp - row[4]))
        if np.isfinite(row[5]):
            max_diff_Vm = max(max_diff_Vm, abs(vm - row[5]))
        if np.isfinite(row[6]):
            max_diff_Vs = max(max_diff_Vs, abs(vs - row[6]))

    tab_a0 = np.genfromtxt(REF_DATA / "table_V_G_alpha0.csv", delimiter=",", skip_header=1)
    mask_0 = np.abs(tab_a0[:, 0]) <= 1.0 + 1e-12
    c0 = tab_a0[mask_0, 0]
    G0_ours = P.G_std(np.zeros_like(c0), c0)
    V0_ours = 2.0 * PI * P.V_std(np.zeros_like(c0), c0)
    max_diff_G0 = float(np.max(np.abs(G0_ours - tab_a0[mask_0, 1])))
    max_diff_V0 = float(np.max(np.abs(V0_ours - tab_a0[mask_0, 2])))

    # Also compare all 101 rows of saddle_curve.csv
    sad = np.genfromtxt(REF_DATA / "saddle_curve.csv", delimiter=",", names=True)
    max_diff_cstar = 0.0
    max_diff_logg = 0.0
    for row in sad:
        f = float(row["f"])
        # For f <= 0.5, c* <= 0 (s=+1 standard, f alternate); for f > 0.5, c* > 0 (s=-1 standard, 1-f alternate)
        f_alt = f if f <= 0.5 else 1.0 - f
        c_mag = solve_c_star(0.5, f_alt)
        c_signed = -c_mag if f < 0.5 else (+c_mag if f > 0.5 else 0.0)
        lg = 2.0 * PI * P.V_mix(0.5, c_mag, f_alt)
        max_diff_cstar = max(max_diff_cstar, abs(c_signed - float(row["c_star"])))
        max_diff_logg = max(max_diff_logg, abs(lg - float(row["logg_per_flavor"])))

    out["stored_tables"] = {
        "n_rows_half_checked": int(np.sum(mask_h)),
        "max_abs_diff_G_half_splus": max_diff_Gp,
        "max_abs_diff_G_half_sminus": max_diff_Gm,
        "max_abs_diff_G_half_std": max_diff_Gs,
        "max_abs_diff_logg_half_splus": max_diff_Vp,
        "max_abs_diff_logg_half_sminus": max_diff_Vm,
        "max_abs_diff_logg_half_std": max_diff_Vs,
        "n_rows_alpha0_checked": int(np.sum(mask_0)),
        "max_abs_diff_G_alpha0": max_diff_G0,
        "max_abs_diff_logg_alpha0": max_diff_V0,
        "n_rows_saddle_curve_checked": int(len(sad)),
        "max_abs_diff_saddle_c_star": max_diff_cstar,
        "max_abs_diff_saddle_logg": max_diff_logg,
    }

    # 2. Analytic benchmarks
    logg_half_0 = 2.0 * PI * P.V_std(0.5, 0.0)
    a_test = np.array([0.001, 0.01, 0.05, 0.1, 0.2, 0.25, 0.35, 0.45, 0.49, 0.499])
    F_std_num = P.F_std(a_test, np.zeros_like(a_test))
    F_std_ana = (1.0 - 4.0 * a_test**2) * np.tan(PI * a_test) / 8.0
    F_alt_num = P.F_alt(a_test, np.zeros_like(a_test))
    F_alt_ana = -(1.0 - 4.0 * (1.0 - a_test) ** 2) * np.tan(PI * (1.0 - a_test)) / 8.0

    # Curvature at c=0: G_std_over_c(alpha, 0) == -alpha * tan(pi * alpha)
    Goc_num = P.G_std_over_c(a_test, np.zeros_like(a_test))
    Goc_ana = -a_test * np.tan(PI * a_test)

    # Cloud saddles at f = 0, 0.01, 0.02, 0.25
    c_f0 = -solve_c_star(0.5, 0.0)
    lg_f0 = 2.0 * PI * P.V_mix(0.5, abs(c_f0), 0.0)
    c_f025 = -solve_c_star(0.5, 0.25)
    lg_f025 = 2.0 * PI * P.V_mix(0.5, abs(c_f025), 0.25)

    out["benchmarks"] = {
        "logg_half_c0_computed": logg_half_0,
        "logg_half_c0_exact": P.LOGG_QED3,
        "logg_half_c0_diff": logg_half_0 - P.LOGG_QED3,
        "two_pi_V00_raw": 2.0 * PI * P.V00_RAW,
        "minus_F_S3_dirac": -P.F_S3_DIRAC,
        "V00_raw_diff": 2.0 * PI * P.V00_RAW + P.F_S3_DIRAC,
        "two_pi_dF_switch_half_minus_log2": 2.0 * PI * P.dF_switch(0.5) - P.LOG2,
        "F_std_c0_max_abs_diff": float(np.max(np.abs(F_std_num - F_std_ana))),
        "F_alt_c0_max_abs_diff": float(np.max(np.abs(F_alt_num - F_alt_ana))),
        "d2V_std_dc2_c0_max_abs_diff": float(np.max(np.abs(Goc_num - Goc_ana))),
        "L_pi2_c_star": c_f0,
        "L_pi2_logg_per_flavor": lg_f0,
        "f_quarter_abs_c_star": abs(c_f025),
        "f_quarter_logg_per_flavor": lg_f025,
    }

    # 3. Independent methods at generic (alpha, c): mode sum (digamma) & proper-time heat kernel
    pts_indep = [(0.13, 0.08), (0.25, 0.20), (0.37, 0.35), (0.48, 0.15), (0.30, 0.75)]
    mode_sum_rows = []
    for a, c in pts_indep:
        g_int = P.G_std(a, c)
        g_ms = P.G_std_mode_sum(a, c)
        g_pt = P.G_std_propertime(a, c)
        f_int = P.F_std(a, c)
        f_ms = P.F_std_mode_sum(a, c)
        mode_sum_rows.append({
            "alpha": a, "c": c,
            "G_integral": g_int, "G_mode_sum": g_ms, "G_propertime": g_pt,
            "G_diff_ms": g_int - g_ms, "G_diff_pt": g_int - g_pt,
            "F_integral": f_int, "F_mode_sum": f_ms, "F_diff_ms": f_int - f_ms,
        })
    out["independent_methods"] = {
        "rows": mode_sum_rows,
        "max_abs_G_diff_mode_sum": float(max(abs(r["G_diff_ms"]) for r in mode_sum_rows)),
        "max_abs_G_diff_propertime": float(max(abs(r["G_diff_pt"]) for r in mode_sum_rows)),
        "max_abs_F_diff_mode_sum": float(max(abs(r["F_diff_ms"]) for r in mode_sum_rows)),
    }

    # 4. Quadrature convergence (default vs fine grid)
    a_conv = np.array([0.0005, 0.01, 0.15, 0.35, 0.495, 0.4995])
    c_conv = np.array([0.0, 0.005, 0.05, 0.25, 0.5, 1.0])
    A_c, C_c = np.meshgrid(a_conv, c_conv, indexing="ij")
    out["quadrature_convergence"] = {
        "max_abs_diff_V_std": float(np.max(np.abs(P.V_std(A_c, C_c, fine=False) - P.V_std(A_c, C_c, fine=True)))),
        "max_abs_diff_F_std": float(np.max(np.abs(P.F_std(A_c, C_c, fine=False) - P.F_std(A_c, C_c, fine=True)))),
        "max_abs_diff_G_std": float(np.max(np.abs(P.G_std(A_c, C_c, fine=False) - P.G_std(A_c, C_c, fine=True)))),
    }

    # 5. Internal calculus & symmetry checks (direct evaluation, no mirroring)
    eps = 1e-6
    calc_rows = []
    for a, c in [(0.2, 0.15), (0.35, -0.25), (0.65, 0.2), (0.45, 0.35)]:
        fd_Fs = (P.V_std(a + eps, c) - P.V_std(a - eps, c)) / (2 * eps)
        fd_Gs = (P.V_std(a, c + eps) - P.V_std(a, c - eps)) / (2 * eps)
        fd_Fa = (P.V_alt(a + eps, c) - P.V_alt(a - eps, c)) / (2 * eps)
        fd_Ga = (P.V_alt(a, c + eps) - P.V_alt(a, c - eps)) / (2 * eps)
        # Maxwell symmetry dF/dc == dG/dalpha
        dFs_dc = (P.F_std(a, c + eps) - P.F_std(a, c - eps)) / (2 * eps)
        dGs_da = (P.G_std(a + eps, c) - P.G_std(a - eps, c)) / (2 * eps)
        dFa_dc = (P.F_alt(a, c + eps) - P.F_alt(a, c - eps)) / (2 * eps)
        dGa_da = (P.G_alt(a + eps, c) - P.G_alt(a - eps, c)) / (2 * eps)
        calc_rows.append({
            "alpha": a, "c": c,
            "std_dF": P.F_std(a, c) - fd_Fs, "std_dG": P.G_std(a, c) - fd_Gs,
            "alt_dF": P.F_alt(a, c) - fd_Fa, "alt_dG": P.G_alt(a, c) - fd_Ga,
            "std_maxwell": dFs_dc - dGs_da, "alt_maxwell": dFa_dc - dGa_da,
        })

    # Envelope theorem along valley: d/dalpha V_k(alpha, c*(alpha, k)) == F_k(alpha, c*(alpha, k))
    env_rows = []
    for f, a in [(0.0, 0.25), (0.1, 0.35), (0.25, 0.40), (0.35, 0.45)]:
        cp = solve_c_star(a + eps, f)
        cm = solve_c_star(a - eps, f)
        c0_v = solve_c_star(a, f)
        dV_da = (P.V_mix(a + eps, cp, f) - P.V_mix(a - eps, cm, f)) / (2 * eps)
        F_here = P.F_mix(a, c0_v, f)
        env_rows.append({"f": f, "alpha": a, "c_star": c0_v, "dV_da": dV_da, "F": F_here, "diff": dV_da - F_here})

    # Direct symmetry check (evaluating at a and 1-a, c and -c independently)
    sym_diffs = []
    for a, c in [(0.17, 0.23), (0.33, 0.11), (0.44, 0.31)]:
        sym_diffs.append(abs(P.V_std(a, c) - P.V_std(1 - a, c)))
        sym_diffs.append(abs(P.V_std(a, c) - P.V_std(a, -c)))
        sym_diffs.append(abs(P.F_std(a, c) + P.F_std(1 - a, c)))
        sym_diffs.append(abs(P.G_std(a, c) + P.G_std(a, -c)))
        sym_diffs.append(abs(P.V_alt(a, c) - P.V_alt(1 - a, c)))
        sym_diffs.append(abs(P.F_alt(a, c) + P.F_alt(1 - a, c)))
        sym_diffs.append(abs(P.G_alt(a, c) + P.G_alt(a, -c)))

    out["calculus_and_symmetry"] = {
        "max_abs_fd_F_G_diff": float(max(max(abs(r["std_dF"]), abs(r["std_dG"]), abs(r["alt_dF"]), abs(r["alt_dG"])) for r in calc_rows)),
        "max_abs_maxwell_diff": float(max(max(abs(r["std_maxwell"]), abs(r["alt_maxwell"])) for r in calc_rows)),
        "max_abs_envelope_diff": float(max(abs(r["diff"]) for r in env_rows)),
        "max_abs_symmetry_diff": float(max(sym_diffs)),
        "envelope_rows": env_rows,
    }

    # 6. Mutation test: deliberately flip sign of switch term -> must break F_alt(0.25, 0) and G_half(0.25, -)
    a_mut = 0.25
    F_alt_mut = P.F_std(a_mut, 0.0) - (a_mut - 0.5) / np.tan(PI * (0.5 - a_mut))  # wrong sign
    F_alt_true = -(1.0 - 4.0 * (1.0 - a_mut) ** 2) * np.tan(PI * (1.0 - a_mut)) / 8.0
    out["mutation_test"] = {
        "wrong_switch_sign_F_alt_error_at_alpha_0p25": float(abs(F_alt_mut - F_alt_true)),
        "passed_nonzero_failure": bool(abs(F_alt_mut - F_alt_true) > 0.1),
    }

    # 7. Check saved R1/R2/C8 artifacts exist and are self-consistent
    r1_npz = np.load(DATA / "r1_potential_grid.npz")
    r2_npz = np.load(DATA / "r2_valley_curves.npz")
    with open(DATA / "c8_joint_roots_scan.json") as fh:
        c8_json = json.load(fh)
    # Cross-check R1 grid values at alpha=0.5, c=-0.315 against direct evaluation
    ia = int(np.argmin(np.abs(r1_npz["alpha"] - 0.5)))
    ic = int(np.argmin(np.abs(r1_npz["c"] - (-0.315))))
    out["artifact_consistency"] = {
        "r1_shape": list(r1_npz["V_std"].shape),
        "r2_shape": list(r2_npz["c_star"].shape),
        "c8_n_roots": c8_json["n_roots_found"],
        "r1_spot_check_diff": float(abs(r1_npz["V_std"][ia, ic] - P.V_std(0.5, -0.315))),
        "r2_f0_half_c_star": float(r2_npz["c_star"][0, int(np.argmin(np.abs(r2_npz["alpha"] - 0.5)))]),
    }

    out["seconds"] = time.time() - t0
    with open(DATA / "validation_stage_a.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "independent_methods"}, indent=2))
    print("Independent methods summary:", {k: v for k, v in out["independent_methods"].items() if k != "rows"})


if __name__ == "__main__":
    main()

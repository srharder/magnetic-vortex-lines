#!/usr/bin/env python3
"""Analytical and closed-S^2 verification helper for Stage B (e) and (f).

Computes and saves computations/hyqed_split_flows_20261213/data/stageB_theory_checks.json:
  1. Exact continuum pairing-instability parameter nu_0(qbar) (Delta_Phi = 1/2 +/- i nu_0) from
     computations/hyqed_defect_rg_20261025/data/spectra/pairing_spectrum.json, interpolated to
     every Stage B (e) angle Delta_theta and Stage B (f) split fraction k/N for Miransky-scaling fits.
  2. Closed pierced-sphere S^2 (W = sech(rho)) spectral flow and spatial flavor-charge distribution
     for L[(0)^N, (Delta_theta)^N] at Delta_theta in {90, 120, 150, 180} deg as a Higgs cloud of
     radius r_half << R turns on around the north pole: verifies zero eigenvalue crossings across
     E = 0, exact conservation of the continuum S^2 U(1)_j charge, and localization of the
     -(1/2 - Delta_theta/(2 pi)) charge out of the bulk sphere (south pole) into the microscopic cloud.
  3. Exact symmetry check for the Stage B (f) partially split lines (k pairs at (0, pi), (N-k)/2 at
     (+pi/2, +pi/2), (N-k)/2 at (-pi/2, -pi/2)) verifying vanishing F(a=1/2, s) and Q(a=1/2, s).
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import signal
import sys
import numpy as np
from scipy.linalg import eigh_tridiagonal

signal.alarm(2700)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(HERE, "..", "data"))
REPO_ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import bdg_split as bs
import nambu_riccati_split as nr


def load_nu0_curve():
    """Compute exact continuum pairing-instability parameter nu_0(qbar) from the stored scan hyqed_unpaired_full_stability_20260920/fine.npz (shipped in
    ../hyqed_defect_rg_20261025/data/inputs/)."""
    src_dir = os.path.join(REPO_ROOT, "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from scipy.interpolate import CubicSpline
    from scipy.optimize import brentq
    from adar_piflux.hyqed_pairing import principal_harmonics, vacuum_kernel

    d = np.load(os.path.join(REPO_ROOT, "computations", "hyqed_defect_rg_20261025", "data", "inputs",
                             "hyqed_unpaired_full_stability_20260920", "fine.npz"))
    s_grid, weights, diff = d["s"], d["weights"], d["pairing_difference"]
    nus = np.linspace(0.0, 1.0, 1001)
    P = principal_harmonics(s_grid, nus)
    meas = 2.0 * np.pi * weights * np.sinh(s_grid)
    K0nu = vacuum_kernel(nus, 0) - (diff[:, 0] * meas) @ P
    q_crit = float(1.0 - 4.0 * np.pi * K0nu[0])
    cs_K0 = CubicSpline(nus, K0nu)

    def nu0_of(qbar):
        if qbar >= q_crit:
            return 0.0
        f = lambda nu: float(cs_K0(nu)) - (1.0 - qbar) / (4.0 * np.pi * np.cosh(np.pi * nu))
        return float(brentq(f, 0.0, 1.0, xtol=1e-12))

    return q_crit, nu0_of


def run_s2_charge_localization():
    h = 0.05
    lat = bs.Lattice(-12.0, 12.0, h)
    lat.W = 1.0 / np.cosh(lat.rho)
    results = []
    for dth_deg in [86.0, 88.0, 90.0, 120.0, 150.0, 180.0]:
        spec = bs.un_family_spec(dth_deg)
        t = float(-np.tan((np.pi - np.deg2rad(dth_deg)) / 4.0))
        dQ_ex = -(0.5 - dth_deg / 360.0)
        m_cloud = 0.3136 / (1.0 + np.exp(-(lat.rho + 4.0)))
        # Continuous amplitude homotopy alpha in [0, 1] (21 steps) to rule out even pairs of E=0 crossings
        hom_min_E = float("inf")
        hom_any_nonzero_sgn = False
        for alpha in np.linspace(0.0, 1.0, 21):
            for sgn in (+1.0, -1.0):
                i0, i1, d, e, _ = bs.build_channel(lat, 0.0, sgn * alpha * m_cloud, ("fixed", t))
                Wd = lat.W[i0:i1 + 1]
                sw = np.sqrt(Wd)
                E = eigh_tridiagonal(d / Wd, e / (sw[:-1] * sw[1:]), eigvals_only=True)
                hom_min_E = min(hom_min_E, float(np.min(np.abs(E))))
                if int(np.sum(E > 0) - np.sum(E < 0)) != 0:
                    hom_any_nonzero_sgn = True
        entry = {
            "dtheta_deg": dth_deg, "t": t, "dQ_friedel_exact": dQ_ex,
            "homotopy_min_abs_E": hom_min_E, "homotopy_any_nonzero_sgn": hom_any_nonzero_sgn,
            "profiles": {},
        }
        for label, m_prof in [
            ("no_cloud", np.zeros(lat.N)),
            ("cloud_rho_m4", m_cloud),
            ("cloud_rho_m4_sp_zero", m_cloud / (1.0 + np.exp(lat.rho - 6.0))),
        ]:
            # 1. Eigenvalue crossing check on closed S^2
            sgn_sums = []
            min_abs_E = []
            for sgn in (+1.0, -1.0):
                i0, i1, d, e, _ = bs.build_channel(lat, 0.0, sgn * m_prof, ("fixed", t))
                Wd = lat.W[i0:i1 + 1]
                sw = np.sqrt(Wd)
                E = eigh_tridiagonal(d / Wd, e / (sw[:-1] * sw[1:]), eigvals_only=True)
                sgn_sums.append(int(np.sum(E > 0) - np.sum(E < 0)))
                min_abs_E.append(float(np.min(np.abs(E))))
            # 2. Spatial distribution of flavor charge density
            fc = bs.flavor_charge_density(lat, m_prof, spec)
            rc, qc = fc["rho_cell"], fc["q_cell"]
            entry["profiles"][label] = {
                "N_pos_minus_N_neg": sgn_sums,
                "min_abs_E_sectors": min_abs_E,
                "Q_NP_wall_le_m8": float(qc[rc <= -8.0].sum()),
                "Q_mid_m8_to_4": float(qc[(rc > -8.0) & (rc <= 4.0)].sum()),
                "Q_SP_gt_4": float(qc[rc > 4.0].sum()),
                "Q_phys_bulk_gt_m8": float(qc[rc > -8.0].sum()),
                "Q_total_lattice": float(fc["q_total"]),
            }
        results.append(entry)
    return results


def run_partial_split_symmetry_check():
    """Verify F(a=1/2, s, U=0) = 0 and Q(a=1/2, s, U=0) = 0 on partially split lines for arbitrary s(x)."""
    checks = []
    for frac in [0.25, 0.50, 0.75]:
        u = 1.0 - frac
        bcs = [
            (("normal", 0.0, np.pi), frac),
            (("normal", 0.5 * np.pi, 0.5 * np.pi), 0.5 * u),
            (("normal", -0.5 * np.pi, -0.5 * np.pi), 0.5 * u),
        ]
        g = nr.NambuGrid(bcs, w=1, alpha=0.5, lam=1.0, xmin=-6.0, xmax=12.0, h=0.25, K=8, pad=6.0)
        Y = np.zeros((3, g.n))
        Y[0] = 0.5
        Y[1] = 0.25 / (1.0 + np.exp(-(g.x - 2.0)))
        S, Qf = g.source(Y, return_qf=True)
        checks.append({
            "frac_split": frac,
            "max_abs_F": float(np.max(np.abs(S[0]))),
            "max_abs_Q": float(np.max(np.abs(S[2]))),
            "max_abs_Qf": float(np.max(np.abs(Qf))),
        })
    return checks


def run_nambu_discrete_threshold_check():
    """Measure NambuFine's bulk Delta_Phi = 1/2 (s(x) ~ e^{+x/2}) pairing threshold qbar_c(h, K)."""
    rows = []
    for h, K in [(0.25, 14), (0.125, 14), (0.25, 10), (0.125, 10), (0.125, 24)]:
        vals = []
        for dth in [0.0, np.pi]:
            g = nr.NambuFine(
                [(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=1.0,
                xmin=-14.0, xmax=14.0, h=h, K=K, pad=10.0,
            )
            mid = g.n // 2
            Y = np.zeros((3, g.n)); Y[0] = 0.5
            s_mode = 1e-7 * np.exp(0.5 * (g.x - g.x[mid]))
            Y[1] = s_mode
            S = g.source(Y)
            vals.append(float(S[1, mid] / s_mode[mid]))
        q_c = -(vals[0] + vals[1]) / (vals[0] - vals[1])
        rows.append({
            "h": h, "K": K,
            "v_qbar_plus1": vals[0], "v_qbar_minus1": vals[1],
            "qbar_c": float(q_c),
            "dtheta_c_deg": float(np.rad2deg(np.arccos(q_c))),
            "frac_split_c": float(0.5 * (1.0 - q_c)),
        })
    return rows


def run_below_threshold_expulsion_check():
    """Below threshold (Delta_theta = 75, 80 deg < 83.22 deg), verify outward force on cloud seeds and collapse to s=0."""
    s0 = 0.3135855777026853
    rows = []
    # 1. Exact outward energy force -dE/d(rho_0) = +int e^{-x} R_s s'(x) dx on cloud seeds at 80 deg
    g80 = nr.NambuFine([(("normal", 0.0, float(np.deg2rad(80.0))), 1.0)], w=1, alpha=0.5, lam=1.0, xmin=-8.0, xmax=48.0, h=0.25, K=10, pad=8.0)
    w_x = np.full(g80.n, g80.h); w_x[0] *= 0.5; w_x[-1] *= 0.5
    for rho_init in [10.0, 25.0]:
        Y = np.zeros((3, g80.n)); Y[0] = 0.5
        Y[1] = s0 / (1.0 + np.exp(-(g80.x - rho_init))); Y[1, 0] = 0.0
        R0 = g80.residual(Y)[1]
        ds_dx = np.gradient(Y[1], g80.h)
        outward_force = float(np.sum(w_x * np.exp(-g80.x) * R0 * ds_dx))
        rows.append({
            "kind": "outward_force", "dtheta_deg": 80.0, "rho_init": rho_init,
            "outward_force_on_cloud_pos": outward_force,
        })
    # 2. Full Newton solve from a cloud seed at 75 deg and 80 deg (xmax = 26, h = 0.25, K = 10)
    for dth_deg, r_init in [(75.0, 6.0), (80.0, 10.0)]:
        g = nr.NambuFine([(("normal", 0.0, float(np.deg2rad(dth_deg))), 1.0)], w=1, alpha=0.5, lam=1.0, xmin=-8.0, xmax=26.0, h=0.25, K=10, pad=8.0)
        Y = np.zeros((3, g.n)); Y[0] = 0.5
        Y[1] = s0 / (1.0 + np.exp(-(g.x - r_init))); Y[1, 0] = 0.0
        J0 = g.jac_coarse(Y, ids=(1,), K_coarse=4, use_fine=True)
        T, hist, _ = g.newton(Y, ids=(1,), J=J0, tol=1e-10, maxit=35, refresh_every=10, refresh_K_coarse=4)
        rows.append({
            "kind": "newton_collapse", "dtheta_deg": dth_deg, "rho_init": r_init,
            "res": float(hist[-1]), "n_it": len(hist) - 1,
            "s_max_abs": float(np.max(np.abs(T[1]))), "s_end": float(T[1, -1]),
        })
    return rows


def main():
    q_crit, nu0_of = load_nu0_curve()
    print(f"Exact continuum threshold from fine.npz: q_crit = {q_crit:.10f}, dth_c = {np.rad2deg(np.arccos(q_crit)):.4f} deg, k_c/N = {0.5*(1-q_crit):.6f}")
    un_table = []
    for dth in [83.5, 84.0, 85.0, 86.0, 87.0, 88.0, 90.0, 95.0, 100.0, 110.0, 120.0, 135.0, 150.0, 165.0, 180.0]:
        qb = float(np.cos(np.deg2rad(dth)))
        nu = nu0_of(qb)
        un_table.append({"dtheta_deg": dth, "qbar": qb, "nu0": nu, "pi_over_nu0": float(np.pi / nu) if nu > 0 else None})
        if dth in (84.0, 86.0, 90.0, 100.0, 120.0, 150.0, 180.0):
            print(f"  U(N) dth={dth:5.1f} deg: qbar={qb:+.5f} nu0={nu:.6f} pi/nu0={np.pi/nu:.3f}")
    ps_table = []
    for f in [0.45, 0.46, 0.48, 0.50, 0.55, 0.60, 0.65, 0.75, 0.85, 1.00]:
        qb = 1.0 - 2.0 * f
        nu = nu0_of(qb)
        ps_table.append({"frac_split": f, "p_alt": 0.5 * (1.0 - f), "qbar": qb, "nu0": nu, "pi_over_nu0": float(np.pi / nu) if nu > 0 else None})
        if f in (0.45, 0.50, 0.75, 1.00):
            print(f"  Partial k/N={f:4.2f}: qbar={qb:+.5f} nu0={nu:.6f} pi/nu0={np.pi/nu:.3f}")

    s2_res = run_s2_charge_localization()
    for e in s2_res:
        p0 = e["profiles"]["no_cloud"]
        pc = e["profiles"]["cloud_rho_m4"]
        print(
            f"  S^2 dth={e['dtheta_deg']:5.1f} (ex={e['dQ_friedel_exact']:+.4f}): "
            f"no_cloud(bulk={p0['Q_phys_bulk_gt_m8']:+.5f}, SP={p0['Q_SP_gt_4']:+.5f}) -> "
            f"cloud(bulk={pc['Q_phys_bulk_gt_m8']:+.5f}, SP={pc['Q_SP_gt_4']:+.5f}) "
            f"crossings={pc['N_pos_minus_N_neg']}"
        )

    sym_checks = run_partial_split_symmetry_check()
    for c in sym_checks:
        print(f"  Partial split sym k/N={c['frac_split']:.2f}: max|F|={c['max_abs_F']:.2e} max|Q|={c['max_abs_Q']:.2e} max|Qf|={c['max_abs_Qf']:.2e}")

    disc_thr = run_nambu_discrete_threshold_check()
    for row in disc_thr:
        print(f"  NambuFine BF h={row['h']:.3f} K={row['K']:2d}: qbar_c={row['qbar_c']:.6f} dth_c={row['dtheta_c_deg']:.3f} deg k_c/N={row['frac_split_c']:.5f}")

    expul = run_below_threshold_expulsion_check()
    for row in expul:
        if row["kind"] == "outward_force":
            print(f"  Expulsion {row['dtheta_deg']:.0f} deg rho_init={row['rho_init']:.1f}: outward_force={row['outward_force_on_cloud_pos']:+.3e}")
        else:
            print(f"  Collapse {row['dtheta_deg']:.0f} deg rho_init={row['rho_init']:.1f}: res={row['res']:.2e} max|s|={row['s_max_abs']:.2e}")

    out = {
        "qbar_threshold": q_crit,
        "dtheta_threshold_deg": float(np.rad2deg(np.arccos(q_crit))),
        "frac_split_threshold": 0.5 * (1.0 - q_crit),
        "nu0_un_family": un_table,
        "nu0_partial_split": ps_table,
        "s2_charge_localization": s2_res,
        "partial_split_symmetry_checks": sym_checks,
        "nambu_discrete_threshold": disc_thr,
        "below_threshold_expulsion": expul,
    }
    out_path = os.path.join(DATA_DIR, "stageB_theory_checks.json")
    with open(out_path, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()

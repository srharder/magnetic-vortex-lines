#!/usr/bin/env python3
"""Stage B (e) frozen-holonomy production script: U(N) family L[(0)^N, (Delta_theta)^N] at a_phi = 1/2.

Tests eq:hyqed-phi-unstable (cos(Delta_theta) = 0.118055, Delta_theta_c = 83.22 deg) and the
reconciliation of the UV continuous flavor level kappa_j = -Delta_theta/(2 pi) != 1/2 with the
IR paired fixed point L_e/L_m (kappa_j = 1/2 mod 1, s_0 = 0.313586, p = 0).

Runs TWO completely independent solvers:
  1. NambuFine (Richardson-extrapolated matrix Riccati, nambu_riccati_split.py):
     - Dense scan Delta_theta in [70, 180] deg (wide boxes up to xmax=90 near threshold,
       box-size independence checks below threshold, h=0.25 & h=0.125 checks, Miransky scaling),
     - Zero-energy reflection matrix Z(x) -> |W_11(r)|, V_12(r), kappa_j(r),
     - Direct microscopic U(1)_j flavor charge density 2*Q_f(x): total charge stored in the
       Higgs cloud vs exact Friedel sum rule -(1/2 - Delta_theta/(2 pi)) and outer r^{-2 s_0} tail,
     - Relative winding c != 0 (w = 0, w = 2) stability & collapse checks at 120, 150, 180 deg.
  2. Staggered BdG lattice Galerkin-Newton solver (bdg_split.py):
     - Exact continuum threshold check (s=0 pairing Hessian for 80..90 deg on wide box),
     - Independent free_ir=True flows at h=0.10 (95..180 deg) and h=0.05 (120, 150 deg),
     - Exact + 4-component ODE + lattice singular-mode boundary flows R(r) and kappa_j(r),
     - Independent microscopic U(1)_j flavor charge density via bdg_split.flavor_charge_density().

Usage:
  python run_stageB_e_frozen_cluster.py --mode quick --workers 2
  python run_stageB_e_frozen_cluster.py --mode full --workers 16
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time
import numpy as np
from scipy.linalg import eigh

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import bdg_split as bs
import nambu_riccati_split as nr

S0_CONT = 0.3135855777026853


def _half_radius(x, s, s_ref):
    target = 0.5 * s_ref
    idx = np.where(s >= target)[0]
    if len(idx) == 0 or idx[0] == 0:
        return None
    i = int(idx[0])
    return float(x[i - 1] + (target - s[i - 1]) / (s[i] - s[i - 1]) * (x[i] - x[i - 1]))


def _kappa_from_Z(Z_arr):
    """Extract running kappa_j(r) = (1/(2 pi)) arg det tilde{W}_j(r) from 2x2 Z(r) at a=1/2.
    For normal pair (0, dth), Z_0 = diag(-1, e^{-i dth}) => det(-Z_0) = -e^{-i dth}?
    Wait: W_tilde(r) = diag(W11, W22) vs off-diagonal V; specifically the phase of ../../hyqed_island_cores_20261213 is:
      kappa_j(r) = -(1/pi) arctan(tan(dth/2) cosh(2 I(r))) = (1/(2 pi)) arg(W11 / W22^*).
    Verify from Z: Z_00 = -W11, Z_11 = W22^*, so -Z_00 / Z_11 = W11 / W22^*!
    Wait: at r -> 0, Z_00 = -e^{i th1}, Z_11 = e^{-i th2}, so (-Z_00) * Z_11 = e^{i(th1 - th2)}!
    Wait: let's check arg(W11 * W22^*) = arg(e^{i(th1-th2)} / denom^2)!
      At I=0: denom=1 => arg = th1 - th2 = -dth => / (2 pi) = -dth / (2 pi)!
      Check exact: denom = 1 + (1 - e^{-i dth}) sinh^2 I = e^{-i dth/2} (cos(dth/2) + i sin(dth/2) cosh(2 I)).
      So W11 * W22^* = e^{-i dth} / (e^{-i dth} (cos(dth/2) + i sin(dth/2) cosh(2 I))^2)
                     = 1 / (cos(dth/2) + i sin(dth/2) cosh(2 I))^2
                     => (1/(2 pi)) arg(W11 * W22^*) = -(1/pi) arctan(tan(dth/2) cosh(2 I))!!
    EXACT! And since Z_00 = -W11 and Z_11 = W22^* (because Z_0 = diag(-e^{i th1}, e^{-i th2})),
    we have (-Z_00) * Z_11 = W11 * W22^* directly!
    """
    prod = (-Z_arr[:, 0, 0]) * Z_arr[:, 1, 1]
    # Unwrap phase starting in (-pi, 0] for dth in (0, pi]
    ang = np.unwrap(np.angle(prod))
    if ang[0] > 1e-6:
        ang -= 2.0 * np.pi
    return ang / (2.0 * np.pi)


def _nambu_pairing_hessian_eigs(g, Y, n_eigs=4):
    J = g.jac(Y, ids=(1,), eps=1e-6)
    w = np.exp(-g.x[1:-1])
    H = w[:, None] * J[1:-1, 1:-1]
    Hs = 0.5 * (H + H.T)
    M = np.diag(w)
    ev = eigh(Hs, M, eigvals_only=True)
    return {
        "lowest_eigs": [float(v) for v in ev[:n_eigs]],
        "n_neg": int(np.sum(ev < -1e-12)),
    }


def run_nambu_un_case(job):
    """Worker: run one NambuFine U(N) family (0, dtheta) case at frozen holonomy 1/2."""
    t0 = time.time()
    label = job["label"]
    dth_deg = float(job["dtheta_deg"])
    dth = float(np.deg2rad(dth_deg))
    w = int(job.get("w", 1))
    quart = float(job.get("quart", 0.0))
    xmin = float(job.get("xmin", -8.0))
    xmax = float(job.get("xmax", 30.0))
    h = float(job.get("h", 0.25))
    K = int(job.get("K", 14))
    rho_init = float(job.get("rho_init", 5.0))
    s_init_amp = float(job.get("s_init_amp", S0_CONT))
    do_hess_zero = bool(job.get("do_hess_zero", False))
    do_hess_sol = bool(job.get("do_hess_sol", False))
    do_qf = bool(job.get("do_qf", True))

    g = nr.NambuFine(
        [(("normal", 0.0, dth), 1.0)], w=w, alpha=0.5, lam=1.0,
        quart=quart, M=0.0, xmin=xmin, xmax=xmax, h=h, K=K, pad=8.0,
    )
    Y = np.zeros((3, g.n))
    Y[0] = 0.5
    if s_init_amp > 0.0:
        Y[1] = s_init_amp / (1.0 + np.exp(-(g.x - rho_init)))
        Y[1, 0] = 0.0

    kc = max(4, abs(w) // 2 + 3)
    J0 = g.jac_coarse(Y, ids=(1,), K_coarse=kc)
    T, hist, _ = g.newton(Y, ids=(1,), J=J0, tol=1e-10, maxit=65, refresh_every=10, refresh_K_coarse=kc)
    s = T[1]
    rh = _half_radius(g.x, s, S0_CONT) if w == 1 else None

    out = {
        "label": label,
        "dtheta_deg": dth_deg,
        "cos_dtheta": float(np.cos(dth)),
        "w": w,
        "c_rel": w - 1,
        "quart": quart,
        "xmin": xmin,
        "xmax": xmax,
        "h": h,
        "K": K,
        "res": float(hist[-1]),
        "n_it": len(hist) - 1,
        "s_max": float(np.max(s)),
        "s_min": float(np.min(s)),
        "s_end": float(s[-1]),
        "s_end_minus_s0": float(s[-1] - S0_CONT),
        "rho_half": rh,
        "y2r_half": float(np.exp(rh)) if rh is not None else None,
        "kappa_uv_exact": -dth_deg / 360.0,
        "dQ_friedel_exact": -(0.5 - dth_deg / 360.0),
    }

    stride = max(1, int(round(0.5 / h)))
    out["rho_sample"] = [round(float(v), 4) for v in g.x[::stride]]
    out["s_sample"] = [round(float(v), 8) for v in s[::stride]]

    # Reflection matrix Z(x) and microscopic U(1)_j flavor charge Qf(x)
    if w == 1 and rh is not None and s[-1] > 0.5 * S0_CONT:
        Z = g.zero_energy_Z(T, kbar=0.0)
        I_cum = np.zeros(g.n)
        I_cum[1:] = np.cumsum(0.5 * (s[:-1] + s[1:]) * h)
        ex = bs.reflection_matrix_exact(0.0, dth, I_cum)
        kap_Z = _kappa_from_Z(Z)
        kap_ex = -(1.0 / np.pi) * np.arctan(np.tan(0.5 * dth) * np.cosh(2.0 * I_cum)) if dth_deg < 179.999 else np.full(g.n, -0.5)
        out["bc_flow"] = {
            "W11_end": float(abs(Z[-1, 0, 0])),
            "V12_end": [float(Z[-1, 0, 1].real), float(Z[-1, 0, 1].imag)],
            "max_err_W_vs_exact": float(np.max(np.abs(np.abs(Z[:, 0, 0]) - ex["norm_W"]))),
            "max_err_V_vs_exact": float(np.max(np.abs(np.abs(Z[:, 0, 1]) - ex["norm_V"]))),
            "kappa_Z_start": float(kap_Z[0]),
            "kappa_Z_end": float(kap_Z[-1]),
            "kappa_max_err_vs_exact": float(np.max(np.abs(kap_Z - kap_ex))),
        }
        # Fit decay rate of |W_11(r)| on [rh + 4, rh + 12]
        mW = (g.x >= rh + 4.0) & (g.x <= min(xmax - 2.0, rh + 12.0)) & (np.abs(Z[:, 0, 0]) > 1e-13)
        if np.sum(mW) >= 5:
            out["bc_flow"]["W_decay_exp"] = float(-np.polyfit(g.x[mW], np.log(np.abs(Z[mW, 0, 0])), 1)[0])

        if do_qf:
            _, Qf = g.source(T, return_qf=True)
            # Per pair: Q_pair(x) = 2 * Qf(x) (since Qf is per Dirac flavor, 2 flavors per pair)
            Q_pair = 2.0 * Qf
            # Trapezoidal integral over the radial box
            Q_cum = np.zeros(g.n)
            Q_cum[1:] = np.cumsum(0.5 * (Q_pair[:-1] + Q_pair[1:]) * h)
            # Also fit outer power-law tail of |Q_pair(x)| for x in [rh + 4, rh + 12] vs 2 s_0 = 0.627171
            mQ = (g.x >= rh + 4.0) & (g.x <= min(xmax - 3.0, rh + 12.0)) & (np.abs(Q_pair) > 1e-10)
            q_tail_exp = None
            if np.sum(mQ) >= 5 and np.all(np.sign(Q_pair[mQ]) == np.sign(Q_pair[mQ][0])):
                q_tail_exp = float(-np.polyfit(g.x[mQ], np.log(np.abs(Q_pair[mQ])), 1)[0])
            # Estimate analytic missing IR tail beyond xmax using Q_pair(xmax) / (2 s_0)
            tail_est = float(Q_pair[-1] / (2.0 * S0_CONT))
            # Check exact derivative of kappa_ex(x): d kappa_ex / dx = - (2 s / pi) * sin(dth) sinh(2 I) / ...
            # Wait: Friedel sum rule predicts integral of Q_pair(x) dx = kappa_IR - kappa_UV = -(1/2 - dth/(2 pi))
            q_peak_idx = int(np.argmax(np.abs(Q_pair)))
            out["flavor_charge"] = {
                "Q_pair_total_box": float(Q_cum[-1]),
                "Q_pair_plus_tail_est": float(Q_cum[-1] + tail_est),
                "dQ_friedel_exact": float(-(0.5 - dth_deg / 360.0)),
                "rel_err_box": float(abs(Q_cum[-1] - (-(0.5 - dth_deg / 360.0))) / max(abs(0.5 - dth_deg / 360.0), 1e-12)) if dth_deg < 179.999 else float(abs(Q_cum[-1])),
                "rel_err_with_tail": float(abs((Q_cum[-1] + tail_est) - (-(0.5 - dth_deg / 360.0))) / max(abs(0.5 - dth_deg / 360.0), 1e-12)) if dth_deg < 179.999 else float(abs(Q_cum[-1] + tail_est)),
                "Q_pair_peak_rho": float(g.x[q_peak_idx]),
                "Q_pair_peak_val": float(Q_pair[q_peak_idx]),
                "Q_tail_exp": q_tail_exp,
                "Q_pair_sample": [round(float(v), 8) for v in Q_pair[::stride]],
                "Q_cum_sample": [round(float(v), 8) for v in Q_cum[::stride]],
            }

    if do_hess_zero:
        Y0 = np.zeros((3, g.n)); Y0[0] = 0.5
        out["hess_s0"] = _nambu_pairing_hessian_eigs(g, Y0)
    if do_hess_sol:
        out["hess_sol"] = _nambu_pairing_hessian_eigs(g, T)

    out["wall_s"] = round(time.time() - t0, 2)
    return out


def run_bdg_un_case(job):
    """Worker: independent staggered BdG check for U(N) family (0, dtheta) at frozen holonomy 1/2."""
    t0 = time.time()
    label = job["label"]
    dth_deg = float(job["dtheta_deg"])
    dth = float(np.deg2rad(dth_deg))
    h = float(job["h"])
    rho_a = float(job.get("rho_a", -8.0))
    rho_b = float(job.get("rho_b", 20.0))
    pad_ir = float(job.get("pad_ir", 5.0))
    H = float(job.get("H", 0.25))
    free_ir = bool(job.get("free_ir", True))
    rho_on = float(job.get("rho_on", 5.0))
    do_solve = bool(job.get("do_solve", True))
    do_charge = bool(job.get("do_charge", True))

    C, s_lat = bs.conformal_lattice_data(h, p=0.0)
    pad_uv = float(job.get("pad_uv", 5.0))
    lat = bs.Lattice(rho_a - pad_uv, rho_b + pad_ir, h)
    fg = bs.FieldGrid(lat, rho_a, rho_b, H, free_ir=free_ir, basis="phi")
    spec = bs.un_family_spec(dth_deg)
    bg = np.zeros(lat.N) if free_ir else fg.pinned_ir_background(lat, s_lat)
    prob = bs.Problem(lat, spec, C, M=0.0, y2=1.0, lam4=0.0, field=fg, background=bg)

    prob0 = bs.Problem(lat, spec, C, M=0.0, y2=1.0, lam4=0.0, field=fg, background=np.zeros(lat.N))
    ev0, _, _, _ = prob0.hessian_spectrum(np.zeros(fg.n), eps=1e-4, n_workers=1)

    out = {
        "label": label,
        "dtheta_deg": dth_deg,
        "cos_dtheta": float(np.cos(dth)),
        "h": h,
        "rho_a": rho_a,
        "rho_b": rho_b,
        "H": H,
        "C": float(C),
        "s_lat": float(s_lat),
        "hess_s0_lowest": [float(v) for v in ev0[:4]],
        "hess_s0_n_neg": int(np.sum(ev0 < -1e-12)),
    }

    if do_solve:
        x = lat.rho
        lg = lambda z: 1.0 / (1.0 + np.exp(-(z - rho_on)))
        S = np.clip((lg(x) - lg(rho_a)) / (lg(rho_b) - lg(rho_a)), 0.0, 1.0)
        S[x <= rho_a] = 0.0
        S[x >= rho_b] = 1.0
        c0 = np.linalg.lstsq(fg.B, s_lat * S - bg, rcond=None)[0]
        if free_ir:
            c0 = prob.gradient_flow_warmup(c0, steps=25, dt=0.6, nonnegative=True, verbose=False)
        sol = prob.newton(c0, tol=1e-9, maxit=40, verbose=False, refresh_every=12, n_workers=1)
        m = sol["m"]
        Rloc = prob.local_residual(m, sol["gt"])
        ev_sol, _, _, _ = prob.hessian_spectrum(sol["c"], eps=1e-5, n_workers=1)
        rh = _half_radius(lat.rho, m, s_lat)
        res_max = float(np.abs(sol["r"]).max())
        out.update({
            "converged": bool(res_max < 1e-7),
            "res": res_max,
            "Rloc_max": float(np.max(np.abs(Rloc[(lat.rho > rho_a + 1.0) & (lat.rho < rho_b - 1.0)]))),
            "s_max": float(np.max(m)),
            "s_end": float(m[lat.rho >= rho_b - 1e-6].mean()),
            "s_end_minus_slat": float(m[lat.rho >= rho_b - 1e-6].mean() - s_lat),
            "rho_half": rh,
            "y2r_half": float(np.exp(rh)) if rh is not None else None,
            "hess_sol_lowest": [float(v) for v in ev_sol[:4]],
            "hess_sol_n_neg": int(np.sum(ev_sol < -1e-12)),
        })
        stride = max(1, int(round(0.5 / lat.delta)))
        out["rho_sample"] = [round(float(v), 4) for v in lat.rho[::stride]]
        out["s_sample"] = [round(float(v), 8) for v in m[::stride]]

        if rh is not None and out["s_end"] > 0.5 * s_lat:
            # Exact vs ODE singular-mode reflection flow
            I_grid = np.zeros(lat.N)
            I_grid[1:] = np.cumsum(0.5 * (m[:-1] + m[1:]) * lat.delta)
            ex = bs.reflection_matrix_exact(0.0, dth, I_grid)
            ode = bs.integrate_nambu_ode_pair(0.0, dth, lat.rho, m, E=0.0)
            out["bc_ode_check"] = {
                "W11_end": float(abs(ode["W11"][-1])),
                "V12_end": [float(ode["V12"][-1].real), float(ode["V12"][-1].imag)],
                "ode_vs_exact_max_err_W": float(np.max(np.abs(ode["W11"] - ex["W11"]))),
                "ode_vs_exact_max_err_V": float(np.max(np.abs(ode["V12"] - ex["V12"]))),
            }
            if do_charge:
                fc = bs.flavor_charge_density(lat, m, spec)
                rc = fc["rho_cell"]
                qp = fc["q_per_drho"]
                m_wall = rc <= rho_a
                m_cloud = (rc > rho_a) & (rc <= rho_b)
                q_wall = float(fc["q_cell"][m_wall].sum())
                q_cloud = float(fc["q_cell"][m_cloud].sum())
                q_at_b = float(qp[m_cloud][-1])
                tail_est = q_at_b / (2.0 * s_lat)
                mQ = (rc >= rh + 4.0) & (rc <= min(rho_b - 2.0, rh + 11.0)) & (np.abs(qp) > 1e-8)
                q_tail_exp = None
                if np.sum(mQ) >= 5 and np.all(np.sign(qp[mQ]) == np.sign(qp[mQ][0])):
                    q_tail_exp = float(-np.polyfit(rc[mQ], np.log(np.abs(qp[mQ])), 1)[0])
                dQ_ex = -(0.5 - dth_deg / 360.0)
                c_stride = max(1, int(round(0.5 / h)))
                out["flavor_charge"] = {
                    "Q_wall": q_wall,
                    "Q_cloud_to_rhob": q_cloud,
                    "Q_cloud_plus_tail": float(q_cloud + tail_est),
                    "Q_net_enclosed_rhob": float(q_wall + q_cloud),
                    "Q_net_enclosed_inf_est": float(q_wall + q_cloud + tail_est),
                    "Q_total_all": float(fc["q_total"]),
                    "dQ_friedel_exact": float(dQ_ex),
                    "rel_err_cloud_vs_exact": float(abs((q_cloud + tail_est) - dQ_ex) / max(abs(dQ_ex), 1e-12)) if dth_deg < 179.999 else float(abs(q_cloud)),
                    "Q_tail_exp": q_tail_exp,
                    "rho_cell_sample": [round(float(v), 4) for v in rc[::c_stride]],
                    "q_per_drho_sample": [round(float(v), 8) for v in qp[::c_stride]],
                    "q_cum_sample": [round(float(v), 8) for v in fc["q_cum"][::c_stride]],
                }

    out["wall_s"] = round(time.time() - t0, 2)
    return out


def build_jobs(mode):
    nambu_jobs = []
    bdg_jobs = []

    if mode == "quick":
        nambu_jobs = [
            {"label": "nf_dth120_h25", "dtheta_deg": 120.0, "xmax": 26.0, "h": 0.25, "K": 10, "rho_init": 6.5, "do_qf": True},
            {"label": "nf_dth080_h25", "dtheta_deg": 80.0, "xmax": 40.0, "h": 0.25, "K": 10, "rho_init": 15.0, "do_hess_zero": True},
            {"label": "nf_dth120_w0", "dtheta_deg": 120.0, "w": 0, "xmax": 22.0, "h": 0.25, "K": 10, "rho_init": 6.0, "do_hess_zero": True, "do_qf": False},
        ]
        bdg_jobs = [
            {"label": "bdg_dth120_h10", "dtheta_deg": 120.0, "h": 0.10, "rho_b": 20.0, "rho_on": 6.5, "do_charge": True},
            {"label": "bdg_dth082_s0", "dtheta_deg": 82.0, "h": 0.10, "rho_b": 26.0, "do_solve": False},
        ]
        return nambu_jobs, bdg_jobs

    # --- FULL PRODUCTION MODE ---
    # 1. NambuFine below-threshold checks (box-size invariance + s=0 Hessian + clean small-seed collapse)
    for dth in [70.0, 75.0, 80.0, 82.0]:
        for xm in [40.0, 70.0]:
            nambu_jobs.append({
                "label": f"nf_below_d{int(dth):03d}_xm{int(xm)}", "dtheta_deg": dth,
                "xmax": xm, "h": 0.25, "K": 14, "rho_init": 0.4 * xm, "s_init_amp": 0.05,
                "do_hess_zero": (xm == 40.0), "do_qf": False,
            })
    # Also fine h=0.125 check near threshold (80, 82, 83, 83.5, 84)
    for dth, xm, ri, amp in [(80.0, 50.0, 20.0, 0.05), (82.0, 60.0, 30.0, 0.05), (83.0, 70.0, 40.0, 0.05), (83.5, 80.0, 50.0, S0_CONT), (84.0, 80.0, 48.0, S0_CONT)]:
        nambu_jobs.append({
            "label": f"nf_thr_d{int(round(dth*10)):04d}_h125", "dtheta_deg": dth,
            "xmax": xm, "h": 0.125, "K": 14, "rho_init": ri, "s_init_amp": amp, "do_qf": (dth >= 84.0),
        })

    # 2. NambuFine above-threshold dense scan (84..180 deg) with full Qf + Z(x)
    above_specs = [
        (84.0, 90.0, 54.0),
        (85.0, 72.0, 40.0),
        (86.0, 62.0, 33.0),
        (87.0, 54.0, 28.0),
        (88.0, 50.0, 24.0),
        (90.0, 44.0, 18.0),
        (95.0, 38.0, 13.0),
        (100.0, 34.0, 10.5),
        (110.0, 32.0, 7.8),
        (120.0, 30.0, 6.2),
        (135.0, 28.0, 4.8),
        (150.0, 28.0, 4.0),
        (165.0, 28.0, 3.65),
        (180.0, 28.0, 3.55),
    ]
    for dth, xm, ri in above_specs:
        nambu_jobs.append({
            "label": f"nf_d{int(dth):03d}_h25", "dtheta_deg": dth,
            "xmax": xm, "h": 0.25, "K": 14, "rho_init": ri,
            "do_hess_zero": (dth in (90.0, 120.0, 150.0)),
            "do_hess_sol": (dth in (90.0, 120.0, 150.0)),
            "do_qf": True,
        })
    # Fine h=0.125 cross-checks at key angles
    for dth, xm, ri in [(90.0, 42.0, 18.0), (100.0, 34.0, 10.5), (120.0, 30.0, 6.2), (150.0, 28.0, 4.0), (180.0, 28.0, 3.55)]:
        nambu_jobs.append({
            "label": f"nf_d{int(dth):03d}_h125", "dtheta_deg": dth,
            "xmax": xm, "h": 0.125, "K": 14, "rho_init": ri, "do_qf": True,
        })
    # Quartic dependence check at 120 deg
    for q in [1.0, 10.0]:
        nambu_jobs.append({
            "label": f"nf_d120_q{int(q)}_h25", "dtheta_deg": 120.0, "quart": q,
            "xmax": 30.0, "h": 0.25, "K": 14, "rho_init": 6.5, "do_qf": True,
        })
    # c != 0 (w = 0, w = 2) checks at 120, 150, 180 deg
    for dth in [120.0, 150.0, 180.0]:
        for w in [0, 2]:
            nambu_jobs.append({
                "label": f"nf_d{int(dth):03d}_w{w}_h25", "dtheta_deg": dth, "w": w,
                "xmax": 24.0, "h": 0.25, "K": 12, "rho_init": 5.0,
                "do_hess_zero": True, "do_qf": False,
            })

    # 3. Independent staggered BdG threshold + flow + microscopic charge checks
    for dth in [80.0, 82.0, 83.0, 83.5, 84.0, 85.0, 86.0, 90.0]:
        bdg_jobs.append({
            "label": f"bdg_thr_d{int(round(dth*10)):04d}_h10", "dtheta_deg": dth,
            "h": 0.10, "rho_b": 34.0, "do_solve": False, "do_charge": False,
        })
    for dth, rb, ri in [(95.0, 30.0, 13.0), (100.0, 26.0, 10.5), (110.0, 24.0, 7.8),
                        (120.0, 22.0, 6.2), (135.0, 20.0, 4.8), (150.0, 20.0, 4.0),
                        (165.0, 20.0, 3.65), (180.0, 20.0, 3.55)]:
        bdg_jobs.append({
            "label": f"bdg_d{int(dth):03d}_h10", "dtheta_deg": dth,
            "h": 0.10, "rho_b": rb, "rho_on": ri, "do_solve": True, "do_charge": True,
        })
    # h = 0.05 refinement at 120 and 150 deg
    for dth, rb, ri in [(120.0, 20.0, 6.2), (150.0, 20.0, 4.0)]:
        bdg_jobs.append({
            "label": f"bdg_d{int(dth):03d}_h05", "dtheta_deg": dth,
            "h": 0.05, "rho_b": rb, "rho_on": ri, "do_solve": True, "do_charge": True,
        })

    return nambu_jobs, bdg_jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--outdir", type=str, default=HERE)
    args = ap.parse_args()

    t_start = time.time()
    os.makedirs(args.outdir, exist_ok=True)
    nambu_jobs, bdg_jobs = build_jobs(args.mode)
    print(f"Stage B (e) frozen [{args.mode}]: {len(nambu_jobs)} NambuFine + {len(bdg_jobs)} BdG jobs on {args.workers} workers", flush=True)

    # Warm up Numba cache once in main process
    _gw = nr.NambuFine([(("normal", 0.0, np.pi), 1.0)], w=1, alpha=0.5, lam=1.0, xmin=-4.0, xmax=4.0, h=0.5, K=4, pad=4.0)
    _gw.source(np.zeros((3, _gw.n)), return_qf=True)

    nambu_results = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(run_nambu_un_case, nambu_jobs):
                nambu_results.append(r)
                q_str = ""
                if "flavor_charge" in r:
                    fc = r["flavor_charge"]
                    q_str = f" Q={fc['Q_pair_total_box']:+.5f}(ex={fc['dQ_friedel_exact']:+.5f})"
                print(
                    f"  [NF] {r['label']:24s} ({r['wall_s']:5.1f}s): res={r['res']:.1e} "
                    f"s_end={r['s_end']:.5f} rho_h={r['rho_half']}{q_str}",
                    flush=True,
                )
    else:
        for j in nambu_jobs:
            r = run_nambu_un_case(j)
            nambu_results.append(r)
            print(f"  [NF] {r['label']:24s} ({r['wall_s']:5.1f}s): res={r['res']:.1e} s_end={r['s_end']:.5f} rho_h={r['rho_half']}", flush=True)

    with open(os.path.join(args.outdir, "stageB_e_frozen_nambu.json"), "w") as fp:
        json.dump({"mode": args.mode, "nambu": nambu_results}, fp, indent=2)

    bdg_results = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(run_bdg_un_case, bdg_jobs):
                bdg_results.append(r)
                q_str = ""
                if "flavor_charge" in r:
                    fc = r["flavor_charge"]
                    q_str = f" Q_cl={fc['Q_cloud_plus_tail']:+.5f}(ex={fc['dQ_friedel_exact']:+.5f},net={fc['Q_net_enclosed_inf_est']:+.1e})"
                print(
                    f"  [BDG] {r['label']:22s} ({r['wall_s']:5.1f}s): s0_ev0={r['hess_s0_lowest'][0]:+.3e} "
                    f"rho_h={r.get('rho_half', None)}{q_str}",
                    flush=True,
                )
    else:
        for j in bdg_jobs:
            r = run_bdg_un_case(j)
            bdg_results.append(r)
            print(f"  [BDG] {r['label']:22s} ({r['wall_s']:5.1f}s): s0_ev0={r['hess_s0_lowest'][0]:+.3e}", flush=True)

    all_out = {
        "mode": args.mode,
        "total_wall_s": round(time.time() - t_start, 2),
        "nambu": nambu_results,
        "bdg": bdg_results,
    }
    with open(os.path.join(args.outdir, "stageB_e_frozen_all.json"), "w") as fp:
        json.dump(all_out, fp, indent=2)
    print(f"Stage B (e) frozen DONE in {all_out['total_wall_s']:.1f}s -> stageB_e_frozen_all.json", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Stage B (f) production script: partially split current-free lines at frozen holonomy 1/2.

Computes flows, endpoint plateaus s(p), singular-mode reflection matrices R(r), pairing Hessians,
and full static gauge Hessians (a_phi, r a_tau) for the current-free partially split lines:
  - k/N of the N Yukawa pairs at (0, pi),
  - (1 - k/N)/2 pairs at (+pi/2, +pi/2), and (1 - k/N)/2 pairs at (-pi/2, -pi/2),
corresponding to alternate component fraction p = (1 - k/N)/2 in the paired-line classification
(section 7.1 of the paper).

Runs TWO completely independent solvers:
  1. NambuFine (Richardson-extrapolated matrix Riccati, nambu_riccati_split.py): wide boxes
     up to xmax=85 covering k/N in {1/4, 1/2, 3/4} plus a dense threshold scan across
     k_c/N = (1 - 0.118055)/2 = 0.440973, quartic lambda_4/y^2 in {0, 1, 10}, h-refinement
     (h=0.25 and h=0.125), free-IR and pinned-IR tests at k/N=1/4, and singular-mode Z(x).
  2. Staggered BdG lattice Galerkin-Newton solver (bdg_split.py): independent flows at h=0.10
     and h=0.05/0.07, pairing Hessians (at s=0 and on cloud), FULL static gauge Hessians
     (holonomy + electric channels, lambda/y^2 in {0.01, 0.1, 1, 10, 100, inf}), and exact +
     ODE + lattice singular-mode reflection flows for both split and unsplit pairs.

Usage:
  python run_stageB_f_cluster.py --mode quick --workers 2
  python run_stageB_f_cluster.py --mode full --workers 16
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


def _pair_bcs_partial(frac_split):
    f = float(frac_split)
    bcs = []
    if f > 0.0:
        bcs.append((("normal", 0.0, np.pi), f))
    if f < 1.0:
        u = 1.0 - f
        bcs.append((("normal", 0.5 * np.pi, 0.5 * np.pi), 0.5 * u))
        bcs.append((("normal", -0.5 * np.pi, -0.5 * np.pi), 0.5 * u))
    return bcs


def _half_radius(x, s, s_ref):
    target = 0.5 * s_ref
    idx = np.where(s >= target)[0]
    if len(idx) == 0 or idx[0] == 0:
        return None
    i = int(idx[0])
    return float(x[i - 1] + (target - s[i - 1]) / (s[i] - s[i - 1]) * (x[i] - x[i - 1]))


def _nambu_pairing_hessian_eigs(g, Y, n_eigs=4):
    """Symmetric pairing Hessian eigenvalues of NambuFine at profile Y with respect to inner sites."""
    J = g.jac(Y, ids=(1,), eps=1e-6)
    # Remove boundary rows/cols (site 0 Dirichlet, site -1 Neumann)
    # Weight by e^{-x} for the AdS_2 inner product (residual R[1] = r * dGamma/ds -> e^{-x} R[1] = dGamma/ds)
    w = np.exp(-g.x[1:-1])
    H = (w[:, None] * J[1:-1, 1:-1])
    Hs = 0.5 * (H + H.T)
    asym = float(np.max(np.abs(H - H.T)) / max(np.max(np.abs(Hs)), 1e-30))
    M = np.diag(w)
    ev = eigh(Hs, M, eigvals_only=True)
    return {
        "lowest_eigs": [float(v) for v in ev[:n_eigs]],
        "n_neg": int(np.sum(ev < -1e-12)),
        "rel_asym": asym,
    }


def run_nambu_partial_case(job):
    """Worker: run one NambuFine partially-split flow."""
    t0 = time.time()
    label = job["label"]
    frac = float(job["frac_split"])
    p_alt = 0.5 * (1.0 - frac)
    s_cont = float(bs.continuum_conformal_root(p_alt)) if p_alt < 0.5 else 0.0
    quart = float(job.get("quart", 0.0))
    xmin = float(job.get("xmin", -8.0))
    xmax = float(job.get("xmax", 30.0))
    h = float(job.get("h", 0.25))
    K = int(job.get("K", 14))
    rho_init = float(job.get("rho_init", 6.0))
    s_init_amp = float(job.get("s_init_amp", s_cont))
    s_right_pin = job.get("s_right_pin", None)
    do_hess_zero = bool(job.get("do_hess_zero", False))
    do_hess_sol = bool(job.get("do_hess_sol", False))
    do_Z = bool(job.get("do_Z", False))

    g = nr.NambuFine(
        _pair_bcs_partial(frac), w=1, alpha=0.5, lam=1.0,
        quart=quart, M=0.0, xmin=xmin, xmax=xmax, h=h, K=K, pad=8.0,
    )
    Y = np.zeros((3, g.n))
    Y[0] = 0.5
    if s_init_amp > 0.0:
        Y[1] = s_init_amp / (1.0 + np.exp(-(g.x - rho_init)))
        Y[1, 0] = 0.0
        if s_right_pin is not None:
            Y[1, -1] = float(s_right_pin)

    J0 = g.jac_coarse(Y, ids=(1,), K_coarse=4, s_right_pin=s_right_pin)
    T, hist, _ = g.newton(Y, ids=(1,), J=J0, tol=1e-10, maxit=65, refresh_every=10, refresh_K_coarse=4, s_right_pin=s_right_pin)
    s = T[1]
    rh = _half_radius(g.x, s, s_cont) if s_cont > 0 else None

    # Fit IR tail exponent relative to s[-1] if cloud formed and plateau reached
    ir_fits = {}
    if rh is not None and s[-1] > 0.5 * s_cont and xmax - rh > 12.0:
        s_end = float(s[-1])
        dev = s_end - s
        for off_a, off_b in [(6.0, 10.0), (10.0, 14.0), (14.0, 18.0)]:
            a, b = rh + off_a, rh + off_b
            if b > xmax - 4.0:
                continue
            m = (g.x >= a) & (g.x <= b) & (np.abs(dev) > 1e-11)
            if np.sum(m) >= 5 and np.all(np.sign(dev[m]) == np.sign(dev[m][0])):
                sl = -float(np.polyfit(g.x[m], np.log(np.abs(dev[m])), 1)[0])
                ir_fits[f"[{a:.1f},{b:.1f}]"] = {
                    "exp": sl,
                    "sign": int(np.sign(dev[m][0])),
                    "dev_a": float(dev[m][0]),
                    "dev_b": float(dev[m][-1]),
                }

    out = {
        "label": label,
        "frac_split": frac,
        "p_alt": p_alt,
        "qbar": 1.0 - 2.0 * frac,
        "s_cont": s_cont,
        "quart": quart,
        "xmin": xmin,
        "xmax": xmax,
        "h": h,
        "K": K,
        "s_right_pin": s_right_pin,
        "res": float(hist[-1]),
        "n_it": len(hist) - 1,
        "s_max": float(np.max(s)),
        "s_min": float(np.min(s)),
        "s_end": float(s[-1]),
        "s_end_minus_cont": float(s[-1] - s_cont),
        "rho_half": rh,
        "y2r_half": float(np.exp(rh)) if rh is not None else None,
        "ir_fits": ir_fits,
        "wall_s": round(time.time() - t0, 2),
    }

    # Save thinned profile (every ~0.5 in x)
    stride = max(1, int(round(0.5 / h)))
    out["rho_sample"] = [round(float(v), 4) for v in g.x[::stride]]
    out["s_sample"] = [round(float(v), 8) for v in s[::stride]]

    if do_hess_zero:
        Y0 = np.zeros((3, g.n)); Y0[0] = 0.5
        out["hess_s0"] = _nambu_pairing_hessian_eigs(g, Y0)
    if do_hess_sol:
        out["hess_sol"] = _nambu_pairing_hessian_eigs(g, T)
    if do_Z:
        # Transport zero-energy Z(x) for split (0, pi) and unsplit (+pi/2, +pi/2), (-pi/2, -pi/2)
        z_split = g.zero_energy_Z(T, kbar=0.0, z0=nr.normal_pair_z0(0.0, np.pi).reshape(2, 2))
        z_unsp_p = g.zero_energy_Z(T, kbar=0.0, z0=nr.normal_pair_z0(0.5 * np.pi, 0.5 * np.pi).reshape(2, 2))
        z_unsp_m = g.zero_energy_Z(T, kbar=0.0, z0=nr.normal_pair_z0(-0.5 * np.pi, -0.5 * np.pi).reshape(2, 2))
        # Compare |Z_00| = |W_11| against exact sech(2 I)
        I_cum = np.zeros(g.n)
        I_cum[1:] = np.cumsum(0.5 * (s[:-1] + s[1:]) * h)
        ex_split = bs.reflection_matrix_exact(0.0, np.pi, I_cum)
        out["bc_flow"] = {
            "split_W11_end": float(abs(z_split[-1, 0, 0])),
            "split_V12_end": [float(z_split[-1, 0, 1].real), float(z_split[-1, 0, 1].imag)],
            "split_max_err_W_vs_exact": float(np.max(np.abs(np.abs(z_split[:, 0, 0]) - ex_split["norm_W"]))),
            "split_max_err_V_vs_exact": float(np.max(np.abs(np.abs(z_split[:, 0, 1]) - ex_split["norm_V"]))),
            "unsplit_plus_max_V": float(np.max(np.abs(z_unsp_p[:, 0, 1]))),
            "unsplit_minus_max_V": float(np.max(np.abs(z_unsp_m[:, 0, 1]))),
            "unsplit_plus_end_W11": [float(z_unsp_p[-1, 0, 0].real), float(z_unsp_p[-1, 0, 0].imag)],
            "unsplit_minus_end_W11": [float(z_unsp_m[-1, 0, 0].real), float(z_unsp_m[-1, 0, 0].imag)],
        }
    return out


def run_bdg_partial_case(job):
    """Worker: run one staggered BdG partially-split flow + pairing Hessian + optional full gauge Hessian."""
    t0 = time.time()
    label = job["label"]
    frac = float(job["frac_split"])
    p_alt = 0.5 * (1.0 - frac)
    h = float(job["h"])
    rho_a = float(job.get("rho_a", -8.0))
    rho_b = float(job.get("rho_b", 22.0))
    pad_ir = float(job.get("pad_ir", 5.0))
    H = float(job.get("H", 0.25))
    quart = float(job.get("quart", 0.0))
    free_ir = bool(job.get("free_ir", True))
    rho_on = float(job.get("rho_on", 6.0))
    do_solve = bool(job.get("do_solve", True))
    do_gauge = bool(job.get("do_gauge", False))
    gauge_lams = job.get("gauge_lams", [0.01, 0.1, 1.0, 10.0, 100.0])
    HG = float(job.get("HG", 0.5))

    C, s_lat = bs.conformal_lattice_data(h, p=p_alt)
    s_cont = float(bs.continuum_conformal_root(p_alt))
    pad_uv = float(job.get("pad_uv", 5.0))
    lat = bs.Lattice(rho_a - pad_uv, rho_b + pad_ir, h)
    fg = bs.FieldGrid(lat, rho_a, rho_b, H, free_ir=free_ir, basis="phi")
    spec = bs.partial_split_spec(frac)
    bg = np.zeros(lat.N) if free_ir else fg.pinned_ir_background(lat, s_lat)
    prob = bs.Problem(lat, spec, C, M=0.0, y2=1.0, lam4=quart, field=fg, background=bg)

    # s = 0 pairing Hessian (always evaluated with zero background)
    prob0 = bs.Problem(lat, spec, C, M=0.0, y2=1.0, lam4=quart, field=fg, background=np.zeros(lat.N))
    ev0, _, _, _ = prob0.hessian_spectrum(np.zeros(fg.n), eps=1e-4, n_workers=1)

    out = {
        "label": label,
        "frac_split": frac,
        "p_alt": p_alt,
        "qbar": 1.0 - 2.0 * frac,
        "h": h,
        "rho_a": rho_a,
        "rho_b": rho_b,
        "H": H,
        "quart": quart,
        "free_ir": free_ir,
        "C": float(C),
        "s_cont": s_cont,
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
        if free_ir and frac < 0.45:
            # For linearly stable k/N=1/4, start from a full cloud seed at s_lat to test collapse to s=0
            c0 = np.linalg.lstsq(fg.B, s_lat * S, rcond=None)[0]
            sol = prob.newton(c0, tol=1e-9, maxit=40, verbose=False, refresh_every=12, n_workers=1)
        elif free_ir:
            c0 = np.linalg.lstsq(fg.B, s_lat * S, rcond=None)[0]
            c0 = prob.gradient_flow_warmup(c0, steps=25, dt=0.6, nonnegative=True, verbose=False)
            sol = prob.newton(c0, tol=1e-9, maxit=40, verbose=False, refresh_every=12, n_workers=1)
        else:
            c0 = np.linalg.lstsq(fg.B, s_lat * S - bg, rcond=None)[0]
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

        # Singular-mode ODE + exact check for split and unsplit pairs if cloud formed
        if rh is not None and out["s_end"] > 0.5 * s_lat:
            I_grid = np.zeros(lat.N)
            I_grid[1:] = np.cumsum(0.5 * (m[:-1] + m[1:]) * lat.delta)
            ex_sp = bs.reflection_matrix_exact(0.0, np.pi, I_grid)
            ode_sp = bs.integrate_nambu_ode_pair(0.0, np.pi, lat.rho, m, E=0.0)
            ode_un = bs.integrate_nambu_ode_pair(0.5 * np.pi, 0.5 * np.pi, lat.rho, m, E=0.0)
            out["bc_ode_check"] = {
                "split_W11_end": float(abs(ode_sp["W11"][-1])),
                "split_V12_end": [float(ode_sp["V12"][-1].real), float(ode_sp["V12"][-1].imag)],
                "split_ode_vs_exact_max_err": float(np.max(np.abs(ode_sp["W11"] - ex_sp["W11"]))),
                "unsplit_max_V12": float(np.max(np.abs(ode_un["V12"]))),
                "unsplit_end_W11": [float(ode_un["W11"][-1].real), float(ode_un["W11"][-1].imag)],
            }
    else:
        m = np.zeros(lat.N)

    if do_gauge:
        t_g = time.time()
        ga = rho_a + 1.0
        gb = rho_b - 1.0
        gh = bs.full_gauge_hessian(lat, m, spec, ga, gb, HG, gauge_lams, n_workers=1)
        gh["gauge_wall_s"] = round(time.time() - t_g, 2)
        out["gauge_hessian"] = gh

    out["wall_s"] = round(time.time() - t0, 2)
    return out


def build_jobs(mode):
    nambu_jobs = []
    bdg_jobs = []

    if mode == "quick":
        nambu_jobs = [
            {"label": "nf_f075_q0_h25", "frac_split": 0.75, "quart": 0.0, "xmax": 28.0, "h": 0.25, "K": 10, "rho_init": 6.0, "do_hess_zero": True, "do_hess_sol": True, "do_Z": True},
            {"label": "nf_f050_q0_h25", "frac_split": 0.50, "quart": 0.0, "xmax": 44.0, "h": 0.25, "K": 10, "rho_init": 16.0, "do_hess_zero": True, "do_hess_sol": True, "do_Z": True},
            {"label": "nf_f025_q0_h25_free", "frac_split": 0.25, "quart": 0.0, "xmax": 36.0, "h": 0.25, "K": 10, "rho_init": 10.0, "do_hess_zero": True},
        ]
        bdg_jobs = [
            {"label": "bdg_f075_q0_h10", "frac_split": 0.75, "h": 0.10, "rho_b": 20.0, "H": 0.25, "quart": 0.0, "free_ir": True, "rho_on": 6.0, "do_gauge": True, "gauge_lams": [0.01, 1.0, 100.0]},
            {"label": "bdg_f025_s0_h10", "frac_split": 0.25, "h": 0.10, "rho_b": 18.0, "H": 0.25, "quart": 0.0, "free_ir": True, "do_solve": False, "do_gauge": True, "gauge_lams": [0.01, 1.0, 100.0]},
        ]
        return nambu_jobs, bdg_jobs

    # --- FULL PRODUCTION MODE ---
    # 1. Core NambuFine runs for k/N = 3/4, 1/2, 1/4 (+ quartic, h-refinement, pinned/box checks)
    # k/N = 3/4 (p = 1/8, s = 0.270622)
    for quart, ri in [(0.0, 5.7), (1.0, 5.8), (10.0, 6.2)]:
        nambu_jobs.append({
            "label": f"nf_f075_q{int(quart)}_h25", "frac_split": 0.75, "quart": quart,
            "xmax": 34.0, "h": 0.25, "K": 14, "rho_init": ri,
            "do_hess_zero": (quart == 0.0), "do_hess_sol": True, "do_Z": (quart == 0.0),
        })
    nambu_jobs.append({
        "label": "nf_f075_q0_h125", "frac_split": 0.75, "quart": 0.0,
        "xmax": 30.0, "h": 0.125, "K": 14, "rho_init": 5.7, "do_Z": True,
    })
    # k/N = 1/2 (p = 1/4, s = 0.208443)
    for quart, ri in [(0.0, 16.0), (1.0, 16.2), (10.0, 17.0)]:
        nambu_jobs.append({
            "label": f"nf_f050_q{int(quart)}_h25", "frac_split": 0.50, "quart": quart,
            "xmax": 50.0, "h": 0.25, "K": 14, "rho_init": ri,
            "do_hess_zero": (quart == 0.0), "do_hess_sol": True, "do_Z": (quart == 0.0),
        })
    nambu_jobs.append({
        "label": "nf_f050_q0_h125", "frac_split": 0.50, "quart": 0.0,
        "xmax": 46.0, "h": 0.125, "K": 14, "rho_init": 16.0, "do_Z": True,
    })
    # k/N = 1/4 (p = 3/8, s = 0.118243, linearly STABLE at s=0!)
    s38 = float(bs.continuum_conformal_root(0.375))
    for xmax, ri in [(26.0, 6.0), (46.0, 15.0), (70.0, 25.0)]:
        nambu_jobs.append({
            "label": f"nf_f025_free_xm{int(xmax)}", "frac_split": 0.25, "quart": 0.0,
            "xmax": xmax, "h": 0.25, "K": 14, "rho_init": ri,
            "do_hess_zero": (xmax <= 46.0),
        })
    # Pinned-IR checks at k/N = 1/4 (test whether a finite-amplitude bounce/cloud exists or decays to 0)
    for xmax, ri in [(30.0, 10.0), (50.0, 25.0)]:
        nambu_jobs.append({
            "label": f"nf_f025_pinned_xm{int(xmax)}", "frac_split": 0.25, "quart": 0.0,
            "xmax": xmax, "h": 0.25, "K": 14, "rho_init": ri, "s_right_pin": s38,
            "do_hess_sol": (xmax == 30.0),
        })
    # Threshold scan across k_c/N = 0.440973
    scan_specs = [
        (0.40, 60.0, 25.0),
        (0.43, 70.0, 35.0),
        (0.44, 80.0, 45.0),
        (0.45, 85.0, 50.0),
        (0.46, 75.0, 34.0),
        (0.48, 60.0, 22.0),
        (0.55, 42.0, 11.5),
        (0.60, 36.0, 9.0),
        (0.65, 34.0, 7.5),
        (0.85, 30.0, 4.6),
        (1.00, 28.0, 3.6),
    ]
    for f, xm, ri in scan_specs:
        nambu_jobs.append({
            "label": f"nf_scan_f{int(round(f*1000)):04d}_h25", "frac_split": f, "quart": 0.0,
            "xmax": xm, "h": 0.25, "K": 14, "rho_init": ri,
        })
    for f, xm, ri in [(0.48, 56.0, 22.0), (0.60, 36.0, 9.0)]:
        nambu_jobs.append({
            "label": f"nf_scan_f{int(round(f*1000)):04d}_h125", "frac_split": f, "quart": 0.0,
            "xmax": xm, "h": 0.125, "K": 14, "rho_init": ri,
        })

    # 2. Independent staggered BdG flows + FULL STATIC GAUGE HESSIANS
    # k/N = 3/4 (p = 1/8)
    bdg_jobs.append({
        "label": "bdg_f075_q0_h10_free", "frac_split": 0.75, "h": 0.10, "rho_b": 22.0,
        "H": 0.25, "quart": 0.0, "free_ir": True, "rho_on": 5.7, "do_gauge": True, "HG": 0.5,
    })
    bdg_jobs.append({
        "label": "bdg_f075_q0_h10_pinned", "frac_split": 0.75, "h": 0.10, "rho_b": 22.0,
        "H": 0.25, "quart": 0.0, "free_ir": False, "rho_on": 5.7, "do_gauge": False,
    })
    bdg_jobs.append({
        "label": "bdg_f075_q1_h10_free", "frac_split": 0.75, "h": 0.10, "rho_b": 22.0,
        "H": 0.25, "quart": 1.0, "free_ir": True, "rho_on": 5.8, "do_gauge": False,
    })
    bdg_jobs.append({
        "label": "bdg_f075_q10_h10_free", "frac_split": 0.75, "h": 0.10, "rho_b": 22.0,
        "H": 0.25, "quart": 10.0, "free_ir": True, "rho_on": 6.2, "do_gauge": False,
    })
    bdg_jobs.append({
        "label": "bdg_f075_q0_h05_free", "frac_split": 0.75, "h": 0.05, "rho_b": 20.0,
        "H": 0.25, "quart": 0.0, "free_ir": True, "rho_on": 5.7, "do_gauge": True, "HG": 0.5,
    })
    # k/N = 1/2 (p = 1/4) -- wide box rho_b=34 since rho_half ~ 16.3
    bdg_jobs.append({
        "label": "bdg_f050_q0_h10_free", "frac_split": 0.50, "h": 0.10, "rho_b": 34.0,
        "H": 0.25, "quart": 0.0, "free_ir": True, "rho_on": 16.0, "do_gauge": True, "HG": 0.5,
    })
    bdg_jobs.append({
        "label": "bdg_f050_q0_h10_pinned", "frac_split": 0.50, "h": 0.10, "rho_b": 34.0,
        "H": 0.25, "quart": 0.0, "free_ir": False, "rho_on": 16.0, "do_gauge": False,
    })
    bdg_jobs.append({
        "label": "bdg_f050_q0_h07_free", "frac_split": 0.50, "h": 0.07, "rho_b": 32.0,
        "H": 0.25, "quart": 0.0, "free_ir": True, "rho_on": 16.0, "do_gauge": False,
    })
    # k/N = 1/4 (p = 3/8) -- s=0 pairing Hessian + cloud collapse check + QED_3 gauge Hessian at s=0
    bdg_jobs.append({
        "label": "bdg_f025_q0_h10_free", "frac_split": 0.25, "h": 0.10, "rho_b": 24.0,
        "H": 0.25, "quart": 0.0, "free_ir": True, "rho_on": 8.0, "do_gauge": True, "HG": 0.5,
    })
    bdg_jobs.append({
        "label": "bdg_f025_s0_h05", "frac_split": 0.25, "h": 0.05, "rho_b": 20.0,
        "H": 0.25, "quart": 0.0, "free_ir": True, "do_solve": False, "do_gauge": True, "HG": 0.5,
    })
    # Also check threshold in BdG (k/N = 0.43, 0.44, 0.45, 0.46: s=0 pairing Hessian on rho_b=34)
    for f in [0.43, 0.44, 0.45, 0.46]:
        bdg_jobs.append({
            "label": f"bdg_thresh_f{int(round(f*1000)):04d}_h10", "frac_split": f, "h": 0.10,
            "rho_b": 34.0, "H": 0.25, "quart": 0.0, "free_ir": True, "do_solve": False, "do_gauge": False,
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
    print(f"Stage B (f) [{args.mode}]: {len(nambu_jobs)} NambuFine jobs + {len(bdg_jobs)} BdG jobs on {args.workers} workers", flush=True)

    # Conformal reference table
    ref_table = []
    for f in [0.25, 0.40, 0.44, 0.440973, 0.45, 0.46, 0.50, 0.60, 0.75, 1.00]:
        p = 0.5 * (1.0 - f)
        ref_table.append({
            "frac_split": f,
            "p_alt": p,
            "qbar": 1.0 - 2.0 * f,
            "s2_uv": 1.0 - f,
            "s_cont": float(bs.continuum_conformal_root(p)) if p < 0.5 else 0.0,
        })

    # Warm up Numba cache once in main process before forking workers
    _gw = nr.NambuFine(_pair_bcs_partial(0.75), w=1, alpha=0.5, lam=1.0, xmin=-4.0, xmax=4.0, h=0.5, K=4, pad=4.0)
    _gw.source(np.zeros((3, _gw.n)))

    nambu_results = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(run_nambu_partial_case, nambu_jobs):
                nambu_results.append(r)
                print(
                    f"  [NF] {r['label']:24s} ({r['wall_s']:5.1f}s): res={r['res']:.1e} "
                    f"s_end={r['s_end']:.6f} (cont={r['s_cont']:.6f}) rho_h={r['rho_half']}",
                    flush=True,
                )
    else:
        for j in nambu_jobs:
            r = run_nambu_partial_case(j)
            nambu_results.append(r)
            print(
                f"  [NF] {r['label']:24s} ({r['wall_s']:5.1f}s): res={r['res']:.1e} "
                f"s_end={r['s_end']:.6f} (cont={r['s_cont']:.6f}) rho_h={r['rho_half']}",
                flush=True,
            )

    with open(os.path.join(args.outdir, "stageB_f_nambu.json"), "w") as fp:
        json.dump({"mode": args.mode, "ref_table": ref_table, "nambu": nambu_results}, fp, indent=2)

    bdg_results = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(run_bdg_partial_case, bdg_jobs):
                bdg_results.append(r)
                print(
                    f"  [BDG] {r['label']:24s} ({r['wall_s']:5.1f}s): s0_ev0={r['hess_s0_lowest'][0]:+.4e} "
                    f"s_end={r.get('s_end', None)} rho_h={r.get('rho_half', None)}",
                    flush=True,
                )
    else:
        for j in bdg_jobs:
            r = run_bdg_partial_case(j)
            bdg_results.append(r)
            print(
                f"  [BDG] {r['label']:24s} ({r['wall_s']:5.1f}s): s0_ev0={r['hess_s0_lowest'][0]:+.4e} "
                f"s_end={r.get('s_end', None)} rho_h={r.get('rho_half', None)}",
                flush=True,
            )

    all_out = {
        "mode": args.mode,
        "total_wall_s": round(time.time() - t_start, 2),
        "ref_table": ref_table,
        "nambu": nambu_results,
        "bdg": bdg_results,
    }
    with open(os.path.join(args.outdir, "stageB_f_all.json"), "w") as fp:
        json.dump(all_out, fp, indent=2)
    print(f"Stage B (f) DONE in {all_out['total_wall_s']:.1f}s -> stageB_f_all.json", flush=True)


if __name__ == "__main__":
    main()

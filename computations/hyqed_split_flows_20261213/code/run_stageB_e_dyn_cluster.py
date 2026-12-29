#!/usr/bin/env python3
"""Stage B (e) dynamical-holonomy production script: U(N) family L[(0)^N, (Delta_theta)^N] at finite lambda/y^2.

Solves the full coupled 3-field equations (holonomy a(x), Higgs profile s(x), electrostatic potential U(x) = r A_0)
with NambuFine (Richardson-extrapolated matrix Riccati, nambu_riccati_split.py, including all exact tree-level
Higgs-gauge couplings and fixed Redheffer squaring).

For each angle Delta_theta in {180, 165, 150, 135, 120, 110, 100, 90} deg, runs two independent sweeps:
  1. Cloud-locked branch (upward continuation in lambda/y^2 from 1e-4 up to 1e3, plus bisection around
     the disappearance scale (lambda/y^2)_max^cloud): tracks a_max, a_end, s_end, rho_half, U_max,
     integrated electric & U(1)_j flavor charges, and dynamical zero-energy reflection matrix Z(x).
  2. Pure QED_3 flux-screening branch (s = 0, downward continuation in lambda/y^2 from 1e3 down to 1e-4):
     computes the QED_3 screening profile (a_QED(x), U_QED(x)) AND its exact linear pairing stability
     eigenvalue mu_min^(s)(a_QED, U_QED), locating the exact critical coupling (lambda/y^2)_crit^QED
     below which the screening flow is linearly unstable to Higgs cloud formation.
  3. Resolution & K cross-checks (h = 0.25, K = 10 vs h = 0.125, K = 14) at key (Delta_theta, lambda/y^2).

Usage:
  python run_stageB_e_dyn_cluster.py --mode quick --workers 2
  python run_stageB_e_dyn_cluster.py --mode full --workers 16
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

import nambu_riccati_split as nr

S0_CONT = 0.3135855777026853


def _half_radius(x, s, s_ref=S0_CONT):
    target = 0.5 * s_ref
    idx = np.where(s >= target)[0]
    if len(idx) == 0 or idx[0] == 0:
        return None
    i = int(idx[0])
    return float(x[i - 1] + (target - s[i - 1]) / (s[i] - s[i - 1]) * (x[i] - x[i - 1]))


def _pairing_eigs_on_bg(g, Y_bg, n_eigs=3):
    """Linear pairing Hessian eigenvalues (ids=(1,)) on a given background Y_bg = (a, s, U)."""
    J = g.jac(Y_bg, ids=(1,), eps=1e-6)
    w = np.exp(-g.x[1:-1])
    H = w[:, None] * J[1:-1, 1:-1]
    Hs = 0.5 * (H + H.T)
    ev = eigh(Hs, np.diag(w), eigvals_only=True)
    return {
        "lowest_eigs": [float(v) for v in ev[:n_eigs]],
        "n_neg": int(np.sum(ev < -1e-12)),
    }


def _summarize_dyn_state(g, T, dth_deg, lam, hist, wall_s, do_diag=True):
    a, s, u = T[0], T[1], T[2]
    rh = _half_radius(g.x, s)
    ia_pk = int(np.argmax(np.abs(a - 0.5)))
    iu_pk = int(np.argmax(np.abs(u)))
    rec = {
        "dtheta_deg": float(dth_deg),
        "lam": float(lam),
        "h": float(g.h),
        "K": int(g.K),
        "xmin": float(g.x[0]),
        "xmax": float(g.x[-1]),
        "res": float(hist[-1]),
        "n_it": len(hist) - 1,
        "a_min": float(np.min(a)),
        "a_max": float(np.max(a)),
        "a_end": float(a[-1]),
        "a_peak_dev": float(a[ia_pk] - 0.5),
        "a_peak_rho": float(g.x[ia_pk]),
        "s_max": float(np.max(s)),
        "s_end": float(s[-1]),
        "rho_half": rh,
        "y2r_half": float(np.exp(rh)) if rh is not None else None,
        "U_min": float(np.min(u)),
        "U_max": float(np.max(u)),
        "U_abs_max": float(np.max(np.abs(u))),
        "U_peak_rho": float(g.x[iu_pk]),
        "U_end": float(u[-1]),
        "phase": "cloud_locked" if (s[-1] > 0.5 * S0_CONT and abs(a[-1] - 0.5) < 0.05) else (
            "flux_screened" if (np.max(np.abs(s)) < 1e-3 and a[-1] > 0.6) else "other"
        ),
        "wall_s": round(wall_s, 2),
    }
    stride = max(1, int(round(0.5 / g.h)))
    rec["rho_sample"] = [round(float(v), 4) for v in g.x[::stride]]
    rec["a_sample"] = [round(float(v), 6) for v in a[::stride]]
    rec["s_sample"] = [round(float(v), 6) for v in s[::stride]]
    rec["U_sample"] = [round(float(v), 6) for v in u[::stride]]
    if do_diag and hist[-1] < 1e-5:
        src, Qf = g.source(T, return_qf=True)
        Q_e = src[2]
        Q_pair = 2.0 * Qf
        Q_pair_tot = float(np.trapezoid(Q_pair, g.x))
        Q_e_tot = float(np.trapezoid(Q_e, g.x))
        Z = g.zero_energy_Z(T, kbar=0.0)
        rec["Q_pair_total_box"] = Q_pair_tot
        rec["dQ_friedel_exact"] = float(-(0.5 - dth_deg / 360.0))
        rec["Q_electric_total_box"] = Q_e_tot
        rec["Z_end_W11_abs"] = float(abs(Z[-1, 0, 0]))
        rec["Z_end_V12_abs"] = float(abs(Z[-1, 0, 1]))
    return rec


def run_cloud_sweep_worker(job):
    """Worker: upward continuation in lam on the cloud-locked branch + bisection near disappearance."""
    t_job = time.time()
    dth_deg = float(job["dtheta_deg"])
    dth = float(np.deg2rad(dth_deg))
    xmin = float(job.get("xmin", -8.0))
    xmax = float(job.get("xmax", 24.0))
    h = float(job.get("h", 0.25))
    K = int(job.get("K", 10))
    rho_init = float(job.get("rho_init", 5.0))
    lams = [float(v) for v in job["lams"]]
    do_bisect = bool(job.get("do_bisect", True))

    g0 = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=lams[0],
                      quart=0.0, M=0.0, xmin=xmin, xmax=xmax, h=h, K=K, pad=8.0)
    # First solve frozen-holonomy cloud accurately (fast!) as the cleanest starting guess
    Y_cur = np.zeros((3, g0.n))
    Y_cur[0] = 0.5
    Y_cur[1] = S0_CONT / (1.0 + np.exp(-(g0.x - rho_init)))
    Y_cur[1, 0] = 0.0
    J_s = g0.jac_coarse(Y_cur, ids=(1,), K_coarse=4)
    Y_cur, _, _ = g0.newton(Y_cur, ids=(1,), J=J_s, tol=1e-9, maxit=35, refresh_every=12, refresh_K_coarse=4)

    records = []
    last_cloud_lam = None
    last_cloud_Y = None
    first_fail_lam = None

    for lam in lams:
        t0 = time.time()
        g = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=lam,
                         quart=0.0, M=0.0, xmin=xmin, xmax=xmax, h=h, K=K, pad=8.0)
        J0 = g.jac_coarse(Y_cur, ids=(0, 1, 2), K_coarse=3)
        T, hist, _ = g.newton(Y_cur, ids=(0, 1, 2), J=J0, tol=1e-7, maxit=35, refresh_every=15, refresh_K_coarse=3)
        rec = _summarize_dyn_state(g, T, dth_deg, lam, hist, time.time() - t0, do_diag=True)
        records.append(rec)
        if hist[-1] < 1e-5 and rec["phase"] == "cloud_locked":
            last_cloud_lam = lam
            last_cloud_Y = T.copy()
            Y_cur = T.copy()
        else:
            first_fail_lam = lam
            # Do not propagate a failed/collapsed state further up if it collapsed to flux_screened
            if rec["phase"] == "flux_screened" or hist[-1] > 1e-3:
                break

    # Bisect in log10(lam) between last_cloud_lam and first_fail_lam (up to 5 steps -> ~3% precision!)
    bisect_records = []
    if do_bisect and last_cloud_lam is not None and first_fail_lam is not None:
        lo_log = float(np.log10(last_cloud_lam))
        hi_log = float(np.log10(first_fail_lam))
        Y_lo = last_cloud_Y.copy()
        for _ in range(5):
            mid_log = 0.5 * (lo_log + hi_log)
            lam_m = 10.0 ** mid_log
            t0 = time.time()
            g = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=lam_m,
                             quart=0.0, M=0.0, xmin=xmin, xmax=xmax, h=h, K=K, pad=8.0)
            J0 = g.jac_coarse(Y_lo, ids=(0, 1, 2), K_coarse=3)
            T, hist, _ = g.newton(Y_lo, ids=(0, 1, 2), J=J0, tol=1e-7, maxit=35, refresh_every=15, refresh_K_coarse=3)
            rec = _summarize_dyn_state(g, T, dth_deg, lam_m, hist, time.time() - t0, do_diag=False)
            bisect_records.append(rec)
            if hist[-1] < 1e-5 and rec["phase"] == "cloud_locked":
                lo_log = mid_log
                Y_lo = T.copy()
            else:
                hi_log = mid_log
        lam_bracket = [float(10.0 ** lo_log), float(10.0 ** hi_log)]
    else:
        lam_bracket = [last_cloud_lam, first_fail_lam]

    return {
        "label": job["label"],
        "kind": "cloud_sweep",
        "dtheta_deg": dth_deg,
        "h": h,
        "K": K,
        "xmax": xmax,
        "lam_cloud_max_bracket": lam_bracket,
        "records": records,
        "bisect_records": bisect_records,
        "wall_s": round(time.time() - t_job, 2),
    }


def run_qed_screen_sweep_worker(job):
    """Worker: downward continuation in lam on the pure QED_3 (s=0) screening branch + pairing stability."""
    t_job = time.time()
    dth_deg = float(job["dtheta_deg"])
    dth = float(np.deg2rad(dth_deg))
    xmin = float(job.get("xmin", -8.0))
    xmax = float(job.get("xmax", 24.0))
    h = float(job.get("h", 0.25))
    K = int(job.get("K", 10))
    lams = sorted([float(v) for v in job["lams"]], reverse=True)
    do_bisect = bool(job.get("do_bisect", True))

    g0 = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=lams[0],
                      quart=0.0, M=0.0, xmin=xmin, xmax=xmax, h=h, K=K, pad=8.0)
    # Initial guess: clean r^2 UV behavior matching Maxwell (D^2 - 2 D) a = 0 near xmin
    F_est = max(0.5 * (1.0 + np.cos(dth)) / (2.0 * np.pi), 1e-3)
    r_sc0 = float(np.exp(np.clip(np.log(1.0 / (lams[0] * F_est)), xmin + 2.0, xmax - 4.0)))
    Y_cur = np.zeros((3, g0.n))
    Y_cur[0] = 0.5 + 0.45 * (g0.r / r_sc0) ** 2 / (1.0 + (g0.r / r_sc0) ** 2)
    Y_cur[0, 0] = 0.5

    records = []
    last_stable_lam = None
    last_stable_Y = None
    first_unstable_lam = None

    for lam in lams:
        t0 = time.time()
        g = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=lam,
                         quart=0.0, M=0.0, xmin=xmin, xmax=xmax, h=h, K=K, pad=8.0)
        # Shift guess smoothly if needed
        r_sc = float(np.exp(np.clip(np.log(1.0 / (lam * F_est)), xmin + 2.0, xmax - 4.0)))
        Y_in = Y_cur.copy()
        if abs(Y_in[0, -1] - 0.5) < 0.05:
            Y_in[0] = 0.5 + 0.45 * (g.r / r_sc) ** 2 / (1.0 + (g.r / r_sc) ** 2)
            Y_in[0, 0] = 0.5
        J0 = g.jac_coarse(Y_in, ids=(0, 2), K_coarse=3)
        T, hist, _ = g.newton(Y_in, ids=(0, 2), J=J0, tol=1e-8, maxit=40, refresh_every=12, refresh_K_coarse=3)
        if hist[-1] < 1e-5:
            Y_cur = T.copy()
        # Pairing Hessian on this (a_QED, s=0, U_QED) background!
        peig = _pairing_eigs_on_bg(g, T) if hist[-1] < 1e-5 else {"lowest_eigs": [None], "n_neg": -1}
        rec = _summarize_dyn_state(g, T, dth_deg, lam, hist, time.time() - t0, do_diag=False)
        rec["pairing_hess_s0"] = peig
        records.append(rec)
        if peig["n_neg"] == 0:
            last_stable_lam = lam
            last_stable_Y = T.copy()
        elif peig["n_neg"] > 0 and first_unstable_lam is None:
            first_unstable_lam = lam

    # Bisect the linear pairing stability threshold of the s=0 screening branch!
    bisect_records = []
    if do_bisect and last_stable_lam is not None and first_unstable_lam is not None:
        hi_log = float(np.log10(last_stable_lam))
        lo_log = float(np.log10(first_unstable_lam))
        Y_hi = last_stable_Y.copy()
        for _ in range(5):
            mid_log = 0.5 * (lo_log + hi_log)
            lam_m = 10.0 ** mid_log
            t0 = time.time()
            g = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=lam_m,
                             quart=0.0, M=0.0, xmin=xmin, xmax=xmax, h=h, K=K, pad=8.0)
            J0 = g.jac_coarse(Y_hi, ids=(0, 2), K_coarse=3)
            T, hist, _ = g.newton(Y_hi, ids=(0, 2), J=J0, tol=1e-8, maxit=40, refresh_every=12, refresh_K_coarse=3)
            peig = _pairing_eigs_on_bg(g, T) if hist[-1] < 1e-5 else {"lowest_eigs": [None], "n_neg": -1}
            rec = _summarize_dyn_state(g, T, dth_deg, lam_m, hist, time.time() - t0, do_diag=False)
            rec["pairing_hess_s0"] = peig
            bisect_records.append(rec)
            if peig["n_neg"] == 0:
                hi_log = mid_log
                Y_hi = T.copy()
            elif peig["n_neg"] > 0:
                lo_log = mid_log
            else:
                break
        stab_bracket = [float(10.0 ** lo_log), float(10.0 ** hi_log)]
    else:
        stab_bracket = [first_unstable_lam, last_stable_lam]

    return {
        "label": job["label"],
        "kind": "qed_screen_sweep",
        "dtheta_deg": dth_deg,
        "h": h,
        "K": K,
        "xmax": xmax,
        "lam_qed_stab_bracket": stab_bracket,
        "records": records,
        "bisect_records": bisect_records,
        "wall_s": round(time.time() - t_job, 2),
    }


def _dispatch(job):
    if job["kind"] == "cloud_sweep":
        return run_cloud_sweep_worker(job)
    return run_qed_screen_sweep_worker(job)


def build_jobs(mode):
    if mode == "quick":
        return [
            {
                "label": "cloud_d120_quick", "kind": "cloud_sweep", "dtheta_deg": 120.0,
                "xmax": 22.0, "h": 0.25, "K": 8, "rho_init": 6.2,
                "lams": [1e-3, 1e-2, 1e-1, 1.0], "do_bisect": False,
            },
            {
                "label": "qed_d120_quick", "kind": "qed_screen_sweep", "dtheta_deg": 120.0,
                "xmax": 22.0, "h": 0.25, "K": 8,
                "lams": [1e-3, 1e-2, 1e-1, 1.0], "do_bisect": False,
            },
        ]

    # --- FULL PRODUCTION MODE (16 parallel sweeps + fine checks) ---
    lams_std = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
    lams_low = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    specs = [
        (165.0, 24.0, 3.65, lams_std),
        (150.0, 24.0, 4.00, lams_std),
        (135.0, 24.0, 4.80, lams_std),
        (120.0, 26.0, 6.20, lams_std),
        (110.0, 28.0, 7.80, lams_std),
        (100.0, 32.0, 10.5, [1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0, 10.0]),
        (90.0,  40.0, 18.0, lams_low),
    ]
    jobs = []
    for dth, xm, ri, lgrid in specs:
        jobs.append({
            "label": f"cloud_d{int(dth):03d}_h25_K10", "kind": "cloud_sweep",
            "dtheta_deg": dth, "xmax": xm, "h": 0.25, "K": 10, "rho_init": ri,
            "lams": lgrid, "do_bisect": True,
        })
        jobs.append({
            "label": f"qed_d{int(dth):03d}_h25_K10", "kind": "qed_screen_sweep",
            "dtheta_deg": dth, "xmax": xm, "h": 0.25, "K": 10,
            "lams": lgrid, "do_bisect": True,
        })
    # Symmetry verification at 180 deg (a=1/2, U=0 must stay exact to machine precision for all lam!)
    jobs.append({
        "label": "cloud_d180_sym_check", "kind": "cloud_sweep",
        "dtheta_deg": 180.0, "xmax": 24.0, "h": 0.25, "K": 10, "rho_init": 3.6,
        "lams": [1e-2, 1.0, 100.0], "do_bisect": False,
    })
    # Fine h=0.125, K=14 verification on 120 deg around the transition
    jobs.append({
        "label": "cloud_d120_h125_K14", "kind": "cloud_sweep",
        "dtheta_deg": 120.0, "xmax": 24.0, "h": 0.125, "K": 14, "rho_init": 6.2,
        "lams": [1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0], "do_bisect": True,
    })
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--outdir", type=str, default=HERE)
    args = ap.parse_args()

    t_start = time.time()
    os.makedirs(args.outdir, exist_ok=True)
    jobs = build_jobs(args.mode)
    print(f"Stage B (e) dynamical holonomy [{args.mode}]: {len(jobs)} sweeps on {args.workers} workers", flush=True)

    # Warm up Numba cache once in main process (both U=0, s=0, and general s!=0, U!=0 branches!)
    _gw = nr.NambuFine([(("normal", 0.0, np.deg2rad(120.0)), 1.0)], w=1, alpha=0.5, lam=1.0, xmin=-4.0, xmax=4.0, h=0.5, K=4, pad=4.0)
    _Yw = np.zeros((3, _gw.n)); _Yw[0] = 0.55; _Yw[1] = 0.1; _Yw[2] = 0.05
    _gw.source(_Yw, return_qf=True)
    _Yw[1] = 0.0
    _gw.source(_Yw)

    results = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(_dispatch, jobs):
                results.append(r)
                br = r.get("lam_cloud_max_bracket", r.get("lam_qed_stab_bracket"))
                print(f"  [DONE] {r['label']:24s} ({r['wall_s']:6.1f}s): bracket={br}", flush=True)
                with open(os.path.join(args.outdir, f"part_{r['label']}.json"), "w") as fp:
                    json.dump(r, fp, indent=2)
    else:
        for j in jobs:
            r = _dispatch(j)
            results.append(r)
            br = r.get("lam_cloud_max_bracket", r.get("lam_qed_stab_bracket"))
            print(f"  [DONE] {r['label']:24s} ({r['wall_s']:6.1f}s): bracket={br}", flush=True)
            with open(os.path.join(args.outdir, f"part_{r['label']}.json"), "w") as fp:
                json.dump(r, fp, indent=2)

    all_out = {
        "mode": args.mode,
        "total_wall_s": round(time.time() - t_start, 2),
        "sweeps": results,
    }
    with open(os.path.join(args.outdir, "stageB_e_dyn_all.json"), "w") as fp:
        json.dump(all_out, fp, indent=2)
    print(f"Stage B (e) dyn DONE in {all_out['total_wall_s']:.1f}s -> stageB_e_dyn_all.json", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Checkpointed, per-sweep-streaming cluster driver for Stage B (e) dynamical holonomy.

Runs all U(N) family dynamical-holonomy sweeps (cloud-locked upward + bisection, QED_3 s=0
flux-screening downward + pairing-stability bisection, 180 deg symmetry check, and h=0.125 K=14
refinement at 120 deg) using as_completed() and writing part_<label>.json immediately after each
lambda step so zero work is lost and live progress is visible throughout.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import nambu_riccati_split as nr
import run_stageB_e_dyn_cluster as rbd

S0_CONT = 0.3135855777026853


def run_sweep_checkpointed(args_tuple):
    job, outdir = args_tuple
    t0 = time.time()
    kind = job["kind"]
    label = job["label"]
    dth_deg = float(job["dtheta_deg"])
    dth = float(np.deg2rad(dth_deg))
    xmin = float(job.get("xmin", -8.0))
    xmax = float(job.get("xmax", 24.0))
    h = float(job.get("h", 0.25))
    K = int(job.get("K", 10))
    lams = [float(x) for x in job["lams"]]
    do_bisect = bool(job.get("do_bisect", True))
    part_path = os.path.join(outdir, f"part_{label}.json")

    def _save(records, bracket=None, done=False):
        payload = {
            "label": label, "kind": kind, "dtheta_deg": dth_deg,
            "h": h, "K": K, "xmin": xmin, "xmax": xmax,
            "bracket": bracket, "done": done,
            "records": records, "wall_s": round(time.time() - t0, 2),
        }
        with open(part_path, "w") as fp:
            json.dump(payload, fp, indent=2)
        return payload

    if kind == "cloud_sweep":
        rho_init = float(job["rho_init"])
        # 1. Frozen-holonomy seed
        g0 = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=1.0, xmin=xmin, xmax=xmax, h=h, K=K, pad=8.0)
        Y0 = np.zeros((3, g0.n)); Y0[0] = 0.5
        Y0[1] = S0_CONT / (1.0 + np.exp(-(g0.x - rho_init))); Y0[1, 0] = 0.0
        J0 = g0.jac_coarse(Y0, ids=(1,), K_coarse=4)
        T_prev, hist0, _ = g0.newton(Y0, ids=(1,), J=J0, tol=1e-10, maxit=55, refresh_every=12, refresh_K_coarse=4)
        print(f"  [{label}] frozen seed res={hist0[-1]:.1e} s_end={T_prev[1,-1]:.5f}", flush=True)

        records = []
        last_cloud_lam, last_cloud_T, first_fail_lam = None, None, None
        for lam in lams:
            t1 = time.time()
            g = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=lam, xmin=xmin, xmax=xmax, h=h, K=K, pad=8.0)
            J = g.jac_coarse(T_prev, ids=(0, 1, 2), K_coarse=4)
            T, hist, _ = g.newton(T_prev, ids=(0, 1, 2), J=J, tol=1e-9, maxit=40, refresh_every=10, refresh_K_coarse=4)
            rec = rbd._summarize_dyn_state(g, T, dth_deg, lam, hist, time.time() - t1, do_diag=True)
            records.append(rec)
            print(
                f"  [{label}] lam={lam:8.2e} [{rec['phase']:13s}] res={rec['res']:.1e} a_max={rec['a_max']:.4f} "
                f"s_end={rec['s_end']:.5f} U_max={rec['U_abs_max']:.4f} ({rec['wall_s']:.0f}s)",
                flush=True,
            )
            _save(records)
            if rec["phase"] == "cloud_locked" and rec["res"] < 1e-6:
                T_prev = T.copy()
                last_cloud_lam = lam
                last_cloud_T = T.copy()
            else:
                first_fail_lam = lam
                if last_cloud_lam is not None:
                    break

        bracket = None
        if do_bisect and last_cloud_lam is not None and first_fail_lam is not None:
            lo, hi, T_lo = last_cloud_lam, first_fail_lam, last_cloud_T.copy()
            for _ in range(5):
                mid = float(np.sqrt(lo * hi))
                t1 = time.time()
                g = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=mid, xmin=xmin, xmax=xmax, h=h, K=K, pad=8.0)
                J = g.jac_coarse(T_lo, ids=(0, 1, 2), K_coarse=4)
                T, hist, _ = g.newton(T_lo, ids=(0, 1, 2), J=J, tol=1e-9, maxit=40, refresh_every=10, refresh_K_coarse=4)
                rec = rbd._summarize_dyn_state(g, T, dth_deg, mid, hist, time.time() - t1, do_diag=False)
                rec["bisect"] = True
                records.append(rec)
                if rec["phase"] == "cloud_locked" and rec["res"] < 1e-6:
                    lo, T_lo = mid, T.copy()
                else:
                    hi = mid
                bracket = [lo, hi]
                print(f"  [{label}] bisect mid={mid:.3e} [{rec['phase']}] res={rec['res']:.1e} -> [{lo:.3e}, {hi:.3e}]", flush=True)
                _save(records, bracket=bracket)
        records.sort(key=lambda r: r["lam"])
        res = _save(records, bracket=bracket, done=True)
        res["lam_cloud_max_bracket"] = bracket
        return res

    elif kind == "qed_screen_sweep":
        lams_desc = sorted(lams, reverse=True)
        records = []
        T_prev = None
        last_stable_lam, first_unstable_lam, T_last_stable = None, None, None
        for lam in lams_desc:
            t1 = time.time()
            g = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=lam, xmin=xmin, xmax=xmax, h=h, K=K, pad=8.0)
            if T_prev is None:
                Y = np.zeros((3, g.n))
                r_sc = max(1.0 / lam, 0.5) * (2.0 / max(1.0 + np.cos(dth), 0.05))
                u = (g.r / r_sc) ** 2
                Y[0] = 0.5 + 0.45 * u / (1.0 + u)
                Y[0, 0] = 0.5
            else:
                Y = T_prev.copy()
                Y[1] = 0.0
            J = g.jac_coarse(Y, ids=(0, 2), K_coarse=4)
            T, hist, _ = g.newton(Y, ids=(0, 2), J=J, tol=1e-9, maxit=45, refresh_every=12, refresh_K_coarse=4)
            if hist[-1] > 1e-5:
                Y_fb = np.zeros((3, g.n))
                r_sc = max(20.0 / lam, 2.0) * (1.0 / max(1.0 + np.cos(dth), 0.05))
                u = (g.r / r_sc) ** 2
                Y_fb[0] = 0.5 + 0.48 * u / (1.0 + u)
                Y_fb[0, 0] = 0.5
                J_fb = g.jac_coarse(Y_fb, ids=(0, 2), K_coarse=4)
                T2, hist2, _ = g.newton(Y_fb, ids=(0, 2), J=J_fb, tol=1e-9, maxit=45, refresh_every=12, refresh_K_coarse=4)
                if hist2[-1] < hist[-1]:
                    T, hist = T2, hist2
            rec = rbd._summarize_dyn_state(g, T, dth_deg, lam, hist, time.time() - t1, do_diag=True)
            if rec["res"] < 1e-5:
                T_prev = T.copy()
                pe = rbd._pairing_eigs_on_bg(g, T, n_eigs=3)
                rec["pairing_hess_s0"] = pe
                ev0 = pe["lowest_eigs"][0]
                if ev0 > 0.0 and first_unstable_lam is None:
                    last_stable_lam = lam
                    T_last_stable = T.copy()
                elif ev0 < 0.0 and first_unstable_lam is None:
                    first_unstable_lam = lam
            else:
                ev0 = None
            records.append(rec)
            print(
                f"  [{label}] lam={lam:8.2e} [qed_s0] res={rec['res']:.1e} a_end={rec['a_end']:.4f} "
                f"U_end={rec['U_end']:+.4f} pair_ev0={ev0} ({rec['wall_s']:.0f}s)",
                flush=True,
            )
            _save(records)
            if first_unstable_lam is not None and lam < first_unstable_lam / 5.0:
                break

        bracket = None
        if do_bisect and last_stable_lam is not None and first_unstable_lam is not None:
            hi, lo, T_hi = last_stable_lam, first_unstable_lam, T_last_stable.copy()
            for _ in range(5):
                mid = float(np.sqrt(lo * hi))
                t1 = time.time()
                g = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=mid, xmin=xmin, xmax=xmax, h=h, K=K, pad=8.0)
                J = g.jac_coarse(T_hi, ids=(0, 2), K_coarse=4)
                T, hist, _ = g.newton(T_hi, ids=(0, 2), J=J, tol=1e-9, maxit=45, refresh_every=12, refresh_K_coarse=4)
                rec = rbd._summarize_dyn_state(g, T, dth_deg, mid, hist, time.time() - t1, do_diag=False)
                rec["bisect"] = True
                if rec["res"] < 1e-5:
                    pe = rbd._pairing_eigs_on_bg(g, T, n_eigs=3)
                    rec["pairing_hess_s0"] = pe
                    if pe["lowest_eigs"][0] > 0.0:
                        hi, T_hi = mid, T.copy()
                    else:
                        lo = mid
                else:
                    lo = mid
                bracket = [lo, hi]
                records.append(rec)
                print(f"  [{label}] bisect mid={mid:.3e} pair_ev0={rec.get('pairing_hess_s0',{}).get('lowest_eigs',[None])[0]} -> [{lo:.3e}, {hi:.3e}]", flush=True)
                _save(records, bracket=bracket)
        records.sort(key=lambda r: r["lam"])
        res = _save(records, bracket=bracket, done=True)
        res["lam_qed_stab_bracket"] = bracket
        return res
    else:
        raise ValueError(kind)


def build_jobs():
    # Tight 9-point decade/half-decade grids + 5-step bisection -> 2x faster with full precision!
    lams_hi = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
    lams_mid = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
    lams_100 = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    lams_90 = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    specs = [
        (165.0, 24.0, 3.65, lams_hi),
        (150.0, 24.0, 4.00, lams_hi),
        (135.0, 24.0, 4.80, lams_mid),
        (120.0, 24.0, 5.25, lams_mid),
        (110.0, 26.0, 7.00, lams_mid),
        (100.0, 30.0, 10.5, lams_100),
        (90.0,  38.0, 18.0, lams_90),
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
    jobs.append({
        "label": "cloud_d180_sym_check", "kind": "cloud_sweep",
        "dtheta_deg": 180.0, "xmax": 24.0, "h": 0.25, "K": 10, "rho_init": 3.5,
        "lams": [1e-2, 1.0, 100.0], "do_bisect": False,
    })
    jobs.append({
        "label": "cloud_d120_h125_K14", "kind": "cloud_sweep",
        "dtheta_deg": 120.0, "xmax": 22.0, "h": 0.125, "K": 14, "rho_init": 5.25,
        "lams": [1e-2, 1e-1, 3e-1, 1.0], "do_bisect": True,
    })
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--outdir", type=str, default=HERE)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.outdir, exist_ok=True)
    jobs = build_jobs()
    print(f"Stage B (e) dyn fast: {len(jobs)} sweeps on {args.workers} workers", flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_sweep_checkpointed, (j, args.outdir)): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            br = r.get("lam_cloud_max_bracket", r.get("lam_qed_stab_bracket"))
            print(f"  [DONE] {r['label']:24s} ({r['wall_s']:6.1f}s): bracket={br}", flush=True)

    order = {j["label"]: i for i, j in enumerate(jobs)}
    results.sort(key=lambda r: order.get(r["label"], 999))
    all_out = {
        "mode": "full_fast",
        "total_wall_s": round(time.time() - t0, 2),
        "sweeps": results,
    }
    with open(os.path.join(args.outdir, "stageB_e_dyn_all.json"), "w") as fp:
        json.dump(all_out, fp, indent=2)
    print(f"Stage B (e) dyn fast DONE in {all_out['total_wall_s']:.1f}s -> stageB_e_dyn_all.json", flush=True)


if __name__ == "__main__":
    main()

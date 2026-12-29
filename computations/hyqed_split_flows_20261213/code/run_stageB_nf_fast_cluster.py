#!/usr/bin/env python3
"""Fast checkpointed cluster driver for Stage B (e) frozen & Stage B (f) NambuFine profiles.

Avoids the two bottlenecks of the initial batch scripts:
  1. Uses as_completed() and saves part_nf_<group>_<label>.json immediately after each job.
  2. Skips stalling below-threshold Newton runs and multi-hour full-K=14 NambuFine Hessians
     (linear stability is verified independently by BdG and verify_stageB_below_and_friedel.py).
Computes all K=14 above-threshold NambuFine profiles (h=0.25 and h=0.125), singular-mode Z(x),
microscopic flavor charge 2*Q_f(x), quartic checks, c != 0 checks (w=0, 2), and pinned-IR checks.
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

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import bdg_split as bs
import run_stageB_f_cluster as rbf
import run_stageB_e_frozen_cluster as rbe

S0_CONT = 0.3135855777026853


def build_fast_jobs():
    e_jobs = []
    # 1. Stage B (e) frozen above-threshold dense scan (84..180 deg, h=0.25, K=14, with Z(x) and Qf(x))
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
        e_jobs.append({
            "label": f"nf_d{int(dth):03d}_h25", "dtheta_deg": dth,
            "xmax": xm, "h": 0.25, "K": 14, "rho_init": ri,
            "do_hess_zero": False, "do_hess_sol": False, "do_qf": True,
        })
    # Fine h=0.125 cross-checks at key angles
    for dth, xm, ri in [(90.0, 42.0, 18.0), (100.0, 34.0, 10.5), (120.0, 30.0, 6.2), (150.0, 28.0, 4.0), (180.0, 28.0, 3.55)]:
        e_jobs.append({
            "label": f"nf_d{int(dth):03d}_h125", "dtheta_deg": dth,
            "xmax": xm, "h": 0.125, "K": 14, "rho_init": ri,
            "do_hess_zero": False, "do_hess_sol": False, "do_qf": True,
        })
    # Quartic checks at 120 deg
    for q in [1.0, 10.0]:
        e_jobs.append({
            "label": f"nf_d120_q{int(q)}_h25", "dtheta_deg": 120.0, "quart": q,
            "xmax": 30.0, "h": 0.25, "K": 14, "rho_init": 6.5,
            "do_hess_zero": False, "do_hess_sol": False, "do_qf": True,
        })
    # c != 0 (w = 0, w = 2) checks at 120, 150, 180 deg (use K=10 for quick Hessian + collapse)
    for dth in [120.0, 150.0, 180.0]:
        for w in [0, 2]:
            e_jobs.append({
                "label": f"nf_d{int(dth):03d}_w{w}_h25", "dtheta_deg": dth, "w": w,
                "xmax": 22.0, "h": 0.25, "K": 10, "rho_init": 5.0,
                "do_hess_zero": True, "do_hess_sol": False, "do_qf": False,
            })

    # 2. Stage B (f) partially-split NambuFine profiles (k/N in {3/4, 1/2, 1/4} + dense scan)
    f_jobs = []
    for quart, ri in [(0.0, 5.7), (1.0, 5.8), (10.0, 6.2)]:
        f_jobs.append({
            "label": f"nf_f075_q{int(quart)}_h25", "frac_split": 0.75, "quart": quart,
            "xmax": 34.0, "h": 0.25, "K": 14, "rho_init": ri,
            "do_hess_zero": False, "do_hess_sol": False, "do_Z": (quart == 0.0),
        })
    f_jobs.append({
        "label": "nf_f075_q0_h125", "frac_split": 0.75, "quart": 0.0,
        "xmax": 30.0, "h": 0.125, "K": 14, "rho_init": 5.7, "do_Z": True,
    })
    for quart, ri in [(0.0, 16.0), (1.0, 16.2), (10.0, 17.0)]:
        f_jobs.append({
            "label": f"nf_f050_q{int(quart)}_h25", "frac_split": 0.50, "quart": quart,
            "xmax": 50.0, "h": 0.25, "K": 14, "rho_init": ri,
            "do_hess_zero": False, "do_hess_sol": False, "do_Z": (quart == 0.0),
        })
    f_jobs.append({
        "label": "nf_f050_q0_h125", "frac_split": 0.50, "quart": 0.0,
        "xmax": 46.0, "h": 0.125, "K": 14, "rho_init": 16.0, "do_Z": True,
    })
    s38 = float(bs.continuum_conformal_root(0.375))
    for xmax, ri in [(30.0, 10.0), (50.0, 25.0)]:
        f_jobs.append({
            "label": f"nf_f025_pinned_xm{int(xmax)}", "frac_split": 0.25, "quart": 0.0,
            "xmax": xmax, "h": 0.25, "K": 14, "rho_init": ri, "s_right_pin": s38,
            "do_hess_zero": False, "do_hess_sol": False,
        })
    for f, xm, ri in [
        (0.45, 85.0, 50.0), (0.46, 75.0, 34.0), (0.48, 60.0, 22.0),
        (0.55, 42.0, 11.5), (0.60, 36.0, 9.0), (0.65, 34.0, 7.5),
        (0.85, 30.0, 4.6), (1.00, 28.0, 3.6),
    ]:
        f_jobs.append({
            "label": f"nf_scan_f{int(round(f*1000)):04d}_h25", "frac_split": f, "quart": 0.0,
            "xmax": xm, "h": 0.25, "K": 14, "rho_init": ri,
        })
    for f, xm, ri in [(0.48, 56.0, 22.0), (0.60, 36.0, 9.0)]:
        f_jobs.append({
            "label": f"nf_scan_f{int(round(f*1000)):04d}_h125", "frac_split": f, "quart": 0.0,
            "xmax": xm, "h": 0.125, "K": 14, "rho_init": ri,
        })
    return e_jobs, f_jobs


def _dispatch(item):
    group, job = item
    if group == "e":
        res = rbe.run_nambu_un_case(job)
    elif group == "f":
        res = rbf.run_nambu_partial_case(job)
    else:
        raise ValueError(group)
    res["group"] = group
    return group, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--outdir", type=str, default=HERE)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.outdir, exist_ok=True)
    e_jobs, f_jobs = build_fast_jobs()
    items = [("e", j) for j in e_jobs] + [("f", j) for j in f_jobs]
    # Schedule heaviest (h=0.125, large xmax) first for best load balance across 16 cores
    items.sort(key=lambda it: -(it[1].get("xmax", 30.0) / it[1].get("h", 0.25)))
    print(f"Stage B NF fast: {len(e_jobs)} Stage B(e) + {len(f_jobs)} Stage B(f) = {len(items)} jobs on {args.workers} workers", flush=True)

    e_res, f_res = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_dispatch, it): it for it in items}
        for fut in as_completed(futs):
            group, r = fut.result()
            if group == "e":
                e_res.append(r)
            else:
                f_res.append(r)
            p_path = os.path.join(args.outdir, f"part_nf_{group}_{r['label']}.json")
            with open(p_path, "w") as fp:
                json.dump(r, fp, indent=2)
            q_str = ""
            if "flavor_charge" in r:
                fc = r["flavor_charge"]
                q_str = f" Q={fc['Q_pair_total_box']:+.5f}(ex={fc['dQ_friedel_exact']:+.5f})"
            print(
                f"  [NF-{group}] {r['label']:24s} ({r['wall_s']:5.1f}s): res={r['res']:.1e} "
                f"s_end={r['s_end']:.5f} rh={r['rho_half']}{q_str}",
                flush=True,
            )

    e_order = {j["label"]: i for i, j in enumerate(e_jobs)}
    f_order = {j["label"]: i for i, j in enumerate(f_jobs)}
    e_res.sort(key=lambda r: e_order.get(r["label"], 999))
    f_res.sort(key=lambda r: f_order.get(r["label"], 999))

    out = {
        "total_wall_s": round(time.time() - t0, 2),
        "stageB_e_nambu": e_res,
        "stageB_f_nambu": f_res,
    }
    with open(os.path.join(args.outdir, "stageB_nf_fast_all.json"), "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"Stage B NF fast DONE in {out['total_wall_s']:.1f}s -> stageB_nf_fast_all.json", flush=True)


if __name__ == "__main__":
    main()

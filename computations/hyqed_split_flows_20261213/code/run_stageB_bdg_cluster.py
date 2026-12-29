#!/usr/bin/env python3
"""Fast parallel cluster driver for ALL Stage B staggered BdG jobs (Stage B (f) + Stage B (e) frozen).

Runs all 14 Stage B (f) partially-split BdG jobs (with include_higgs=True full static gauge Hessians!)
and all 18 Stage B (e) frozen-holonomy U(N)-family BdG jobs (threshold scan, flows 95..180 deg at
h=0.10 and h=0.05, ODE/exact BC flows, and microscopic flavor_charge_density) using as_completed()
with immediate per-job checkpointing (part_bdg_*.json).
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

import run_stageB_f_cluster as rbf
import run_stageB_e_frozen_cluster as rbe


def _dispatch(item):
    group, job = item
    if group == "f":
        res = rbf.run_bdg_partial_case(job)
    elif group == "e":
        res = rbe.run_bdg_un_case(job)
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
    _, f_bdg = rbf.build_jobs("full")
    _, e_bdg = rbe.build_jobs("full")
    # Put heaviest (h=0.05 and gauge Hessian) jobs first so they start immediately on free cores
    items = [("f", j) for j in f_bdg] + [("e", j) for j in e_bdg]
    items.sort(key=lambda it: (0 if it[1].get("h", 0.1) <= 0.06 else 1, 0 if it[1].get("do_gauge", False) else 1))
    print(f"Stage B BdG combined: {len(f_bdg)} Stage B(f) + {len(e_bdg)} Stage B(e) = {len(items)} jobs on {args.workers} workers", flush=True)

    f_res, e_res = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_dispatch, it): it for it in items}
        for fut in as_completed(futs):
            group, r = fut.result()
            if group == "f":
                f_res.append(r)
            else:
                e_res.append(r)
            p_path = os.path.join(args.outdir, f"part_bdg_{group}_{r['label']}.json")
            with open(p_path, "w") as fp:
                json.dump(r, fp, indent=2)
            extra = ""
            if "gauge_hessian" in r:
                ls = r["gauge_hessian"]["lambda_scan"]
                extra = " Heff(inf)=" + f"{ls['inf']['lowest_effective_holonomy'][0]:+.4f}"
            if "flavor_charge" in r:
                fc = r["flavor_charge"]
                extra += f" Q_cl={fc['Q_cloud_plus_tail']:+.5f}(ex={fc['dQ_friedel_exact']:+.5f})"
            print(
                f"  [BDG-{group}] {r['label']:26s} ({r['wall_s']:5.1f}s): s0_ev0={r['hess_s0_lowest'][0]:+.3e} rh={r.get('rho_half')}{extra}",
                flush=True,
            )

    # Restore original label ordering
    f_order = {j["label"]: i for i, j in enumerate(f_bdg)}
    e_order = {j["label"]: i for i, j in enumerate(e_bdg)}
    f_res.sort(key=lambda r: f_order.get(r["label"], 999))
    e_res.sort(key=lambda r: e_order.get(r["label"], 999))

    out = {
        "total_wall_s": round(time.time() - t0, 2),
        "stageB_f_bdg": f_res,
        "stageB_e_bdg": e_res,
    }
    with open(os.path.join(args.outdir, "stageB_bdg_all.json"), "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"Stage B BdG combined DONE in {out['total_wall_s']:.1f}s -> stageB_bdg_all.json", flush=True)


if __name__ == "__main__":
    main()

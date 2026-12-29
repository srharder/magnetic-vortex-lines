#!/usr/bin/env python3
"""Refinement check (h = 0.125, K = 10) for Stage B (e) dynamical holonomy at Delta_theta = 120 deg.

Refines BOTH branches at Delta_theta = 120 deg from
(h = 0.25, K = 10) to (h = 0.125, K = 10) at identical box sizes (xmax = 24.0 for QED_3 s=0,
xmax = 22.0 for cloud-locked, y^2 eps = e^{-8}), seeded from the converged h = 0.25 profiles in
data/stageB_e_dyn_summary.json and saving incrementally after every point:
  - Worker 1: QED_3 (s = 0) branch at lam in {0.075, 0.080} (+ 0.085 if needed) -> brackets (lam/y^2)_crit^QED.
  - Worker 2: Cloud-locked branch at lam in {0.01, 0.080, 0.090, 0.095} with fresh K_coarse=4 Jacobians
              -> confirms coexistence directly at h = 0.125 and gives the h = 0.125 continuation lower bound.

Writes computations/hyqed_split_flows_20261213/data/stageB_e_dyn_h125.json.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

signal.alarm(2400)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(HERE, "..", "data"))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import nambu_riccati_split as nr
import run_stageB_e_dyn_cluster as rbd
import run_stageB_e_dyn_qed_high_angle as rbh


def _seed_from_record(g, rec):
    Y = np.zeros((3, g.n))
    rs = np.asarray(rec["rho_sample"], dtype=float)
    Y[0] = np.interp(g.x, rs, np.asarray(rec["a_sample"], dtype=float))
    Y[1] = np.interp(g.x, rs, np.asarray(rec["s_sample"], dtype=float))
    Y[2] = np.interp(g.x, rs, np.asarray(rec["U_sample"], dtype=float))
    Y[0, 0] = 0.5
    Y[1, 0] = 0.0
    Y[2, 0] = 0.0
    return Y


def _save_partial(tag, payload):
    p = os.path.join(DATA_DIR, f"_tmp_stageB_h125_{tag}.json")
    with open(p, "w") as fp:
        json.dump(payload, fp, indent=2)


def run_qed_120_h125():
    t0 = time.time()
    d = json.load(open(os.path.join(DATA_DIR, "stageB_e_dyn_summary.json")))
    q120 = [s for s in d["qed_sweeps"] if s["dtheta_deg"] == 120.0][0]
    seed_rec = min(q120["records"], key=lambda r: abs(r["lam"] - 0.0806))

    dth_deg = 120.0
    dth = float(np.deg2rad(dth_deg))
    xmax, h, K = 24.0, 0.125, 10
    records = []

    g_init = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=0.075, xmin=-8.0, xmax=xmax, h=h, K=K, pad=8.0)
    T_prev = _seed_from_record(g_init, seed_rec)
    T_prev[1] = 0.0
    t_j = time.time()
    J_reuse = g_init.jac_coarse(T_prev, ids=(0, 2), K_coarse=4)
    print(f"  [QED 120 h=0.125] initial K_coarse=4 Jacobian built in {time.time()-t_j:.1f}s", flush=True)

    def _eval_lam(lam, T_start, J_use):
        t1 = time.time()
        g = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=lam, xmin=-8.0, xmax=xmax, h=h, K=K, pad=8.0)
        T, hist, J_out = g.newton(T_start, ids=(0, 2), J=J_use.copy(), tol=1e-8, maxit=22, refresh_every=0)
        res = float(hist[-1])
        pe = rbh._pairing_eigs(g, T, n_eigs=3) if res < 1e-6 else None
        ev0 = pe["lowest_eigs"][0] if pe else None
        rec = {
            "dtheta_deg": dth_deg, "lam": lam, "h": h, "K": K, "xmax": xmax,
            "res": res, "n_it": len(hist) - 1,
            "a_end": float(T[0, -1]), "U_end": float(T[2, -1]), "U_min": float(np.min(T[2])),
            "pairing_hess_s0": pe, "wall_s": round(time.time() - t1, 2),
        }
        print(f"  [QED 120 h=0.125] lam={lam:.5f} res={res:.2e} nit={rec['n_it']:2d} a_end={rec['a_end']:.5f} ev0={ev0} ({rec['wall_s']:.0f}s)", flush=True)
        return rec, T, J_out

    for lam in [0.075, 0.080]:
        rec, T_out, J_out = _eval_lam(lam, T_prev, J_reuse)
        records.append(rec)
        _save_partial("qed", records)
        if rec["res"] < 1e-6:
            T_prev = T_out.copy()
            J_reuse = J_out.copy()

    # Step once more only if no sign change yet
    valid = [r for r in records if r["res"] < 1e-6 and r["pairing_hess_s0"] is not None]
    poss = [r for r in valid if r["pairing_hess_s0"]["lowest_eigs"][0] > 0]
    if not poss:
        rec, T_out, J_out = _eval_lam(0.085, T_prev, J_reuse)
        records.append(rec)
        _save_partial("qed", records)

    valid = [r for r in records if r["res"] < 1e-6 and r["pairing_hess_s0"] is not None]
    negs = [r["lam"] for r in valid if r["pairing_hess_s0"]["lowest_eigs"][0] < 0]
    poss = [r["lam"] for r in valid if r["pairing_hess_s0"]["lowest_eigs"][0] > 0]
    bracket = [max(negs), min(poss)] if (negs and poss) else None
    records.sort(key=lambda r: r["lam"])
    return {
        "label": "qed_d120_h125_K10",
        "dtheta_deg": dth_deg, "h": h, "K": K, "xmax": xmax,
        "lam_qed_stab_bracket": bracket,
        "records": records,
        "wall_s": round(time.time() - t0, 2),
    }


def run_cloud_120_h125():
    t0 = time.time()
    d = json.load(open(os.path.join(DATA_DIR, "stageB_e_dyn_summary.json")))
    c120 = [s for s in d["cloud_sweeps"] if s["dtheta_deg"] == 120.0][0]
    seed_01 = min(c120["records"], key=lambda r: abs(r["lam"] - 0.01))
    seed_10 = min(c120["records"], key=lambda r: abs(r["lam"] - 0.10))

    dth_deg = 120.0
    dth = float(np.deg2rad(dth_deg))
    xmax, h, K = 22.0, 0.125, 10
    records = []

    g0 = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=0.080, xmin=-8.0, xmax=xmax, h=h, K=K, pad=8.0)
    T_prev = _seed_from_record(g0, seed_10)

    # Fresh K_coarse=4 Jacobian at each coexistence-region step (0.080, 0.090, 0.095)
    for lam in [0.080, 0.090, 0.095]:
        t1 = time.time()
        g = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=lam, xmin=-8.0, xmax=xmax, h=h, K=K, pad=8.0)
        J = g.jac_coarse(T_prev, ids=(0, 1, 2), K_coarse=4, use_fine=False)
        T, hist, _ = g.newton(T_prev, ids=(0, 1, 2), J=J, tol=1e-8, maxit=25, refresh_every=0)
        rec = rbd._summarize_dyn_state(g, T, dth_deg, lam, hist, time.time() - t1, do_diag=(hist[-1] < 1e-6))
        records.append(rec)
        _save_partial("cloud", records)
        print(
            f"  [CLOUD 120 h=0.125] lam={lam:.4f} [{rec['phase']}] res={rec['res']:.2e} nit={rec['n_it']:2d} "
            f"a_max={rec['a_max']:.5f} rh={rec['rho_half']} Qf={rec.get('Q_pair_total_box')} ({rec['wall_s']:.0f}s)",
            flush=True,
        )
        if rec["phase"] == "cloud_locked" and rec["res"] < 1e-6:
            T_prev = T.copy()
        else:
            break

    records.sort(key=lambda r: r["lam"])
    ok = [r["lam"] for r in records if r["phase"] == "cloud_locked" and r["res"] < 1e-6]
    fail = [r["lam"] for r in records if not (r["phase"] == "cloud_locked" and r["res"] < 1e-6)]
    bracket = [max(ok), min(fail)] if (ok and fail) else None
    return {
        "label": "cloud_d120_h125_K10",
        "dtheta_deg": dth_deg, "h": h, "K": K, "xmax": xmax,
        "lam_cloud_converged_lower_bound": max(ok) if ok else None,
        "lam_cloud_stall_bracket": bracket,
        "records": records,
        "wall_s": round(time.time() - t0, 2),
    }


def main():
    t0 = time.time()
    _gw = nr.NambuFine([(("normal", 0.0, np.deg2rad(120.0)), 1.0)], w=1, alpha=0.5, lam=1.0, xmin=-4.0, xmax=4.0, h=0.5, K=4, pad=4.0)
    _Yw = np.zeros((3, _gw.n)); _Yw[0] = 0.55; _Yw[1] = 0.1; _Yw[2] = 0.05
    _gw.source(_Yw, return_qf=True)

    with ProcessPoolExecutor(max_workers=2) as ex:
        fq = ex.submit(run_qed_120_h125)
        fc = ex.submit(run_cloud_120_h125)
        qed_res = fq.result()
        cloud_res = fc.result()

    out = {
        "total_wall_s": round(time.time() - t0, 2),
        "qed_120_h125": qed_res,
        "cloud_120_h125": cloud_res,
    }
    path = os.path.join(DATA_DIR, "stageB_e_dyn_h125.json")
    with open(path, "w") as fp:
        json.dump(out, fp, indent=2)
    # Clean temporary checkpoints once full output is written
    for tag in ("qed", "cloud"):
        tp = os.path.join(DATA_DIR, f"_tmp_stageB_h125_{tag}.json")
        if os.path.exists(tp):
            os.remove(tp)
    print(f"Saved {path} in {out['total_wall_s']:.1f}s")
    print("QED 120 h=0.125 bracket:", qed_res["lam_qed_stab_bracket"])
    print("CLOUD 120 h=0.125 lower bound / stall bracket:", cloud_res["lam_cloud_converged_lower_bound"], cloud_res["lam_cloud_stall_bracket"])


if __name__ == "__main__":
    main()

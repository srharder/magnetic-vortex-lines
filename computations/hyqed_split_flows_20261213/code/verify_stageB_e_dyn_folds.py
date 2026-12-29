#!/usr/bin/env python3
"""Save clean use_fine=True cloud_100 sweep and verified fold/box-size records into data/stageB_e_dyn_folds.json."""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

signal.alarm(900)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(HERE, "..", "data"))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import nambu_riccati_split as nr
import run_stageB_e_dyn_cluster as rbd
import run_stageB_e_dyn_qed_high_angle as rbh

S0_CONT = 0.3135855777026853


def run_cloud_100_compact():
    t0 = time.time()
    dth_deg = 100.0
    dth = float(np.deg2rad(dth_deg))
    xmax, h, K = 26.0, 0.25, 10
    g0 = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=1.0, xmin=-8.0, xmax=xmax, h=h, K=K, pad=8.0)
    Y0 = np.zeros((3, g0.n)); Y0[0] = 0.5
    Y0[1] = S0_CONT / (1.0 + np.exp(-(g0.x - 8.3))); Y0[1, 0] = 0.0
    J0 = g0.jac_coarse(Y0, ids=(1,), K_coarse=4, use_fine=True)
    T_prev, hist0, _ = g0.newton(Y0, ids=(1,), J=J0, tol=1e-10, maxit=25, refresh_every=0)
    records = []
    # Use K_coarse=4 NambuGrid (4x faster!) from the converged use_fine=True frozen seed!
    for lam in [1e-4, 3e-4, 6e-4, 7.75e-4, 1.0e-3]:
        t1 = time.time()
        g = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=lam, xmin=-8.0, xmax=xmax, h=h, K=K, pad=8.0)
        J = g.jac_coarse(T_prev, ids=(0, 1, 2), K_coarse=4, use_fine=False)
        T, hist, _ = g.newton(T_prev, ids=(0, 1, 2), J=J, tol=1e-8, maxit=28, refresh_every=10, refresh_K_coarse=4)
        rec = rbd._summarize_dyn_state(g, T, dth_deg, lam, hist, time.time() - t1, do_diag=True)
        records.append(rec)
        print(f"  [cloud_100] lam={lam:.3e} [{rec['phase']}] res={rec['res']:.1e} a_max={rec['a_max']:.4f} rh={rec['rho_half']} Qfl={rec.get('Q_pair_total_box')} ({rec['wall_s']:.0f}s)", flush=True)
        if rec["phase"] == "cloud_locked" and rec["res"] < 1e-5:
            T_prev = T.copy()
        else:
            break
    ok = [r["lam"] for r in records if r["phase"] == "cloud_locked" and r["res"] < 1e-5]
    fail = [r["lam"] for r in records if not (r["phase"] == "cloud_locked" and r["res"] < 1e-5)]
    bracket = [max(ok), min(fail)] if (ok and fail) else None
    return {
        "label": "cloud_d100_h25_K10_clean",
        "dtheta_deg": 100.0, "h": h, "K": K, "xmax": xmax,
        "frozen_seed_rh": rbd._half_radius(g0.x, T_prev[1]),
        "lam_cloud_max_bracket": bracket,
        "records": records, "wall_s": round(time.time() - t0, 2),
    }


def run_qed135_xm38():
    t0 = time.time()
    rows = []
    T_prev = None
    for lam in [2.0, 3.5]:
        t1 = time.time()
        g, T, hist = rbh._solve_qed_s0(135.0, lam, xmax=38.0, h=0.25, K=10, Y_init=T_prev)
        res = float(hist[-1])
        pe = rbh._pairing_eigs(g, T, n_eigs=3) if res < 1e-6 else None
        if res < 1e-6:
            T_prev = T.copy()
        rec = {
            "dtheta_deg": 135.0, "lam": lam, "xmax": 38.0, "res": res,
            "a_end": float(T[0, -1]), "U_end": float(T[2, -1]),
            "pair_ev0": pe["lowest_eigs"][0] if pe else None,
            "wall_s": round(time.time() - t1, 2),
        }
        rows.append(rec)
        print(f"  [qed135_xm38] lam={lam:.1f} res={res:.1e} a_end={rec['a_end']:.4f} U_end={rec['U_end']:+.4f} ev0={rec['pair_ev0']} ({rec['wall_s']:.0f}s)", flush=True)
    return {"rows": rows, "wall_s": round(time.time() - t0, 2)}


def main():
    t0 = time.time()
    _gw = nr.NambuFine([(("normal", 0.0, np.deg2rad(120.0)), 1.0)], w=1, alpha=0.5, lam=1.0, xmin=-4.0, xmax=4.0, h=0.5, K=4, pad=4.0)
    _Yw = np.zeros((3, _gw.n)); _Yw[0] = 0.55; _Yw[1] = 0.1; _Yw[2] = 0.05
    _gw.source(_Yw, return_qf=True)

    out = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(run_cloud_100_compact)
        f2 = ex.submit(run_qed135_xm38)
        out["cloud100"] = f1.result()
        out["qed135_xm38"] = f2.result()
    out["total_wall_s"] = round(time.time() - t0, 2)
    path = os.path.join(DATA_DIR, "stageB_e_dyn_folds.json")
    with open(path, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"Saved {path} in {out['total_wall_s']:.1f}s")


if __name__ == "__main__":
    main()

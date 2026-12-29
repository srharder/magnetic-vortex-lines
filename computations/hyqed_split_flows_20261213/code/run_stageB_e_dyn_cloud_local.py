#!/usr/bin/env python3
"""Local Numba-accelerated cloud-locked dynamical-holonomy sweeps for Stage B (e).

Because the coupled (s != 0, U != 0) 4x4 Pade Redheffer step is ~50x faster with Numba than
with the pure-NumPy fallback, this script runs the cloud-locked upward
continuation + bisection of (lambda/y^2)_max^cloud across Delta_theta in {100, 110, 120, 135, 150, 165} deg
on 2 local workers (OMP_NUM_THREADS=1 each), saving per-angle checkpoints after every lambda step.
"""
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

signal.alarm(2650)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(HERE, "..", "data"))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import nambu_riccati_split as nr
import run_stageB_e_dyn_cluster as rbd

S0_CONT = 0.3135855777026853


def run_cloud_angle(spec):
    dth_deg, xmax, rho_init, lams, h, K = spec
    t0 = time.time()
    dth = float(np.deg2rad(dth_deg))
    label = f"cloud_d{int(dth_deg):03d}_h{int(round(h*100)):02d}_K{K}"
    part_path = os.path.join(DATA_DIR, f"part_{label}.json")

    def _save(records, bracket=None, done=False):
        payload = {
            "label": label, "kind": "cloud_sweep", "dtheta_deg": float(dth_deg),
            "h": float(h), "K": int(K), "xmin": -8.0, "xmax": float(xmax),
            "lam_cloud_max_bracket": bracket, "done": done,
            "records": records, "wall_s": round(time.time() - t0, 2),
        }
        with open(part_path, "w") as fp:
            json.dump(payload, fp, indent=2)
        return payload

    # 1. Converged frozen-holonomy seed (use K_coarse=6..8 near threshold to ensure <1e-10 seed)
    g0 = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=1.0, xmin=-8.0, xmax=xmax, h=h, K=K, pad=8.0)
    Y0 = np.zeros((3, g0.n)); Y0[0] = 0.5
    Y0[1] = S0_CONT / (1.0 + np.exp(-(g0.x - rho_init))); Y0[1, 0] = 0.0
    kc_seed = 6 if dth_deg <= 105.0 else 4
    J0 = g0.jac_coarse(Y0, ids=(1,), K_coarse=kc_seed)
    T_prev, hist0, _ = g0.newton(Y0, ids=(1,), J=J0, tol=1e-10, maxit=55, refresh_every=12, refresh_K_coarse=kc_seed)
    print(f"  [{label}] frozen seed res={hist0[-1]:.1e} s_end={T_prev[1,-1]:.5f} rh={rbd._half_radius(g0.x, T_prev[1])}", flush=True)

    # 2. Upward continuation in lambda/y^2 (step smartly with warm-start T_prev)
    records = []
    last_ok_lam, last_ok_T, first_fail_lam = None, None, None
    for lam in lams:
        t1 = time.time()
        g = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=lam, xmin=-8.0, xmax=xmax, h=h, K=K, pad=8.0)
        J = g.jac_coarse(T_prev, ids=(0, 1, 2), K_coarse=4)
        T, hist, _ = g.newton(T_prev, ids=(0, 1, 2), J=J, tol=1e-9, maxit=32, refresh_every=10, refresh_K_coarse=4)
        rec = rbd._summarize_dyn_state(g, T, dth_deg, lam, hist, time.time() - t1, do_diag=True)
        records.append(rec)
        print(
            f"  [{label}] lam={lam:8.2e} [{rec['phase']:13s}] res={rec['res']:.1e} a_max={rec['a_max']:.4f} "
            f"a_end={rec['a_end']:.4f} s_end={rec['s_end']:.5f} U_max={rec['U_abs_max']:.4f} "
            f"Qfl={rec.get('Q_pair_total_box')} ({rec['wall_s']:.0f}s)",
            flush=True,
        )
        _save(records)
        if rec["phase"] == "cloud_locked" and rec["res"] < 1e-6:
            T_prev = T.copy()
            last_ok_lam = lam
            last_ok_T = T.copy()
        else:
            first_fail_lam = lam
            if last_ok_lam is not None:
                break

    # 3. Geometric bisection of (lambda/y^2)_max^cloud
    bracket = None
    if last_ok_lam is not None and first_fail_lam is not None:
        lo, hi, T_lo = last_ok_lam, first_fail_lam, last_ok_T.copy()
        for _ in range(5):
            mid = float(np.sqrt(lo * hi))
            t1 = time.time()
            g = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=mid, xmin=-8.0, xmax=xmax, h=h, K=K, pad=8.0)
            J = g.jac_coarse(T_lo, ids=(0, 1, 2), K_coarse=4)
            T, hist, _ = g.newton(T_lo, ids=(0, 1, 2), J=J, tol=1e-9, maxit=32, refresh_every=10, refresh_K_coarse=4)
            rec = rbd._summarize_dyn_state(g, T, dth_deg, mid, hist, time.time() - t1, do_diag=False)
            rec["bisect"] = True
            records.append(rec)
            if rec["phase"] == "cloud_locked" and rec["res"] < 1e-6:
                lo, T_lo = mid, T.copy()
            else:
                hi = mid
            bracket = [lo, hi]
            print(f"  [{label}] bisect mid={mid:.3e} [{rec['phase']}] res={rec['res']:.1e} a_max={rec['a_max']:.4f} -> [{lo:.3e}, {hi:.3e}]", flush=True)
            _save(records, bracket=bracket)

    records.sort(key=lambda r: r["lam"])
    return _save(records, bracket=bracket, done=True)


def main():
    t0 = time.time()
    specs = [
        # (dth_deg, xmax, rho_init, lams, h, K)
        (120.0, 22.0, 5.25, [1e-2, 1e-1, 3e-1, 1.0, 3.0], 0.25, 10),
        (135.0, 22.0, 4.30, [1e-1, 1.0, 3.0, 10.0, 30.0, 100.0], 0.25, 10),
        (110.0, 24.0, 6.40, [1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0], 0.25, 10),
        (150.0, 22.0, 3.82, [1.0, 10.0, 100.0, 1000.0], 0.25, 10),
        (100.0, 28.0, 10.5, [1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1], 0.25, 10),
        (165.0, 22.0, 3.58, [10.0, 100.0, 1000.0], 0.25, 10),
    ]
    print(f"Running {len(specs)} local Numba cloud-locked sweeps on 2 workers...", flush=True)
    # Warm up JIT once in main process
    _gw = nr.NambuFine([(("normal", 0.0, np.deg2rad(120.0)), 1.0)], w=1, alpha=0.5, lam=1.0, xmin=-4.0, xmax=4.0, h=0.5, K=4, pad=4.0)
    _Yw = np.zeros((3, _gw.n)); _Yw[0] = 0.55; _Yw[1] = 0.1; _Yw[2] = 0.05
    _gw.source(_Yw, return_qf=True)

    sweeps = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(run_cloud_angle, sp): sp for sp in specs}
        for fut in as_completed(futs):
            sw = fut.result()
            sweeps.append(sw)
            print(f"=== DONE {sw['label']} ({sw['wall_s']:.1f}s): bracket={sw['lam_cloud_max_bracket']} ===", flush=True)

    sweeps.sort(key=lambda s: s["dtheta_deg"])
    out = {"total_wall_s": round(time.time() - t0, 2), "sweeps": sweeps}
    path = os.path.join(DATA_DIR, "stageB_e_dyn_cloud_local.json")
    with open(path, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"Saved {path} in {out['total_wall_s']:.1f}s")


if __name__ == "__main__":
    main()

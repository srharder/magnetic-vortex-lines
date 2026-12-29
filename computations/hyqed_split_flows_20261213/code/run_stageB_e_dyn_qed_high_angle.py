#!/usr/bin/env python3
"""Converged QED_3 (s=0) dynamical-holonomy sweeps for high angles Delta_theta in {135, 150, 165} deg.

At large Delta_theta (135..165 deg), the UV current F = -(1 + cos dth)/(4 pi) is small, so the
QED_3 (s=0) solution drifts slowly upward along the quasi-adiabatic F ~ 0, Q ~ 0 manifold
(a(24) ~ 0.64 at 150 deg, lam=10, rather than immediately reaching a=1). Initializing near a=0.5
with K_coarse=8 avoids the a=0.95 basin stall seen in the generic downward sweep, converges to
res <= 1e-8, and computes exact linear pairing stability mu_min^(s)(a_QED, U_QED) + bisection of
(lambda/y^2)_crit^QED.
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
from scipy.linalg import eigh

signal.alarm(1800)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(HERE, "..", "data"))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import nambu_riccati_split as nr


def _pairing_eigs(g, Y_bg, n_eigs=3):
    J = g.jac(Y_bg, ids=(1,), eps=1e-6)
    w = np.exp(-g.x[1:-1])
    H = w[:, None] * J[1:-1, 1:-1]
    Hs = 0.5 * (H + H.T)
    ev = eigh(Hs, np.diag(w), eigvals_only=True)
    return {"lowest_eigs": [float(v) for v in ev[:n_eigs]], "n_neg": int(np.sum(ev < -1e-12))}


def _solve_qed_s0(dth_deg, lam, xmax=24.0, h=0.25, K=10, Y_init=None):
    dth = float(np.deg2rad(dth_deg))
    g = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=lam, xmin=-8.0, xmax=xmax, h=h, K=K, pad=8.0)
    if Y_init is None:
        # Start gently from a=0.5 (linear UV perturbation scaled by current)
        Y = np.zeros((3, g.n))
        amp = min(0.25, 0.35 * (1.0 + np.cos(dth)))
        r_sc = max(1.0 / lam, 0.2)
        u = (g.r / r_sc) ** 2
        Y[0] = 0.5 + amp * u / (1.0 + u)
        Y[0, 0] = 0.5
    else:
        Y = Y_init.copy()
        Y[1] = 0.0
    J = g.jac_coarse(Y, ids=(0, 2), K_coarse=8)
    T, hist, _ = g.newton(Y, ids=(0, 2), J=J, tol=1e-9, maxit=35, refresh_every=10, refresh_K_coarse=8)
    if hist[-1] > 1e-6:
        # Retry with exact K Jacobian from current state
        J2 = g.jac_coarse(T, ids=(0, 2), K_coarse=K)
        T2, hist2, _ = g.newton(T, ids=(0, 2), J=J2, tol=1e-9, maxit=20, refresh_every=20)
        if hist2[-1] < hist[-1]:
            T, hist = T2, hist2
    return g, T, hist


def run_angle_sweep(spec):
    dth_deg, lams, xmax = spec
    t0 = time.time()
    records = []
    # Sweep UPWARD from small lam (where a stays near 0.5, easiest continuation!)
    T_prev = None
    last_neg_lam, first_pos_lam, T_last_neg = None, None, None
    for lam in sorted(lams):
        t1 = time.time()
        g, T, hist = _solve_qed_s0(dth_deg, lam, xmax=xmax, h=0.25, K=10, Y_init=T_prev)
        res = float(hist[-1])
        rec = {
            "dtheta_deg": float(dth_deg),
            "lam": float(lam),
            "xmax": float(xmax),
            "h": 0.25,
            "K": 10,
            "res": res,
            "a_max": float(np.max(T[0])),
            "a_end": float(T[0, -1]),
            "U_abs_max": float(np.max(np.abs(T[2]))),
            "U_end": float(T[2, -1]),
            "wall_s": round(time.time() - t1, 2),
        }
        if res < 1e-6:
            T_prev = T.copy()
            src, qf = g.source(T, return_qf=True)
            Z = g.zero_energy_Z(T, kbar=0.0)
            pe = _pairing_eigs(g, T, n_eigs=3)
            rec["int_Q"] = float(np.trapezoid(src[2], g.x))
            rec["int_2Qf"] = float(np.trapezoid(2.0 * qf, g.x))
            rec["th1_end_deg"] = float(np.rad2deg(np.angle(-Z[-1, 0, 0])) % 360.0)
            rec["th2_end_deg"] = float(np.rad2deg(np.angle(np.conj(Z[-1, 1, 1]))) % 360.0)
            rec["pairing_hess_s0"] = pe
            ev0 = pe["lowest_eigs"][0]
            if ev0 < 0.0:
                last_neg_lam = lam
                T_last_neg = T.copy()
            elif ev0 > 0.0 and first_pos_lam is None:
                first_pos_lam = lam
        else:
            ev0 = None
        records.append(rec)
        print(
            f"  [qed_d{int(dth_deg)}] lam={lam:8.2e} res={res:.1e} a_end={rec['a_end']:.4f} "
            f"U_end={rec['U_end']:+.4f} int2Qf={rec.get('int_2Qf')} pair_ev0={ev0} ({rec['wall_s']:.1f}s)",
            flush=True,
        )

    bracket = None
    if last_neg_lam is not None and first_pos_lam is not None:
        lo, hi, T_lo = last_neg_lam, first_pos_lam, T_last_neg.copy()
        for _ in range(5):
            mid = float(np.sqrt(lo * hi))
            t1 = time.time()
            g, T, hist = _solve_qed_s0(dth_deg, mid, xmax=xmax, h=0.25, K=10, Y_init=T_lo)
            res = float(hist[-1])
            rec = {
                "dtheta_deg": float(dth_deg), "lam": mid, "xmax": float(xmax), "h": 0.25, "K": 10,
                "bisect": True, "res": res, "a_end": float(T[0, -1]), "U_end": float(T[2, -1]),
                "wall_s": round(time.time() - t1, 2),
            }
            if res < 1e-6:
                pe = _pairing_eigs(g, T, n_eigs=3)
                rec["pairing_hess_s0"] = pe
                ev0 = pe["lowest_eigs"][0]
                if ev0 < 0.0:
                    lo, T_lo = mid, T.copy()
                else:
                    hi = mid
            else:
                hi = mid
            bracket = [lo, hi]
            records.append(rec)
            print(f"  [qed_d{int(dth_deg)}] bisect mid={mid:.3e} res={res:.1e} ev0={rec.get('pairing_hess_s0',{}).get('lowest_eigs',[None])[0]} -> [{lo:.3e}, {hi:.3e}]", flush=True)
    records.sort(key=lambda r: r["lam"])
    return {
        "label": f"qed_d{int(dth_deg)}_h25_K10_clean",
        "kind": "qed_screen_sweep",
        "dtheta_deg": float(dth_deg),
        "h": 0.25, "K": 10, "xmax": float(xmax),
        "lam_qed_stab_bracket": bracket,
        "records": records,
        "wall_s": round(time.time() - t0, 2),
    }


def main():
    t0 = time.time()
    specs = [
        (135.0, [1e-2, 1e-1, 1.0, 10.0, 100.0], 24.0),
        (150.0, [1e-1, 1.0, 10.0, 100.0, 1000.0], 24.0),
        (165.0, [1.0, 10.0, 100.0, 1000.0], 24.0),
    ]
    print("Running clean upward-continuation QED_3 (s=0) sweeps for 135, 150, 165 deg on 2 workers...", flush=True)
    sweeps = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(run_angle_sweep, sp): sp for sp in specs}
        for fut in as_completed(futs):
            sw = fut.result()
            sweeps.append(sw)
            print(f"=== DONE {sw['label']} ({sw['wall_s']:.1f}s): bracket={sw['lam_qed_stab_bracket']} ===", flush=True)
    sweeps.sort(key=lambda s: s["dtheta_deg"])
    out = {"total_wall_s": round(time.time() - t0, 2), "sweeps": sweeps}
    path = os.path.join(DATA_DIR, "stageB_e_dyn_qed_high_angle.json")
    with open(path, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"Saved {path} in {out['total_wall_s']:.1f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Targeted local verification checks for Stage B (e):
1. Clean below-threshold linear stability & collapse check (Delta_theta in {75, 80, 82, 83, 84, 85} deg)
   using exact NambuFine K=14 Jacobian at s=0 (avoiding the K_coarse=4 NambuGrid threshold shift).
2. Direct comparison of microscopic U(1)_j flavor charge density (NambuFine 2*Q_f(x)) against the
   exact zero-energy singular-mode Friedel profile
     Q_j^Friedel(r) = -(1/pi) arctan( sin(dth) sinh^2 I(r) / (1 + 2 sin^2(dth/2) sinh^2 I(r)) )
   and its derivative dQ_j^Friedel / drho ~ (y^2 r)^{-2 s_0}, at Delta_theta in {100, 120, 150} deg.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import json
import signal
import sys
import time
import numpy as np
from scipy.linalg import eigh

signal.alarm(900)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(HERE, "..", "data"))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import nambu_riccati_split as nr

S0_CONT = 0.3135855777026853


def friedel_Q_profile(dth_rad, I_arr):
    """Exact zero-energy singular-mode Friedel integrated charge Q_j^Friedel(I(r))."""
    sh2 = np.sinh(I_arr) ** 2
    s_half2 = np.sin(0.5 * dth_rad) ** 2
    num = np.sin(dth_rad) * sh2
    den = 1.0 + 2.0 * s_half2 * sh2
    return -(1.0 / np.pi) * np.arctan2(num, den)


def check_friedel_profile():
    print("=== 1. Microscopic 2*Q_f(x) vs exact zero-energy Friedel profile Q_j^Friedel(I(r)) ===", flush=True)
    rows = []
    for dth_deg, xmax, ri in [(100.0, 34.0, 10.5), (120.0, 30.0, 6.2), (150.0, 28.0, 4.0)]:
        t0 = time.time()
        dth = float(np.deg2rad(dth_deg))
        g = nr.NambuFine(
            [(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=1.0,
            quart=0.0, M=0.0, xmin=-8.0, xmax=xmax, h=0.25, K=14, pad=8.0,
        )
        Y = np.zeros((3, g.n)); Y[0] = 0.5
        Y[1] = S0_CONT / (1.0 + np.exp(-(g.x - ri)))
        Y[1, 0] = 0.0
        J0 = g.jac_coarse(Y, ids=(1,), K_coarse=4)
        T, hist, _ = g.newton(Y, ids=(1,), J=J0, tol=1e-11, maxit=50, refresh_every=10, refresh_K_coarse=4)
        s = T[1]
        _, qf = g.source(T, return_qf=True)
        q_pair = 2.0 * qf  # per Yukawa pair dQ_j / drho
        q_cum = np.zeros(g.n)
        q_cum[1:] = np.cumsum(0.5 * (q_pair[:-1] + q_pair[1:]) * g.h)

        # Exact zero-energy Friedel profile from I(r) = int s drho
        I_cum = np.zeros(g.n)
        I_cum[1:] = np.cumsum(0.5 * (s[:-1] + s[1:]) * g.h)
        Q_fr = friedel_Q_profile(dth, I_cum)
        dQ_fr = np.gradient(Q_fr, g.h)

        idx_h = int(np.where(s >= 0.5 * S0_CONT)[0][0])
        rh = float(g.x[idx_h - 1] + (0.5 * S0_CONT - s[idx_h - 1]) / (s[idx_h] - s[idx_h - 1]) * g.h)

        # Compare tail ratio q_pair / dQ_fr in the IR (rh + 5 .. xmax - 3)
        mt = (g.x >= rh + 5.0) & (g.x <= xmax - 3.0) & (np.abs(q_pair) > 1e-8)
        tail_ratio_mean = float(np.mean(q_pair[mt] / dQ_fr[mt]))
        tail_ratio_max_dev = float(np.max(np.abs(q_pair[mt] / dQ_fr[mt] - 1.0)))
        q_tail_exp = float(-np.polyfit(g.x[mt], np.log(np.abs(q_pair[mt])), 1)[0])
        fr_tail_exp = float(-np.polyfit(g.x[mt], np.log(np.abs(dQ_fr[mt])), 1)[0])

        dQ_ex = -(0.5 - dth_deg / 360.0)
        q_tot_box = float(q_cum[-1])
        q_tail_est = float(q_pair[-1] / (2.0 * S0_CONT))

        max_cum_diff = float(np.max(np.abs(q_cum - Q_fr)))
        peak_rho_micro = float(g.x[int(np.argmin(q_pair))])
        peak_rho_fr = float(g.x[int(np.argmin(dQ_fr))])

        stride = 2  # every 0.5
        rec = {
            "dtheta_deg": dth_deg,
            "res": float(hist[-1]),
            "rho_half": rh,
            "dQ_friedel_exact": dQ_ex,
            "Q_micro_box": q_tot_box,
            "Q_micro_plus_tail": float(q_tot_box + q_tail_est),
            "Q_friedel_box": float(Q_fr[-1]),
            "rel_err_total_vs_exact": float(abs(q_tot_box + q_tail_est - dQ_ex) / abs(dQ_ex)),
            "max_abs_diff_Qcum_vs_Qfriedel": max_cum_diff,
            "peak_rho_micro": peak_rho_micro,
            "peak_rho_friedel": peak_rho_fr,
            "ir_tail_ratio_micro_over_friedel_mean": tail_ratio_mean,
            "ir_tail_ratio_max_dev_from_1": tail_ratio_max_dev,
            "q_micro_tail_exp": q_tail_exp,
            "q_friedel_tail_exp": fr_tail_exp,
            "rho_sample": [round(float(v), 3) for v in g.x[::stride]],
            "q_micro_sample": [round(float(v), 8) for v in q_pair[::stride]],
            "q_friedel_sample": [round(float(v), 8) for v in dQ_fr[::stride]],
            "Qcum_micro_sample": [round(float(v), 7) for v in q_cum[::stride]],
            "Qcum_friedel_sample": [round(float(v), 7) for v in Q_fr[::stride]],
            "wall_s": round(time.time() - t0, 2),
        }
        rows.append(rec)
        print(
            f"  dth={dth_deg:5.1f} ({rec['wall_s']:4.1f}s): rh={rh:.3f} Q_tot+tail={q_tot_box+q_tail_est:+.6f} (ex={dQ_ex:+.6f}, rel={rec['rel_err_total_vs_exact']:.1e}) "
            f"| max|Q_mic-Q_Fr|={max_cum_diff:.4f} | IR tail ratio={tail_ratio_mean:.4f} (exp mic={q_tail_exp:.4f}, Fr={fr_tail_exp:.4f}, 2s0={2*S0_CONT:.4f})",
            flush=True,
        )
    return rows


def check_below_threshold():
    print("\n=== 2. Clean below-threshold linear stability & collapse check (NambuFine, K=12, xmax=32) ===", flush=True)
    rows = []
    # Use xmax=32, K=12 (n=161, 1 full jac ~ 60s) and reuse J0 without refreshes for collapse tests!
    for dth_deg, xmax in [(75.0, 32.0), (80.0, 32.0), (82.0, 32.0), (83.0, 36.0), (85.0, 36.0)]:
        t0 = time.time()
        dth = float(np.deg2rad(dth_deg))
        g = nr.NambuFine(
            [(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=1.0,
            quart=0.0, M=0.0, xmin=-8.0, xmax=xmax, h=0.25, K=12, pad=8.0,
        )
        Y0 = np.zeros((3, g.n)); Y0[0] = 0.5
        J0 = g.jac(Y0, ids=(1,), eps=1e-6)
        w = np.exp(-g.x[1:-1])
        H = w[:, None] * J0[1:-1, 1:-1]
        Hs = 0.5 * (H + H.T)
        ev = eigh(Hs, np.diag(w), eigvals_only=True)
        n_neg = int(np.sum(ev < -1e-12))

        collapse = {}
        if dth_deg <= 83.0:
            for tag, amp, r0 in [("small_seed_0p05", 0.05, 10.0), ("cloud_seed_s0", S0_CONT, 14.0)]:
                Yi = Y0.copy()
                Yi[1] = amp / (1.0 + np.exp(-(g.x - r0)))
                Yi[1, 0] = 0.0
                # Start from exact J0 (for small seed) or damped Broyden (no expensive full refresh!)
                T, hist, _ = g.newton(Yi, ids=(1,), J=J0.copy(), tol=1e-11, maxit=45, refresh_every=0)
                collapse[tag] = {
                    "res": float(hist[-1]),
                    "n_it": len(hist) - 1,
                    "s_max_abs": float(np.max(np.abs(T[1]))),
                    "s_end": float(T[1, -1]),
                }
        rec = {
            "dtheta_deg": dth_deg,
            "cos_dtheta": float(np.cos(dth)),
            "xmax": xmax,
            "h": 0.25,
            "K": 12,
            "s0_lowest_eigs": [float(v) for v in ev[:4]],
            "s0_n_neg": n_neg,
            "collapse_tests": collapse,
            "wall_s": round(time.time() - t0, 2),
        }
        rows.append(rec)
        c_str = ""
        if collapse:
            c_str = " | " + ", ".join(f"{k}: smax={v['s_max_abs']:.2e}(res={v['res']:.1e})" for k, v in collapse.items())
        print(f"  dth={dth_deg:4.1f} (cos={np.cos(dth):+.4f}, xm={xmax:4.0f}, {rec['wall_s']:4.1f}s): ev0={ev[0]:+.5f} (neg={n_neg}){c_str}", flush=True)
    return rows


def main():
    t0 = time.time()
    out = {
        "friedel_comparison": check_friedel_profile(),
        "below_threshold": check_below_threshold(),
        "total_wall_s": round(time.time() - t0, 2),
    }
    path = os.path.join(DATA_DIR, "stageB_below_and_friedel.json")
    with open(path, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"\nSaved {path} in {out['total_wall_s']:.1f}s")


if __name__ == "__main__":
    main()

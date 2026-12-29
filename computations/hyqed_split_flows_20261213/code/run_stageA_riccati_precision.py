#!/usr/bin/env python3
"""Stage A independent precision cross-checks with Richardson-extrapolated matrix Riccati (NambuFine).

Supplements run_stageA_riccati.py and the staggered BdG cluster runs (run_stageA_cluster.py) with:
  1. Angular-momentum cutoff convergence K in {10, 14, 18, 24} at h = 0.125, xmin = -8;
  2. Deep tube-radius scan xmin in {-4, -6, -8, -10, -12, -16, -24, -40} (h = 0.25, K = 14) and
     direct Neumann UV BC Phi'(epsilon) = 0 check of the exact 2D s-wave epsilon -> 0 limit;
  3. Wide-box (xmax = 32, h = 0.125, K = 14) two-exponent IR asymptotics
     s_inf - s(r) = C_Phi (y^2 r)^{-(Delta_Phi - 1)} + C_cl (y^2 r)^{-1}
     for lambda_4/y^2 in {0, 1, 10}, plus direct measurement of NambuFine's discrete conformal
     exponent alpha_zero(h, K) at h in {0.25, 0.125, 0.0625}.

Saves results to computations/hyqed_split_flows_20261213/data/stageA_riccati_precision.json.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import json
import signal
import sys
import time
import numpy as np
from scipy.optimize import curve_fit

signal.alarm(2700)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(HERE, "..", "data"))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import nambu_riccati_split as nr

S0_CONT = 0.3135855777026853


class NambuFineNeumannUV(nr.NambuFine):
    """NambuFine with Neumann UV BC d(Phi)/dr = 0 at xmin (exact epsilon -> 0 limit of Dirichlet tube)."""

    def residual(self, Y, src=None, s_left=0.0, s_right_pin=None, a_right_pin=None):
        R = super().residual(Y, src=src, s_left=s_left, s_right_pin=s_right_pin, a_right_pin=a_right_pin)
        R[1, 0] = Y[1, 1] * np.exp(-self.h) - Y[1, 0]
        return R


def _half_radius(x, s, s_ref):
    idx = int(np.where(s >= 0.5 * s_ref)[0][0])
    return float(x[idx - 1] + (0.5 * s_ref - s[idx - 1]) / (s[idx] - s[idx - 1]) * (x[idx] - x[idx - 1]))


def run_K_conv():
    rows = []
    for K in [10, 14, 18, 24]:
        t0 = time.time()
        g = nr.NambuFine([(("normal", 0.0, np.pi), 1.0)], w=1, alpha=0.5, lam=1.0,
                         xmin=-8.0, xmax=22.0, h=0.125, K=K, pad=8.0)
        Y = np.zeros((3, g.n)); Y[0] = 0.5; Y[1] = S0_CONT / (1.0 + np.exp(-(g.x - 3.6))); Y[1, 0] = 0.0
        J0 = g.jac_coarse(Y, ids=(1,), K_coarse=4)
        T, hist, _ = g.newton(Y, ids=(1,), J=J0, tol=1e-10, maxit=30, refresh_every=12, refresh_K_coarse=4)
        s = T[1]; rh = _half_radius(g.x, s, S0_CONT)
        rows.append({
            "K": K, "h": 0.125, "res": float(hist[-1]), "rho_half": rh,
            "y2r_half": float(np.exp(rh)), "s_end": float(s[-1]), "wall_s": round(time.time() - t0, 2),
        })
    return rows


def run_deep_tube_and_neumann():
    tube_rows = []
    for xmin in [-4.0, -6.0, -8.0, -10.0, -12.0, -16.0, -24.0, -40.0]:
        t0 = time.time()
        g = nr.NambuFine([(("normal", 0.0, np.pi), 1.0)], w=1, alpha=0.5, lam=1.0,
                         xmin=xmin, xmax=22.0, h=0.25, K=14, pad=8.0)
        Y = np.zeros((3, g.n)); Y[0] = 0.5; Y[1] = S0_CONT / (1.0 + np.exp(-(g.x - 3.4))); Y[1, 0] = 0.0
        J0 = g.jac_coarse(Y, ids=(1,), K_coarse=4)
        T, hist, _ = g.newton(Y, ids=(1,), J=J0, tol=1e-10, maxit=35, refresh_every=12, refresh_K_coarse=4)
        s = T[1]; rh = _half_radius(g.x, s, S0_CONT)
        tube_rows.append({
            "xmin": xmin, "h": 0.25, "K": 14, "res": float(hist[-1]), "rho_half": rh,
            "y2r_half": float(np.exp(rh)), "wall_s": round(time.time() - t0, 2),
        })

    rc = np.array([r["xmin"] for r in tube_rows])
    rh = np.array([r["rho_half"] for r in tube_rows])
    f = lambda x, a, b, c: a + b / (np.abs(x) + c)
    popt, _ = curve_fit(f, rc, rh, p0=[2.8, 7.5, 2.5])
    fit = {
        "formula": "rho_inf + A / (|rho_c| + B)",
        "rho_inf": float(popt[0]), "y2r_inf": float(np.exp(popt[0])),
        "A": float(popt[1]), "B": float(popt[2]),
        "max_abs_err": float(np.max(np.abs(f(rc, *popt) - rh))),
    }

    neumann_rows = []
    for h in [0.25, 0.125]:
        t0 = time.time()
        g = NambuFineNeumannUV([(("normal", 0.0, np.pi), 1.0)], w=1, alpha=0.5, lam=1.0,
                               xmin=-8.0, xmax=22.0, h=h, K=14, pad=8.0)
        Y = np.zeros((3, g.n)); Y[0] = 0.5; Y[1] = S0_CONT / (1.0 + np.exp(-(g.x - 2.9)))
        J0 = g.jac_coarse(Y, ids=(1,), K_coarse=4)
        J0[0, :] = 0.0; J0[0, 0] = -1.0; J0[0, 1] = np.exp(-h)
        T, hist, _ = g.newton(Y, ids=(1,), J=J0, tol=1e-10, maxit=35, refresh_every=0)
        s = T[1]; rh_n = _half_radius(g.x, s, S0_CONT)
        neumann_rows.append({
            "h": h, "K": 14, "res": float(hist[-1]), "rho_half": rh_n,
            "y2r_half": float(np.exp(rh_n)),
            "Phi_at_core_over_y2": float(s[0] * np.exp(-g.x[0])),
            "wall_s": round(time.time() - t0, 2),
        })
    return tube_rows, fit, neumann_rows


def run_ir_tail_and_alpha_zero():
    # Discrete conformal exponent alpha_zero(h, K=14)
    alpha_rows = []
    for h in [0.25, 0.125, 0.0625]:
        g = nr.NambuFine([(("paired", 0.0), 1.0)], w=1, alpha=0.5, lam=1.0,
                         xmin=-6.0, xmax=6.0, h=h, K=14, pad=8.0, pad_s_left=S0_CONT)
        Y0 = np.zeros((3, g.n)); Y0[0] = 0.5; Y0[1] = S0_CONT
        S0 = g.source(Y0)[1]
        mid = g.n // 2
        alphas = [0.90, 0.9091, 0.93, 0.95, 0.97]
        kvals = []
        for a in alphas:
            eps = 1e-8
            Y1 = Y0.copy(); Y1[1] = S0_CONT + eps * np.exp(-a * g.x)
            S1 = g.source(Y1)[1]
            kvals.append(float((S1[mid] - S0[mid]) / (eps * np.exp(-a * g.x[mid]))))
        a_zero = float(np.interp(0.0, kvals[::-1], alphas[::-1]))
        alpha_rows.append({"h": h, "K": 14, "alpha_zero": a_zero})

    # Wide-box xmax=32 IR tail fits for quart in {0, 1, 10} at h=0.125, K=14
    a_h125 = [r["alpha_zero"] for r in alpha_rows if abs(r["h"] - 0.125) < 1e-9][0]
    ir_rows = []
    for quart in [0.0, 1.0, 10.0]:
        t0 = time.time()
        g = nr.NambuFine([(("normal", 0.0, np.pi), 1.0)], w=1, alpha=0.5, lam=1.0,
                         quart=quart, M=0.0, xmin=-8.0, xmax=32.0, h=0.125, K=14, pad=8.0)
        Y = np.zeros((3, g.n)); Y[0] = 0.5; Y[1] = S0_CONT / (1.0 + np.exp(-(g.x - 3.6))); Y[1, 0] = 0.0
        J0 = g.jac_coarse(Y, ids=(1,), K_coarse=4)
        T, hist, _ = g.newton(Y, ids=(1,), J=J0, tol=1e-11, maxit=35, refresh_every=12, refresh_K_coarse=4)
        s = T[1]; s_inf = float(s[-1]); dev = s_inf - s
        rh = _half_radius(g.x, s, s_inf)
        windows = {}
        for a, b in [(8, 12), (12, 16), (16, 20), (20, 24)]:
            m = (g.x >= a) & (g.x <= b) & (dev > 1e-12)
            sl = float(-np.polyfit(g.x[m], np.log(dev[m]), 1)[0])
            windows[f"[{a},{b}]"] = {"eff_exp": sl, "dev_a": float(dev[m][0]), "dev_b": float(dev[m][-1])}
        m2 = (g.x >= 14.0) & (g.x <= 26.0)
        fits = {}
        for label, exp1 in [("continuum_0.9091", 0.9091), ("discrete_alpha_zero", a_h125)]:
            A = np.column_stack([np.exp(-exp1 * g.x[m2]), np.exp(-1.0 * g.x[m2])])
            c, _, _, _ = np.linalg.lstsq(A, dev[m2], rcond=None)
            rel = float(np.max(np.abs(dev[m2] - A @ c)) / np.max(np.abs(dev[m2])))
            fits[label] = {"exp1": exp1, "C_Phi": float(c[0]), "C_cl": float(c[1]), "max_rel_err": rel}
        ir_rows.append({
            "lam4_over_y2": quart, "h": 0.125, "K": 14, "xmax": 32.0,
            "res": float(hist[-1]), "rho_half": rh, "y2r_half": float(np.exp(rh)),
            "s_inf": s_inf, "windows": windows, "two_exp_fits_14_26": fits,
            "wall_s": round(time.time() - t0, 2),
        })
    return alpha_rows, ir_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge-existing", action="store_true", help="Reuse K_conv and deep_tube from existing JSON if present")
    args = ap.parse_args()
    out_path = os.path.join(DATA_DIR, "stageA_riccati_precision.json")
    existing = json.load(open(out_path)) if (args.merge_existing and os.path.exists(out_path)) else {}

    t0 = time.time()
    k_rows = existing.get("K_conv_h125") or run_K_conv()
    if "deep_tube_scan_h25" in existing and existing["deep_tube_scan_h25"]:
        tube_rows = existing["deep_tube_scan_h25"]
        rc = np.array([r["xmin"] for r in tube_rows])
        rh = np.array([r["rho_half"] for r in tube_rows])
        f = lambda x, a, b, c: a + b / (np.abs(x) + c)
        popt, _ = curve_fit(f, rc, rh, p0=[2.8, 7.5, 2.5])
        tube_fit = {
            "formula": "rho_inf + A / (|rho_c| + B)",
            "rho_inf": float(popt[0]), "y2r_inf": float(np.exp(popt[0])),
            "A": float(popt[1]), "B": float(popt[2]),
            "max_abs_err": float(np.max(np.abs(f(rc, *popt) - rh))),
        }
        neumann_rows = []
        for h in [0.25, 0.125]:
            ts = time.time()
            g = NambuFineNeumannUV([(("normal", 0.0, np.pi), 1.0)], w=1, alpha=0.5, lam=1.0,
                                   xmin=-8.0, xmax=22.0, h=h, K=14, pad=8.0)
            Y = np.zeros((3, g.n)); Y[0] = 0.5; Y[1] = S0_CONT / (1.0 + np.exp(-(g.x - 2.9)))
            J0 = g.jac_coarse(Y, ids=(1,), K_coarse=4)
            J0[0, :] = 0.0; J0[0, 0] = -1.0; J0[0, 1] = np.exp(-h)
            T, hist, _ = g.newton(Y, ids=(1,), J=J0, tol=1e-10, maxit=35, refresh_every=0)
            s = T[1]; rh_n = _half_radius(g.x, s, S0_CONT)
            neumann_rows.append({
                "h": h, "K": 14, "res": float(hist[-1]), "rho_half": rh_n,
                "y2r_half": float(np.exp(rh_n)),
                "Phi_at_core_over_y2": float(s[0] * np.exp(-g.x[0])),
                "wall_s": round(time.time() - ts, 2),
            })
    else:
        tube_rows, tube_fit, neumann_rows = run_deep_tube_and_neumann()

    alpha_rows, ir_rows = run_ir_tail_and_alpha_zero()

    out = {
        "K_conv_h125": k_rows,
        "deep_tube_scan_h25": tube_rows,
        "deep_tube_fit": tube_fit,
        "neumann_uv_limit": neumann_rows,
        "discrete_alpha_zero_K14": alpha_rows,
        "ir_tail_xmax32_h125": ir_rows,
        "wall_s": round(time.time() - t0, 2),
    }
    with open(out_path, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"Wrote {out_path} in {out['wall_s']:.1f}s")
    for r in ir_rows:
        f2 = r["two_exp_fits_14_26"]["discrete_alpha_zero"]
        print(f"  quart={r['lam4_over_y2']:4.1f}: rho_h={r['rho_half']:.5f} C_Phi={f2['C_Phi']:+.3f} C_cl={f2['C_cl']:+.3f} rel={f2['max_rel_err']:.2e}")


if __name__ == "__main__":
    main()

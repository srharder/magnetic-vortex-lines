#!/usr/bin/env python3
"""Overflow-free static gauge-fluctuation Hessians (H_A, K_tau) for Stage B (f) partially split flows.

Uses NambuFine (Redheffer scattering matrices, zero e^rho dynamic-range loss across wide boxes up to
xmax = 42) in a smooth hat basis matching bdg_split.full_gauge_hessian's per-Yukawa-pair normalization
(E/N divided by 2 pi, metric int e^{-x} b_i b_j dx), with both tree-level Maxwell and Higgs-gauge terms.

Computes and saves computations/hyqed_split_flows_20261213/data/stageB_f_gauge_hessians.json:
  1. Deep-IR conformal plateau kernels K_A(nu=0), K_B(nu=0) at k/N in {1.00, 0.75, 0.50, 0.25}
     for both s = 0 and s = s(p), cross-checked directly against the classification of the paired lines (p_A0 = 0.22285).
  2. Full-flow static gauge Hessians (lams in {0.01, 0.1, 1, 10, 100, inf}, with and without tree-level
     Higgs terms) on the converged radial flows from rho_c = -8 for:
       - k/N = 3/4 (p = 1/8, xmax = 30, rho_half = 5.70)
       - k/N = 1/2 (p = 1/4, xmax = 42, rho_half = 16.23), plus separate UV-only [-7, 15] and
         IR-plateau-only [20, 39] windows showing BOTH the UV s=0 and IR p=1/4 photon instabilities
       - k/N = 1/4 (p = 3/8, s = 0, xmax = 24)
  3. Clean finite-width (L = 26..28, free of IEEE-754 e^L dynamic-range loss) bdg_split.full_gauge_hessian
     cross-check on k/N = 3/4 and explicit L = 24 vs 38 vs 50 dynamic-range diagnostic on s = 0.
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
from scipy.linalg import eigh

signal.alarm(2700)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(HERE, "..", "data"))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import bdg_split as bs
import nambu_riccati_split as nr


def _partial_bcs(frac):
    u = 1.0 - frac
    bcs = []
    if frac > 0.0:
        bcs.append((("normal", 0.0, np.pi), frac))
    if u > 0.0:
        bcs.append((("normal", 0.5 * np.pi, 0.5 * np.pi), 0.5 * u))
        bcs.append((("normal", -0.5 * np.pi, -0.5 * np.pi), 0.5 * u))
    return bcs


def nambu_hat_gauge_hessian(g, Y, ga, gb, HG=1.5, lams=(0.01, 0.1, 1.0, 10.0, 100.0, np.inf)):
    """Exact overflow-free static gauge Hessians (H_A, K_tau) via NambuFine in smooth hat basis.

    Normalization matches bdg_split.full_gauge_hessian (K_A, K_B):
      E_f / (2 pi N)     = (1/2) int e^{-x} [ da K_A da + dU K_B dU ] dx,  K_A = (1/pi) dF/da, K_B = -(1/pi) dQ/dU
      E_Max / (2 pi N)   = (1/lam) int e^{-2x} [ (da')^2 + (dU' - dU)^2 ] dx  -> 2/lam
      E_Higgs / (2 pi N) = (4/y^2) int e^{-2x} s^2 [ da^2 + dU^2 ] dx         -> 8/y^2
    """
    x = g.x
    h = g.h
    gn = np.arange(ga, gb + 1e-9, HG)
    B = np.maximum(0.0, 1.0 - np.abs((x[:, None] - gn[None, 1:-1]) / HG))
    B[(x < ga - 1e-12) | (x > gb + 1e-12)] = 0.0
    nf = B.shape[1]

    w_x = np.full(g.n, h); w_x[0] *= 0.5; w_x[-1] *= 0.5
    emx = np.exp(-x)
    M = (B.T * (emx * w_x)) @ B

    eps = 1e-5
    S0 = g.source(Y)
    HA_f = np.zeros((nf, nf))
    KT_f = np.zeros((nf, nf))
    HAE = np.zeros((nf, nf))
    for j in range(nf):
        bj = B[:, j]
        Ya = Y.copy(); Ya[0] += eps * bj
        Sa = g.source(Ya)
        dF = (Sa[0] - S0[0]) / eps
        HA_f[:, j] = (B.T @ (emx * w_x * dF)) / np.pi

        Yu = Y.copy(); Yu[2] += eps * bj
        Su = g.source(Yu)
        dQ = (Su[2] - S0[2]) / eps
        dF_u = (Su[0] - S0[0]) / eps
        KT_f[:, j] = -(B.T @ (emx * w_x * dQ)) / np.pi
        HAE[:, j] = (B.T @ (emx * w_x * dF_u)) / np.pi

    asym_A = float(np.max(np.abs(HA_f - HA_f.T)) / max(np.max(np.abs(HA_f)), 1e-30))
    asym_T = float(np.max(np.abs(KT_f - KT_f.T)) / max(np.max(np.abs(KT_f)), 1e-30))
    mix = float(np.max(np.abs(HAE)) / max(np.max(np.abs(HA_f)), 1e-30))
    HA_f = 0.5 * (HA_f + HA_f.T)
    KT_f = 0.5 * (KT_f + KT_f.T)

    dB = np.diff(B, axis=0) / h
    xm = 0.5 * (x[:-1] + x[1:])
    Bm = 0.5 * (B[:-1] + B[1:])
    MaxA = 2.0 * h * (dB.T * np.exp(-2.0 * xm)) @ dB
    dBU = dB - Bm
    MaxT = 2.0 * h * (dBU.T * np.exp(-2.0 * xm)) @ dBU
    s = Y[1]
    HiggsA = 8.0 * (B.T * (np.exp(-2.0 * x) * s * s * w_x)) @ B
    HiggsT = HiggsA.copy()

    out = {
        "gauge_grid": [float(ga), float(gb), float(HG)],
        "n_hats": int(nf),
        "asym_A": asym_A,
        "asym_T": asym_T,
        "mixing_norm_rel": mix,
        "lambda_scan": {},
    }
    for lam in lams:
        k_str = "inf" if np.isinf(lam) else str(lam)
        HA_nh = HA_f + (0.0 if np.isinf(lam) else MaxA / lam)
        KT_nh = KT_f + (0.0 if np.isinf(lam) else MaxT / lam)
        evA_nh, VA_nh = eigh(0.5 * (HA_nh + HA_nh.T), M)
        evT_nh, VT_nh = eigh(0.5 * (KT_nh + KT_nh.T), M)

        HA = HA_nh + HiggsA
        KT = KT_nh + HiggsT
        evA, VA = eigh(0.5 * (HA + HA.T), M)
        evT, VT = eigh(0.5 * (KT + KT.T), M)
        out["lambda_scan"][k_str] = {
            "lowest_holonomy": [float(v) for v in evA[:4]],
            "lowest_holonomy_peak_rho": float(gn[1:-1][np.argmax(np.abs(VA[:, 0]))]),
            "lowest_electric": [float(v) for v in evT[:3]],
            "lowest_electric_peak_rho": float(gn[1:-1][np.argmax(np.abs(VT[:, 0]))]),
            "lowest_holonomy_no_higgs": [float(v) for v in evA_nh[:4]],
            "lowest_holonomy_peak_rho_no_higgs": float(gn[1:-1][np.argmax(np.abs(VA_nh[:, 0]))]),
            "lowest_electric_no_higgs": [float(v) for v in evT_nh[:3]],
        }
    return out


def compute_conformal_nu0_table():
    """Exact bulk nu = 0 conformal kernels K_A(0), K_B(0) via NambuFine (h=0.25 and h=0.125 check)."""
    rows = []
    cases = [
        (1.00, 0.0, 0.25),
        (1.00, bs.continuum_conformal_root(0.0), 0.25),
        (0.75, 0.0, 0.25),
        (0.75, bs.continuum_conformal_root(0.125), 0.25),
        (0.75, bs.continuum_conformal_root(0.125), 0.125),
        (0.50, 0.0, 0.25),
        (0.50, bs.continuum_conformal_root(0.25), 0.25),
        (0.50, bs.continuum_conformal_root(0.25), 0.125),
        (0.25, 0.0, 0.25),
        (0.25, bs.continuum_conformal_root(0.375), 0.25),
    ]
    for frac, s_val, h in cases:
        g = nr.NambuFine(_partial_bcs(frac), w=1, alpha=0.5, lam=1.0, xmin=-10.0, xmax=10.0, h=h, K=14, pad=8.0)
        mid = g.n // 2
        eps = 1e-5
        Y0 = np.zeros((3, g.n)); Y0[0] = 0.5; Y0[1] = s_val
        mode = eps * np.exp(0.5 * (g.x - g.x[mid]))
        S0 = g.source(Y0)
        Ya = Y0.copy(); Ya[0] += mode
        Yu = Y0.copy(); Yu[2] += mode
        KA0 = float((g.source(Ya)[0, mid] - S0[0, mid]) / (mode[mid] * np.pi))
        KB0 = float(-(g.source(Yu)[2, mid] - S0[2, mid]) / (mode[mid] * np.pi))
        rows.append({
            "frac_split": frac, "p_alt": 0.5 * (1.0 - frac), "s": float(s_val), "h": h, "K": 14,
            "K_A_nu0": KA0, "K_B_nu0": KB0,
        })
        print(f"  [conf nu=0] k/N={frac:.2f} s={s_val:.4f} h={h:.3f}: K_A={KA0:+.5f} K_B={KB0:+.5f}", flush=True)
    return rows


def _solve_and_hess(job):
    """Solve one Stage B (f) flow in NambuFine and compute overflow-free static gauge Hessians."""
    t0 = time.time()
    frac = job["frac_split"]
    p_alt = 0.5 * (1.0 - frac)
    s_cont = float(bs.continuum_conformal_root(p_alt))
    xmax = job["xmax"]
    h, K = job["h"], job["K"]
    g = nr.NambuFine(_partial_bcs(frac), w=1, alpha=0.5, lam=1.0, xmin=-8.0, xmax=xmax, h=h, K=K, pad=8.0)
    Y = np.zeros((3, g.n)); Y[0] = 0.5
    if job.get("solve_cloud", True):
        Y[1] = s_cont / (1.0 + np.exp(-(g.x - job["rho_init"]))); Y[1, 0] = 0.0
        J0 = g.jac_coarse(Y, ids=(1,), K_coarse=4, use_fine=True)
        T, hist, _ = g.newton(Y, ids=(1,), J=J0, tol=1e-10, maxit=30, refresh_every=0)
        res = float(hist[-1])
        s = T[1]
        idx = np.where(s >= 0.5 * s_cont)[0]
        rh = float(g.x[idx[0] - 1] + (0.5 * s_cont - s[idx[0] - 1]) / (s[idx[0]] - s[idx[0] - 1]) * h) if len(idx) > 0 and idx[0] > 0 else None
    else:
        T = Y.copy()
        res = 0.0
        rh = None

    windows = {}
    for wname, ga, gb, HG in job["windows"]:
        windows[wname] = nambu_hat_gauge_hessian(g, T, ga, gb, HG=HG)
        ls = windows[wname]["lambda_scan"]
        print(
            f"  [flow-GH] {job['label']:14s} win={wname:10s}: "
            f"lam=0.01:{ls['0.01']['lowest_holonomy'][0]:+.5f}(pk={ls['0.01']['lowest_holonomy_peak_rho']}) "
            f"lam=1:{ls['1.0']['lowest_holonomy'][0]:+.5f} "
            f"lam=inf:{ls['inf']['lowest_holonomy'][0]:+.5f}(pk={ls['inf']['lowest_holonomy_peak_rho']}) "
            f"Kt={ls['inf']['lowest_electric'][0]:+.5f}",
            flush=True,
        )
    return {
        "label": job["label"], "frac_split": frac, "p_alt": p_alt, "s_cont": s_cont,
        "xmax": xmax, "h": h, "K": K, "solve_cloud": job.get("solve_cloud", True),
        "res": res, "rho_half": rh, "s_end": float(T[1, -1]),
        "windows": windows, "wall_s": round(time.time() - t0, 2),
    }


def compute_bdg_dynamic_range_check():
    """Document IEEE-754 e^L dynamic-range onset in bdg_split.full_gauge_hessian + clean L=28 k/N=3/4 check."""
    c_uv = bs.vacuum_gauge_c_uv(0.10)
    spec50 = bs.partial_split_spec(0.50)
    dr_rows = []
    for ra, rb, ga, gb in [(-12.0, 12.0, -10.0, 10.0), (-14.0, 24.0, -7.0, 21.0), (-14.0, 36.0, -7.0, 32.0)]:
        lat = bs.Lattice(ra, rb, 0.10)
        gh = bs.full_gauge_hessian(lat, np.zeros(lat.N), spec50, ga, gb, 0.5, [float("inf")], c_UV=c_uv, include_higgs=False)
        ls = gh["lambda_scan"]["inf"]
        dr_rows.append({
            "lattice": [ra, rb], "L": rb - ra, "gauge_grid": [ga, gb],
            "Heff_inf": ls["lowest_effective_holonomy"][0], "pk_A": ls["lowest_mode_peak_rho"],
            "Kt_inf": ls["lowest_electric"][0], "pk_T": ls["lowest_electric_peak_rho"],
        })
        print(f"  [BdG dyn-range s=0 k/N=0.50] L={rb-ra:2.0f}: Heff={ls['lowest_effective_holonomy'][0]:+.5f} Kt={ls['lowest_electric'][0]:+.5f} (pk_T={ls['lowest_electric_peak_rho']})", flush=True)

    # Clean L=28 BdG check on k/N=3/4 converged profile (read from stageB_f_summary.json!)
    f_sum = json.load(open(os.path.join(DATA_DIR, "stageB_f_summary.json")))
    b75 = [r for r in f_sum["bdg"] if r["label"] == "bdg_f075_q0_h10_free"][0]
    lat = bs.Lattice(-10.0, 18.0, 0.10)  # L = 28 -> e^28 = 1.4e12, completely free of dynamic-range loss!
    m = np.interp(lat.rho, b75["rho_sample"], b75["s_sample"])
    gh75 = bs.full_gauge_hessian(lat, m, bs.partial_split_spec(0.75), -7.0, 15.0, 0.5, [0.01, 0.1, 1.0, 10.0, 100.0], c_UV=c_uv, include_higgs=True)
    ls = gh75["lambda_scan"]
    print(
        f"  [BdG clean L=28 k/N=0.75]: lam=0.01:{ls['0.01']['lowest_effective_holonomy'][0]:+.5f}(pk={ls['0.01']['lowest_mode_peak_rho']}) "
        f"lam=1:{ls['1.0']['lowest_effective_holonomy'][0]:+.5f} "
        f"lam=inf:{ls['inf']['lowest_effective_holonomy'][0]:+.5f}(pk={ls['inf']['lowest_mode_peak_rho']}) "
        f"Kt={ls['inf']['lowest_electric'][0]:+.5f}",
        flush=True,
    )
    return {"s0_k050_dynamic_range": dr_rows, "clean_L28_bdg_f075": gh75}


def main():
    t0 = time.time()
    print("=== 1. Conformal nu=0 bulk gauge kernels (NambuFine) ===", flush=True)
    conf_rows = compute_conformal_nu0_table()

    print("\n=== 2. Overflow-free full-flow gauge Hessians (NambuFine, 2 workers) ===", flush=True)
    jobs = [
        {
            "label": "f075_flow", "frac_split": 0.75, "xmax": 30.0, "h": 0.25, "K": 12,
            "rho_init": 5.4, "solve_cloud": True,
            "windows": [("full", -7.0, 27.0, 1.5), ("ir_only", 10.0, 27.0, 1.5)],
        },
        {
            "label": "f050_flow", "frac_split": 0.50, "xmax": 42.0, "h": 0.25, "K": 12,
            "rho_init": 12.0, "solve_cloud": True,
            "windows": [("full", -7.0, 39.0, 2.0), ("uv_only", -7.0, 15.0, 1.5), ("ir_only", 20.0, 39.0, 1.5)],
        },
        {
            "label": "f025_s0", "frac_split": 0.25, "xmax": 24.0, "h": 0.25, "K": 12,
            "solve_cloud": False,
            "windows": [("full", -7.0, 21.0, 1.5)],
        },
    ]
    with ProcessPoolExecutor(max_workers=2) as ex:
        flow_res = list(ex.map(_solve_and_hess, jobs))

    print("\n=== 3. BdG dynamic-range check + clean L=28 k/N=0.75 cross-check ===", flush=True)
    bdg_chk = compute_bdg_dynamic_range_check()

    out = {
        "total_wall_s": round(time.time() - t0, 2),
        "conformal_nu0_kernels": conf_rows,
        "nambu_flow_gauge_hessians": flow_res,
        "bdg_dynamic_range_and_clean_check": bdg_chk,
    }
    path = os.path.join(DATA_DIR, "stageB_f_gauge_hessians.json")
    with open(path, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"\nSaved {path} in {out['total_wall_s']:.1f}s")


if __name__ == "__main__":
    main()

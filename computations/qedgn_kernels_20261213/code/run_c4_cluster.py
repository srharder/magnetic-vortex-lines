#!/usr/bin/env python3
"""Production script (C4): fluctuation kernels on H^2 x S^1 for QED3-GN cloud lines.

Computes for 27 values of f = n_-/N_f in [0, 1/2] (13 values in [0, 0.05]):
1. ell = 0: holonomy kernel with Gauss's law K_eff(p), K_bb(p), k_B(p), K_bchi(p), sigma kernel K_ss(p)
   on 29 principal-series momenta p in [0, 8]; numerical stability threshold f_c; numerical complex dimensions
   1/2 +- i p_0 for sampled f > f_c; numerical real defect dimensions on L[pi/2] (holonomy ~2.115, sigma ~1.909)
   and for sampled 0 < f < f_c (relevant C_pi-odd singlet and lowest sigma operator); ell = 0 harmonic
   one-form limit k_B(Delta -> 1).
2. ell = 1..6: K_bb (direct and Ward check), k_B, K_bchi, K_eff, K_ss, sigma-photon decoupling checks,
   and harmonic one-form sector eigenvalues K_harm^{(ell, +-)} = c_ell +- i Rhat_ell on all 27 values of f.
3. Convergence and benchmark validation: cutoff/grid refinement checks at ell = 0 and ell = 1..6,
   harmonic limit k_B(Delta=0.99) vs c_ell, trivial-line and QED3 c=0 benchmarks.

Usage:
    python run_c4_cluster.py [--workers N] [--smoke]
Writes all outputs to ./c4_results/ inside the script's own folder; the shipped copies are in ../data/.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import concurrent.futures as cf
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np
from scipy import optimize, special as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kernels_core as K  # noqa: E402

PI = np.pi

F_GRID = np.array([
    0.0, 0.002, 0.005, 0.01, 0.015, 0.02, 0.022, 0.023, 0.0235, 0.025, 0.03, 0.04, 0.05,
    0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25, 0.30, 0.35, 0.40, 0.45, 0.48, 0.50,
], dtype=float)

P_GRID = np.array([
    0.0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.35, 0.40, 0.429, 0.45,
    0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0,
], dtype=float)


def _worker_leg(args):
    idx, p, U = args
    P, dP = K.leg_P_dP(complex(0.5, float(p)), U)
    return idx, P, dP


def build_conical_tables(ps: np.ndarray, U: np.ndarray, workers: int) -> tuple[np.ndarray, np.ndarray]:
    n_p = len(ps)
    P_mat = np.empty((n_p, U.size), dtype=float)
    dP_mat = np.empty((n_p, U.size), dtype=float)
    tasks = [(i, float(p), U) for i, p in enumerate(ps)]
    if workers <= 1:
        for t in tasks:
            i, P, dP = _worker_leg(t)
            P_mat[i] = P
            dP_mat[i] = dP
    else:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            for i, P, dP in ex.map(_worker_leg, tasks):
                P_mat[i] = P
                dP_mat[i] = dP
    return P_mat, dP_mat


def _worker_ell0(args):
    idx, f, ps, P_mat, dP_mat, kmax, n_per_seg = args
    t0 = time.time()
    sad = K.Ell0Saddle(f, kmax=kmax, n_per_seg=n_per_seg)
    n_p = len(ps)
    Kbb = np.empty(n_p)
    kB = np.empty(n_p)
    Kbc = np.empty(n_p)
    Keff = np.empty(n_p)
    Kss = np.empty(n_p)
    bs_err = 0.0
    for j, p in enumerate(ps):
        r = sad.eval_at(complex(0.5, float(p)), P_mat[j], dP_mat[j])
        Kbb[j] = r["Kbb"]
        kB[j] = r["kB"]
        Kbc[j] = r["Kbc"]
        Keff[j] = r["Keff"]
        Kss[j] = r["Kss"]
        bs_err = max(bs_err, r["max_abs_bs_bubble"])

    # Complex dimension p_0 if Keff < 0 somewhere on real p
    p0_complex = None
    if np.min(Keff) < 0.0:
        neg = np.where(Keff < 0.0)[0]
        j_last = int(neg[-1])
        if j_last < n_p - 1:
            p_lo, p_hi = float(ps[j_last]), float(ps[j_last + 1])
            p0_complex = float(optimize.brentq(
                lambda pp: sad.eval_at(complex(0.5, pp))["Keff"], p_lo, p_hi, xtol=1e-7, rtol=1e-7, maxiter=60
            ))

    # Real defect dimensions for stable lines (Keff(0) > 0)
    Delta_hol_lowest = None
    Delta_sig_lowest = None
    if not sad.is_c0:
        # Lowest sigma operator: first zero of K_ss(Delta) above 1.0 (below first double-trace pole 2 - 2|c*| for f>0 or 2 + 2|c*| for f=0)
        ac = abs(sad.c)
        d_pole_sig = min(2.0 - 2.0 * ac if f > 0.0 else 2.0 + 2.0 * ac, 1.0 + 2.0 * np.hypot(1.0, ac))
        # Scan for sigma zero on [1.05, d_pole_sig - 1e-5] (log-clustered near pole for small f > 0)
        d_grid_s = np.concatenate([
            np.linspace(1.05, d_pole_sig - 0.02, 12),
            d_pole_sig - np.array([0.01, 0.003, 0.001, 2e-4, 1e-5]),
        ])
        ks_vals = [sad.eval_at(float(d))["Kss"] for d in d_grid_s]
        for j in range(len(d_grid_s) - 1):
            if ks_vals[j] * ks_vals[j + 1] <= 0.0:
                Delta_sig_lowest = float(optimize.brentq(
                    lambda d: sad.eval_at(float(d))["Kss"], float(d_grid_s[j]), float(d_grid_s[j + 1]), xtol=1e-6, maxiter=50
                ))
                break

        # Lowest holonomy defect operator for stable lines
        if Keff[0] > 0.0:
            if f == 0.0:
                # L[pi/2]: lowest holonomy zero is above 2.0 (paper: 2.115), below next pole 2 + 2|c*| = 2.627
                d_grid_h = np.linspace(1.85, 2.45, 13)
                kh_vals = [sad.eval_at(float(d))["Keff"] for d in d_grid_h]
                for j in range(len(d_grid_h) - 1):
                    if kh_vals[j] * kh_vals[j + 1] <= 0.0:
                        Delta_hol_lowest = float(optimize.brentq(
                            lambda d: sad.eval_at(float(d))["Keff"], float(d_grid_h[j]), float(d_grid_h[j + 1]), xtol=1e-6, maxiter=50
                        ))
                        break
            else:
                # 0 < f < f_c: relevant C_pi-odd singlet zero lies in (0.5, 2|c*|) (shadow pole at 2|c*| ~ 0.62)
                d_shadow = 2.0 * ac
                d_grid_h = np.linspace(0.5005, d_shadow - 0.002, 16)
                kh_vals = [sad.eval_at(float(d))["Keff"] for d in d_grid_h]
                for j in range(len(d_grid_h) - 1):
                    if kh_vals[j] * kh_vals[j + 1] <= 0.0:
                        Delta_hol_lowest = float(optimize.brentq(
                            lambda d: sad.eval_at(float(d))["Keff"], float(d_grid_h[j]), float(d_grid_h[j + 1]), xtol=1e-6, maxiter=50
                        ))
                        break

    # ell = 0 harmonic limit check: k_B(Delta = 0.999)
    kB_harm_near = float(sad.eval_at(0.999)["kB"])
    kB_harm_near2 = float(sad.eval_at(0.9995)["kB"])

    return dict(
        idx=idx,
        f=float(f),
        c_star=float(sad.c),
        logg_per_flavor=float(K.logg_half_saddle(f, sad.c)),
        V_aa=float(sad.V_aa),
        V_cc=float(sad.V_cc),
        Kbb=Kbb,
        kB=kB,
        Kbc=Kbc,
        Keff=Keff,
        Kss=Kss,
        min_Keff=float(np.min(Keff)),
        p_at_min_Keff=float(ps[int(np.argmin(Keff))]),
        min_kB=float(np.min(kB)),
        min_Kss=float(np.min(Kss)),
        p0_complex=p0_complex,
        Delta_hol_lowest=Delta_hol_lowest,
        Delta_sig_lowest=Delta_sig_lowest,
        kB_at_Delta_0p999=kB_harm_near,
        kB_at_Delta_0p9995=kB_harm_near2,
        max_abs_bs_bubble=bs_err,
        seconds=time.time() - t0,
    )


def _worker_ell_higher(args):
    idx, f, ps, P_mat, dP_mat, ell_max, m_win, ns, out_dir = args
    t0 = time.time()
    sad = K.EllHigherSaddle(f, ell_max=ell_max, m_win=m_win, ns=ns)
    ell_results = {}
    for ell in range(1, ell_max + 1):
        ell_results[ell] = sad.eval_ell(ell, ps, P_mat, dP_mat)
    # Save per-f checkpoint
    ckpt = Path(out_dir) / f"ckpt_ell_higher_f{idx:02d}.npz"
    save_dict = dict(f=f, c_star=sad.c, ps=ps)
    for ell in range(1, ell_max + 1):
        r = ell_results[ell]
        for key in ("Kbb", "Kbb_ward", "kB", "Kbc", "Keff", "Kss", "c_ell_of_p"):
            save_dict[f"ell{ell}_{key}"] = r[key]
        for key in ("c_ell", "c_ell_spread", "Rhat", "K_harm_abs2", "rho_ell", "Kss_const", "ward_max_abs_diff", "max_abs_bs_mix", "max_abs_chis_mix"):
            save_dict[f"ell{ell}_{key}"] = r[key]
    np.savez_compressed(ckpt, **save_dict)
    return idx, f, sad.c, ell_results, time.time() - t0


def run_validation_checks(out_dir: Path, P0_gl: np.ndarray, dP0_gl: np.ndarray, workers: int) -> dict:
    """Run cutoff/grid convergence, harmonic limit, trivial-line, and QED3 benchmarks."""
    t0 = time.time()
    val = {}

    # 1. ell = 0 convergence: KMAX=40 vs 56, n_per_seg=36 vs 48 at representative f
    conv_ell0 = []
    U_fine, _ = K.make_gl_grid(48)
    P_fine_0, dP_fine_0 = K.leg_P_dP(0.5, U_fine)
    P_fine_p, dP_fine_p = K.leg_P_dP(complex(0.5, 0.429), U_fine)
    for f in (0.0, 0.01, 0.023, 0.25, 0.50):
        s_def = K.Ell0Saddle(f, kmax=40, n_per_seg=36)
        s_k56 = K.Ell0Saddle(f, kmax=56, n_per_seg=36)
        s_g48 = K.Ell0Saddle(f, kmax=40, n_per_seg=48)
        r_def = s_def.eval_at(0.5, P0_gl[0], dP0_gl[0])
        r_k56 = s_k56.eval_at(0.5, P0_gl[0], dP0_gl[0])
        r_g48 = s_g48.eval_at(0.5, P_fine_0, dP_fine_0)
        rec = {
            "f": f,
            "Keff_0_default": r_def["Keff"],
            "Keff_0_diff_kmax56": r_k56["Keff"] - r_def["Keff"],
            "Keff_0_diff_grid48": r_g48["Keff"] - r_def["Keff"],
            "kB_0_diff_kmax56": r_k56["kB"] - r_def["kB"],
            "kB_0_diff_grid48": r_g48["kB"] - r_def["kB"],
            "Kss_0_diff_kmax56": r_k56["Kss"] - r_def["Kss"],
            "Kss_0_diff_grid48": r_g48["Kss"] - r_def["Kss"],
        }
        if f == 0.25:
            # Also check at p = 0.429
            j429 = int(np.argmin(np.abs(P_GRID - 0.429)))
            r1 = s_def.eval_at(complex(0.5, 0.429), P0_gl[j429], dP0_gl[j429])
            r2 = s_k56.eval_at(complex(0.5, 0.429), P0_gl[j429], dP0_gl[j429])
            r3 = s_g48.eval_at(complex(0.5, 0.429), P_fine_p, dP_fine_p)
            rec["Keff_0p429_diff_kmax56"] = r2["Keff"] - r1["Keff"]
            rec["Keff_0p429_diff_grid48"] = r3["Keff"] - r1["Keff"]
        conv_ell0.append(rec)
    val["ell0_convergence"] = conv_ell0

    # 2. ell = 1..6 convergence: m_win=32 vs 42 and ns=2048 vs 3072 at f=0, 0.01, 0.25 (at p=0, 1.0)
    ps_c = np.array([0.0, 1.0])
    _, U2048 = K.make_log_grid(2048)
    _, U3072 = K.make_log_grid(3072)
    P2048, dP2048 = build_conical_tables(ps_c, U2048, workers)
    P3072, dP3072 = build_conical_tables(ps_c, U3072, workers)
    # Harmonic limit Delta = 0.99 (lambda = 0.0099) on U2048
    P_h99, dP_h99 = K.leg_P_dP(0.99, U2048)
    conv_higher = []
    harm_limit_checks = []
    for f in (0.0, 0.01, 0.25):
        s_def = K.EllHigherSaddle(f, ell_max=6, m_win=32, ns=2048)
        s_m42 = K.EllHigherSaddle(f, ell_max=6, m_win=42, ns=2048)
        s_n3k = K.EllHigherSaddle(f, ell_max=6, m_win=32, ns=3072)
        for ell in (1, 2, 3, 6):
            r_def = s_def.eval_ell(ell, ps_c, P2048, dP2048)
            r_m42 = s_m42.eval_ell(ell, ps_c, P2048, dP2048)
            r_n3k = s_n3k.eval_ell(ell, ps_c, P3072, dP3072)
            conv_higher.append({
                "f": f, "ell": ell,
                "Keff_0_default": float(r_def["Keff"][0]),
                "Keff_0_diff_m42": float(r_m42["Keff"][0] - r_def["Keff"][0]),
                "Keff_0_diff_ns3072": float(r_n3k["Keff"][0] - r_def["Keff"][0]),
                "Kss_0_diff_m42": float(r_m42["Kss"][0] - r_def["Kss"][0]),
                "Kss_0_diff_ns3072": float(r_n3k["Kss"][0] - r_def["Kss"][0]),
                "c_ell_default": float(r_def["c_ell"]),
                "c_ell_diff_m42": float(r_m42["c_ell"] - r_def["c_ell"]),
                "c_ell_diff_ns3072": float(r_n3k["c_ell"] - r_def["c_ell"]),
                "Rhat_default": float(r_def["Rhat"]),
                "Rhat_diff_m42": float(r_m42["Rhat"] - r_def["Rhat"]),
                "Rhat_diff_ns3072": float(r_n3k["Rhat"] - r_def["Rhat"]),
            })
        # Check harmonic limit k_B(Delta=0.99) vs c_ell for ell = 1, 2, 3
        # Evaluate k_B at Delta = 0.99 directly via eval_ell using imaginary p = -i * 0.49 -> lam = 0.0099!
        # Since eval_ell uses lams = 0.25 + p^2, passing p_eff = sqrt(0.0099 - 0.25) isn't real; compute directly:
        for ell in (1, 2, 3):
            r_def = s_def.eval_ell(ell, ps_c, P2048, dP2048)
            # Compute k_B at Delta = 0.99 (lam = 0.0099)
            lo = int(np.ceil(-ell / 2.0 - s_def.m_win))
            hi = int(np.floor(-ell / 2.0 + s_def.m_win))
            ks_l = list(range(lo, hi + 1))
            ds = np.diff(s_def.S)
            w_s = np.zeros_like(s_def.S)
            w_s[0] = 0.5 * ds[0]; w_s[-1] = 0.5 * ds[-1]; w_s[1:-1] = 0.5 * (ds[:-1] + ds[1:])
            w_u = w_s * s_def.U
            lam99 = 0.99 * (1.0 - 0.99)
            vA_l = []; vL_l = []; vC_l = []
            for k in ks_l:
                Pb, Qb, _, Pibb, _, _, _, _, _, _ = s_def._pair_structs(k, k + ell)
                Ph1, Ph2 = K._phi12_from_PQ(Pb, Qb, s_def.U, s_def.S)
                vA_l.append(-2 * PI * float(np.sum(w_u * s_def.SH * Pibb * (P_h99 - 1.0))))
                vL_l.append(-lam99**2 * 2 * PI * float(np.sum(w_u * s_def.SH * Ph1 * P_h99)))
                vC_l.append(-lam99**2 * 2 * PI * float(np.sum(w_u * s_def.SH * Ph2 * P_h99)))
            n_mid = np.array([k + 0.5 * ell for k in ks_l])
            def stail(arr):
                arr = np.array(arr)
                tot = float(arr.sum())
                for side in (+1.0, -1.0):
                    sel = np.where(side * n_mid >= s_def.m_win - 12)[0]
                    x = side * n_mid[sel]
                    A = np.vstack([x**-2, x**-4]).T
                    co = np.linalg.lstsq(A, arr[sel], rcond=None)[0]
                    st = float(np.max(x) + 1.0)
                    tot += float(co[0] * sp.zeta(2.0, st) + co[1] * sp.zeta(4.0, st))
                return tot
            Kbb99 = stail(vA_l); KLL99 = stail(vL_l); KCC99 = stail(vC_l)
            Delta99 = ell * ell * Kbb99 - KLL99
            kB99 = (KCC99 + Delta99) / lam99
            harm_limit_checks.append({
                "f": f, "ell": ell, "c_ell_principal_series": float(r_def["c_ell"]),
                "Delta_over_lam_at_Delta_0p99": float(Delta99 / lam99),
                "kB_at_Delta_0p99": float(kB99),
                "rel_diff_kB99_vs_c_ell": float(abs(kB99 - r_def["c_ell"]) / abs(r_def["c_ell"])),
            })
    val["ell_higher_convergence"] = conv_higher
    val["harmonic_limit_checks"] = harm_limit_checks

    # 3. Imposed c = 0, f = 0 single-phase control at ell = 1, 2, 3 (actual massless saddle f = 1/2 has Rhat = 0)
    s_qed3 = K.EllHigherSaddle(0.0, c=0.0, ell_max=3, m_win=32, ns=2048)
    qed3_bench = []
    for ell in (1, 2, 3):
        r = s_qed3.eval_ell(ell, ps_c, P2048, dP2048)
        qed3_bench.append({
            "control": "imposed c=0, f=0 (single-phase standard modes; actual massless saddle f=1/2 has Rhat=0)",
            "ell": ell, "Kbb_0": float(r["Kbb"][0]), "kB_0": float(r["kB"][0]),
            "c_ell": float(r["c_ell"]), "abs_Rhat": abs(float(r["Rhat"])),
            "Kss_0": float(r["Kss"][0]), "Kss_const": float(r["Kss_const"]),
        })
    val["qed3_c0_ell123_benchmarks"] = qed3_bench

    # 3b. Kss_all_std_const_ell tail-cutoff convergence (L = 80 vs L = 400)
    kss_L_conv = []
    for f in (0.0, 0.01, 0.5):
        c_val = K.solve_c_star_half(f)
        for ell in (1, 3, 6):
            v80 = K.Kss_all_std_const_ell(ell, c_val, L=80.0)
            v400 = K.Kss_all_std_const_ell(ell, c_val, L=400.0)
            kss_L_conv.append({
                "f": f, "ell": ell, "c_star": c_val,
                "Kss_const_L80": v80, "Kss_const_L400": v400, "diff_L400_minus_L80": v400 - v80,
            })
    val["Kss_const_L_convergence"] = kss_L_conv

    # 4. QED3 c = 0 ell = 0 benchmarks (K_sigma(0) = 0.440973, K_std(0) = 0.235960, k_B(0) = 0.357106)
    s_c0_ell0 = K.Ell0Saddle(0.5, c=0.0, kmax=40, n_per_seg=36)
    r_c0 = s_c0_ell0.eval_at(0.5, P0_gl[0], dP0_gl[0])
    val["qed3_c0_ell0_benchmarks"] = {
        "K_sigma_0": float(r_c0["Kss"]),
        "K_std_0": float(r_c0["K_std_c0"]),
        "k_B_0": float(r_c0["kB"]),
        "K_eff_mass_split_0": float(r_c0["Keff"]),
        "targets": {"K_sigma_0": 0.440973, "K_std_0": 0.235960, "k_B_0": 0.357106, "K_eff_mass_split_0": -0.764040},
    }

    # 5. Mutation test: dropping Gauss's law at L[pi/2] (f=0) must give negative K_bb(0) < 0 vs K_eff(0) > 0.723
    s_lpi2 = K.Ell0Saddle(0.0, kmax=40, n_per_seg=36)
    r_lpi2 = s_lpi2.eval_at(0.5, P0_gl[0], dP0_gl[0])
    val["mutation_test_gauss_law"] = {
        "L_pi2_Kbb_without_gauss_law": float(r_lpi2["Kbb"]),
        "L_pi2_Keff_with_gauss_law": float(r_lpi2["Keff"]),
        "passed_sign_flip": bool(r_lpi2["Kbb"] < 0.0 and r_lpi2["Keff"] > 0.7),
    }

    val["seconds"] = time.time() - t0
    return val


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true", help="Quick 2-point local smoke test")
    args = parser.parse_args()
    signal.alarm(2700 if args.smoke else 6800)

    t_all = time.time()
    out_dir = HERE / ("c4_smoke" if args.smoke else "c4_results")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        fs = np.array([0.0, 0.25])
        ps = np.array([0.0, 0.429, 2.0])
        ell_max = 2
        kmax, n_seg, m_win, ns = 28, 28, 22, 1024
        workers = min(args.workers, 2)
    else:
        fs = F_GRID
        ps = P_GRID
        ell_max = 6
        kmax, n_seg, m_win, ns = 40, 36, 32, 2048
        workers = args.workers

    print(f"[C4] Starting: {len(fs)} f-values, {len(ps)} p-values, ell=0..{ell_max}, workers={workers}", flush=True)

    # Stage 1: Conical tables on both grids
    t1 = time.time()
    U_gl, _ = K.make_gl_grid(n_seg)
    _, U_log = K.make_log_grid(ns)
    P_gl, dP_gl = build_conical_tables(ps, U_gl, workers)
    P_log, dP_log = build_conical_tables(ps, U_log, workers)
    print(f"[Stage 1] Conical tables built in {time.time() - t1:.1f}s", flush=True)

    # Stage 2: ell = 0 across all f
    t2 = time.time()
    tasks0 = [(i, float(f), ps, P_gl, dP_gl, kmax, n_seg) for i, f in enumerate(fs)]
    if workers <= 1:
        res0 = [_worker_ell0(t) for t in tasks0]
    else:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            res0 = list(ex.map(_worker_ell0, tasks0))
    res0.sort(key=lambda r: r["idx"])

    # Exact stability threshold f_c by bisection of Keff(p=0; f) = 0
    f_threshold = None
    c_threshold = None
    logg_threshold = None
    if not args.smoke:
        def keff_p0(fv: float) -> float:
            s = K.Ell0Saddle(fv, kmax=kmax, n_per_seg=n_seg)
            return s.eval_at(0.5, P_gl[0], dP_gl[0])["Keff"]
        f_threshold = float(optimize.brentq(keff_p0, 0.020, 0.026, xtol=1e-7, rtol=1e-7, maxiter=40))
        c_threshold = K.solve_c_star_half(f_threshold)
        logg_threshold = K.logg_half_saddle(f_threshold, c_threshold)
        print(f"[Stage 2] Exact stability threshold: f_c = {f_threshold:.7f}, c* = {c_threshold:.8f}, log g/N_f = {logg_threshold:.8f}", flush=True)

    np.savez_compressed(
        out_dir / "c4_ell0.npz",
        f=fs,
        p=ps,
        c_star=np.array([r["c_star"] for r in res0]),
        logg_per_flavor=np.array([r["logg_per_flavor"] for r in res0]),
        V_aa=np.array([r["V_aa"] for r in res0]),
        V_cc=np.array([r["V_cc"] for r in res0]),
        Kbb=np.array([r["Kbb"] for r in res0]),
        kB=np.array([r["kB"] for r in res0]),
        Kbc=np.array([r["Kbc"] for r in res0]),
        Keff=np.array([r["Keff"] for r in res0]),
        Kss=np.array([r["Kss"] for r in res0]),
        min_Keff=np.array([r["min_Keff"] for r in res0]),
        min_kB=np.array([r["min_kB"] for r in res0]),
        min_Kss=np.array([r["min_Kss"] for r in res0]),
        p0_complex=np.array([np.nan if r["p0_complex"] is None else r["p0_complex"] for r in res0]),
        Delta_hol_lowest=np.array([np.nan if r["Delta_hol_lowest"] is None else r["Delta_hol_lowest"] for r in res0]),
        Delta_sig_lowest=np.array([np.nan if r["Delta_sig_lowest"] is None else r["Delta_sig_lowest"] for r in res0]),
    )

    ell0_summary = {
        "n_f": len(fs),
        "n_p": len(ps),
        "kmax": kmax,
        "n_per_seg": n_seg,
        "stability_threshold": {
            "f_c": f_threshold,
            "c_star_at_fc": c_threshold,
            "logg_per_flavor_at_fc": logg_threshold,
        },
        "rows": [
            {
                k: r[k]
                for k in (
                    "f", "c_star", "logg_per_flavor", "V_aa", "V_cc",
                    "min_Keff", "p_at_min_Keff", "min_kB", "min_Kss",
                    "p0_complex", "Delta_hol_lowest", "Delta_sig_lowest",
                    "kB_at_Delta_0p999", "kB_at_Delta_0p9995", "max_abs_bs_bubble",
                )
            }
            for r in res0
        ],
        "seconds": time.time() - t2,
    }
    with open(out_dir / "c4_ell0_summary.json", "w") as fh:
        json.dump(ell0_summary, fh, indent=2, allow_nan=False)
    print(f"[Stage 2] ell=0 complete in {time.time() - t2:.1f}s", flush=True)
    for r in res0:
        if r["f"] in (0.0, 0.01, 0.02, 0.023, 0.0235, 0.25, 0.5):
            print(f"   f={r['f']:.4f} c*={r['c_star']:+.6f} minKeff={r['min_Keff']:+.6f} minKss={r['min_Kss']:+.6f} "
                  f"p0={r['p0_complex']} Dhol={r['Delta_hol_lowest']} Dsig={r['Delta_sig_lowest']}", flush=True)

    # Stage 3: ell = 1..ell_max across all f
    t3 = time.time()
    tasks_hi = [(i, float(f), ps, P_log, dP_log, ell_max, m_win, ns, str(out_dir)) for i, f in enumerate(fs)]
    if workers <= 1:
        res_hi = [_worker_ell_higher(t) for t in tasks_hi]
    else:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            res_hi = list(ex.map(_worker_ell_higher, tasks_hi))
    res_hi.sort(key=lambda x: x[0])

    # Assemble combined (nf, ell_max, np) arrays
    nf, np_ = len(fs), len(ps)
    Kbb_h = np.empty((nf, ell_max, np_))
    Kbb_w_h = np.empty((nf, ell_max, np_))
    kB_h = np.empty((nf, ell_max, np_))
    Kbc_h = np.empty((nf, ell_max, np_))
    Keff_h = np.empty((nf, ell_max, np_))
    Kss_h = np.empty((nf, ell_max, np_))
    c_ell_p_h = np.empty((nf, ell_max, np_))
    c_ell_h = np.empty((nf, ell_max))
    c_ell_spr_h = np.empty((nf, ell_max))
    Rhat_h = np.empty((nf, ell_max))
    Kharm2_h = np.empty((nf, ell_max))
    rho_h = np.empty((nf, ell_max))
    Kss_c_h = np.empty((nf, ell_max))
    ward_err_h = np.empty((nf, ell_max))
    bs_mix_h = np.empty((nf, ell_max))
    chis_mix_h = np.empty((nf, ell_max))

    rows_hi = []
    for idx, f_val, c_val, er, sec in res_hi:
        f_rec = {"f": float(f_val), "c_star": float(c_val), "seconds": float(sec), "ells": {}}
        for ell in range(1, ell_max + 1):
            r = er[ell]
            el = ell - 1
            Kbb_h[idx, el] = r["Kbb"]
            Kbb_w_h[idx, el] = r["Kbb_ward"]
            kB_h[idx, el] = r["kB"]
            Kbc_h[idx, el] = r["Kbc"]
            Keff_h[idx, el] = r["Keff"]
            Kss_h[idx, el] = r["Kss"]
            c_ell_p_h[idx, el] = r["c_ell_of_p"]
            c_ell_h[idx, el] = r["c_ell"]
            c_ell_spr_h[idx, el] = r["c_ell_spread"]
            Rhat_h[idx, el] = r["Rhat"]
            Kharm2_h[idx, el] = r["K_harm_abs2"]
            rho_h[idx, el] = r["rho_ell"]
            Kss_c_h[idx, el] = r["Kss_const"]
            ward_err_h[idx, el] = r["ward_max_abs_diff"]
            bs_mix_h[idx, el] = r["max_abs_bs_mix"]
            chis_mix_h[idx, el] = r["max_abs_chis_mix"]
            f_rec["ells"][str(ell)] = {
                "min_Keff": float(np.min(r["Keff"])),
                "min_Kbb": float(np.min(r["Kbb"])),
                "min_kB": float(np.min(r["kB"])),
                "min_Kss": float(np.min(r["Kss"])),
                "Kss_const": float(r["Kss_const"]),
                "c_ell": float(r["c_ell"]),
                "c_ell_spread": float(r["c_ell_spread"]),
                "Rhat": float(r["Rhat"]),
                "K_harm_abs2": float(r["K_harm_abs2"]),
                "rho_ell": float(r["rho_ell"]),
                "ward_max_abs_diff": float(r["ward_max_abs_diff"]),
                "max_abs_bs_mix": float(r["max_abs_bs_mix"]),
                "max_abs_chis_mix": float(r["max_abs_chis_mix"]),
            }
        rows_hi.append(f_rec)

    np.savez_compressed(
        out_dir / "c4_ell1_to_6.npz",
        f=fs,
        ells=np.arange(1, ell_max + 1),
        p=ps,
        c_star=np.array([x[2] for x in res_hi]),
        Kbb=Kbb_h,
        Kbb_ward=Kbb_w_h,
        kB=kB_h,
        Kbc=Kbc_h,
        Keff=Keff_h,
        Kss=Kss_h,
        c_ell_of_p=c_ell_p_h,
        c_ell=c_ell_h,
        c_ell_spread=c_ell_spr_h,
        Rhat=Rhat_h,
        K_harm_abs2=Kharm2_h,
        rho_ell=rho_h,
        Kss_const=Kss_c_h,
        ward_max_abs_diff=ward_err_h,
        max_abs_bs_mix=bs_mix_h,
        max_abs_chis_mix=chis_mix_h,
    )

    hi_summary = {
        "n_f": nf,
        "ells": list(range(1, ell_max + 1)),
        "n_p": np_,
        "m_win": m_win,
        "ns": ns,
        "global_minima": {
            "min_Keff_all": float(np.min(Keff_h)),
            "min_Kbb_all": float(np.min(Kbb_h)),
            "min_kB_all": float(np.min(kB_h)),
            "min_Kss_all": float(np.min(Kss_h)),
            "min_c_ell_all": float(np.min(c_ell_h)),
            "max_ward_diff_all": float(np.max(ward_err_h)),
            "max_c_ell_spread_all": float(np.max(c_ell_spr_h)),
            "max_bs_mix_all": float(np.max(bs_mix_h)),
            "max_chis_mix_all": float(np.max(chis_mix_h)),
        },
        "rows": rows_hi,
        "seconds": time.time() - t3,
    }
    with open(out_dir / "c4_ell1_to_6_summary.json", "w") as fh:
        json.dump(hi_summary, fh, indent=2, allow_nan=False)
    print(f"[Stage 3] ell=1..{ell_max} complete in {time.time() - t3:.1f}s; global minima: {hi_summary['global_minima']}", flush=True)

    # Stage 4: Validation & convergence checks (skip in smoke mode)
    if not args.smoke:
        val = run_validation_checks(out_dir, P_gl, dP_gl, workers)
        with open(out_dir / "c4_validation.json", "w") as fh:
            json.dump(val, fh, indent=2, allow_nan=False)
        print(f"[Stage 4] Validation checks complete in {val['seconds']:.1f}s", flush=True)

    # Clean up per-f checkpoint files once combined arrays are written
    for ck in out_dir.glob("ckpt_ell_higher_f*.npz"):
        ck.unlink()

    print(f"[C4] ALL DONE in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Apply and verify the exact y = 1/lambda tail correction for Kss_all_std_const_ell.

The production run of run_c4_cluster.py used only the leading O(1/L) tail
ell^2 / (4 L) at L = 80 in Kss_all_std_const_ell(ell, c). Because the constant-mode tail
is independent of the principal-series momentum p, this script:
  1. Verifies the corrected Kss_all_std_const_ell(ell, c, L) for L = 80 vs L = 400 and
     against 2/pi at (ell=1, c=0).
  2. Applies the exact p-independent tail shift delta_Kss_const(ell, c_star) idempotently
     to data/c4_ell1_to_6.npz, data/c4_ell1_to_6_summary.json, and data/c4_validation.json.
  3. Verifies the updated Kss_const directly against fresh Kss_all_std_const_ell calls
     for all ell = 1..6 at f = 0 and f = 1/2 (where dKss_alt = 0), and optionally
     (--verify-full-saddle) re-evaluates full EllHigherSaddle at (f=0.01, 0.50; ell=6, p=0).
  4. Records auxiliary checks (L-cutoff convergence, f = 1e-5 relevant singlet
     root, off-grid m = 1/4 pole fraction, and massless benchmark discrepancies).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
from scipy import integrate, optimize

signal.alarm(2700)

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import kernels_core as K  # noqa: E402


def tail_shift(ell: int, c: float, L: float = 80.0) -> float:
    """Return (new exact tail - old leading ell^2/(4L) tail) at cutoff L."""
    ac = abs(float(c))
    m2 = ac * ac
    a2 = m2 + 0.25 * (ell * ell)
    new_tail = (
        0.25
        * (ell * ell)
        * integrate.quad(
            lambda y: 1.0 / ((1.0 + m2 * y * y) ** 1.5 * (1.0 + a2 * y * y)),
            0.0,
            1.0 / L,
            limit=200,
            epsabs=1e-15,
            epsrel=1e-14,
        )[0]
    )
    old_tail = 0.25 * (ell * ell) / L
    return float(new_tail - old_tail)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-full-saddle", action="store_true",
                    help="Also rebuild full EllHigherSaddle at f=0.01 and f=0.50, ell=6, p=0 (~2 min).")
    args = ap.parse_args()
    t0 = time.time()

    # 1. Verify Kss_all_std_const_ell L = 80 vs L = 400 and c=0, ell=1 vs 2/pi
    kss_L_conv = []
    max_L_diff = 0.0
    for f in (0.0, 0.01, 0.5):
        c_val = K.solve_c_star_half(f)
        for ell in (1, 3, 6):
            v80 = K.Kss_all_std_const_ell(ell, c_val, L=80.0)
            v400 = K.Kss_all_std_const_ell(ell, c_val, L=400.0)
            diff = v400 - v80
            max_L_diff = max(max_L_diff, abs(diff))
            kss_L_conv.append({
                "f": f, "ell": ell, "c_star": c_val,
                "Kss_const_L80": v80, "Kss_const_L400": v400, "diff_L400_minus_L80": diff,
            })
    c0_ell1 = K.Kss_all_std_const_ell(1, 0.0, L=80.0)
    print(f"[Check 1] max |L=400 - L=80| = {max_L_diff:.3e}; Kss_const(ell=1, c=0) - 2/pi = {c0_ell1 - 2.0/np.pi:+.3e}")
    assert max_L_diff < 1e-12, f"L convergence failed: {max_L_diff}"
    assert abs(c0_ell1 - 2.0 / np.pi) < 1e-10, f"c=0 ell=1 check failed: {c0_ell1}"

    # 2. Load stored higher-spin arrays and apply exact p-independent shift idempotently
    hi_npz = dict(np.load(DATA / "c4_ell1_to_6.npz"))
    with open(DATA / "c4_ell1_to_6_summary.json") as fh:
        hi_sum = json.load(fh)
    with open(DATA / "c4_validation.json") as fh:
        val = json.load(fh)

    fs = hi_npz["f"]
    ells = hi_npz["ells"]
    c_stars = hi_npz["c_star"]
    i0 = int(np.argmin(np.abs(fs - 0.0)))
    i01 = int(np.argmin(np.abs(fs - 0.01)))
    ih = int(np.argmin(np.abs(fs - 0.5)))

    fresh_f0_ell6 = K.Kss_all_std_const_ell(6, float(c_stars[i0]), L=80.0)
    stored_f0_ell6 = float(hi_npz["Kss_const"][i0, 5])
    sh_f0_ell6 = tail_shift(6, float(c_stars[i0]))

    if abs(stored_f0_ell6 - fresh_f0_ell6) < 1e-10:
        print("[Patch] c4_ell1_to_6.npz already has the exact tail fix; skipping shift.")
    else:
        err_before = abs((stored_f0_ell6 + sh_f0_ell6) - fresh_f0_ell6)
        print(f"[Patch] Before shift (f=0, ell=6 Kss_const): stored={stored_f0_ell6:.10f}, "
              f"fresh={fresh_f0_ell6:.10f}, stored+shift-fresh={err_before:.3e}")
        assert err_before < 1e-10, f"Unexpected mismatch before shift: {err_before}"

        for idx, c_val in enumerate(c_stars):
            for el_i, ell in enumerate(ells):
                sh = tail_shift(int(ell), float(c_val))
                hi_npz["Kss"][idx, el_i, :] += sh
                hi_npz["Kss_const"][idx, el_i] += sh
                row_e = hi_sum["rows"][idx]["ells"][str(int(ell))]
                row_e["min_Kss"] = float(np.min(hi_npz["Kss"][idx, el_i, :]))
                row_e["Kss_const"] = float(hi_npz["Kss_const"][idx, el_i])

        hi_sum["global_minima"]["min_Kss_all"] = float(np.min(hi_npz["Kss"]))
        hi_sum["kss_const_tail_method"] = "exact y=1/lambda integral at L=80 (verified L=80 vs 400 to <1.3e-13)"

        # Update qed3_c0_ell123_benchmarks (imposed c=0, f=0 single-phase control)
        for rec in val["qed3_c0_ell123_benchmarks"]:
            ell = int(rec["ell"])
            sh0 = tail_shift(ell, 0.0)
            rec["control"] = "imposed c=0, f=0 (single-phase standard modes; actual massless saddle f=1/2 has Rhat=0)"
            rec["Kss_0"] = float(rec["Kss_0"] + sh0)
            rec["Kss_const"] = float(rec["Kss_const"] + sh0)

        np.savez_compressed(DATA / "c4_ell1_to_6.npz", **hi_npz)
        with open(DATA / "c4_ell1_to_6_summary.json", "w") as fh:
            json.dump(hi_sum, fh, indent=2, allow_nan=False)
        print("[Patch] Updated c4_ell1_to_6.npz and c4_ell1_to_6_summary.json.")

    # 3. Verify all 6 spins at f = 0 and f = 0.5 directly against fresh Kss_all_std_const_ell
    hi_check = np.load(DATA / "c4_ell1_to_6.npz")
    max_const_err = 0.0
    for idx in (i0, ih):
        for el_i, ell in enumerate(ells):
            fresh_c = K.Kss_all_std_const_ell(int(ell), float(c_stars[idx]), L=80.0)
            max_const_err = max(max_const_err, abs(float(hi_check["Kss_const"][idx, el_i]) - fresh_c))
    print(f"[Verify] max |stored - fresh| Kss_const over f in {{0, 0.5}}, ell=1..6: {max_const_err:.3e}")
    assert max_const_err < 1e-10
    print(f"[Verify] Updated f=0.01, ell=6, p=0 Kss = {float(hi_check['Kss'][i01, 5, 0]):.10f} "
          f"(shift = {tail_shift(6, float(c_stars[i01])):+.10e})")
    print(f"[Verify] Updated f=0.50, ell=6, p=0 Kss = {float(hi_check['Kss'][ih, 5, 0]):.10f} "
          f"(shift = {tail_shift(6, 0.0):+.10e})")
    print(f"[Verify] Updated global min Kss (ell=1..6) = {float(np.min(hi_check['Kss'])):.10f}")

    if args.verify_full_saddle:
        _, U_log = K.make_log_grid(ns=2048)
        P0, dP0 = K.leg_P_dP(complex(0.5, 0.0), U_log)
        for f_test in (0.01, 0.5):
            sad = K.EllHigherSaddle(f_test, ell_max=6, m_win=32, ns=2048)
            r6 = sad.eval_ell(6, np.array([0.0]), P0[None, :], dP0[None, :])
            idx = int(np.argmin(np.abs(hi_check["f"] - f_test)))
            d_kss = abs(float(hi_check["Kss"][idx, 5, 0]) - float(r6["Kss"][0]))
            print(f"[Verify full] f={f_test:.2f}, ell=6, p=0: |stored - fresh| = {d_kss:.3e}")
            assert d_kss < 1e-10

    # 4. Auxiliary checks: f = 1e-5 relevant singlet root, off-grid m = 1/4 pole fraction, massless diffs
    sad_tiny = K.Ell0Saddle(1e-5, kmax=40, n_per_seg=36)
    two_m_tiny = 2.0 * abs(sad_tiny.c)
    d_hol_tiny = float(optimize.brentq(
        lambda d: sad_tiny.eval_at(float(d))["Keff"], 0.625, two_m_tiny - 1e-7, xtol=1e-10
    ))
    f_pole_m025 = float(optimize.brentq(lambda f: abs(K.solve_c_star_half(f)) - 0.25, 0.15, 0.20, xtol=1e-12))
    print(f"[Aux] f=1e-5: 2|c*|={two_m_tiny:.8f}, Delta_hol={d_hol_tiny:.8f}")
    print(f"[Aux] Off-grid pole m=|c*|=1/4 at f={f_pole_m025:.8f}")

    # Check f=1/2 massless row vs stability_curves.npz and vs printed rounded targets
    ell0_npz = np.load(DATA / "c4_ell0.npz")
    ih0 = int(np.argmin(np.abs(ell0_npz["f"] - 0.5)))
    p0_half = float(ell0_npz["p0_complex"][ih0])
    stab = np.load(REPO / "computations" / "qedgn_stability_20261009" / "data" / "stability_curves.npz")
    b0 = val["qed3_c0_ell0_benchmarks"]
    print(
        f"[Aux] f=1/2 vs stability_curves.npz: "
        f"|K_std(0) - A(0)| = {abs(b0['K_std_0'] - float(stab['A'][0])):.3e}, "
        f"|K_sigma(0) - Sigma(0)| = {abs(b0['K_sigma_0'] - float(stab['Sigma'][0])):.3e}"
    )
    print(
        f"[Aux] f=1/2 vs printed targets: "
        f"K_sigma={abs(b0['K_sigma_0'] - 0.440973):.3e}, "
        f"K_std={abs(b0['K_std_0'] - 0.23596):.3e}, "
        f"k_B={abs(b0['k_B_0'] - 0.357106):.3e}, "
        f"K_eff={abs(b0['K_eff_mass_split_0'] - (-0.76404)):.3e}, "
        f"p0={abs(p0_half - 0.57409):.3e}"
    )

    val["Kss_const_L_convergence"] = kss_L_conv
    val["extra_checks_20261213"] = {
        "Kss_const_max_diff_L80_vs_L400": max_L_diff,
        "Kss_const_ell1_c0_minus_2_over_pi": float(c0_ell1 - 2.0 / np.pi),
        "f_0p01_ell6_p0_Kss_updated": float(hi_check["Kss"][i01, 5, 0]),
        "f_0p01_ell6_tail_shift": tail_shift(6, float(c_stars[i01])),
        "f_0p50_ell6_p0_Kss_updated": float(hi_check["Kss"][ih, 5, 0]),
        "f_0p50_ell6_tail_shift": tail_shift(6, 0.0),
        "f_1e_5_Delta_hol": d_hol_tiny,
        "f_1e_5_2_abs_c_star": two_m_tiny,
        "off_grid_pole_m_quarter_f": f_pole_m025,
        "f_half_vs_stability_curves_A0": float(abs(b0["K_std_0"] - float(stab["A"][0]))),
        "f_half_vs_stability_curves_Sigma0": float(abs(b0["K_sigma_0"] - float(stab["Sigma"][0]))),
        "f_half_vs_printed_targets": {
            "K_sigma_0_vs_0p440973": float(abs(b0["K_sigma_0"] - 0.440973)),
            "K_std_0_vs_0p23596": float(abs(b0["K_std_0"] - 0.23596)),
            "k_B_0_vs_0p357106": float(abs(b0["k_B_0"] - 0.357106)),
            "K_eff_0_vs_m0p76404": float(abs(b0["K_eff_mass_split_0"] - (-0.76404))),
            "p0_vs_0p57409": float(abs(p0_half - 0.57409)),
        },
    }
    with open(DATA / "c4_validation.json", "w") as fh:
        json.dump(val, fh, indent=2, allow_nan=False)
    print(f"[Done] All checks passed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

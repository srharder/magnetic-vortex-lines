#!/usr/bin/env python3
"""Audit and CSV export of the fluctuation kernels (C4).

Reads curated outputs in computations/qedgn_kernels_20261213/data/:
  c4_ell0.npz, c4_ell0_summary.json, c4_ell1_to_6.npz, c4_ell1_to_6_summary.json,
  c4_validation.json
Writes:
  data/c4_ell0_table.csv
  data/c4_ell1_to_6_summary.csv
  data/c4_harmonic_oneforms.csv
  data/audit_stage_b.json
Verifies the benchmarks, strict JSON, Ward identities, sigma-photon decoupling,
positivity of all ell=1..6 and harmonic sectors, and convergence spreads.
"""
from __future__ import annotations

import csv
import json
import signal
from pathlib import Path

import numpy as np

signal.alarm(2700)

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"


def main() -> None:
    ell0 = np.load(DATA / "c4_ell0.npz")
    hi = np.load(DATA / "c4_ell1_to_6.npz")
    with open(DATA / "c4_ell0_summary.json") as fh:
        ell0_sum = json.load(fh)
    with open(DATA / "c4_ell1_to_6_summary.json") as fh:
        hi_sum = json.load(fh)
    with open(DATA / "c4_validation.json") as fh:
        val = json.load(fh)

    # Export readable CSV tables
    with open(DATA / "c4_ell0_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "n_minus_over_Nf", "c_star", "logg_per_flavor", "V_aa", "V_cc",
            "min_Keff", "p_at_min_Keff", "min_kB", "min_Kss",
            "p0_complex", "Delta_hol_lowest", "Delta_sig_lowest",
            "kB_at_Delta_0p999", "kB_at_Delta_0p9995",
        ])
        for row in ell0_sum["rows"]:
            def fmt(x) -> str:
                return "" if x is None else f"{x:.10f}"
            w.writerow([
                f"{row['f']:.6f}", f"{row['c_star']:.12f}", f"{row['logg_per_flavor']:.12f}",
                f"{row['V_aa']:.10f}", f"{row['V_cc']:.10f}",
                f"{row['min_Keff']:.10f}", f"{row['p_at_min_Keff']:.4f}",
                f"{row['min_kB']:.10f}", f"{row['min_Kss']:.10f}",
                fmt(row["p0_complex"]), fmt(row["Delta_hol_lowest"]), fmt(row["Delta_sig_lowest"]),
                f"{row['kB_at_Delta_0p999']:.10e}", f"{row['kB_at_Delta_0p9995']:.10e}",
            ])

    with open(DATA / "c4_ell1_to_6_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "n_minus_over_Nf", "c_star", "ell",
            "min_Keff", "min_Kbb", "min_kB", "min_Kss",
            "c_ell", "c_ell_spread", "Rhat", "K_harm_abs2", "rho_ell",
            "ward_max_abs_diff", "max_abs_bs_mix", "max_abs_chis_mix",
        ])
        for row in hi_sum["rows"]:
            for ell_str, e in row["ells"].items():
                w.writerow([
                    f"{row['f']:.6f}", f"{row['c_star']:.12f}", int(ell_str),
                    f"{e['min_Keff']:.10f}", f"{e['min_Kbb']:.10f}", f"{e['min_kB']:.10f}", f"{e['min_Kss']:.10f}",
                    f"{e['c_ell']:.10f}", f"{e['c_ell_spread']:.4e}", f"{e['Rhat']:.10f}",
                    f"{e['K_harm_abs2']:.10f}", f"{e['rho_ell']:.10f}",
                    f"{e['ward_max_abs_diff']:.4e}", f"{e['max_abs_bs_mix']:.4e}", f"{e['max_abs_chis_mix']:.4e}",
                ])

    with open(DATA / "c4_harmonic_oneforms.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n_minus_over_Nf", "c_star", "ell", "Re_K_harm_c_ell", "Im_K_harm_Rhat", "abs_K_harm", "rho_ell"])
        for row in hi_sum["rows"]:
            for ell_str, e in row["ells"].items():
                w.writerow([
                    f"{row['f']:.6f}", f"{row['c_star']:.12f}", int(ell_str),
                    f"{e['c_ell']:.10f}", f"{e['Rhat']:.10f}",
                    f"{np.sqrt(e['K_harm_abs2']):.10f}", f"{e['rho_ell']:.10f}",
                ])

    # Benchmark and consistency audit
    fs = ell0["f"]
    i0 = int(np.argmin(np.abs(fs - 0.0)))
    iq = int(np.argmin(np.abs(fs - 0.25)))
    ih = int(np.argmin(np.abs(fs - 0.50)))
    fc = float(ell0_sum["stability_threshold"]["f_c"])

    # Relevant singlet dimensions on 0 < f < f_c
    rel_dims = [
        {"f": r["f"], "Delta_hol_lowest": r["Delta_hol_lowest"], "Delta_sig_lowest": r["Delta_sig_lowest"]}
        for r in ell0_sum["rows"]
        if 0.0 < r["f"] < fc
    ]

    # Convergence spreads
    max_ell0_kmax = max(abs(r["Keff_0_diff_kmax56"]) for r in val["ell0_convergence"])
    max_ell0_grid = max(abs(r["Keff_0_diff_grid48"]) for r in val["ell0_convergence"])
    max_hi_m42_keff = max(abs(r["Keff_0_diff_m42"]) for r in val["ell_higher_convergence"])
    max_hi_ns_keff = max(abs(r["Keff_0_diff_ns3072"]) for r in val["ell_higher_convergence"])
    max_hi_m42_cell = max(abs(r["c_ell_diff_m42"]) for r in val["ell_higher_convergence"])
    max_hi_ns_cell = max(abs(r["c_ell_diff_ns3072"]) for r in val["ell_higher_convergence"])
    max_hi_m42_rhat = max(abs(r["Rhat_diff_m42"]) for r in val["ell_higher_convergence"])
    max_hi_m42_kss = max(abs(r["Kss_0_diff_m42"]) for r in val["ell_higher_convergence"])

    audit = {
        "n_f": int(len(fs)),
        "n_f_below_0p05": int(np.sum(fs <= 0.05 + 1e-12)),
        "ells_computed": [0] + [int(x) for x in hi["ells"]],
        "benchmarks": {
            "L_pi2_min_Keff_ell0": float(ell0["min_Keff"][i0]),
            "L_pi2_Delta_hol_lowest": float(ell0["Delta_hol_lowest"][i0]),
            "L_pi2_Delta_sig_lowest": float(ell0["Delta_sig_lowest"][i0]),
            "stability_threshold_fc": fc,
            "f_quarter_p0_complex": float(ell0["p0_complex"][iq]),
            "f_half_K_sigma_0": float(ell0["min_Kss"][ih]),
            "f_half_K_eff_0": float(ell0["min_Keff"][ih]),
            "f_half_p0_complex": float(ell0["p0_complex"][ih]),
        },
        "relevant_singlets_stable_window": rel_dims,
        "positivity_ell1_to_6_all_27_f": {
            "all_Keff_positive": bool(np.all(hi["Keff"] > 0.0)),
            "all_Kbb_positive": bool(np.all(hi["Kbb"] > 0.0)),
            "all_kB_positive": bool(np.all(hi["kB"] > 0.0)),
            "all_Kss_positive": bool(np.all(hi["Kss"] > 0.0)),
            "all_harmonic_c_ell_positive": bool(np.all(hi["c_ell"] > 0.0)),
            "min_Keff": float(np.min(hi["Keff"])),
            "min_Kbb": float(np.min(hi["Kbb"])),
            "min_kB": float(np.min(hi["kB"])),
            "min_Kss": float(np.min(hi["Kss"])),
            "min_c_ell": float(np.min(hi["c_ell"])),
            "ell1_to_6_min_by_ell": {
                str(int(ell)): {
                    "min_Keff": float(np.min(hi["Keff"][:, ell - 1, :])),
                    "min_kB": float(np.min(hi["kB"][:, ell - 1, :])),
                    "min_Kss": float(np.min(hi["Kss"][:, ell - 1, :])),
                    "min_c_ell": float(np.min(hi["c_ell"][:, ell - 1])),
                    "max_abs_Rhat": float(np.max(np.abs(hi["Rhat"][:, ell - 1]))),
                }
                for ell in hi["ells"]
            },
        },
        "ward_and_decoupling": {
            "max_ward_diff_all": float(np.max(hi["ward_max_abs_diff"])),
            "max_c_ell_spread_all": float(np.max(hi["c_ell_spread"])),
            "max_bs_mix_ell0": float(max(r["max_abs_bs_bubble"] for r in ell0_sum["rows"])),
            "max_bs_mix_ell1_to_6": float(np.max(hi["max_abs_bs_mix"])),
            "max_chis_mix_ell1_to_6": float(np.max(hi["max_abs_chis_mix"])),
        },
        "convergence_spreads": {
            "ell0_Keff_kmax_40_vs_56": max_ell0_kmax,
            "ell0_Keff_grid_36_vs_48": max_ell0_grid,
            "ell1_to_6_Keff_mwin_32_vs_42": max_hi_m42_keff,
            "ell1_to_6_Keff_ns_2048_vs_3072": max_hi_ns_keff,
            "ell1_to_6_c_ell_mwin_32_vs_42": max_hi_m42_cell,
            "ell1_to_6_c_ell_ns_2048_vs_3072": max_hi_ns_cell,
            "ell1_to_6_Rhat_mwin_32_vs_42": max_hi_m42_rhat,
            "ell1_to_6_Kss_mwin_32_vs_42": max_hi_m42_kss,
        },
        "harmonic_limit_checks": val["harmonic_limit_checks"],
        "qed3_c0_ell0_benchmarks": val["qed3_c0_ell0_benchmarks"],
        "qed3_c0_ell123_benchmarks": val["qed3_c0_ell123_benchmarks"],
        "Kss_const_L_convergence": val.get("Kss_const_L_convergence", []),
        "extra_checks_20261213": val.get("extra_checks_20261213", {}),
        "mutation_test_gauss_law": val["mutation_test_gauss_law"],
    }

    with open(DATA / "audit_stage_b.json", "w") as fh:
        json.dump(audit, fh, indent=2, allow_nan=False)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Collect the key numbers of saddles.json, validation.json and kernel_sigma.json into one file,
data/results_qedgn_gn_cloud_20261009.json.  Runtime < 1 s."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[3] / "computations" / "qedgn_gn_cloud_20261009" / "data"


def main():
    s = json.load(open(OUT / "saddles.json"))
    v = json.load(open(OUT / "validation.json"))
    k = json.load(open(OUT / "kernel_sigma.json"))
    curve = np.loadtxt(OUT / "saddle_curve.csv", delimiter=",", skiprows=1)
    sig = {round(r["f"], 2): r for r in k["half_flux"]}
    rows = []
    for f in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]:
        i = int(np.argmin(np.abs(curve[:, 0] - f)))
        r = {"f": float(curve[i, 0]), "c_star": float(curve[i, 1]), "logg_per_flavor": float(curve[i, 2]),
             "Vpp": float(curve[i, 3]), "Delta_chi_s=+1": float(curve[i, 4]),
             "Delta_chi_s=-1": float(curve[i, 5]) if f > 0 else None, "Delta_kappa=+-1": float(curve[i, 6])}
        if round(f, 2) in sig:
            q = sig[round(f, 2)]
            r.update({"sigma_l0_lowest_Delta": q["zeros"][0] if q["zeros"] else None,
                      "sigma_K_at_nu=0": q["K_at_nu=0"], "sigma_first_double_trace": q["Delta_first_double_trace"]})
        rows.append(r)
    res = {
        "conventions": s["conventions"],
        "scheme": "critical point: zeta-regularized channel sum + analytic continuation in the H^2 spectral parameter "
                  "(only power divergences removed); equals a proper-time cutoff with the c/sqrt(pi eps) term removed",
        "alpha0": {"roots": s["alpha0"]["roots"], "G_over_c3_small_c": v["iv"]["extrapolated_c3_coefficient"],
                   "pi_log2": v["iv"]["pi_log2"], "V4_coefficient": v["iv"]["v4 = c^4 coefficient of V(0,c)"]},
        "half_flux_curve": rows,
        "integer_configurations": [{kk: e[kk] for kk in ["N_f", "n_plus", "n_minus", "f", "c_star", "logg_total",
                                                          "logg_per_flavor", "Vpp", "sea_charge", "can_end",
                                                          "unbroken_flavor", "spectrum"]}
                                   for e in s["integer_configurations"]],
        "checks": {
            "two_pi_V00_raw": v["i"]["two_pi_V00_raw"], "minus_F_S3_Dirac": v["i"]["minus_F_S3_Dirac"],
            "G_half_c=1e-8": [v["ii"]["rows"][0]["G(1/2,c;+)"], v["ii"]["rows"][0]["G(1/2,c;-)"]],
            "one_over_2pi": v["ii"]["one_over_2pi"],
            "logg_half_c0": v["iii"]["two_pi_[V(1/2,0)-V(0,0)]"], "logg_QED3_closed_form": v["iii"]["closed_form"],
            "position_space_c2_finite_part": v["iv"]["position_space"]["fit_finite_part_B"],
            "GHK_a_sigma2_d3": v["iv"]["GHK_a_sigma^2_at_d=3+-1e-8"], "one_over_3log2": v["iv"]["1/(3 log 2)"],
            "proper_time_max_abs_diff": max(abs(r["diff"]) for r in v["vi"]),
            "per_channel_scheme_constant_k": sorted(set(round(r["k_std"], 13) for r in v["vii"]["rows"])),
            "J0": v["ix"]["J(0)_mpmath"], "minus_1_plus_gamma_over_pi": v["ix"]["-(1+gamma)/pi"],
            "sigma_kernel_trivial_line_max_abs_dev": max(abs(r["K_channel_sum"] - r["K_exact_flat_correlator"])
                                                          for r in k["trivial_line_check"] if "Delta" in r),
            "sigma_kernel_trivial_line_pointwise_ratios": [r["pointwise_ratio_channel_sum_over_exact"]
                                                           for r in k["trivial_line_check"] if "u" in r],
            "sigma_kernel_mass_split_nu0": k["cross_check_mass_split_nu0"],
            "current_at_saddle_f0": s["current_check"][0],
        },
    }
    json.dump(res, open(OUT / "results_qedgn_gn_cloud_20261009.json", "w"), indent=1, default=float)
    print("wrote", OUT / "results_qedgn_gn_cloud_20261009.json")


if __name__ == "__main__":
    main()

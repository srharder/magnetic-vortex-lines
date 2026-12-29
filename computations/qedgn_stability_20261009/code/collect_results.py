#!/usr/bin/env python3
"""Collect the key numbers into data/results_qedgn_stability_20261009.json (run after all run_*.py)."""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from gnk import core as C  # noqa: E402

O = C.OUT
s0 = json.load(open(O / "sigma_ell0_summary.json")); st = json.load(open(O / "stability_ell0.json"))
s1 = json.load(open(O / "sigma_ell1.json")); ck = json.load(open(O / "checks.json")); gc = json.load(open(O / "grid_convergence.json"))
d = np.load(O / "sigma_ell0.npz"); nu = d["nu"]; h = 1 / np.cosh(np.pi * nu)
d1 = np.load(O / "sigma_ell1.npz"); nu1 = d1["nu"]
at = lambda arr, x, v: float(arr[np.argmin(abs(x - v))])

table0 = [{"nu": v, "Sigma": at(d["Sigma"], nu, v), "K0_trivial": at(d["K0_sigma_closed"], nu, v), "K_std": at(d["Kstd_photon"], nu, v),
           "k_B": at(d["k_B_stored"], nu, v), "Sigma_minus_sech": at(d["Sigma"] - h, nu, v), "Kstd_minus_sech": at(d["Kstd_photon"] - h, nu, v),
           "trace_A_plus_Sigma_minus_sech": at(d["Kstd_photon"] + d["Sigma"] - h, nu, v)}
          for v in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 6.0, 10.0)]
table1 = [{"nu": v, "K1_sigma_half_flux": at(d1["K1_half"], nu1, v), "K1_sigma_trivial": at(d1["K1_zero_closed"], nu1, v),
           "flat": at(d1["flat"], nu1, v)} for v in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0)]
cont = {}
for r in ck["7_continuation_to_i/2"]:
    cont.setdefault(r["kernel"], []).append(r)
res = {
    "conventions": "per flavor, kernels = 2 pi x one-flavor polarization; sigma with unit Yukawa vertex; b = delta a_phi; "
                   "chi unit-normalized coexact photon; h(nu) = 1/cosh(pi nu); lambda = 1/4 + nu^2",
    "ell0_structure_derived": {
        "K_ss": "Sigma(nu) - <cos^2 theta> h(nu)", "K_bb": "K_std(nu) - <sin^2 theta> h(nu)",
        "K_bs": "-<sin theta cos theta> h(nu)", "K_schi": "i <cos theta>/(pi sqrt(lambda)) (contact term)",
        "K_bchi": "i <sin theta>/(pi sqrt(lambda)) (QED3 note)", "K_chichi": "k_B(nu) (theta independent)"},
    "Sigma_exact_values_derived": {"Sigma(i/2)": "1/pi", "K0_trivial(i/2)": "0", "K0_trivial(nu)": "(pi/2)|Gamma(3/4+i nu/2)/Gamma(1/4+i nu/2)|^2",
                                   "R_exc(nu)": "(1/pi)[gamma_E + Re psi(1/2+i nu)] + 1/(2 cosh pi nu)",
                                   "K1_trivial(nu)": "(pi/2)|Gamma(5/4+i nu/2)/Gamma(3/4+i nu/2)|^2", "K1_half(i/2)": "2/pi", "K1_trivial(i/2)": "pi/4"},
    "table_ell0_computed": table0, "table_ell1_computed": table1,
    "stability_ell0_computed": {"A(0)": st["A(0)=K_std(0)"], "Sigma(0)": st["Sigma(0)"], "k_B(0)": st["k_B(0)"],
                                "lines": st["lines"], "T_family_table": st["T_family_table"], "L_pm_pi2": st["L_pm_pi2"],
                                "universal": st["universal"], "disk_grid_121x121": st["disk"],
                                "QED3_mass_split_nu0": st["QED3_mass_split_nu0"], "balanced_split_sigma_nu0": st["balanced_split_sigma_block_nu0"]},
    "ell1_computed": {k: s1[k] for k in ("K1_half_min", "K1_half_nu_at_min", "constant_mode_trivial", "constant_mode_half_flux",
                                         "trivial_max_abs_dev_nu_le_2", "trivial_max_abs_dev_nu_le_12", "half_spread_over_KMAX_nu_le_2",
                                         "half_spread_over_KMAX_all")},
    "validation_computed": {
        "trivial_ell0_max_abs_dev_nu_le_2": s0["trivial_line_max_abs_dev_nu_le_2"],
        "trivial_ell0_max_abs_dev_nu_le_10": s0["trivial_line_max_abs_dev_nu_le_10"],
        "trivial_ell0_max_rel_dev_nu_le_30": s0["trivial_line_max_rel_dev_all"],
        "Kstd_recomputed_vs_QED3_table_nu_le_3": s0["Kstd_recomputed_vs_stored_max_abs_nu_le_3"],
        "Kstd_recomputed_vs_QED3_table_all": s0["Kstd_recomputed_vs_stored_max_abs_all"],
        "Sigma_spread_KMAX_32_48_64_and_tail_forms_nu_le_2": s0["Sigma_spread_over_KMAX_and_tail_forms_nu_le_2"],
        "Sigma_radial_grid_768_and_1152_vs_576_nu_le_2": max(gc["max_abs_Sigma_g64_minus_g48_nu_le_2"], gc["max_abs_Sigma_g48s_minus_g48_nu_le_2"]),
        "Sigma_radial_grid_768_and_1152_vs_576_nu_le_12": max(gc["max_abs_Sigma_g64_minus_g48_all"], gc["max_abs_Sigma_g48s_minus_g48_all"]),
        "exceptional_closed_form_vs_quadrature_max": s0["exceptional_closed_vs_grid_max"],
        "zeta_constant_modes": ck["3_zeta_constant_modes"],
        "per_channel_constant_modes_max_dev": max(max(abs(r["sigma_num"] - r["sigma_closed"]), abs(r["photon_num"] - r["photon_closed"]),
                                                      abs(r["4Tb2_num"] - r["4Tb2_closed"])) for r in ck["2_per_channel_constant_modes"]),
        "trivial_transform_identity_max_dev": max(abs(r["diff"]) for r in ck["4_trivial_transform"]),
        "theta_dependence_quadrature_max_dev": max(max(abs(r["dK_ss_num"] - r["dK_ss_closed"]), abs(r["K_bs_num"] - r["K_bs_closed"]))
                                                   for r in ck["5_theta_dependence"]),
        "continuation_to_i/2_nu_le_0.6": {k: [(r["deg"], r["value_at_i/2"]) for r in v if r["nu_max"] == 0.6] for k, v in cont.items()},
        "continuation_to_i/2_all_fits_range": {k: [min(r["value_at_i/2"] for r in v), max(r["value_at_i/2"] for r in v)] for k, v in cont.items()},
        "Sigma_minus_trivial_times_nu2": s0["Sigma_minus_trivial_times_nu2_at"],
        "scipy_hyp2f1_rel_err_vs_mpmath": ck["1_scipy_vs_mpmath_propagator"],
    },
}
json.dump(res, open(O / "results_qedgn_stability_20261009.json", "w"), indent=1)
print(json.dumps({k: res[k] for k in ("stability_ell0_computed",)}, indent=1)[:4000])

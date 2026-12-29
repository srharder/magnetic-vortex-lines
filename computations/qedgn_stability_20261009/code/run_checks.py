#!/usr/bin/env python3
"""Checks of the closed forms and exact relations used for the sigma kernel (writes checks.json).

 1. scipy vs mpmath hypergeometric propagators at large kappa (why the channel store uses mpmath).
 2. Per-channel constant modes: B^sigma_k(i/2) - B^sigma_1(i/2) and the photon analog against F'(k)/k and F''(k);
    the exceptional channel at theta = pi/2 against kappa = 1; 4 T[b^2](i/2) against (1/2pi)(2k psi'(k) - 1/k).
 3. The four zeta-regularized constant modes (sigma 0 and 1/pi, photon pi/8 and 1/2pi).
 4. Trivial-line transform Int e^{-|l|u} P_{-1/2+i nu}(cosh u) du against the Gamma ratio (l = 0, 1, 2).
 5. Exceptional channel: closed form of R_e(nu) against quadrature and the w-series; theta dependence of the sigma
    block (-cos^2 theta / cosh pi nu) and of the holonomy-sigma mixing (-sin theta cos theta / cosh pi nu) by quadrature.
 6. Sigma-coexact mixing: pairwise cancellation of a_k b_k between kappa and -kappa; flux of the exceptional potential.
 7. Continuation of Sigma(nu), K0(nu) and K_std(nu) to nu = i/2 by polynomials in nu^2 (targets 1/pi, 0, 1/2pi).
"""
from __future__ import annotations

import json
import sys

import mpmath as mp
import numpy as np
from scipy.special import digamma, polygamma

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from gnk import core as C, closed_forms as CF  # noqa: E402


def fine_grid():
    segs = list(np.logspace(-6, np.log10(60), 44))
    U, W = C.gauss_grid(32, segs)
    return U, W


def main():
    out = {}
    # 1 ---------------------------------------------------------------------------------------------------------
    rows = []
    for k in (8, 16, 24, 30, 36, 40):
        U = np.array([0.02, 0.2, 0.4, 0.5, 0.63])
        a, b = C.propagator_std(k, U); am, bm = C.propagator_std_mp(k, U, dps=30)
        rows.append({"kappa": k, "max_rel_err_scipy": float(np.max(np.abs(np.r_[a / am - 1, b / bm - 1])))})
    out["1_scipy_vs_mpmath_propagator"] = rows
    # 2 ---------------------------------------------------------------------------------------------------------
    U, W = fine_grid(); sh = np.sinh(U); w = 1 / np.cosh(U / 2) ** 2; omw = np.tanh(U / 2) ** 2
    T0 = lambda k: 2 * np.pi * np.sum(W * sh * k)
    cl_s = lambda k: (2 * digamma(k) + 1 / k) / (2 * np.pi)
    cl_p = lambda k: (2 * digamma(k) + 2 * k * polygamma(1, k)) / (2 * np.pi)
    a1, b1 = C.propagator_std_mp(1.0, U)
    rows = []
    for k in (0.5, 1.5, 2.0, 3.0, 5.5, 10.0):
        a, b = C.propagator_std_mp(k, U)
        ds = T0(-2 * (a * a + b * b)) - T0(-2 * (a1 * a1 + b1 * b1)); dp = -T0(2 * (a * a - b * b)) + T0(2 * (a1 * a1 - b1 * b1))
        rows.append({"kappa": k, "sigma_num": ds, "sigma_closed": cl_s(k) - cl_s(1.0),
                     "photon_num": dp, "photon_closed": cl_p(k) - cl_p(1.0),
                     "4Tb2_num": T0(4 * b * b), "4Tb2_closed": (2 * k * polygamma(1, k) - 1 / k) / (2 * np.pi)})
    out["2_per_channel_constant_modes"] = rows
    Pi_e = -(1 / (8 * np.pi ** 2)) * w ** 2 / omw
    out["2_exceptional_pi2_minus_kappa1"] = {"num": T0(Pi_e + 2 * (a1 * a1 + b1 * b1)), "closed": -1 / (2 * np.pi)}
    # 3 ---------------------------------------------------------------------------------------------------------
    out["3_zeta_constant_modes"] = CF.zeta_constant_modes()
    # 4 ---------------------------------------------------------------------------------------------------------
    mp.mp.dps = 25
    rows = []
    for nu in (0.0, 0.3, 1.0, 2.5):
        for ell in (0, 1, 2):
            f = lambda u: mp.exp(-ell * u) * mp.re(mp.legenp(-mp.mpf(1) / 2 + 1j * mp.mpf(nu), 0, mp.cosh(u)))
            num = mp.quad(f, [0, 1, 4, 10, 25, 60, 120])
            a_ = (ell + mp.mpf(1) / 2 + 1j * mp.mpf(nu)) / 2; b_ = (ell + mp.mpf(3) / 2 + 1j * mp.mpf(nu)) / 2
            cl = mp.re(mp.gamma(a_) * mp.gamma(mp.conj(a_)) / (2 * mp.gamma(b_) * mp.gamma(mp.conj(b_))))
            rows.append({"nu": nu, "ell": ell, "num": float(num), "closed": float(cl), "diff": float(num - cl)})
    out["4_trivial_transform"] = rows
    # 5 ---------------------------------------------------------------------------------------------------------
    g = C.Grid(); nus = [0.0, 0.25, 0.5, 1.0, 2.0, 5.0]; Pm1 = g.Pm1(nus)
    rows = []
    for th in (0.0, 0.3, np.pi / 4, 1.2, np.pi / 2):
        for nu in nus:
            dss = g.T(C.Pi_sigma_exc(th, g) - C.Pi_sigma_exc_pi2(g), Pm1[nu])
            be = np.cos(th) / (4 * np.pi * np.cosh(g.U / 2)); ce = np.sin(th) / (4 * np.pi * np.cosh(g.U / 2))
            dbs = g.T(-4 * be * ce, Pm1[nu])
            rows.append({"theta": th, "nu": nu, "dK_ss_num": dss, "dK_ss_closed": -np.cos(th) ** 2 / np.cosh(np.pi * nu),
                         "K_bs_num": dbs, "K_bs_closed": -np.sin(th) * np.cos(th) / np.cosh(np.pi * nu)})
    out["5_theta_dependence"] = rows
    out["5_R_exc"] = [{"nu": nu, "closed": float(CF.R_exc_pi2([nu])[0]), "grid": g.Tsub(C.Pi_sigma_exc_pi2(g), Pm1[nu]),
                       "series": CF.R_exc_pi2_series(nu)} for nu in nus[:5]]
    # 6 ---------------------------------------------------------------------------------------------------------
    store = C.ChannelStore(g)
    canc = max(float(np.max(np.abs(store.get(k)[0] * store.get(k)[1] + store.get(-k)[0] * store.get(-k)[1])))
               for k in (1.0, 2.0, 5.0))
    u = np.array([0.1, 1.0, 5.0])
    flux = 2 * np.pi * np.sinh(u) * (1 / (2 * np.pi ** 2)) / np.sinh(u)      # 2 pi sinh u G'(u) with G = log tanh(u/2)/2pi^2
    out["6_sigma_coexact"] = {"max_|a_k b_k + a_-k b_-k|": canc,
                              "exceptional_flux_over_cos_theta_(i omitted)": flux.tolist(), "target_1/pi": 1 / np.pi}
    # 7 ---------------------------------------------------------------------------------------------------------
    d = np.load(C.OUT / "sigma_ell0.npz"); nu = d["nu"]
    rows = []
    for name, target in (("Sigma", 1 / np.pi), ("K0_sigma", 0.0), ("Kstd_photon", 1 / (2 * np.pi))):
        y = d[name]
        for numax in (0.6, 0.8, 1.0):
            for deg in (3, 4, 5):
                sel = nu <= numax + 1e-9
                c = np.polyfit(nu[sel] ** 2, y[sel], deg)
                rows.append({"kernel": name, "nu_max": numax, "deg": deg, "value_at_i/2": float(np.polyval(c, -0.25)), "target": target})
    out["7_continuation_to_i/2"] = rows
    json.dump(out, open(C.OUT / "checks.json", "w"), indent=1, default=float)
    # compact printout
    print("1:", [(r["kappa"], f"{r['max_rel_err_scipy']:.1e}") for r in out["1_scipy_vs_mpmath_propagator"]])
    print("2: max dev sigma", max(abs(r["sigma_num"] - r["sigma_closed"]) for r in out["2_per_channel_constant_modes"]),
          " photon", max(abs(r["photon_num"] - r["photon_closed"]) for r in out["2_per_channel_constant_modes"]),
          " 4Tb2", max(abs(r["4Tb2_num"] - r["4Tb2_closed"]) for r in out["2_per_channel_constant_modes"]),
          " exc", out["2_exceptional_pi2_minus_kappa1"])
    print("3:", {k: v["diff"] for k, v in out["3_zeta_constant_modes"].items()})
    print("4: max |diff|", max(abs(r["diff"]) for r in out["4_trivial_transform"]))
    print("5: max dev K_ss", max(abs(r["dK_ss_num"] - r["dK_ss_closed"]) for r in out["5_theta_dependence"]),
          " K_bs", max(abs(r["K_bs_num"] - r["K_bs_closed"]) for r in out["5_theta_dependence"]),
          " R_exc", max(max(abs(r["closed"] - r["grid"]), abs(r["closed"] - r["series"])) for r in out["5_R_exc"]))
    print("6:", out["6_sigma_coexact"])
    for name in ("Sigma", "K0_sigma", "Kstd_photon"):
        vals = [r["value_at_i/2"] for r in out["7_continuation_to_i/2"] if r["kernel"] == name]
        print("7:", name, f"min {min(vals):.6f} max {max(vals):.6f}")


if __name__ == "__main__":
    main()

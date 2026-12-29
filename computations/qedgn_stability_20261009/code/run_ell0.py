#!/usr/bin/env python3
"""Sigma kernel of QED-GN+ at circle momentum ell = 0 on the 189 nu values of the QED3 photon table.

Computes, per flavor and normalized as 2 pi times the one-flavor polarization:
  * K0_sigma(nu): trivial line (alpha = 0), channel sum, compared with the closed form (pi/2)|G(3/4+i nu/2)/G(1/4+i nu/2)|^2;
  * Sigma(nu):    half flux, all standard channels plus the exceptional channel at theta = pi/2;
                  the full sigma block for phase theta is Sigma(nu) - cos^2(theta)/cosh(pi nu);
  * Kstd_photon(nu): the QED3 holonomy kernel K_std recomputed with the same (mpmath) propagators, for comparison with
                  the stored QED3 table data/cache/ell0_dense_photon_copy.npz;
  * W(nu) = K_std - Sigma = 4 sum_kappa T[b_kappa^2] (regularized): an independent route to Sigma through the photon.
Method: K(nu) = M + sum_channels T[Pi (P_nu - 1)] + tail, with M the zeta-regularized constant mode (closed forms in
gnk/closed_forms.py), channels |kappa| <= KMAX explicit and the tail fitted by c2/k^2 + c4/k^4 + c6/k^6 (Hurwitz sums).
Usage: python run_ell0.py [KMAX]   (default 64; the channel cache makes reruns fast).
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from scipy.special import zeta as hurwitz

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from gnk import core as C, closed_forms as CF  # noqa: E402

KMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 64


def tail_sum(ks, R, kmax_used, window=16, powers=(2, 4, 6)):
    """Sum of R over channels |kappa| <= kmax_used plus the fitted inverse-power tail beyond."""
    ks = np.asarray(ks); sel = ks <= kmax_used + 1e-9
    kk, RR = ks[sel], R[sel]
    fit = kk > kmax_used - window
    A = np.vstack([kk[fit] ** (-float(p)) for p in powers]).T
    c = np.linalg.lstsq(A, RR[fit], rcond=None)[0]
    start = kk.max() + 1
    tail = sum(c[i] * hurwitz(float(p), start) for i, p in enumerate(powers))
    return RR.sum(axis=0) + tail, tail


def main():
    t0 = time.time()
    ph = np.load(C.PHOTON_DENSE)
    nus = [float(x) for x in ph["nu"]]
    g = C.Grid()
    Pm1 = g.Pm1(nus, verbose=True)
    store = C.ChannelStore(g)
    ks_half = [float(n) for n in range(1, KMAX + 1)]
    ks_zero = [n + 0.5 for n in range(0, KMAX)]
    for k in ks_half + ks_zero:
        store.get(k)
    store.save()
    PM = np.array([Pm1[n] for n in nus]).T
    kernW = (g.W * g.sh)[:, None] * PM                     # quadrature weights x sinh u x (P_nu - 1)

    def R(ks, kind):
        rows = []
        for k in ks:
            a, b = store.get(k)
            if kind == "sigma":
                rows.append(-2 * (a * a + b * b))           # + T[tr S S]
            elif kind == "photon":
                rows.append(-2 * (a * a - b * b))           # - T[tr S g S g]
            elif kind == "b2":
                rows.append(4 * b * b)
        return 2 * np.pi * np.array(rows) @ kernW

    Rs_h, Rs_0 = R(ks_half, "sigma"), R(ks_zero, "sigma")
    Rp_h, Rb_h = R(ks_half, "photon"), R(ks_half, "b2")
    Re = CF.R_exc_pi2(nus)                                   # exceptional channel, theta = pi/2 (sigma) / 0 (photon)
    Re_grid = np.array([g.Tsub(C.Pi_sigma_exc_pi2(g), Pm1[n]) for n in nus])

    res = {}
    for kk in (32, 48, KMAX):
        for name, powers in (("even", (2, 4, 6)), ("all", (2, 3, 4, 5))):
            s0, t0_ = tail_sum(ks_zero, Rs_0, kk - 0.5, powers=powers)
            sh, th = tail_sum(ks_half, Rs_h, kk, powers=powers)
            p, tp = tail_sum(ks_half, Rp_h, kk, powers=powers)
            bb, tb = tail_sum(ks_half, Rb_h, kk, powers=powers)
            res[(kk, name)] = dict(K0=0.0 + 2 * s0, Sigma=1 / np.pi + 2 * sh + Re, Kstd=1 / (2 * np.pi) + 2 * p + Re,
                                   W=-1 / (2 * np.pi) + 2 * bb, tail0=2 * t0_, tailh=2 * th)
    best = res[(KMAX, "even")]
    nu = np.array(nus)
    K0_closed = CF.trivial_sigma_kernel(nu)
    out = dict(nu=nu, K0_sigma=best["K0"], K0_sigma_closed=K0_closed, Sigma=best["Sigma"], Kstd_photon=best["Kstd"],
               Kstd_photon_stored=ph["K_std"], k_B_stored=ph["k_B"], W=best["W"], R_exc=Re, R_exc_grid=Re_grid,
               tail_sigma_half=best["tailh"], tail_sigma_zero=best["tail0"])
    for (kk, name), r in res.items():
        out[f"Sigma_K{kk}_{name}"] = r["Sigma"]; out[f"K0_K{kk}_{name}"] = r["K0"]
    np.savez(C.OUT / "sigma_ell0.npz", **out)

    def at(arr, v):
        return float(arr[np.argmin(abs(nu - v))])
    summ = {
        "KMAX": KMAX, "grid": f"{len(g.U)} Gauss points on {len(g.segments) - 1} segments, u in (0, 300)",
        "trivial_line_max_abs_dev_nu_le_2": float(np.max(abs(best["K0"] - K0_closed)[nu <= 2])),
        "trivial_line_max_abs_dev_nu_le_10": float(np.max(abs(best["K0"] - K0_closed)[nu <= 10])),
        "trivial_line_max_rel_dev_all": float(np.max(abs(best["K0"] / K0_closed - 1))),
        "exceptional_closed_vs_grid_max": float(np.max(abs(Re - Re_grid))),
        "Sigma_route_check_max_abs(Kstd_recomputed - W - Sigma)": float(np.max(abs(best["Kstd"] - best["W"] - best["Sigma"]))),
        "Kstd_recomputed_vs_stored_max_abs_nu_le_3": float(np.max(abs(best["Kstd"] - ph["K_std"])[nu <= 3])),
        "Kstd_recomputed_vs_stored_max_abs_all": float(np.max(abs(best["Kstd"] - ph["K_std"]))),
        "Sigma_spread_over_KMAX_and_tail_forms_nu_le_2": float(np.max([np.max(abs(r["Sigma"] - best["Sigma"])[nu <= 2]) for r in res.values()])),
        "Sigma_spread_over_KMAX_and_tail_forms_all": float(np.max([np.max(abs(r["Sigma"] - best["Sigma"])) for r in res.values()])),
        "Sigma_at": {str(v): at(best["Sigma"], v) for v in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.5, 2, 3, 6, 10, 20, 30)},
        "K0_at": {str(v): at(best["K0"], v) for v in (0, 0.5, 1, 2, 6, 10, 30)},
        "Kstd_recomputed_at": {str(v): at(best["Kstd"], v) for v in (0, 0.2, 0.4, 0.6, 1, 2, 6)},
        "Sigma_over_flat_at": {str(v): at(best["Sigma"] / CF.flat_sigma(nu), v) for v in (0, 1, 2, 6, 10, 20, 30)},
        "Sigma_minus_trivial_times_nu2_at": {str(v): at((best["Sigma"] - K0_closed) * nu ** 2, v) for v in (4, 6, 10, 15, 20, 30)},
        "min_Sigma": float(best["Sigma"].min()), "Sigma_monotone": bool(np.all(np.diff(best["Sigma"]) > 0)),
        "seconds": time.time() - t0,
    }
    json.dump(summ, open(C.OUT / "sigma_ell0_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

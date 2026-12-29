#!/usr/bin/env python3
"""Sigma-sigma block at circle momentum ell = 1 (half flux and trivial line); writes sigma_ell1.npz / sigma_ell1.json.

At ell = 1 the scalar vertex e^{i phi} pairs channel kappa with kappa - 1:
    K^(1)(x, y) = sum_kappa tr[S_kappa(x,y) S_{kappa-1}(y,x)] = sum_kappa 2(-a a' - b b' + c c')   (signed b).
At half flux the exceptional channel enters the two pairs (1, e) and (e, -1), whose sum is -4 a_1 a_e for every theta,
so K^(1) does not depend on the boundary data.  Constant mode (nu = i/2) of a pair, from the resolvent identity
S_kappa S_kappa' = (i/(kappa+kappa')) gamma^phi (S_{-kappa} - S_kappa'):
    P(kappa, kappa') = -2 [b_kappa(0) + b_kappa'(0)] / (kappa + kappa'),
b(0) the coincident value of b (regular part b_0(M) = -(1/4pi)(2 M psi(M) + 1) up to a term linear in M, b_e(0) = cos(theta)/4pi;
the logarithmic UV part and any term linear in kappa give the same constant for every pair, which drops out of the
zeta-regularized sums; relative to log sinh(u/2) the regular part is b_0(M) - gamma M/2pi, checked in check_b0).  The channel sum is
zeta-regularized in the pair midpoint m = kappa - 1/2 (m in Z + 1/2 at half flux, m in Z for the trivial line), with
P(m) = (1/pi) log|m| + O(m^-2).  The trivial line must reproduce (pi/2)|Gamma((5/2+i nu)/2)/Gamma((3/2+i nu)/2)|^2,
whose value at nu = i/2 is pi/4.
"""
from __future__ import annotations

import json
import sys

import mpmath as mp
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from gnk import core as C, closed_forms as CF  # noqa: E402
from run_ell0 import tail_sum  # noqa: E402

KMAX = 64


def b0(M):
    """Regular part of b at coincident points for the standard channel of mass M > 0 (mpmath)."""
    M = mp.mpf(M); return -(2 * M * mp.digamma(M) + 1) / (4 * mp.pi)


def b0prime(M):
    M = mp.mpf(M); return -(2 * mp.digamma(M) + 2 * M * mp.psi(1, M)) / (4 * mp.pi)


def const_modes():
    mp.mp.dps = 30
    P = lambda m: -(b0(m - mp.mpf(1) / 2) + b0(m + mp.mpf(1) / 2)) / m          # standard pair with midpoint m > 1/2
    # trivial line: m in Z; m = 0 pair (1/2, -1/2) -> -2 b0'(1/2)
    S_int = mp.nsum(lambda m: P(m) - mp.log(m) / mp.pi, [1, mp.inf]) + (-mp.zeta(0, 1, 1)) / mp.pi
    C0 = -2 * b0prime(mp.mpf(1) / 2) + 2 * S_int
    # half flux: m in Z + 1/2; the two exceptional pairs give -4 b0(1); standard pairs m = 3/2, 5/2, ...
    S_half = mp.nsum(lambda n: P(n + mp.mpf(1) / 2) - mp.log(n + mp.mpf(1) / 2) / mp.pi, [1, mp.inf]) + (-mp.zeta(0, mp.mpf(3) / 2, 1)) / mp.pi
    Ch = -4 * b0(1) + 2 * S_half
    return C0, Ch


def main():
    ph = np.load(C.PHOTON_DENSE); nus = [float(x) for x in ph["nu"] if x <= 12.0 + 1e-9]
    g = C.Grid(); Pm1 = g.Pm1(nus); store = C.ChannelStore(g)
    kernW = (g.W * g.sh)[:, None] * np.array([Pm1[n] for n in nus]).T
    out = {}
    # ---- check of b0 against the propagator: b(u) + (M/2pi) log sinh(u/2) at small u
    rows = []
    for M in (0.5, 1.0, 2.5, 7.0):
        u = np.array([1e-7]); a, b = C.propagator_std_mp(M, u, dps=30)
        num = float(b[0] + (M / (2 * np.pi)) * np.log(np.sinh(u[0] / 2)))
        rows.append({"M": M, "num_regular_part_wrt_log_sinh": num, "closed_b0": float(b0(M)), "difference": num - float(b0(M)),
                     "expected_difference_-gamma_M/2pi": -float(mp.euler) * M / (2 * np.pi)})
    out["check_b0"] = rows   # the difference is linear in M (a scheme term M*L_b); it cancels in every pair constant mode
    # ---- check of the pair constant-mode formula against direct quadrature (UV-finite differences)
    segs = list(np.logspace(-6, np.log10(60), 44)); U, W = C.gauss_grid(32, segs); sh = np.sinh(U)
    T0 = lambda f: 2 * np.pi * np.sum(W * sh * f)
    ab = {k: C.propagator_std_mp(k, U) for k in (1.0, 2.0, 3.0, 0.5, -0.5, 1.5, -1.0)}
    pair = lambda k1, k2: 2 * (-ab[k1][0] * ab[k2][0] - ab[k1][1] * ab[k2][1])
    bz = lambda k: float(np.sign(k)) * float(b0(abs(k)))
    Pf = lambda k1, k2: -2 * (bz(k1) + bz(k2)) / (k1 + k2)
    ref_num = T0(pair(1.0, 1.0)); ref_cl = Pf(1.0, 1.0)
    rows = []
    for k1, k2 in ((2.0, 1.0), (3.0, 2.0), (1.5, 0.5)):
        rows.append({"pair": [k1, k2], "num": T0(pair(k1, k2)) - ref_num, "closed": Pf(k1, k2) - ref_cl})
    rows.append({"pair": [0.5, -0.5], "num": T0(pair(0.5, -0.5)) - ref_num, "closed": float(-2 * b0prime(0.5)) - ref_cl})
    ae = 1 / (4 * np.pi * np.sinh(U / 2))
    rows.append({"pair": ["(1,e)+(e,-1)", "any theta"], "num": T0(-4 * ab[1.0][0] * ae) - 2 * ref_num, "closed": float(-4 * b0(1)) - 2 * ref_cl})
    out["check_pair_constant_modes"] = rows
    # ---- zeta-regularized constant modes
    C0, Ch = const_modes()
    out["constant_mode_trivial"] = {"value": mp.nstr(C0, 20), "target_pi/4": mp.nstr(mp.pi / 4, 20)}
    out["constant_mode_half_flux"] = {"value": mp.nstr(Ch, 20), "2/pi": mp.nstr(2 / mp.pi, 20)}
    # ---- subtracted pair transforms
    def Rpairs(ms, alpha):
        rows = []
        for m in ms:
            k1, k2 = m + 0.5, m - 0.5
            a1, b1 = store.get(k1) if k1 != 0 else (None, None)
            a2, b2 = store.get(k2) if k2 != 0 else (None, None)
            rows.append(2 * (-a1 * a2 - b1 * b2))
        return 2 * np.pi * np.array(rows) @ kernW
    ms_half = [n + 0.5 for n in range(1, KMAX)]                 # m = 3/2 ... (pairs (2,1) ... (KMAX, KMAX-1)); m < 0 by symmetry
    ms_zero = [float(n) for n in range(1, KMAX)]                # m = 1 ... (pairs (3/2,1/2) ...)
    for k in [m + 0.5 for m in ms_half + ms_zero] + [m - 0.5 for m in ms_half + ms_zero]:
        store.get(k)
    store.save()
    R_h = Rpairs(ms_half, 0.5); R_z = Rpairs(ms_zero, 0.0)
    a1, b1 = store.get(1.0); ae = 1 / (4 * np.pi * np.sinh(g.U / 2))
    R_exc = 2 * np.pi * (-4 * a1 * ae * g.W * g.sh) @ np.array([Pm1[n] for n in nus]).T
    ah, bh = store.get(0.5); am_, bm_ = store.get(-0.5)
    R_m0 = 2 * np.pi * (2 * (-ah * am_ - bh * bm_) * g.W * g.sh) @ np.array([Pm1[n] for n in nus]).T
    res = {}
    for kk in (32, 48, KMAX - 1):
        sh_, _ = tail_sum(ms_half, R_h, kk - 0.5); sz_, _ = tail_sum(ms_zero, R_z, kk)
        res[kk] = dict(K1_half=float(Ch) + R_exc + 2 * sh_, K1_zero=float(C0) + R_m0 + 2 * sz_)
    best = res[KMAX - 1]; nu = np.array(nus)
    K1_closed = CF.trivial_sigma_kernel(nu, ell=1)
    np.savez(C.OUT / "sigma_ell1.npz", nu=nu, K1_half=best["K1_half"], K1_zero=best["K1_zero"], K1_zero_closed=K1_closed,
             flat=CF.flat_sigma(nu, 1), **{f"K1_half_K{k}": r["K1_half"] for k, r in res.items()})
    at = lambda arr, v: float(arr[np.argmin(abs(nu - v))])
    out.update({
        "trivial_max_abs_dev_nu_le_2": float(np.max(abs(best["K1_zero"] - K1_closed)[nu <= 2])),
        "trivial_max_abs_dev_nu_le_12": float(np.max(abs(best["K1_zero"] - K1_closed))),
        "half_spread_over_KMAX_nu_le_2": float(max(np.max(abs(r["K1_half"] - best["K1_half"])[nu <= 2]) for r in res.values())),
        "half_spread_over_KMAX_all": float(max(np.max(abs(r["K1_half"] - best["K1_half"])) for r in res.values())),
        "K1_half_min": float(best["K1_half"].min()), "K1_half_nu_at_min": float(nu[np.argmin(best["K1_half"])]),
        "K1_half_at": {str(v): at(best["K1_half"], v) for v in (0, 0.25, 0.5, 1, 2, 4, 8, 12)},
        "K1_trivial_at": {str(v): at(K1_closed, v) for v in (0, 0.5, 1, 2, 12)},
        "K1_half_over_flat_at": {str(v): at(best["K1_half"] / CF.flat_sigma(nu, 1), v) for v in (0, 1, 2, 4, 8, 12)},
    })
    json.dump(out, open(C.OUT / "sigma_ell1.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()

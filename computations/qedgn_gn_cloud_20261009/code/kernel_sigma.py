#!/usr/bin/env python3
"""Lowest sigma-fluctuation defect operators (circle momentum l = 0) at the half-flux saddles of QED-GN+.

At N_f = infinity the quadratic action of the l = 0 fluctuation delta sigma(x), x in H^2, is N_f/2 times the kernel
    K(lambda)/N_f = V''(c*) - sum_j w_j D_j(Delta),   lambda = Delta (1 - Delta),
    D_j(Delta) = 2 pi int_0^inf du sinh u  k_j(u) [P_{Delta-1}(cosh u) - 1],
    k_j(u) = 2 a_j(u)^2 - 2 b_j(u)^2 cos(2 beta_j)      (l = 0 projection of <psibar psi psibar psi>, one channel),
where (a_j, b_j) are the normalized closed-form AdS2 propagators of the real-mass problem with signed mass mu_j
(hypergeometric branches, as in validate.py), and beta_j is the chiral angle of the channel mass
(cos 2 beta_j = (c^2 - kappa_j^2)/M_j^2; beta = 0 for the exceptional channel with its condition aligned with c).
The subtraction at lambda = 0 makes every D_j finite; the constant is fixed by K(0)/N_f = V''(c*), the curvature of
the homogeneous potential (computed in saddles.py).  A defect operator of dimension Delta corresponds to a zero of K.
The transform converges for Delta below the first double-trace dimension seen by sigma, Delta_first.

Channel sum: exceptional channel per block (weights 1-f and f), non-exceptional channels |kappa| = 1..40, tail
D ~ A/kappa^2 + B/kappa^4 fitted on |kappa| in [20, 40] and summed with Hurwitz zeta functions.

Checks: on the trivial line (alpha = 0, c = 0) the channel sum must reproduce the transform of the flat-space
correlator, sum_j k_j(u) = cosh u/(8 sinh^3 u); on the mass-split line (f = 1/2, c = 0) the value at nu = 0 must equal the
zero-profile kernel Sigma(0) = 0.440973 of the sibling computation (computations/qedgn_stability_20261009).
Numerics: a^2 - b^2 of the exceptional channel is evaluated in closed form (a2_minus_b2); the naive difference of squares
loses all digits for u > 35 and, multiplied by the growing P_{Delta-1}, produced spurious zeros in a first version.
Writes data/kernel_sigma.json.  Runtime about 1 min, single process.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import special as sp
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE.parents[2] / "computations" / "qedgn_gn_cloud_20261009" / "data"
PI = np.pi
UG = np.concatenate([np.logspace(-5, -1, 600)[:-1], np.linspace(0.1, 60, 24000)])
KMAX = 40


def ab(mu, u):
    """normalized a(u), b(u) for signed mass mu (S = a gamma^u + b 1 in the real-mass orientation)."""
    w = 1 / np.cosh(u / 2) ** 2
    if mu == 0:
        return 1 / (4 * PI * np.sinh(u / 2)), 1 / (4 * PI * np.cosh(u / 2))
    with np.errstate(all="ignore"):
        F = sp.hyp2f1(mu, mu, 1 + 2 * mu, w)
        dF = (mu * mu / (1 + 2 * mu)) * sp.hyp2f1(1 + mu, 1 + mu, 2 + 2 * mu, w)
        f = w ** mu * F
        g = w * (mu * w ** (mu - 1) * F + w ** mu * dF) / mu
    norm = 1 / (4 * PI * np.exp(sp.gammaln(1 + 2 * mu) - 2 * sp.gammaln(1 + mu)))
    a = norm * f / np.sinh(u / 2)
    b = norm * g / np.cosh(u / 2)
    a[~np.isfinite(a)] = 0.0
    b[~np.isfinite(b)] = 0.0
    return a, b


def a2_minus_b2(mu, u):
    """a^2 - b^2 without cancellation: with F = 2F1(mu,mu;1+2mu;w), F2 = 2F1(1+mu,1+mu;2+2mu;w),
    a^2 - b^2 = N^2 w^{2mu+1} [F^2/(1-w) - (2mu/(1+2mu)) F F2 - w (mu/(1+2mu))^2 F2^2]  (-> N^2 w^{2mu+2}/(1+2mu))."""
    if mu == 0:
        return 1 / (4 * PI**2 * np.sinh(u) ** 2)
    w = 1 / np.cosh(u / 2) ** 2
    with np.errstate(all="ignore"):
        F = sp.hyp2f1(mu, mu, 1 + 2 * mu, w)
        F2 = sp.hyp2f1(1 + mu, 1 + mu, 2 + 2 * mu, w)
        r = mu / (1 + 2 * mu)
        one_minus_w = np.tanh(u / 2) ** 2
        brk = F * F / one_minus_w - 2 * r * F * F2 - w * r * r * F2 * F2
        norm = 1 / (4 * PI * np.exp(sp.gammaln(1 + 2 * mu) - 2 * sp.gammaln(1 + mu)))
        out = norm**2 * w ** (2 * mu + 1) * w * brk
    out[~np.isfinite(out)] = 0.0
    return out


def k_channel(mu, cos2b):
    """2 a^2 - 2 b^2 cos(2 beta) = 2 (a^2 - b^2) + 2 b^2 (1 - cos 2 beta), evaluated without cancellation."""
    _, b = ab(mu, UG)
    return 2 * a2_minus_b2(mu, UG) + 2 * b * b * (1 - cos2b)


def P(Dh, u):
    """spherical function P_{Dh-1}(cosh u) = cosh^{2(Dh-1)}(u/2) 2F1(1-Dh, 1-Dh; 1; tanh^2(u/2))."""
    return np.cosh(u / 2) ** (2 * (Dh - 1)) * sp.hyp2f1(1 - Dh, 1 - Dh, 1.0, np.tanh(u / 2) ** 2)


def P_nu0(u):
    """P_{-1/2}(cosh u) = 2 K(m = tanh^2(u/2)) / (pi cosh(u/2)), K via ellipkm1(1 - m) (accurate for m -> 1)."""
    return 2 * sp.ellipkm1(1 / np.cosh(u / 2) ** 2) / (PI * np.cosh(u / 2))


def D_of(k, Dh, Pc=None):
    """2 pi int sinh u k (P - 1) du on the grid, plus the exponential tail beyond the last grid point
    (local decay rate from the last two points)."""
    if Pc is None:
        Pc = P(Dh, UG)
    I = np.sinh(UG) * k * (Pc - 1.0)
    val = np.trapezoid(I, UG)
    if I[-1] > 0 and I[-2] > 0:
        rate = -np.log(I[-1] / I[-2]) / (UG[-1] - UG[-2])
        if rate > 1e-3:
            val += I[-1] / rate
    return 2 * PI * val


class Kernel:
    """l = 0 sigma kernel at half flux (alpha = 1/2) or zero holonomy, for given c and alternate fraction f."""

    def __init__(self, alpha, c, f, Vpp):
        self.alpha, self.c, self.f, self.Vpp = alpha, c, f, Vpp
        self.ks = []          # (weight, k-array, kappa or None)
        if alpha == 0.5:
            if f < 1:
                self.ks.append((1 - f, k_channel(-c, 1.0), None))       # s = +1 block, mu = -c
            if f > 0:
                self.ks.append((f, k_channel(+c, 1.0), None))           # s = -1 block, mu = +c
            kap = np.arange(1, KMAX + 1, 1.0)
        else:
            kap = np.arange(0.5, KMAX + 0.5, 1.0)
        self.kap = kap
        self.knon = []
        for kp in kap:
            M = np.hypot(c, kp)
            cos2b = (c * c - kp * kp) / (M * M)
            self.knon.append(2 * k_channel(M, cos2b))                 # +kappa and -kappa

    def first_pole(self):
        """lowest double-trace dimension seen by sigma."""
        cands = []
        if self.alpha == 0.5:
            if self.f < 1:
                cands.append(2 + 2 * (-self.c))       # exceptional: chi^dag d chi, mu = -c
            if self.f > 0:
                cands.append(2 + 2 * (+self.c))
            M1 = np.hypot(self.c, 1.0)
            cands.append(1 + 2 * M1 if self.c != 0 else 3.0)
        else:
            cands.append(1 + 2 * np.hypot(self.c, 0.5))
        return min(cands)

    def K(self, Dh, Pc=None):
        if Pc is None:
            Pc = P(Dh, UG)
        exc = sum(w * D_of(k, Dh, Pc) for w, k, _ in self.ks)
        Ds = np.array([D_of(k, Dh, Pc) for k in self.knon])
        sel = self.kap >= 20
        X = np.c_[self.kap[sel] ** -2.0, self.kap[sel] ** -4.0]
        A, B = np.linalg.lstsq(X, Ds[sel], rcond=None)[0]
        start = self.kap[-1] + 1
        tail = A * sp.zeta(2, start) + B * sp.zeta(4, start)
        return self.Vpp - exc - Ds.sum() - tail


def trivial_check():
    kex = np.cosh(UG) / (8 * np.sinh(UG) ** 3)
    ker = Kernel(0.0, 0.0, 0.0, 0.0)
    rows = []
    for Dh in [1.2, 1.5, 1.8, 1.95]:
        rows.append({"Delta": Dh, "K_channel_sum": ker.K(Dh), "K_exact_flat_correlator": -D_of(kex, Dh)})
    # pointwise: sum over |kappa| <= 39.5 of the channel bubbles against cosh u/(8 sinh^3 u)
    ksum = np.sum(ker.knon, axis=0)
    for u in [1.0, 2.0, 4.0]:
        i = int(np.argmin(np.abs(UG - u)))
        rows.append({"u": float(UG[i]), "pointwise_ratio_channel_sum_over_exact": float(ksum[i] / kex[i])})
    return rows


def main():
    sad = json.load(open(OUT / "saddles.json"))
    curve = np.loadtxt(OUT / "saddle_curve.csv", delimiter=",", skiprows=1)
    rec = {"trivial_line_check": trivial_check()}
    print("trivial-line check:", [(r["Delta"], round(r["K_channel_sum"] - r["K_exact_flat_correlator"], 8))
                                  for r in rec["trivial_line_check"] if "Delta" in r],
          [(r["u"], r["pointwise_ratio_channel_sum_over_exact"]) for r in rec["trivial_line_check"] if "u" in r])
    res = []
    for ftarget in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
        i = int(np.argmin(np.abs(curve[:, 0] - ftarget)))
        f, c, lg, Vpp = curve[i, 0], curve[i, 1], curve[i, 2], curve[i, 3]
        ker = Kernel(0.5, c, f, Vpp)
        Dmax = ker.first_pole()
        grid = np.concatenate([np.linspace(1.0 + 1e-6, Dmax - 0.02, 24), Dmax - np.array([0.01, 0.005, 0.002])])
        Ks = np.array([ker.K(d) for d in grid])
        zeros = []
        for j in range(len(grid) - 1):
            if np.sign(Ks[j]) != np.sign(Ks[j + 1]):
                zeros.append(brentq(ker.K, grid[j], grid[j + 1], xtol=1e-7))
        K_nu0 = ker.K(0.5, P_nu0(UG))
        res.append({"f": f, "c_star": c, "Vpp": Vpp, "Delta_first_double_trace": Dmax, "K_at_nu=0": K_nu0,
                    "K_at_Delta=1": float(Ks[0]), "grid": grid.tolist(), "K_grid": Ks.tolist(), "zeros": zeros,
                    "monotone_decreasing_on_grid": bool(np.all(np.diff(Ks) < 0))})
        print(f"f={f:.2f} c*={c:+.6f} V''={Vpp:.6f} K(nu=0)={K_nu0:.6f} Delta_first={Dmax:.4f} zeros={np.round(zeros, 6)} "
              f"monotone={res[-1]['monotone_decreasing_on_grid']}")
    rec["half_flux"] = res
    rec["cross_check_mass_split_nu0"] = {
        "this_work_K(nu=0)_f=1/2_c=0": [r["K_at_nu=0"] for r in res if abs(r["f"] - 0.5) < 1e-9][0],
        "quoted_Sigma(0)": 0.440973,
        "source": "computations/qedgn_stability_20261009 (sibling computation at zero GN profile, independent channel-sum code)"}
    # zero holonomy, c = 0: the trivial line (V'' = 0): zero at Delta = 1 exactly
    json.dump(rec, open(OUT / "kernel_sigma.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()

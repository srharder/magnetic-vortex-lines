#!/usr/bin/env python3
"""Validation of the QED-GN+ effective action V(alpha, c; s) and gap function G (qedgn_core.py).

Checks:
  (i)    G(0,0) = 0; V(0,0) = 0 by normalization; the raw scheme value 2 pi V(0,0) equals -F_{S^3} of a free Dirac
         fermion (Casini-Huerta-Myers: log Z(S^1_{2pi} x H^2) = -F_{S^3}).
  (ii)   G(1/2, 0; s) = s/(2 pi), i.e. <O> = s/(4 pi^2 r^2) per flavor in flat space.
  (iii)  2 pi [V(1/2,0) - V(0,0)] = log2/4 + 7 zeta(3)/(8 pi^2).
  (iv)   O(c^2) at alpha = 0: zero from the spectral formula (integrand vanishes pointwise) and from the flat-space
         two-point function of psibar psi on H^2 x S^1 (finite part of the integrated correlator); the c^4 coefficient
         pi log2/4 against the large-N fixed point of Giombi-Helfenberger-Khanchandani (arXiv:2211.11073, eq. 3.17).
  (v)    large |c|: heat-kernel series |c|^3/3 - |c|/12 - 1/(240|c|) + 1/(2016|c|^3) - 1/(3840|c|^5).
  (vi)   second regularization: proper-time cutoff on the full 3d operator against the closed form.
  (vii)  position space, per channel: closed-form hypergeometric AdS2 propagators
         against the spectral form of the real-mass condensate, both quantizations.
  (viii) boundary expansion of psibar psi for a channel whose condition is aligned with a real mass: the double
         trace chi^dag chi (dimension 1+2 mu) is absent; the first one is chi^dag d chi (2+2 mu).
  (ix)   J(0) = -(1+gamma)/pi to 30 digits, hence V''(1/2, 0; s) = 1/pi.
  (x)    three independent forms of G_std(1/2, c).
Writes data/validation.json.  Runtime about 1 min.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy import integrate, special

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qedgn_core as Q  # noqa: E402

REPO = HERE.parents[2]
OUT = REPO / "computations" / "qedgn_gn_cloud_20261009" / "data"
PI = np.pi


# ------------------------------------------------------------------ (vi) proper time
def H_pt(t):
    g = lambda l: (l / np.expm1(2 * PI * l) if l > 1e-12 else 1 / (2 * PI)) * np.exp(-t * l * l)
    return 1 / (2 * PI * t) + (2 / PI) * integrate.quad(g, 0, 30, limit=200, epsabs=1e-15, epsrel=1e-13)[0]


def S_pt(t, alpha):
    if t < 2.0:
        n = np.arange(1, 40)
        return np.sqrt(PI / t) * (1 + 2 * np.sum((-1.0) ** n * np.exp(-PI**2 * n**2 / t) * np.cos(2 * PI * n * alpha)))
    j = np.arange(-60, 61) + 0.5
    return np.sum(np.exp(-t * (j - alpha) ** 2))


def G_propertime(alpha, c):
    """-c int_0^inf dt [e^{-t c^2} H(t) S_alpha(t) - t^{-3/2}/(2 sqrt pi)]: proper-time cutoff with only the
    power divergence c/sqrt(pi eps) removed (limit eps -> 0 taken analytically)."""
    f = lambda t: np.exp(-t * c * c) * H_pt(t) * S_pt(t, alpha) - 0.5 / np.sqrt(PI) * t ** -1.5
    g = lambda x: 2 * x * f(x * x)
    v = integrate.quad(g, 0, 3, limit=400, epsabs=1e-13, epsrel=1e-12)[0] \
        + integrate.quad(g, 3, 60, limit=400, epsabs=1e-13, epsrel=1e-12)[0]
    return -c * (v - 1 / np.sqrt(PI * 3600.0))


# ------------------------------------------------------------------ (vii) hypergeometric propagators
mp.mp.dps = 30
FOURPI = 4 * mp.pi


def f_branch(kappa, sign, w):           # closed-form AdS2 propagator branch
    k = sign * mp.mpf(kappa)
    if k == 0:
        return mp.mpf(1)
    return w ** k * mp.hyp2f1(k, k, 1 + 2 * k, w)


def g_branch(kappa, sign, w):           # closed-form AdS2 propagator branch
    kap = mp.mpf(kappa)
    k = sign * kap
    F = mp.hyp2f1(k, k, 1 + 2 * k, w)
    dF = (k * k / (1 + 2 * k)) * mp.hyp2f1(1 + k, 1 + k, 2 + 2 * k, w)
    return w * (k * w ** (k - 1) * F + w ** k * dF) / kap


def f0(kappa, sign):                    # closed-form AdS2 propagator branch
    k = sign * mp.mpf(kappa)
    return mp.gamma(1 + 2 * k) / mp.gamma(1 + k) ** 2


def ab(M, sign, u):
    """normalized (a, b) of a real-mass channel: S = a gamma^u + b 1; sign = +1 standard, -1 alternate."""
    u = mp.mpf(u)
    norm = 1 / (FOURPI * f0(M, sign))
    w = 1 / mp.cosh(u / 2) ** 2
    return norm * f_branch(M, sign, w) / mp.sinh(u / 2), norm * g_branch(M, sign, w) / mp.cosh(u / 2)


def b_reg(M, sign, u0=mp.mpf("1e-14")):
    _, b = ab(M, sign, u0)
    return b + 2 * mp.mpf(M) / FOURPI * mp.log(mp.sinh(u0 / 2))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {}
    V00 = Q.V00()
    FS3 = np.log(2) / 4 + 3 * Q.ZETA3 / (8 * PI**2)

    # (i)
    rec["i"] = {"G(0,0)": Q.G0(0.0), "G(0,+-1e-6)": [Q.G0(1e-6), Q.G0(-1e-6)],
                "V(0,0)_normalized": 0.0, "two_pi_V00_raw": 2 * PI * V00, "minus_F_S3_Dirac": -FS3,
                "diff": 2 * PI * V00 + FS3}

    # (ii)
    rows = []
    for c in [1e-8, 1e-6, 1e-4, -1e-4, -1e-6, -1e-8]:
        rows.append({"c": c, "G(1/2,c;+)": Q.G_half(c, 1), "G(1/2,c;-)": Q.G_half(c, -1)})
    rec["ii"] = {"rows": rows, "one_over_2pi": 1 / (2 * PI),
                 "flat_space_coefficient_s/(4pi^2)": 1 / (4 * PI**2),
                 "weyl": "<O>_flat = r^-2 <O>_{H2xS1}, G = dV/dc = 2 pi <O>_{H2xS1}  =>  <O>_flat = G/(2 pi r^2)"}

    # (iii)
    Vh = Q.V_std_raw(0.5, 0.0)
    rec["iii"] = {"two_pi_[V(1/2,0)-V(0,0)]": 2 * PI * (Vh - V00), "closed_form": Q.LOGG_QED3,
                  "diff": 2 * PI * (Vh - V00) - Q.LOGG_QED3}

    # (iv) O(c^2) at alpha = 0
    lam = np.linspace(0, 20, 2001)
    integrand_c0 = np.abs(Q.lam_coth(lam) * np.tanh(PI * np.maximum(lam, 1e-300)) / np.maximum(lam, 1e-300) - 1.0)
    # position space: 2 pi int_{u>eps} sinh u du int_0^{2pi} dphi (2 cosh u - 2 cos phi)^-2  = A/eps + B + O(eps)
    def pos_integral(eps):
        inner = lambda u: integrate.quad(lambda p: 1 / (2 * np.cosh(u) - 2 * np.cos(p)) ** 2, 0, 2 * PI,
                                         limit=200, epsabs=1e-13, epsrel=1e-12, points=[0.0])[0] if u < 0.3 else \
            integrate.quad(lambda p: 1 / (2 * np.cosh(u) - 2 * np.cos(p)) ** 2, 0, 2 * PI, limit=200)[0]
        return 2 * PI * integrate.quad(lambda u: np.sinh(u) * inner(u), eps, 40, limit=400, points=[1.0],
                                       epsabs=1e-12, epsrel=1e-11)[0]
    eps_list = [0.02, 0.01, 0.005, 0.0025]
    vals = [pos_integral(e) for e in eps_list]
    # fit A/eps + B + C eps
    Amat = np.array([[1 / e, 1.0, e] for e in eps_list])
    coef, *_ = np.linalg.lstsq(Amat, np.array(vals), rcond=None)
    small = [(c, Q.G0(c) / c**3) for c in [0.04, 0.02, 0.01, 0.005, 0.0025]]
    # Richardson in c^2 for the c^3 coefficient of G(0,c)
    x = np.array([c * c for c, _ in small]); y = np.array([v for _, v in small])
    p = np.polyfit(x, y, 2)
    # GHK d->3 limit of a_sigma^2 (their eq. 3.17)
    def a2_ghk(d):
        d = mp.mpf(d)
        H = lambda z: mp.digamma(z + 1) + mp.euler
        return -(d - 3) * (d - 1) / ((d - 2) * d * ((d - 3) * H(d / 2 - 2) + (3 - d) * H(d - 4) - 1))
    v4 = PI * np.log(2) / 4
    eps_GN = 16 / (3 * PI**2)       # 1 - Delta_sigma = 32/(3 pi^2 N), N = 2 N_f two-component flavors (times 1/N_f)
    rec["iv"] = {
        "max_abs_spectral_integrand_at_c=0": float(integrand_c0.max()),
        "position_space": {"eps": eps_list, "values": vals, "fit_A_over_eps": coef[0], "fit_finite_part_B": coef[1],
                           "fit_C": coef[2], "A_expected_pi^2": PI**2,
                           "closed_form": "2pi int sinh u * pi cosh u/(2 sinh^3 u) = pi^2/sinh(eps) = pi^2/eps - pi^2 eps/6"},
        "V''(0,0)_spectral": -Q.h0(0.0),
        "G(0,c)/c^3_small_c": small, "extrapolated_c3_coefficient": p[-1], "pi_log2": PI * np.log(2),
        "v4 = c^4 coefficient of V(0,c)": v4,
        "GHK_a_sigma^2_at_d=3+-1e-8": [float(a2_ghk(3 + 1e-8)), float(a2_ghk(3 - 1e-8))],
        "1/(3 log 2)": 1 / (3 * np.log(2)),
        "c_star^2_GN_from_v4 [x 1/N_f]": PI * eps_GN / (16 * v4),
        "c_star^2_GN_from_GHK [x 1/N_f]": 8 / (PI**2 * 2) / (3 * np.log(2)),
    }

    # (v) large |c|
    # asymptotic series from V_0: sqrt(l^2+c^2) expanded, int l^{2k+1} 2/(e^{2 pi l}-1) = 2 (2k+1)! zeta(2k+2)/(2pi)^{2k+2}
    def Gas(c):
        s = np.sign(c); a = abs(c)
        return c * a - s / 12 + s / (240 * a**2) - 3 * s / (2016 * a**4) + 5 * s / (3840 * a**6)
    def Vas(c):
        a = abs(c)
        return a**3 / 3 - a / 12 - 1 / (240 * a) + 1 / (2016 * a**3) - 1 / (3840 * a**5)
    lg = []
    for c in [1.0, 1.5, 2.0, 3.0, 4.0, 5.0]:
        dVw = Q.Vw(0.5, c) - Q.Vw(0.0, c)
        est = (2 / PI) * np.exp(-2 * PI * c) * ((2 * PI * c + 1) / (4 * PI**2) + 1 / 12)
        lg.append({"c": c, "G(0,c)-series": Q.G0(c) - Gas(c), "G_std(1/2,c)-series": Q.G_half(c, 0) - Gas(c),
                   "next_G_term -35/(16896 c^8)": -35 / (16896 * c**8),
                   "Vraw(0,c)-series": Q.V_std_raw(0.0, c) - Vas(c), "Vraw(1/2,c)-series": Q.V_std_raw(0.5, c) - Vas(c),
                   "next_V_term 5/(16896 c^7)": 5 / (16896 * c**7),
                   "Vw(1/2,c)-Vw(0,c)": dVw,
                   "one-winding estimate (2/pi)e^{-2pi c}[(2pi c+1)/(4pi^2)+1/12]": est, "ratio": dVw / est})
    rec["v"] = {"rows": lg, "series": "V = |c|^3/3 - |c|/12 - 1/(240|c|) + 1/(2016|c|^3) - 1/(3840|c|^5) "
                                      "+ 5/(16896|c|^7) + ... (asymptotic; first two terms = heat kernel "
                                      "|m|^3/(6pi) + R|m|/(48pi) with R = -2, times the circle length 2pi; the "
                                      "third agrees with tr a_2 = -1/30) plus alpha-dependent terms ~ e^{-2pi|c|}"}

    # (vi) proper time
    pt = []
    for alpha, c in [(0.0, 0.2), (0.0, 0.4), (0.0, 1.0), (0.0, 2.0), (0.5, 0.1), (0.5, 0.3), (0.5, 1.0),
                     (0.25, 0.7), (0.4, 0.5)]:
        gpt = G_propertime(alpha, c)
        gdr = Q.G0(c) if alpha == 0 else (Q.G_half(c, 0) if alpha == 0.5 else Q.G_std(alpha, c))
        pt.append({"alpha": alpha, "c": c, "proper_time": gpt, "closed_form": gdr, "diff": gpt - gdr})
    rec["vi"] = pt

    # (vii) per-channel position space
    ch = []
    for Ms in ["0.05", "0.1", "0.2", "0.3136", "0.45", "0.7", "1.5", "3"]:
        M = mp.mpf(Ms)
        k_std = (2 * b_reg(M, +1) + M / (2 * mp.pi) * (mp.digamma(M) + mp.digamma(1 + M))) / M
        row = {"M": Ms, "k_std": float(k_std)}
        if M < 0.5:
            k_alt = (2 * b_reg(M, -1) + M / (2 * mp.pi) * (mp.digamma(-M) + mp.digamma(1 - M))) / M
            shift = 2 * (b_reg(M, -1) - b_reg(M, +1)) + M * mp.cot(mp.pi * M)
            row.update({"k_alt": float(k_alt), "2(b0_alt-b0_std)+M cot(pi M)": float(shift)})
        ch.append(row)
    rec["vii"] = {"rows": ch, "statement": "2 b0(M) = -(M/2pi)[psi(mu)+psi(1+mu)] + k M with mu = +M (standard), "
                                           "-M (alternate) and one M-independent k (per-channel scheme constant; "
                                           "it cancels in the zeta-regularized channel sum)"}

    # (viii) absence of chi^dag chi in the boundary expansion of psibar psi (aligned real mass)
    bt = []
    for Ms, sgn in [("0.3136", +1), ("0.3136", -1), ("0.2084", -1), ("0.7", +1)]:
        M = mp.mpf(Ms)
        mu = sgn * M
        for u in [8, 12, 16]:
            a, b = ab(M, sgn, u)
            w = 1 / mp.cosh(mp.mpf(u) / 2) ** 2
            norm = 1 / (FOURPI * f0(M, sgn))
            ratio = (a * a - b * b) / (norm**2 * w ** (2 * mu + 2) / (1 + 2 * mu))
            bt.append({"M": Ms, "quantization": "standard" if sgn > 0 else "alternate", "u": u,
                       "(a^2-b^2)/[N^2 w^(2mu+2)/(1+2mu)]": float(ratio),
                       "a^2/[N^2 w^(2mu+1)]": float(a * a / (norm**2 * w ** (2 * mu + 1)))})
    rec["viii"] = bt

    # (ix) J(0)
    # integrand (1/pi)[1/sinh^2 x - coth(x)/x + x/(pi^2+x^2)], x = pi*lambda; below x0 the first two terms are
    # replaced by their Taylor series -2/3 + 4x^2/45 - 4x^4/315 + 8x^6/4725 (exact cancellation of the 1/x^2 poles)
    def taylor(x):
        x2 = x * x
        return -mp.mpf(2) / 3 + 4 * x2 / 45 - 4 * x2**2 / 315 + 8 * x2**3 / 4725 - 4 * x2**4 / 18711

    def jint(x):
        if x < mp.mpf("0.02"):
            return taylor(x) + x / (mp.pi**2 + x * x)
        return 1 / mp.sinh(x) ** 2 - mp.coth(x) / x + x / (mp.pi**2 + x**2)
    with mp.workdps(40):
        J0mp = mp.quad(jint, [0, mp.mpf("0.02"), 1, 5, 20, mp.inf]) / mp.pi
        xs = mp.mpf("0.02")
        series_gap = taylor(xs) - (1 / mp.sinh(xs) ** 2 - mp.coth(xs) / xs)
    rec["ix"] = {"J(0)_mpmath": mp.nstr(J0mp, 30), "-(1+gamma)/pi": mp.nstr(-(1 + mp.euler) / mp.pi, 30),
                 "taylor_vs_direct_at_x=0.02": float(series_gap),
                 "diff": float(J0mp + (1 + mp.euler) / mp.pi), "J(0)_scipy": Q.J_half(0.0),
                 "V''(1/2,0;s) = -(gamma/pi + J(0))": float(-(mp.euler / mp.pi + J0mp)), "1/pi": 1 / PI}

    # (x) three forms
    tf = []
    for c in [0.05, 0.3136, 0.7, 1.5]:
        tf.append({"c": c, "psi_form": Q.G_half(c, 0), "P_half_form": Q.G_std_half_direct(c),
                   "generic_alpha_form": Q.G_std(0.5, c)})
    rec["x"] = tf
    json.dump(rec, open(OUT / "validation.json", "w"), indent=1, default=float)

    print("(i)   2piV00 raw =", rec["i"]["two_pi_V00_raw"], " -F_S3 =", -FS3)
    print("(ii)  G(1/2,1e-8;+-) =", rows[0]["G(1/2,c;+)"], rows[0]["G(1/2,c;-)"], " 1/2pi =", 1 / (2 * PI))
    print("(iii) logg(1/2,0) =", rec["iii"]["two_pi_[V(1/2,0)-V(0,0)]"], " closed =", Q.LOGG_QED3)
    print("(iv)  pos-space fit A, B:", coef[0], coef[1], " pi^2 =", PI**2, "; c^3 coeff:", p[-1], " pi log2 =", PI * np.log(2))
    print("      GHK a^2:", rec["iv"]["GHK_a_sigma^2_at_d=3+-1e-8"], " 1/(3log2) =", 1 / (3 * np.log(2)))
    print("      c*^2 N_f (GN):", rec["iv"]["c_star^2_GN_from_v4 [x 1/N_f]"], rec["iv"]["c_star^2_GN_from_GHK [x 1/N_f]"])
    print("(v)   large c:", [(r["c"], f'{r["G(0,c)-series"]:.2e}', f'{r["next_G_term -35/(16896 c^8)"]:.2e}',
                               f'{r["Vw(1/2,c)-Vw(0,c)"]:.3e}', round(r["ratio"], 4)) for r in lg])
    print("(vi)  proper time max |diff| =", max(abs(r["diff"]) for r in pt))
    print("(vii) k values:", sorted(set(round(r["k_std"], 13) for r in ch)), " alt shifts:",
          [r.get("2(b0_alt-b0_std)+M cot(pi M)") for r in ch])
    print("(viii)", [(r["M"], r["quantization"], r["u"], round(r["(a^2-b^2)/[N^2 w^(2mu+2)/(1+2mu)]"], 6)) for r in bt])
    print("(ix)  J0 =", rec["ix"]["J(0)_mpmath"], " -(1+g)/pi =", rec["ix"]["-(1+gamma)/pi"])
    print("(x)   ", [(r["c"], r["psi_form"] - r["P_half_form"], r["psi_form"] - r["generic_alpha_form"]) for r in tf])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Dirac propagators on H^2 (unit radius) for the channels of the holonomy line, in closed form.

Channel j of the fermion around the line is a Dirac fermion on H^2 with the gamma^phi "mass" i*kappa*gamma^phi,
kappa = j - alpha.  Its propagator has the structure
    S(u) = a(u) gamma^{u-hat} - i b(u) gamma^phi        (no identity part for kappa != 0),
and (a, b) are obtained from the real-mass problem (D + kappa) by a fixed chiral rotation.  Writing
    a = f / sinh(u/2),   b = g / cosh(u/2),   w = sech^2(u/2) in (0, 1],
the equations f' = -kappa g tanh(u/2), g' = -kappa f coth(u/2) have the two branches
    f_±(w) = w^{±kappa} 2F1(±kappa, ±kappa; 1 ± 2 kappa; w),      g_± = (w / kappa) df_±/dw,
with a ~ e^{-(1/2 ± kappa) u} at large u.  Standard quantization of channel kappa: the branch decaying as
e^{-(1/2+|kappa|)u} (f_+ for kappa > 0, f_- for kappa < 0); alternate (only |kappa| < 1/2): the other one.
Normalization a -> 1/(2 pi u) at short distance, i.e. f(w -> 1) = 1/(4 pi).  Near u = 0 the function b has the
logarithm  b ~ -2 kappa f(0) log sinh(u/2) + b_0; the regular part b_0 (times 2) is the channel's contribution to
the azimuthal current coefficient C_J (per flavor, <J_phi> = C_J/(2 pi r^2)).  The massless exceptional channel at
half flux has a = 1/(4 pi sinh(u/2)) and the chiral family
    S_theta = a gamma^{u-hat} + (1/(4 pi cosh(u/2))) [ -i cos(theta) gamma^phi + sin(theta) ],
theta = 0 the standard limit (kappa -> 0+), theta = pi the alternate; cos(theta) -> current, sin(theta) -> psi-bar psi."""
from __future__ import annotations

import mpmath as mp

mp.mp.dps = 30
FOURPI = 4 * mp.pi


def _w(u):
    return 1 / mp.cosh(mp.mpf(u) / 2) ** 2


def f_branch(kappa, sign, w):
    """f_± as a function of w = sech^2(u/2); sign = +1 or -1."""
    k = sign * mp.mpf(kappa)
    if k == 0:
        return mp.mpf(1)
    return w ** k * mp.hyp2f1(k, k, 1 + 2 * k, w)


def g_branch(kappa, sign, w):
    """g_± = (w/kappa) df_±/dw, using d/dw 2F1(a,b;c;w) = (ab/c) 2F1(a+1,b+1;c+1;w)."""
    kap = mp.mpf(kappa)
    k = sign * kap
    if kap == 0:
        return mp.mpf(sign)  # massless limit: g -> ±1 (theta = 0 or pi)
    F = mp.hyp2f1(k, k, 1 + 2 * k, w)
    dF = (k * k / (1 + 2 * k)) * mp.hyp2f1(1 + k, 1 + k, 2 + 2 * k, w)
    df_dw = k * w ** (k - 1) * F + w ** k * dF
    return w * df_dw / kap


def f0(kappa, sign):
    """f at u = 0 (w = 1) by Gauss' theorem: Gamma(1+2k)/Gamma(1+k)^2."""
    k = sign * mp.mpf(kappa)
    return mp.gamma(1 + 2 * k) / mp.gamma(1 + k) ** 2


def branch_for(kappa, quantization):
    """Return sign of the branch: standard = decaying as e^{-(1/2+|kappa|)u}."""
    kap = mp.mpf(kappa)
    if quantization == "standard":
        return 1 if kap >= 0 else -1
    if quantization == "alternate":
        if abs(kap) >= mp.mpf(1) / 2:
            raise ValueError("alternate quantization needs |kappa| < 1/2")
        return -1 if kap >= 0 else 1
    raise ValueError(quantization)


def propagator_ab(kappa, quantization, u):
    """Normalized (a(u), b(u)) of channel kappa in the given quantization."""
    s = branch_for(kappa, quantization)
    norm = 1 / (FOURPI * f0(kappa, s))
    w = _w(u)
    return norm * f_branch(kappa, s, w) / mp.sinh(mp.mpf(u) / 2), norm * g_branch(kappa, s, w) / mp.cosh(mp.mpf(u) / 2)


def b_regular_part(kappa, quantization, u0=mp.mpf("1e-12")):
    """b_0 = lim [ b(u) + 2 kappa f(0) log sinh(u/2) ] with f(0) = 1/(4 pi) after normalization."""
    a, b = propagator_ab(kappa, quantization, u0)
    return b + 2 * mp.mpf(kappa) / FOURPI * mp.log(mp.sinh(u0 / 2))


def current_coefficient(kappa, quantization):
    """Channel contribution to C_J (per flavor, flat normalization): 2 b_0."""
    return 2 * b_regular_part(kappa, quantization)


if __name__ == "__main__":
    import json
    from pathlib import Path
    REPO = Path(__file__).resolve().parents[3]        # <repo>/computations/<folder>/code/<file>.py
    OUT = REPO / "computations" / "qed_boundary_conditions_20260924" / "data"
    rec = {}
    # (i) massless limits and the normalization
    a, b = propagator_ab(0, "standard", 1.3)
    rec["massless_a_vs_closed_form"] = mp.nstr(a - 1 / (FOURPI * mp.sinh(mp.mpf(1.3) / 2)), 5)
    rec["massless_b_vs_closed_form"] = mp.nstr(b - 1 / (FOURPI * mp.cosh(mp.mpf(1.3) / 2)), 5)
    rec["massless_current_std"] = mp.nstr(current_coefficient(0, "standard"), 20)
    print("massless: a, b match closed forms to", rec["massless_a_vs_closed_form"], rec["massless_b_vs_closed_form"],
          "; C_J(theta=0) =", rec["massless_current_std"], " 1/(2pi) =", mp.nstr(1 / (2 * mp.pi), 20))
    # (ii) short-distance normalization a -> 1/(2 pi u) and large-u exponents for a massive channel
    kap = mp.mpf("0.3")
    a, _ = propagator_ab(kap, "standard", mp.mpf("1e-6"))
    rec["short_distance_norm"] = mp.nstr(a * 2 * mp.pi * mp.mpf("1e-6"), 12)
    exps = {}
    for q in ("standard", "alternate"):
        a1, _ = propagator_ab(kap, q, 20); a2, _ = propagator_ab(kap, q, 24)
        exps[q] = mp.nstr(-mp.log(a2 / a1) / 4, 10)
    rec["decay_exponents_kappa_0.3"] = exps
    print("a*2*pi*u at u=1e-6:", rec["short_distance_norm"], "; decay exponents at kappa=0.3:", exps, "(expected 0.8, 0.2)")
    # (iii) the exceptional-channel shift: 2[b0_alt - b0_std] vs -kappa cot(pi kappa) = (alpha-1/2) tan(pi alpha)
    rows = []
    for kk in ["0.05", "0.1", "0.2", "0.3", "0.4", "0.45", "0.49"]:
        k = mp.mpf(kk)
        shift = current_coefficient(k, "alternate") - current_coefficient(k, "standard")
        target = -k * mp.cot(mp.pi * k)
        rows.append({"kappa": kk, "alpha": mp.nstr(mp.mpf(1) / 2 - k, 6), "shift_2db0": mp.nstr(shift, 18), "BFKZ_shift": mp.nstr(target, 18),
                     "std_channel_current_2b0": mp.nstr(current_coefficient(k, "standard"), 15)})
        print(f"kappa={kk}: 2(b0_alt-b0_std)={mp.nstr(shift, 15)}  target -k cot(pi k)={mp.nstr(target, 15)}")
    rec["alternate_shift_check"] = rows
    # (iv) the half-flux circle
    circle = []
    for th in [0, mp.pi / 4, mp.pi / 2, 3 * mp.pi / 4, mp.pi, -mp.pi / 2]:
        CJ = mp.cos(th) / (2 * mp.pi); CM = mp.sin(th) / (2 * mp.pi)
        circle.append({"theta": mp.nstr(th, 8), "C_J": mp.nstr(CJ, 12), "C_M": mp.nstr(CM, 12)})
    rec["half_flux_circle_(C_J,C_M)=(cos,sin)/(2pi)"] = circle
    json.dump(rec, open(OUT / "propagator_checks.json", "w"), indent=1)
    print("written", OUT / "propagator_checks.json")

#!/usr/bin/env python3
"""Holonomy potential of the homogeneous standard-core line in large-N scalar QED_3 and the defect entropy
log g_* = c_* N of the standard pi-flux saddle.

Weyl frame H^2 x S^1 (unit radii), N complex scalars, leading order in 1/N.  For a homogeneous line with holonomy
exp(2 pi i alpha) and Hubbard-Stratonovich mass sigma (flat profile sigma/r^2), V(alpha, sigma) is the effective
action per flavor and per unit area of H^2, with
    gap function   G(alpha, sigma) = dV/dsigma,
    holonomy force F(alpha, sigma) = dV/dalpha  (the azimuthal matter current),
and w = sqrt(nu^2 + sigma) continued to w = i eta below the reality bound.  Since dV = F dalpha + G dsigma,
    log g_* / N = 2 pi [V(1/2, sigma_*) - V(0, 0)]
is computed along two paths: (i) along the solution sigma(alpha) of the gap equation G = 0, where only F
contributes; (ii) along alpha at sigma = 0 (the free conformal scalar; this first leg alone is log g / N of the
Z_2 twist line of N free complex scalars) and then along sigma at alpha = 1/2.

Also tabulated: sigma(alpha), F and 2 pi [V(alpha) - V(0)] on the gap-equation solution, and the azimuthal current
C_J = (1 - 4 alpha^2) tan(pi alpha)/8 of a Dirac fermion with the standard condition and its integral.

The gap function has its tail integrated to nu = 200; the tabulation has 201 points.  The finite-difference check
of dF/dalpha at half flux is evaluated with the final gap root.

Writes data/holonomy_potential_data.npz and data/holonomy_potential_numbers.json.
Runtime about 10 s.
"""
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad, cumulative_trapezoid
from scipy.optimize import brentq
from scipy.special import zeta
import warnings

REPO = Path(__file__).resolve().parents[3]  # <repo>/computations/scalar_holonomy_potential_20260929/code/<file>.py
OUT = REPO / "computations" / "scalar_holonomy_potential_20260929" / "data"


def _wterms(nu, sigma):
    x = nu*nu + sigma
    if x >= 0:
        w = np.sqrt(x)
        if w < 1e-12:
            return 2*np.pi, 1.0      # sinh(2pi w)/w -> 2pi, cosh -> 1
        return np.sinh(2*np.pi*w)/w, np.cosh(2*np.pi*w)
    eta = np.sqrt(-x)
    return np.sin(2*np.pi*eta)/eta, np.cos(2*np.pi*eta)


def G_std(alpha, sigma, L=200.0):
    c = np.cos(2*np.pi*alpha)
    def f(nu):
        sw, ch = _wterms(nu, sigma)
        if nu > 30:  # exponentially small corrections dropped: tanh->1, sinh/(cosh-c)->1
            return nu/np.sqrt(nu*nu+sigma) - 1.0
        return nu*np.tanh(np.pi*nu)*sw/(ch - c) - 1.0
    pts = [np.sqrt(-sigma)] if sigma < 0 else None
    a1, _ = quad(f, 0, 30, points=pts, limit=400, epsabs=1e-14, epsrel=1e-13)
    a2, _ = quad(f, 30, L, limit=200, epsabs=1e-15, epsrel=1e-13)
    tail = -sigma/(2*L) + sigma**2/(8*L**3)
    return 0.5*(a1 + a2 + tail)


def F_std(alpha, sigma):
    c = np.cos(2*np.pi*alpha); s = np.sin(2*np.pi*alpha)
    def f(nu):
        sw, ch = _wterms(nu, sigma)
        return nu*np.tanh(np.pi*nu)*s/(ch - c)
    pts = [np.sqrt(-sigma)] if sigma < 0 else None
    v, _ = quad(f, 0, 30, points=pts, limit=400, epsabs=1e-14, epsrel=1e-12)
    return v


def main():
    warnings.filterwarnings('ignore')
    num = {}
    # standard pi-flux saddle and the curvature of V in alpha at half flux
    sig_star = brentq(lambda s: G_std(0.5, s), -0.2499, -0.01, xtol=1e-15)
    h = 1e-5
    dF = (F_std(0.5+h, sig_star) - F_std(0.5-h, sig_star))/(2*h)
    print('sigma_* =', round(sig_star, 10), ' G(0,0) =', G_std(0.0, 0.0), ' dF/dalpha =', round(dF, 7))
    num.update(sigma_star=sig_star, G_at_vacuum=G_std(0.0, 0.0), dF_dalpha_half_flux_finite_difference=dF)

    # gap-equation solution sigma(alpha) near the reality bound sigma = -alpha^2
    alphas = np.concatenate([np.linspace(0.002, 0.05, 13), np.linspace(0.06, 0.5, 45)])
    sig = []
    for a in alphas:
        lo = -a*a*(1-1e-9) if a < 0.5 else -0.25*(1-1e-9)
        lo = max(lo, -0.2499)
        s = brentq(lambda s: G_std(a, s), lo, -1e-14 if a > 0 else 0, xtol=1e-14) if G_std(a, lo)*G_std(a, -1e-14) < 0 else np.nan
        sig.append(s)
    sig = np.array(sig)
    Fv = np.array([F_std(a, s) for a, s in zip(alphas, sig)])
    print(np.round(np.c_[alphas[::6], sig[::6], sig[::6]/alphas[::6]**2, Fv[::6]], 5))
    num["sigma_over_alpha2"] = [{"alpha": float(a), "sigma": float(s), "sigma_over_alpha2": float(s/a**2), "F": float(F)}
                                for a, s, F in zip(alphas[::6], sig[::6], Fv[::6])]

    # log g_* along the two paths
    def sigma_of(a):
        if a <= 0: return 0.0
        lo = max(-a*a*(1-1e-12), -0.25*(1-1e-12))
        return brentq(lambda s: G_std(a, s), lo, -1e-16, xtol=1e-15)

    def Fpath(a):
        return F_std(a, sigma_of(a))

    V_half, err = quad(Fpath, 0, 0.5, limit=100, epsabs=1e-11, epsrel=1e-10)
    c_star = 2*np.pi*V_half
    # alternative path used in the paper: along alpha at sigma=0, then along sigma at alpha=1/2
    I1, _ = quad(lambda a: F_std(a, 0.0), 0, 0.5, limit=100, epsabs=1e-12)
    I2, _ = quad(lambda s: -G_std(0.5, s), sig_star, 0.0, limit=100, epsabs=1e-12)
    print('c_* (gap path) =', c_star, ' c_* (two-leg path) =', 2*np.pi*(I1+I2), ' legs:', 2*np.pi*I1, 2*np.pi*I2)
    # fermions (standard condition): C_J = (1-4a^2) tan(pi a)/8
    CJ = lambda a: (1-4*a*a)*np.tan(np.pi*a)/8
    VF, _ = quad(CJ, 0, 0.5, limit=200, epsabs=1e-13)
    print('fermion log g/Nf =', 2*np.pi*VF, ' closed form =', np.log(2)/4 + 7*zeta(3)/(8*np.pi**2))
    num.update(c_star_gap_path=c_star, c_star_two_leg_path=2*np.pi*(I1+I2), leg1_alpha_at_sigma0=2*np.pi*I1,
               leg2_sigma_at_half_flux=2*np.pi*I2, fermion_logg_per_flavor=2*np.pi*VF,
               fermion_logg_closed_form=np.log(2)/4 + 7*zeta(3)/(8*np.pi**2))

    # tabulation (201 points on 0 <= alpha <= 1/2)
    ag = np.linspace(0, 0.5, 201)
    sg = np.array([sigma_of(a) for a in ag])
    Fg = np.array([F_std(a, s) if a > 0 else 0.0 for a, s in zip(ag, sg)])
    Vg = 2*np.pi*cumulative_trapezoid(Fg, ag, initial=0.0)
    # refine the endpoint with the accurate value
    print('trapezoid c_* =', Vg[-1], ' accurate =', c_star)
    num["c_star_trapezoid_201"] = float(Vg[-1])
    Vg *= c_star/Vg[-1]
    CJg = np.where(ag < 0.5, (1-4*ag**2)*np.tan(np.pi*np.minimum(ag, 0.4999999))/8, 1/(2*np.pi))
    VFg = np.array([2*np.pi*quad(CJ, 0, a, limit=200)[0] for a in ag])
    # a few reference values for the text
    num["reference_values"] = []
    for a in [0.1, 0.25, 0.4, 0.5]:
        i = np.argmin(abs(ag-a))
        print(f'alpha={a}: sigma={sg[i]:.5f}  F={Fg[i]:.5f}  2piV={Vg[i]:.5f} | fermion C_J={CJg[i]:.5f} 2piV_F={VFg[i]:.5f}')
        num["reference_values"].append({"alpha": a, "sigma": float(sg[i]), "F": float(Fg[i]), "two_pi_V": float(Vg[i]),
                                        "fermion_CJ": float(CJg[i]), "fermion_two_pi_V": float(VFg[i])})
    imax = int(np.argmax(Fg))
    num["max_F_on_gap_solution"] = {"alpha": float(ag[imax]), "F": float(Fg[imax])}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / 'holonomy_potential_data.npz', alpha=ag, sigma=sg, F=Fg, V=Vg, CJ=CJg, VF=VFg, c_star=c_star)
    num = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in num.items()}
    json.dump(num, open(OUT / 'holonomy_potential_numbers.json', 'w'), indent=1)
    print('wrote', (OUT / 'holonomy_potential_data.npz').relative_to(REPO), 'and holonomy_potential_numbers.json')


if __name__ == "__main__":
    main()

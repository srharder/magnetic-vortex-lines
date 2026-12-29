#!/usr/bin/env python3
"""Leading large-N_f conformal saddles of a holonomy line in critical scalar QED_3 on H^2 x S^1.

Conventions:
  V(alpha, sigma) = effective action per flavor per unit H^2 area after the circle trace, minus t_c sigma.
  gap function  G = dV/dsigma = sum_m G_m(x,x)  (vacuum subtracted so that G(0,0) = 0)
  force         F = dV/dalpha = -2 sum_m (m - alpha) G_m(x,x)
Standard-core closed forms come from Poisson resummation of the heat kernel; the alternate falloff in a
channel m for a fraction f of the flavors shifts G by (f/2) tan(pi mu_m) and F by -f (m - alpha) tan(pi mu_m).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from mpmath import mp, mpf, quad, tanh, sinh, cosh, sin, cos, sqrt, pi, tan, findroot, exp, psi, inf

mp.dps = 20
REPO = Path(__file__).resolve().parents[3]  # <repo>/computations/pi_flux_lines_20260923/code/<file>.py
OUT = REPO / "computations" / "pi_flux_lines_20260923" / "data"
LAMBDA_NU = mpf(24)  # beyond this the exponentially small terms are < e^{-150}; the algebraic tail is added analytically


# ---------------------------------------------------------------- standard-core closed forms
def _trig(nu, sigma, alpha):
    """Return (sinh(2 pi w)/w, cosh(2 pi w) - cos(2 pi alpha)) with w^2 = nu^2 + sigma, continued for w^2 < 0.

    Cancellation-free forms: cosh 2x - cos 2y = 2 sinh^2 x + 2 sin^2 y for w^2 > 0, and for w = i eta
    2 sin^2(pi alpha) - 2 sin^2(pi eta) = 2 sin(pi (alpha - eta)) sin(pi (alpha + eta))."""
    w2 = nu * nu + sigma
    if w2 > 0:
        w = sqrt(w2)
        return sinh(2 * pi * w) / w, 2 * sinh(pi * w) ** 2 + 2 * sin(pi * alpha) ** 2
    if w2 < 0:
        eta = sqrt(-w2)
        return sin(2 * pi * eta) / eta, 2 * sin(pi * (alpha - eta)) * sin(pi * (alpha + eta))
    return 2 * pi, 2 * sin(pi * alpha) ** 2


def gap_std(alpha, sigma):
    """G(alpha, sigma) for the standard core: (1/2) Int dnu [nu tanh(pi nu) sinh(2 pi w)/(w (cosh 2 pi w - cos 2 pi alpha)) - 1]."""
    alpha, sigma = mpf(alpha), mpf(sigma)
    s2h = sin(pi * alpha) ** 2

    def integrand(nu):
        if nu == 0:
            return mpf(0) if (sigma == 0 and alpha == 0) else -mpf(1)
        num, den = _trig(nu, sigma, alpha)
        return nu * tanh(pi * nu) * num / den - 1

    pts = [mpf(0)]
    if sigma < 0:
        pts.append(sqrt(-sigma))
    pts += [mpf(1), mpf(4), LAMBDA_NU]
    pts = sorted(set(pts))
    body = quad(integrand, pts)
    tail = LAMBDA_NU - sqrt(LAMBDA_NU ** 2 + sigma)  # Int_Lambda^inf (nu/w - 1) dnu
    return (body + tail) / 2


def force_std(alpha, sigma):
    """F(alpha, sigma) for the standard core: Int dnu nu tanh(pi nu) sin(2 pi alpha)/(cosh 2 pi w - cos 2 pi alpha)."""
    alpha, sigma = mpf(alpha), mpf(sigma)
    s2a, s2h = sin(2 * pi * alpha), sin(pi * alpha) ** 2
    if s2a == 0:
        return mpf(0)

    def integrand(nu):
        _, den = _trig(nu, sigma, alpha)
        return nu * tanh(pi * nu) * s2a / den

    pts = [mpf(0)]
    if sigma < 0:
        pts.append(sqrt(-sigma))
    pts += [mpf(1), mpf(4), LAMBDA_NU]
    return quad(integrand, sorted(set(pts)))


def dforce_dalpha_std(alpha, sigma):
    """d F / d alpha for the standard core (analytic derivative of the integrand)."""
    alpha, sigma = mpf(alpha), mpf(sigma)
    s2a, c2a, s2h = sin(2 * pi * alpha), cos(2 * pi * alpha), sin(pi * alpha) ** 2

    def integrand(nu):
        _, den = _trig(nu, sigma, alpha)
        # d/dalpha [ sin(2 pi a) / (C - cos 2 pi a) ] = 2 pi cos(2 pi a)/(C - cos) - 2 pi sin^2(2 pi a)/(C - cos)^2
        return nu * tanh(pi * nu) * (2 * pi * c2a / den - 2 * pi * s2a ** 2 / den ** 2)

    pts = [mpf(0)]
    if sigma < 0:
        pts.append(sqrt(-sigma))
    pts += [mpf(1), mpf(4), LAMBDA_NU]
    return quad(integrand, sorted(set(pts)))


# ---------------------------------------------------------------- independent heat-kernel evaluation (checks)
def _theta(t, alpha, weighted=False):
    """sum_m e^{-t (m-alpha)^2} (weighted=False) or sum_m (m-alpha) e^{-t (m-alpha)^2} (weighted=True)."""
    t, alpha = mpf(t), mpf(alpha)
    if t > mpf("0.5"):
        s = mpf(0)
        M = int(12 / sqrt(t)) + 3
        for m in range(-M, M + 1):
            x = m - alpha
            s += (x if weighted else 1) * exp(-t * x * x)
        return s
    # Poisson form for small t
    pref = sqrt(pi / t)
    if not weighted:
        s = mpf(1)
        k = 1
        while True:
            term = 2 * exp(-pi ** 2 * k * k / t) * cos(2 * pi * k * alpha)
            s += term
            if abs(exp(-pi ** 2 * k * k / t)) < mpf(10) ** (-mp.dps - 2):
                break
            k += 1
        return pref * s
    # d/dalpha of the unweighted theta = 2 t * weighted theta
    s = mpf(0)
    k = 1
    while True:
        e = exp(-pi ** 2 * k * k / t)
        s += -4 * pi * k * e * sin(2 * pi * k * alpha)
        if e < mpf(10) ** (-mp.dps - 2):
            break
        k += 1
    return pref * s / (2 * t)


def _heat_h2(t):
    """Coincident heat kernel density of -nabla^2 - 1/4 on unit H^2: Int dnu nu tanh(pi nu) e^{-t nu^2} / (2 pi)."""
    t = mpf(t)
    return quad(lambda nu: nu * tanh(pi * nu) * exp(-t * nu * nu), [0, 1 / sqrt(t) + 1, inf]) / (2 * pi)


def gap_direct(alpha, sigma, dps=12):
    """G by direct proper-time integration (no Poisson resummation): Int dt K(t) [e^{-t sigma} Theta_alpha(t) - Theta_0(t)]."""
    with mp.workdps(dps):
        alpha, sigma = mpf(alpha), mpf(sigma)
        f = lambda t: _heat_h2(t) * (exp(-t * sigma) * _theta(t, alpha) - _theta(t, 0))
        return quad(f, [0, mpf("0.05"), mpf("0.5"), 2, 10, inf])


def force_direct(alpha, sigma, dps=12):
    """F by direct proper-time integration: -2 Int dt K(t) e^{-t sigma} sum_m (m-alpha) e^{-t (m-alpha)^2}."""
    with mp.workdps(dps):
        alpha, sigma = mpf(alpha), mpf(sigma)
        f = lambda t: -2 * _heat_h2(t) * exp(-t * sigma) * _theta(t, alpha, weighted=True)
        return quad(f, [0, mpf("0.05"), mpf("0.5"), 2, 10, inf])


# ---------------------------------------------------------------- alternate channels
def mu_channel(m, alpha, sigma):
    v = (mpf(m) - mpf(alpha)) ** 2 + mpf(sigma)
    return sqrt(v) if v >= 0 else mp.mpc(0, sqrt(-v))


def admissible(alpha, sigma, A):
    """Reality of every channel and 0 < mu_m < 1/2 for every switched channel m in A."""
    alpha, sigma = mpf(alpha), mpf(sigma)
    if sigma < -min((mpf(m) - alpha) ** 2 for m in range(-3, 5)):
        return False
    for m in A:
        mu = mu_channel(m, alpha, sigma)
        if not (mp.im(mu) == 0 and 0 < mp.re(mu) < mpf(1) / 2):
            return False
    return True


def gap_total(alpha, sigma, f, A):
    g = gap_std(alpha, sigma)
    for m in A:
        g += mpf(f) / 2 * tan(pi * mu_channel(m, alpha, sigma))
    return g


def force_total(alpha, sigma, f, A):
    F = force_std(alpha, sigma)
    for m in A:
        F += -mpf(f) * (mpf(m) - mpf(alpha)) * tan(pi * mu_channel(m, alpha, sigma))
    return F


# ---------------------------------------------------------------- solvers
def sigma_std_root(alpha):
    """Root of the standard gap equation at holonomy alpha, sigma in (-alpha^2, 0]."""
    alpha = mpf(alpha)
    if alpha == 0:
        return mpf(0)
    lo, hi = -alpha * alpha + mpf(10) ** -14, mpf(0)
    glo, ghi = gap_std(alpha, lo), gap_std(alpha, hi)
    if glo * ghi > 0:
        return None
    return findroot(lambda s: gap_std(alpha, s), (lo, hi), solver="anderson", tol=mpf(10) ** -18)


def saddle_at_alpha(alpha, A, n_grid=60):
    """Solve gap and force equations jointly for (sigma, f) at fixed alpha and assignment A.

    Returns a list of dicts (there can be 0, 1 or 2 solutions)."""
    alpha = mpf(alpha)
    A = list(A)
    lo = -alpha * alpha
    hi = min(mpf(1) / 4 - (mpf(m) - alpha) ** 2 for m in A)  # all switched mu_m < 1/2
    if hi <= lo:
        return []
    eps = (hi - lo) * mpf(10) ** -6

    def S_tan(s):
        return sum(tan(pi * mu_channel(m, alpha, s)) for m in A)

    def S_mt(s):
        return sum((mpf(m) - alpha) * tan(pi * mu_channel(m, alpha, s)) for m in A)

    def E(s):  # eliminate f: f = -2G/S_tan from the gap equation, insert into the force equation
        return -2 * gap_std(alpha, s) * S_mt(s) - force_std(alpha, s) * S_tan(s)

    grid = [lo + eps + (hi - eps - lo - eps) * mpf(i) / (n_grid - 1) for i in range(n_grid)]
    vals = [E(s) for s in grid]
    sols = []
    for i in range(n_grid - 1):
        if vals[i] == 0 or vals[i] * vals[i + 1] < 0:
            s = findroot(E, (grid[i], grid[i + 1]), solver="anderson", tol=mpf(10) ** -16)
            f = -2 * gap_std(alpha, s) / S_tan(s)
            rec = {"alpha": float(alpha), "sigma": float(s), "f": float(f),
                   "mu": {str(m): float(mp.re(mu_channel(m, alpha, s))) for m in (0, 1)},
                   "h_minus_switched": {str(m): float(mpf(1) / 2 - mu_channel(m, alpha, s)) for m in A},
                   "admissible": bool(admissible(alpha, s, A) and 0 < f <= 1),
                   "gap_check": float(gap_total(alpha, s, f, A)), "force_check": float(force_total(alpha, s, f, A))}
            sols.append(rec)
    return sols


def symmetric_family(alpha, A, sigmas):
    """Families on the C-symmetric lines (alpha = 1/2 with A = {0,1}; alpha = 0 with A = {0}) where the force vanishes:
    f(sigma) = -2 G_std / sum_{m in A} tan(pi mu_m)."""
    alpha = mpf(alpha)
    rows = []
    for s in sigmas:
        s = mpf(s)
        if not admissible(alpha, s, A):
            continue
        St = sum(tan(pi * mu_channel(m, alpha, s)) for m in A)
        f = -2 * gap_std(alpha, s) / St
        rows.append({"sigma": float(s), "f": float(f), "mu": float(mp.re(mu_channel(A[0], alpha, s))),
                     "h_minus": float(mpf(1) / 2 - mu_channel(A[0], alpha, s)),
                     "force_check": float(force_total(alpha, s, f, A))})
    return rows


# ---------------------------------------------------------------- digamma series at alpha = 1/2 (check)
def gap_adar_series(sigma, nmax=4000):
    """Convergent digamma representation of the standard gap function at half flux, normalized as 2 G:
    G_+ = -1/pi + (2/pi) sum_{n>=0} [psi(n+1) - psi(1/2 + sqrt(n(n+1) + mu^2))], mu^2 = 1/4 + sigma."""
    mu2 = mpf(1) / 4 + mpf(sigma)
    s = mpf(0)
    for n in range(nmax):
        s += psi(0, n + 1) - psi(0, mpf(1) / 2 + sqrt(n * (n + 1) + mu2))
    # tail: psi(n+1) - psi(1/2 + sqrt(n^2+n+mu^2)) ~ (1/4 - mu^2)/(2 n^2) + ...
    tail = (mpf(1) / 4 - mu2) / 2 * (1 / mpf(nmax) )  # sum_{n>=N} 1/(2n^2)*(1/4-mu2) ~ (1/4-mu2)/(2N)
    return -1 / pi + 2 / pi * (s + tail)


if __name__ == "__main__":
    print("module loaded; use run_stage1_checks.py / run_stage1_scan.py")

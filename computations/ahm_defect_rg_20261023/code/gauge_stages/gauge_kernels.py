#!/usr/bin/env python3
"""Collective kernels of homogeneous holonomy lines on H^2 x S^1 (unit radii), leading order in 1/N_f, evaluated
(a) on the principal series, eigenvalue 1/4 + p^2 of -nabla^2 (spherical function P_{-1/2+ip}), and
(b) at real line dimension Delta = 1/2 + y, eigenvalue Delta (1 - Delta) = 1/4 - y^2 (spherical function P_{-1/2+y}).
A zero of a kernel at real p is a complex dimension 1/2 +- i p; a zero at real y is a line operator of dimension 1/2 + y
(the inverse kernel, i.e. the propagator of the fluctuation, has a pole there).

Conventions and the p = 0 (constant-mode, eigenvalue 0, Delta = 1) data are those of
computations/pi_flux_lines_20260923/code/collective_kernel.py (imported, not modified):
  K_ss = -sum_m B_m,   K_sb = 2 sum_m (m - alpha) B_m,   K_bb = 2 sum_m G_m(x,x) - 4 sum_m (m - alpha)^2 B_m,
with B_m the spherical transform of G_m(u)^2 and the constant-mode values taken from closed-form second derivatives of
the effective action (F_alpha, G_alpha, G_Sigma).  Alternate flavors (fraction f, channel m) use the exact alternate
Green function G_- = Q_{h^- - 1}(cosh u)/(2 pi), h^- = 1/2 - mu_m; the transform of G_-^2 - G_+^2 is continued
analytically past its convergence region by subtracting the leading exponentials at large u (each exponential
integral int_{u0}^inf e^{kappa u} du is replaced by -e^{kappa u0}/kappa).  This is done at 30 digits and with the
upper integration limit u0 + 45, which removes the loss of precision of the September routine at h^- < 1/4.
"""
from __future__ import annotations

import sys
from pathlib import Path

SEPT = Path(__file__).resolve().parents[4] / "computations" / "pi_flux_lines_20260923" / "code"
sys.path.insert(0, str(SEPT))
from mpmath import (mp, mpf, mpc, quad, sinh, exp, sqrt, pi, tan, gamma, rgamma, hyp2f1, re, zeta, diff, cos)  # noqa: E402
import collective_kernel as CK  # noqa: E402
import homogeneous_saddles as H  # noqa: E402

HALF = mpf(1) / 2


# ------------------------------------------------------------------ spherical functions
def sph(s, u):
    """Zonal spherical function with P(0) = 1.  s = ('p', p): P_{-1/2+ip}(cosh u); s = ('y', y): P_{-1/2+y}(cosh u)."""
    kind, v = s
    if u == 0:
        return mpf(1)
    if kind == "p":
        return re(hyp2f1(HALF - mpc(0, v), HALF + mpc(0, v), 1, -sinh(u / 2) ** 2))
    return hyp2f1(HALF - v, HALF + v, 1, -sinh(u / 2) ** 2)


def sph_asym(s):
    """Large-u form P ~ sum_j c_j e^{e_j u}: list of (j, exponent e_j) and a function giving the coefficient c_j
    (coefficients are evaluated only for the terms that are kept, which avoids the Gamma poles at integer y)."""
    kind, v = s
    q = mpc(0, v) if kind == "p" else mpf(v)
    expo = [(+1, q - HALF), (-1, -q - HALF)]

    def coef(j):
        return gamma(j * q) * rgamma(HALF + j * q) / sqrt(pi)   # rgamma = 1/Gamma vanishes at the poles
    return expo, coef


def eigenvalue(s):
    kind, v = s
    return mpf(1) / 4 + v * v if kind == "p" else mpf(1) / 4 - v * v


def c_h(h):
    return gamma(h) / (2 * sqrt(pi) * gamma(h + HALF))


def G_h(h, u):
    """Q_{h-1}(cosh u)/(2 pi): the H^2 Green function with large-u falloff e^{-h u} (standard h^+ or alternate h^-)."""
    return c_h(h) * exp(-h * u) * hyp2f1(HALF, h, h + HALF, exp(-2 * u))


# ------------------------------------------------------------------ bubbles with continuation
def _transform_sq_continued(hs_weights, s, u0=8, span=45, minus_one=False):
    """2 pi int_0^inf du sinh(u) [sum_i w_i G_{h_i}(u)^2] [P_s(u) - (1 if minus_one)], continued analytically.

    Leading large-u terms: sinh(u) G_h^2 ~ (c_h^2/2) e^{(1-2h) u}; times P_s ~ sum_j c_j e^{e_j u}.
    All these exponentials (and the '-1' term) are subtracted for u > u0 and integrated analytically."""
    u0 = mpf(u0)
    leads = []  # (coefficient, exponent) of sinh * sum w G^2 * (P - [1]); only exponents with Re > -1/2 are
    # subtracted (the others decay at least like e^{-u/2}, so the plain integral up to u0 + span converges to 1e-11)
    expo, coef = sph_asym(s)
    for h, w in hs_weights:
        a = c_h(h) ** 2 / 2 * w
        for j, ej in expo:
            e = (1 - 2 * h) + ej
            if re(e) > -HALF:
                leads.append((a * coef(j), e))
        if minus_one and (1 - 2 * h) > -HALF:
            leads.append((-a, (1 - 2 * h)))

    kmax = max([re(e) for c, e in leads] + [mpf(0)])
    if kmax - 2 > -HALF:
        raise ValueError(f"continuation would need subleading asymptotic terms (kappa_max = {float(kmax):.3f} >= 1.5)")

    def lead(u):
        return sum(c * exp(e * u) for c, e in leads)

    def integrand(u):
        g2 = sum(w * G_h(h, u) ** 2 for h, w in hs_weights)
        val = sinh(u) * g2 * (sph(s, u) - (1 if minus_one else 0))
        if u > u0:
            val -= lead(u)
        return val

    body = quad(integrand, [0, mpf("0.25"), 1, 3, u0, u0 + 10, u0 + 25, u0 + span])
    cont = sum(-c * exp(e * u0) / e for c, e in leads)
    return re(2 * pi * (body + cont))


def bubble_delta_std(nu, s, u0=8):
    """B(s) - B(const) for a standard channel of exponent nu (h = 1/2 + nu).

    Principal series and real y < 1/2 + 2 nu - 0.3: plain convergent integral at the working precision
    (the September routine for 'p'); otherwise the continued form."""
    kind, v = s
    nu = mpf(nu)
    if kind == "p":
        return CK.bubble_delta_std(nu, v)
    kappa = v - HALF - 2 * nu  # exponent of the growing piece of sinh G^2 P_y
    if kappa < mpf("-0.3"):
        h = HALF + nu
        umax = min(80, float(40 / (-kappa)) + 10)
        return CK.transform_minus_one(lambda u: G_h(h, u) ** 2, mpf(1), umax=umax) if False else \
            2 * pi * quad(lambda u: sinh(u) * G_h(h, u) ** 2 * (sph(s, u) - 1), [0, mpf("0.5"), 2, 6, 15, umax])
    with mp.workdps(_work_dps(kappa, u0 + 35)):
        return _transform_sq_continued([(HALF + nu, mpf(1))], s, u0=u0, span=35, minus_one=True)


def _work_dps(kappa_max, umax):
    """Digits needed to subtract terms of size e^{kappa u} up to u = umax and keep about 12 significant digits."""
    return int(max(30, 14 + float(max(kappa_max, 0)) * float(umax) / 2.302585 + 2))


def alt_delta_bubble(mu, s, u0=8, span=35):
    """Transform of G_-^2 - G_+^2 (alternate minus standard, same channel, exponent mu), continued analytically.
    Not subtracted at the constant mode (the constant-mode value of the alternate shift is handled in closed form).
    The working precision grows with the largest subtracted exponent kappa = 1/2 - 2 h^- + Re(y)."""
    mu = mpf(mu)
    kind, v = s
    kappa = HALF - 2 * (HALF - mu) + (v if kind == "y" else 0)
    with mp.workdps(_work_dps(kappa, u0 + span)):
        return _transform_sq_continued([(HALF - mu, mpf(1)), (HALF + mu, mpf(-1))], s, u0=u0, span=span, minus_one=False)


# ------------------------------------------------------------------ assembled kernel
class LineKernel:
    """Kernel at a homogeneous saddle (alpha, Sigma), fraction f of flavors alternate in the channels A."""

    def __init__(self, alpha, sigma, f=0, A=(), m_max=30, dps=15):
        mp.dps = dps
        self.alpha, self.sigma, self.f, self.A, self.m_max = mpf(alpha), mpf(sigma), mpf(f), tuple(A), m_max
        self.nu = {m: sqrt((mpf(m) - self.alpha) ** 2 + self.sigma) for m in range(-m_max, m_max + 2)}
        self.F_alpha0 = H.dforce_dalpha_std(self.alpha, self.sigma)
        self.G_alpha0 = diff(lambda a: H.gap_std(a, self.sigma), self.alpha) if self.alpha not in (0, HALF) else mpf(0)
        self.G_sigma0 = diff(lambda x: H.gap_std(self.alpha, x), self.sigma) if not (self.alpha == 0 and self.sigma == 0) else None
        self._cache = {}

    def std_sums(self, s):
        key = (s[0], float(s[1]))
        if key in self._cache:
            return self._cache[key]
        S0 = S1 = S2 = mpf(0)
        for m, nu in self.nu.items():
            x = mpf(m) - self.alpha
            if nu < mpf(10) ** -8:  # massless channel (vacuum, m = 0): weight x = 0 in K_bb; K_ss not defined
                continue
            d = bubble_delta_std(nu, s)
            S0 += d; S1 += x * d; S2 += x * x * d
        coeff = -eigenvalue(s) / (24 * pi)   # large-nu tail  dB ~ -(eigenvalue)/(24 pi nu^4)
        mtop = self.m_max + 1
        S0 += coeff * (zeta(4, mtop + 1 - self.alpha) + zeta(4, self.m_max + 1 + self.alpha))
        S1 += coeff * (zeta(3, mtop + 1 - self.alpha) - zeta(3, self.m_max + 1 + self.alpha))
        S2 += coeff * (zeta(2, mtop + 1 - self.alpha) + zeta(2, self.m_max + 1 + self.alpha))
        self._cache[key] = (S0, S1, S2)
        return S0, S1, S2

    def alt_terms(self, s):
        dss = dsb = dbb = mpf(0)
        for m in self.A:
            mu = self.nu[m]
            x = mpf(m) - self.alpha
            dB = alt_delta_bubble(mu, s)
            dss += -self.f * dB
            dsb += 2 * self.f * x * dB
            dbb += self.f * tan(pi * mu) - 4 * self.f * x * x * dB
        return dss, dsb, dbb

    def K(self, s, need_ss=True):
        S0, S1, S2 = self.std_sums(s)
        Kbb = self.F_alpha0 - 4 * S2
        Ksb = self.G_alpha0 + 2 * S1
        Kss = (self.G_sigma0 - S0) if (need_ss and self.G_sigma0 is not None) else None
        if self.A and self.f != 0:
            dss, dsb, dbb = self.alt_terms(s)
            Kbb += dbb; Ksb += dsb
            if Kss is not None:
                Kss += dss
        return Kss, Ksb, Kbb

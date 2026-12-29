#!/usr/bin/env python3
"""Leading collective kernel of a holonomy line on H^2 x S^1 at zero circle momentum.

Fluctuations: s = delta sigma (real, Hubbard-Stratonovich; a maximum before contour rotation) and
b = delta a_phi (gauge-invariant holonomy fluctuation; real, must be a minimum).  Expanding
sum_m Tr log(O_m + delta O_m) with delta O_m = s - 2 (m-alpha) b + b^2 to second order gives, per flavor,
   Gamma^(2) = 1/2 [ K_ss <s,s> + 2 K_sb <s,b> + K_bb <b,b> ],
   K_ss(p) = - sum_m B_m(p),   K_sb(p) = 2 sum_m (m-alpha) B_m(p),   K_bb(p) = 2 sum_m G_m(x,x) - 4 sum_m (m-alpha)^2 B_m(p),
where B_m(p) is the spherical transform of G_m(u)^2 on the principal series (eigenvalue 1/4 + p^2 of -nabla^2).
The physical gauge kernel after eliminating s is  K_red = K_bb - K_sb^2 / K_ss.

Regularization: the p = 0 values are the second derivatives of the (heat-kernel regularized) effective action V,
available in closed form; K(p) - K(0) is UV finite channel by channel and regulator independent.
Alternate channels enter as finite differences of Green functions, G_- = G_+ + (tan(pi mu)/2) P_{-1/2+mu}(cosh u).
"""
from __future__ import annotations

import sys
from pathlib import Path

from mpmath import (mp, mpf, mpc, quad, sinh, cosh, exp, sqrt, pi, tan, gamma, hyp2f1, psi, re, im, log, zeta, diff)

sys.path.insert(0, str(Path(__file__).parent))
import homogeneous_saddles as H  # noqa: E402

mp.dps = 15


# ---------------------------------------------------------------- special functions on H^2 (unit radius)
def c_h(h):
    return gamma(h) / (2 * sqrt(pi) * gamma(h + mpf(1) / 2))


def G_std(h, u):
    """Standard (L^2) Green function of -nabla^2 + nu^2 - 1/4 on H^2, h = 1/2 + nu:  Q_{h-1}(cosh u)/(2 pi)."""
    if u == 0:
        raise ValueError("coincident point")
    return c_h(h) * exp(-h * u) * hyp2f1(mpf(1) / 2, h, h + mpf(1) / 2, exp(-2 * u))


def P_real(mu, u):
    """P_{-1/2+mu}(cosh u) for real mu (a solution of the homogeneous equation with the slow falloff e^{-(1/2-mu) u})."""
    return hyp2f1(mpf(1) / 2 - mu, mpf(1) / 2 + mu, 1, -sinh(u / 2) ** 2)


def P_cone(p, u):
    """Conical function P_{-1/2+ip}(cosh u), real for real p: the zonal spherical function with P(0) = 1."""
    if u == 0:
        return mpf(1)
    return re(hyp2f1(mpf(1) / 2 - mpc(0, p), mpf(1) / 2 + mpc(0, p), 1, -sinh(u / 2) ** 2))


def G_alt(mu, u):
    """Alternate Green function (h^- = 1/2 - mu):  G_+ + (tan(pi mu)/2) P_{-1/2+mu}(cosh u)."""
    return G_std(mpf(1) / 2 + mu, u) + tan(pi * mu) / 2 * P_real(mu, u)


def transform(kernel_u, p, breaks=(0.5, 2, 6, 15), umax=80):
    """Spherical transform  2 pi Int_0^inf du sinh(u) k(u) P_{-1/2+ip}(cosh u)  of a zonal function k(u)."""
    pts = [mpf(0)] + [mpf(b) for b in breaks] + [mpf(umax)]
    return 2 * pi * quad(lambda u: sinh(u) * kernel_u(u) * P_cone(p, u), pts)


def transform_minus_one(kernel_u, p, breaks=(0.5, 2, 6, 15), umax=80):
    """2 pi Int du sinh(u) k(u) [P_{-1/2+ip}(cosh u) - 1]  (the p-dependence of the transform)."""
    pts = [mpf(0)] + [mpf(b) for b in breaks] + [mpf(umax)]
    return 2 * pi * quad(lambda u: sinh(u) * kernel_u(u) * (P_cone(p, u) - 1), pts)


# ---------------------------------------------------------------- standard-channel bubbles
def bubble0_std(nu):
    """Exact zero-momentum bubble  B(0) = 2 pi Int sinh u G_+^2 du = - dG(x,x)/d(nu^2) = psi'(1/2+nu) / (4 pi nu)."""
    return psi(1, mpf(1) / 2 + nu) / (4 * pi * nu)


def bubble_delta_std(nu, p):
    """B(p) - B(0) for a standard channel of exponent nu (absolutely convergent)."""
    h = mpf(1) / 2 + nu
    umax = min(80, float(40 / (2 * nu)) + 10)  # G^2 ~ e^{-2 h u}; integrand ~ e^{(1 - 2h) u} = e^{-2 nu u}
    return transform_minus_one(lambda u: G_std(h, u) ** 2, p, umax=umax)


def bubble_delta_tail_coefficient():
    """Large-nu asymptotics: B(p) - B(0) ~ -(p^2 + 1/4) / (24 pi nu^4)  (flat 2d massive bubble expanded in k^2)."""
    return -1 / (24 * pi)


# ---------------------------------------------------------------- alternate-channel finite differences
def alt_minus_std_bubble(mu, p, subtract_asymptotics=True):
    """Transform of G_-^2 - G_+^2 = tan(pi mu) G_+ P_mu + (tan^2(pi mu)/4) P_mu^2.

    The G_+ P_mu term converges.  The P_mu^2 term converges on the principal series only for h^- = 1/2 - mu > 1/4;
    otherwise it is defined by analytic continuation: the leading large-u exponentials are subtracted beyond u0 and
    their integrals added back as -e^{(a +- i p) u0}/(a +- i p).  Returns (value, converged_flag)."""
    mu = mpf(mu)
    h_plus = mpf(1) / 2 + mu
    t = tan(pi * mu)
    part1 = t * transform(lambda u: G_std(h_plus, u) * P_real(mu, u), p, umax=120)
    a = 2 * mu - mpf(1) / 2  # exponent of the divergence: integrand ~ e^{(a +- ip) u}
    if a < 0 and not subtract_asymptotics:
        part2 = (t ** 2 / 4) * transform(lambda u: P_real(mu, u) ** 2, p, umax=200)
        return part1 + part2, True
    # asymptotic amplitudes: P_{-1/2+mu}(cosh u) ~ A e^{(mu-1/2) u},  P_{-1/2+ip}(cosh u) ~ c e^{(ip-1/2) u} + c.c.
    A = gamma(mu) / (sqrt(pi) * gamma(mu + mpf(1) / 2))
    c = gamma(mpc(0, p)) / (sqrt(pi) * gamma(mpf(1) / 2 + mpc(0, p))) if p != 0 else None
    u0 = mpf(8)
    if p == 0:
        # P_{-1/2}(cosh u) ~ (2/pi) u e^{-u/2} ... handle by a small offset in p
        p = mpf("1e-6")
        c = gamma(mpc(0, p)) / (sqrt(pi) * gamma(mpf(1) / 2 + mpc(0, p)))

    def lead(u):  # leading large-u form of sinh(u) P_mu^2 P_p
        return (A ** 2 / 2) * 2 * re(c * exp((a + mpc(0, p)) * u))

    def integrand(u):
        val = sinh(u) * P_real(mu, u) ** 2 * P_cone(p, u)
        if u > u0:
            val -= lead(u)
        return val

    body = quad(integrand, [0, 0.5, 2, 6, u0, u0 + 20, u0 + 60, u0 + 120])
    # continued integral of the subtracted exponentials over (u0, inf):  Int e^{(a+ip)u} du = -e^{(a+ip)u0}/(a+ip)
    cont = (A ** 2 / 2) * 2 * re(-c * exp((a + mpc(0, p)) * u0) / (a + mpc(0, p)))
    part2 = (t ** 2 / 4) * 2 * pi * (body + cont)
    return part1 + part2, bool(a > 0)  # continuation was needed when the P^2 transform diverges (h^- < 1/4)


# ---------------------------------------------------------------- assembling the kernel
def alt_minus_std_bubble_finite(mu, p):
    """Only the convergent cross term tan(pi mu) T[G_+ P_mu] of the alternate-minus-standard bubble (no P^2 piece)."""
    mu = mpf(mu)
    return tan(pi * mu) * transform(lambda u: G_std(mpf(1) / 2 + mu, u) * P_real(mu, u), p, umax=120)


class Kernel:
    """Collective kernel at a homogeneous saddle (alpha, sigma) with a fraction f of flavors alternate in channels A."""

    def __init__(self, alpha, sigma, f=0, A=(), m_max=40, dps=15):
        self.alpha, self.sigma, self.f, self.A = mpf(alpha), mpf(sigma), mpf(f), tuple(A)
        self.m_max = m_max
        mp.dps = dps
        self.nu = {m: sqrt((mpf(m) - self.alpha) ** 2 + self.sigma) for m in range(-m_max, m_max + 2)}
        # exact p = 0 data of the standard core from the closed-form effective action
        self.F_alpha0 = H.dforce_dalpha_std(self.alpha, self.sigma)
        self.G_alpha0 = diff(lambda a: H.gap_std(a, self.sigma), self.alpha)
        self.G_sigma0 = diff(lambda s: H.gap_std(self.alpha, s), self.sigma)
        self._cache = {}

    # -- standard core --
    def std_sums(self, p):
        """(sum_m dB_m, sum_m (m-a) dB_m, sum_m (m-a)^2 dB_m) with dB_m = B_m(p) - B_m(0), tails included."""
        p = mpf(p)
        if p in self._cache:
            return self._cache[p]
        S0 = S1 = S2 = mpf(0)
        for m, nu in self.nu.items():
            x = mpf(m) - self.alpha
            if nu < mpf(10) ** -8:  # massless channel (vacuum only): infinite B(0); weight x = 0 in K_bb
                continue
            d = bubble_delta_std(nu, p)
            S0 += d
            S1 += x * d
            S2 += x * x * d
        # tails |m - alpha| > m_max + 1/2 with dB ~ -(p^2+1/4)/(24 pi nu^4), nu ~ |m - alpha|
        k2 = p * p + mpf(1) / 4
        coeff = -k2 / (24 * pi)
        mtop = self.m_max + 1
        # sum_{m > mtop} 1/(m-alpha)^4 + sum_{m < -mmax} 1/(m-alpha)^4  (Hurwitz zeta)
        t4 = zeta(4, mtop + 1 - self.alpha) + zeta(4, self.m_max + 1 + self.alpha)
        t2 = zeta(2, mtop + 1 - self.alpha) + zeta(2, self.m_max + 1 + self.alpha)
        t3 = zeta(3, mtop + 1 - self.alpha) - zeta(3, self.m_max + 1 + self.alpha)
        S0 += coeff * t4
        S1 += coeff * t3
        S2 += coeff * t2
        self._cache[p] = (S0, S1, S2)
        return S0, S1, S2

    def std_p0(self):
        """Exact p = 0 kernel of the all-standard core: K_ss = G_sigma, K_sb = G_alpha, K_bb = F_alpha."""
        return self.G_sigma0, self.G_alpha0, self.F_alpha0

    def std_p0_modesum(self):
        """Mode-sum evaluation of K_ss(0) = -sum_m B_m(0) (check of normalization); needs all nu_m > 0."""
        Kss = -sum(bubble0_std(nu) for nu in self.nu.values())
        mtop = self.m_max + 1
        Kss -= (zeta(2, mtop + 1 - self.alpha) + zeta(2, self.m_max + 1 + self.alpha)) / (4 * pi)
        return Kss

    # -- alternate corrections (finite) --
    def alt_terms(self, p):
        """Returns (dK_ss, dK_sb, dK_bb, continued_flag) from the switched channels."""
        dss = dsb = dbb = mpf(0)
        flag = False
        for m in self.A:
            mu = self.nu[m]
            dB, cont = alt_minus_std_bubble(mu, p)
            flag = flag or cont
            x = mpf(m) - self.alpha
            dss += -self.f * dB
            dsb += 2 * self.f * x * dB
            dbb += self.f * tan(pi * mu) - 4 * self.f * x * x * dB
        return dss, dsb, dbb, flag

    def K(self, p):
        """Full 2x2 kernel (K_ss, K_sb, K_bb) at principal-series momentum p, and the continuation flag."""
        S0, S1, S2 = self.std_sums(p)
        Kss = self.G_sigma0 - S0
        Ksb = self.G_alpha0 + 2 * S1
        Kbb = self.F_alpha0 - 4 * S2
        flag = False
        if self.A and self.f != 0:
            dss, dsb, dbb, flag = self.alt_terms(p)
            Kss, Ksb, Kbb = Kss + dss, Ksb + dsb, Kbb + dbb
        return Kss, Ksb, Kbb, flag

    def K_red(self, p):
        Kss, Ksb, Kbb, flag = self.K(p)
        return Kbb - Ksb * Ksb / Kss, flag

    def K_constrained(self, p):
        """Reduced kernel for a single switched channel with h^- < 1/4: the P^2 piece is an unbounded rank-one form in
        (s - 2(m-alpha) b), so the Schur complement slaves s = 2(m-alpha) b and the result is the finite quadratic form
        K_bb + 4 x K_sb + 4 x^2 K_ss evaluated with the standard kernels plus the finite alternate pieces."""
        divergent = [m for m in self.A if self.nu[m] > mpf(1) / 4]  # h^- < 1/4
        if len(divergent) != 1:
            raise ValueError("constrained kernel defined for exactly one divergent switched channel")
        m = divergent[0]
        x = mpf(m) - self.alpha
        S0, S1, S2 = self.std_sums(p)
        Kss = self.G_sigma0 - S0
        Ksb = self.G_alpha0 + 2 * S1
        Kbb = self.F_alpha0 - 4 * S2
        for mm in self.A:
            mu = self.nu[mm]
            xx = mpf(mm) - self.alpha
            dB = alt_minus_std_bubble_finite(mu, p) if mm == m else alt_minus_std_bubble(mu, p)[0]
            Kss += -self.f * dB
            Ksb += 2 * self.f * xx * dB
            Kbb += self.f * tan(pi * mu) - 4 * self.f * xx * xx * dB
        return Kbb + 4 * x * Ksb + 4 * x * x * Kss, (Kss, Ksb, Kbb)


if __name__ == "__main__":
    print("module; see run_stage2_checks.py")

#!/usr/bin/env python3
"""Leading large-N_f effective action of QED3-Gross-Neveu (QED-GN+) for a straight line with a Gross-Neveu
profile <sigma> = c/r and gauge holonomy alpha, in the Weyl frame H^2 x S^1 (unit radii).

Per flavor and per unit area of H^2 (sigma enters as sigma * psibar psi; Euclidean free-energy density):

  channel j in Z+1/2 of the circle is a 2d Dirac fermion on H^2 with mass c (identity direction) and circle
  momentum kappa_j = j - alpha (gamma^phi direction); its spectrum depends only on M_j = sqrt(c^2 + kappa_j^2).
  Spinor density on H^2 (pairs +-i lambda): rho(lambda) = lambda coth(pi lambda) / (2 pi).

  Standard quantization in every channel:
      V_std(alpha, c) = - sum_j int dlambda rho(lambda) log(lambda^2 + M_j^2)                         (2.1)
  regularized by the critical-point subtraction (the c^2 Lambda term is removed; no finite local counterterm
  survives in a parity-preserving scheme); in practice zeta-regularized sum over j plus analytic continuation
  in lambda.  Closed forms used below:
      V_std = V_0(c) + V_w(alpha, c),
      V_0(c)       = |c|^3/3 - int_0^inf lambda (coth(pi lambda) - 1) sqrt(lambda^2 + c^2) dlambda        (2.2)
      V_w(alpha,c) = -(1/2pi) int_0^inf lambda coth(pi lambda) log(1 + 2 cos(2 pi alpha) e^{-2pi w} + e^{-4pi w}),
                     w = sqrt(lambda^2 + c^2)                                                         (2.3)
      G_std(alpha, c) = dV_std/dc = c|c| - c P_alpha(c),
      P_alpha(c) = int_0^inf lambda [coth(pi lambda) X_alpha(w) - 1] / w dlambda,
      X_alpha(w) = sinh(2 pi w) / (cosh(2 pi w) + cos(2 pi alpha)).                                  (2.4)

  Half flux, exceptional channel j = 1/2 (kappa = 0, mass |c|).  The two conformal conditions are labelled by
  s = +-1 with s = +1 -> theta = +pi/2 as c -> 0 (one-point function of the operator conjugate to c equal to
  +1/(4 pi^2 r^2) per flavor).  Along fixed s the channel has signed mass mu = -s c and defect-field dimension
  1/2 + mu = 1/2 - s c; it is standard for s c < 0 and alternate for s c > 0 (unitary for s c <= 1/2).
      G(1/2, c; s) = (c/2pi) [psi(-s c) + psi(1 - s c)] - c J(c),                                     (2.5)
      J(c) = int_0^inf [lambda coth(pi lambda) R(w) - 1 + lambda/(pi(lambda^2+1))] dlambda,
      R(w) = (coth(pi w) - 1/(pi w)) / w,                                                             (2.6)
  and switching standard -> alternate adds dF(|c|) = int_0^|c| x cot(pi x) dx to V.
  All V's are free-energy densities; log g / N_f = 2 pi [V - V(0,0)].
"""
from __future__ import annotations

import numpy as np
from scipy import integrate, special

PI = np.pi
LOG2 = np.log(2.0)
ZETA3 = special.zeta(3.0, 1.0)
LOGG_QED3 = LOG2 / 4 + 7 * ZETA3 / (8 * PI**2)          # 0.279856..., QED3 note eq. (loggval)


def lam_coth(lam):
    """lambda coth(pi lambda), regular at 0 (-> 1/pi)."""
    lam = np.asarray(lam, dtype=float)
    out = np.empty_like(lam)
    small = np.abs(lam) < 1e-6
    out[small] = 1 / PI + PI * lam[small] ** 2 / 3
    ls = lam[~small]
    out[~small] = ls / np.tanh(PI * ls)
    return out if out.ndim else float(out)


def _quad(f, a, b, pts=None, **kw):
    opts = dict(limit=500, epsabs=1e-14, epsrel=1e-13)
    opts.update(kw)
    if pts:
        pts = [p for p in pts if a < p < b]
    return integrate.quad(f, a, b, points=pts or None, **opts)[0]


# ----------------------------------------------------------------------------------------------- alpha = 0
def P0(c):
    """P_0(c) = int lambda sinh(pi c^2/(w+lambda)) / (w sinh(pi lambda) cosh(pi w)) dlambda  (eq. 2.4 at alpha=0)."""
    c = abs(float(c))
    if c == 0.0:
        return 0.0

    def f(lam):
        w = np.hypot(lam, c)
        lsh = 1 / PI if lam < 1e-12 else lam / np.sinh(PI * lam)
        if PI * w > 300:
            return 0.0
        return lsh * np.sinh(PI * c * c / (w + lam)) / (w * np.cosh(PI * w))
    return _quad(f, 0, 40, pts=[c, 1.0, 3.0])


def G0(c):
    """Gap function at zero holonomy, G(0, c) = c|c| - c P_0(c)."""
    return c * abs(c) - c * P0(c)


def h0(c):
    """h(c) = -G(0,c)/c = int [lambda coth(pi lambda) tanh(pi w)/w - 1] dlambda = -|c| + P_0(c)."""
    return -abs(c) + P0(c)


# ------------------------------------------------------------------------------------------ alpha = 1/2
def R_of_w(w):
    """R(w) = (coth(pi w) - 1/(pi w))/w, series below w = 0.05."""
    if w < 0.05:
        x = PI * w
        # coth x - 1/x = x/3 - x^3/45 + 2 x^5/945 - x^7/4725
        return PI * (1 / 3 - x**2 / 45 + 2 * x**4 / 945 - x**6 / 4725)
    return (1 / np.tanh(PI * w) - 1 / (PI * w)) / w


def J_half(c, L=30.0):
    """J(c) of eq. (2.6); smooth and even in c."""
    c = abs(float(c))

    def f(lam):
        w = np.hypot(lam, c)
        return lam_coth(lam) * R_of_w(w) - 1 + lam / (PI * (lam * lam + 1))

    v = _quad(f, 0, L, pts=[c, 0.5, 1.0, 3.0] if c > 0 else [0.5, 1.0, 3.0])
    # tail beyond L: coth's equal 1 to e^{-2 pi L}; integrand = lam/w - 1 - lam/(pi w^2) + lam/(pi(lam^2+1))
    tail = (L - np.sqrt(L * L + c * c)) - np.log((L * L + 1) / (L * L + c * c)) / (2 * PI)
    return v + tail


def G_half(c, s, Jc=None):
    """Gap function at half flux for the exceptional-channel condition s = +1, -1 (eq. 2.5).
    s = 0 means standard quantization of the exceptional channel (mu = |c|)."""
    c = float(c)
    if Jc is None:
        Jc = J_half(c)
    mu = abs(c) if s == 0 else -s * c
    if mu == 0.0:
        # c -> 0 along fixed s: c psi(-s c) -> s
        exc = (s / (2 * PI)) if s != 0 else 0.0
        return exc
    return c / (2 * PI) * (special.digamma(mu) + special.digamma(1 + mu)) - c * Jc


def P_half(c):
    """P_{1/2}(c) = int lambda cosh(pi c^2/(w+lambda)) / (w sinh(pi lambda) sinh(pi w)) dlambda (independent form)."""
    c = abs(float(c))

    def f(lam):
        w = np.hypot(lam, c)
        lsh = 1 / PI if lam < 1e-12 else lam / np.sinh(PI * lam)
        if PI * w > 300:
            return 0.0
        return lsh * np.cosh(PI * c * c / (w + lam)) / (w * np.sinh(PI * w))
    return _quad(f, 0, 40, pts=[c, 1.0, 3.0])


def G_std_half_direct(c):
    """G_std(1/2, c) = c|c| - c P_{1/2}(c), all channels standard (cross-check of eq. 2.5)."""
    return c * abs(c) - c * P_half(c)


# --------------------------------------------------------------------------------------- generic alpha
def X_alpha(w, alpha):
    e1 = np.exp(-2 * PI * w)
    return (1 - e1 * e1) / (1 + 2 * np.cos(2 * PI * alpha) * e1 + e1 * e1)


def G_std(alpha, c):
    """G_std(alpha, c) = c|c| - c P_alpha(c) for generic alpha (all channels standard)."""
    c = float(c)
    if c == 0.0:
        return 0.0
    ac = abs(c)

    def f(lam):
        w = np.hypot(lam, ac)
        return lam_coth(lam) * X_alpha(w, alpha) / w - lam / w

    # lambda coth X/w - 1 = [lambda coth X - lambda]/w + (lambda/w - 1); the second integrates to -|c|
    v = _quad(f, 0, 40, pts=[ac, 1.0, 3.0])
    return c * ac - c * v


def current(alpha, c):
    """Azimuthal current C_J = dV_std/dalpha = sin(2 pi alpha) int lambda coth(pi lambda)/(cosh 2pi w + cos 2pi alpha)."""
    s2 = np.sin(2 * PI * alpha)
    c2 = np.cos(2 * PI * alpha)

    def f(lam):
        w = np.hypot(lam, c)
        e1 = np.exp(-2 * PI * w)
        return lam_coth(lam) * 2 * e1 / (1 + 2 * c2 * e1 + e1 * e1)
    return s2 * _quad(f, 0, 40, pts=[abs(c), 1.0])


# ------------------------------------------------------------------------------------ free energies
def V0(c):
    """V_0(c) of eq. (2.2): H^2 x R part (zero winding), dimensionally continued."""
    c = abs(float(c))

    def f(lam):
        if lam < 1e-12:
            return 0.0
        return lam * 2 / np.expm1(2 * PI * lam) * np.hypot(lam, c)
    return c**3 / 3 - _quad(f, 0, 40, pts=[1.0])


def Vw(alpha, c):
    """V_w(alpha, c) of eq. (2.3): winding part."""
    c = abs(float(c))
    c2 = np.cos(2 * PI * alpha)

    def f(lam):
        w = np.hypot(lam, c)
        e1 = np.exp(-2 * PI * w)
        if abs(alpha - 0.5) < 1e-15:
            val = 2 * np.log1p(-e1) if w > 0 else 0.0
        else:
            val = np.log1p(2 * c2 * e1 + e1 * e1)
        return lam_coth(lam) * val
    pts = [c, 1.0] if c > 0 else [1e-3, 1.0]
    return -_quad(f, 0, 40, pts=pts) / (2 * PI)


def V_std_raw(alpha, c):
    """Raw (scheme-defined) free-energy density, all channels standard."""
    return V0(c) + Vw(alpha, c)


def dF_switch(M):
    """dF(M) = int_0^M x cot(pi x) dx  (alternate minus standard, per unit area), 0 <= M <= 1/2 (and beyond, formally)."""
    M = abs(float(M))
    if M == 0:
        return 0.0
    return _quad(lambda x: (1 / PI if x < 1e-12 else x / np.tan(PI * x)), 0, M)


V00_RAW = None


def V00():
    global V00_RAW
    if V00_RAW is None:
        V00_RAW = V_std_raw(0.0, 0.0)
    return V00_RAW


def logg_half(c, s):
    """log g / N_f = 2 pi [V(1/2, c; s) - V(0,0)] from the closed forms (2.2)-(2.3) plus the switch term."""
    v = V_std_raw(0.5, c)
    if s != 0 and s * c > 0:
        v += dF_switch(abs(c))
    return 2 * PI * (v - V00())


def logg_alpha0(c):
    return 2 * PI * (V_std_raw(0.0, c) - V00())

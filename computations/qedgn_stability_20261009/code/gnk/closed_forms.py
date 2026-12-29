"""Closed forms used for the sigma kernel (numerical checks in run_checks.py).

1. Trivial line (conformally flat space), sigma kernel at circle momentum ell on the principal series nu:
       K0(ell, nu) = (pi/2) |Gamma((|ell| + 3/2 + i nu)/2) / Gamma((|ell| + 1/2 + i nu)/2)|^2 ,
   the inverse of the Weyl-transformed large-N sigma propagator 8/|p| per flavor, using
       Int_0^inf e^{-|ell| u} P_{-1/2+i nu}(cosh u) du = |Gamma((|ell|+1/2+i nu)/2)|^2 / (2 |Gamma((|ell|+3/2+i nu)/2)|^2).
2. Constant modes (nu = i/2) per channel: a constant sigma adds an identity mass m to the channel kappa, whose
   standard-quantized free energy per unit area depends on M = sqrt(kappa^2 + m^2) only, with
       F'(M) = (1/2 pi) [2 M psi(M) + 1] + L M      (L: kappa-independent UV constant),
   so B^sigma_kappa(i/2) = F'(|kappa|)/|kappa|, B^photon_kappa(i/2) = F''(|kappa|), and the exceptional channel at
   theta = pi/2 (sigma) or theta = 0 (photon) gives F''(0) = (1/2 pi)(-2 gamma) + L.
   Zeta-regularized channel sums (L drops out):
       sigma:  M(alpha=0) = 0,           M(alpha=1/2, theta=pi/2) = 1/pi,
       photon: M(alpha=0) = pi/8,        M(alpha=1/2, theta=0)    = 1/(2 pi)   (= dC_J/dalpha, known).
3. Exceptional channel at half flux, subtracted at the constant mode, theta = pi/2 (sigma vertex):
       R_e(nu) = (1/pi) [gamma + Re psi(1/2 + i nu)] + 1/(2 cosh(pi nu)),
   and the theta dependence of the full exceptional bubble is -cos^2(theta)/cosh(pi nu).
"""
from __future__ import annotations

import mpmath as mp
import numpy as np
from scipy.special import loggamma, digamma

EULER = float(mp.euler)


def trivial_sigma_kernel(nu, ell=0):
    nu = np.asarray(nu, dtype=float); L = abs(ell)
    z1 = (L + 1.5 + 1j * nu) / 2; z2 = (L + 0.5 + 1j * nu) / 2
    return (np.pi / 2) * np.exp(2 * (loggamma(z1).real - loggamma(z2).real))


def flat_sigma(nu, ell=0):
    return (np.pi / 4) * np.sqrt(0.25 + np.asarray(nu) ** 2 + ell ** 2)


def flat_photon(nu, ell=0):
    return (np.pi / 8) * np.sqrt(0.25 + np.asarray(nu) ** 2 + ell ** 2)


def re_digamma_half(nu):
    """Re psi(1/2 + i nu) (mpmath, vectorized over a numpy array)."""
    nu = np.atleast_1d(np.asarray(nu, dtype=float))
    return np.array([float(mp.re(mp.digamma(mp.mpf(1) / 2 + 1j * mp.mpf(float(x))))) for x in nu])


def R_exc_pi2(nu):
    nu = np.atleast_1d(np.asarray(nu, dtype=float))
    return (EULER + re_digamma_half(nu)) / np.pi + 0.5 / np.cosh(np.pi * nu)


def R_exc_pi2_series(nu, nmax=None):
    """Same quantity from the w-expansion of the exceptional bubble:
    R_e = -(1/2pi) sum_{n>=1} [ |Gamma(n+1/2+i nu)|^2/Gamma(n+1)^2 - 1/n ]   (mpmath nsum)."""
    mp.mp.dps = 25
    nu = mp.mpf(float(nu))
    term = lambda n: mp.re(mp.gamma(n + mp.mpf(1) / 2 + 1j * nu) * mp.gamma(n + mp.mpf(1) / 2 - 1j * nu)) / mp.gamma(n + 1) ** 2 - 1 / n
    return float(-mp.nsum(term, [1, mp.inf]) / (2 * mp.pi))


def const_mode_sigma_channel(k):
    """kappa-dependent part of B^sigma_kappa(i/2) = F'(|kappa|)/|kappa|."""
    k = abs(k); return (2 * digamma(k) + 1 / k) / (2 * np.pi)


def zeta_constant_modes(dps=30):
    """The four zeta-regularized constant-mode sums (sigma and photon, alpha = 0 and 1/2)."""
    mp.mp.dps = dps
    g = mp.euler

    def S_sigma(a):
        conv = mp.nsum(lambda n: 2 * mp.digamma(n + a) + 1 / (n + a) - 2 * mp.log(n + a), [0, mp.inf])
        return -2 * mp.zeta(0, a, 1) + conv

    def S_photon(a):
        conv = mp.nsum(lambda n: 2 * mp.digamma(n + a) + 2 * (n + a) * mp.psi(1, n + a) - 2 * mp.log(n + a) - 2, [0, mp.inf])
        return -2 * mp.zeta(0, a, 1) + 2 * mp.zeta(0, a) + conv

    half = mp.mpf(1) / 2
    out = {
        "sigma_alpha0": (2 / (2 * mp.pi)) * S_sigma(half),
        "sigma_alpha_half_theta_pi2": (1 / (2 * mp.pi)) * (2 * S_sigma(1) - 2 * g),
        "photon_alpha0": (2 / (2 * mp.pi)) * S_photon(half),
        "photon_alpha_half_theta0": (1 / (2 * mp.pi)) * (2 * S_photon(1) - 2 * g),
    }
    targets = {"sigma_alpha0": mp.mpf(0), "sigma_alpha_half_theta_pi2": 1 / mp.pi,
               "photon_alpha0": mp.pi / 8, "photon_alpha_half_theta0": 1 / (2 * mp.pi)}
    return {k: {"value": mp.nstr(v, 20), "target": mp.nstr(targets[k], 20), "diff": mp.nstr(v - targets[k], 5)} for k, v in out.items()}

"""Leading circular-defect entropy of the massive-standard paired HYQED line.

N_f=2N two-component Dirac fermions. All returned effective-action densities
are per N and per unit volume of H^2 x S^1. The circle has length 2*pi and
Vol_ren(H^2)=-2*pi, so log(g)/N = 4*pi^2 * (V_defect - V_vacuum).

This specifies the canonical determinant normalization, with g_identity=1
and no additional decoupled core Hilbert space. It does not compute Gaussian
collective determinants or establish full stability of the paired candidate.
"""
import numpy as np
from scipy.integrate import quad
from scipy.special import zeta

from .hyqed_paired import bose_correction, gap_function, potential, saddle_amplitude


def free_half_flux_log_g_per_dirac():
    return np.log(2)/4+7*zeta(3)/(8*np.pi**2)


def free_log_g_from_current(alpha=.5, epsabs=1e-12):
    """Independent free-Dirac benchmark using d_alpha log g=2*pi*C_J.

    For 0<=alpha<=1/2, C_J=(1-4*alpha^2)*tan(pi*alpha)/8.
    This integration fixes an additive normalization, not a HYQED RG flow.
    """
    if not 0 <= alpha <= .5:
        raise ValueError('Use 0 <= alpha <= 1/2.')
    def derivative(a):
        # Stable endpoint form; (1-4a^2)tan(pi*a) -> 4/pi.
        t = .5-a
        if abs(t) < 1e-7:
            ratio = 1 if t == 0 else np.pi*t/np.tan(np.pi*t)
            return (1-t)*ratio
        return np.pi/4*(1-4*a*a)*np.tan(np.pi*a)
    return quad(derivative, 0, alpha, epsabs=epsabs, epsrel=epsabs)[0]


def direct_density(d, epsabs=2e-12, upper=np.inf, details=False):
    """Critically subtracted determinant relative to the no-defect vacuum.

    The circle sum has already been performed. The flat-space polynomial
    d^3/(3*pi) is exact. The two remaining integrals are exponentially
    convergent; `upper` provides a tail-convergence diagnostic.
    """
    if d < 0:
        raise ValueError('Use the positive massive-standard branch, d>=0.')
    def curvature(lam):
        if d == 0:
            return 0.
        lc = 1/np.pi if lam == 0 else lam*bose_correction(lam)
        return lc*d*d/(np.hypot(lam,d)+lam)

    def thermal(lam):
        lc = 1/np.pi if lam == 0 else lam/np.tanh(np.pi*lam)
        energy = np.hypot(lam,d)
        # log(1-exp(-x)) remains stable at small x via expm1.
        return lc*(np.log(-np.expm1(-2*np.pi*energy))
                   -np.log1p(np.exp(-2*np.pi*lam)))

    curv, curv_error = quad(curvature, 0, upper, epsabs=epsabs,
                             epsrel=epsabs, limit=200)
    therm, therm_error = quad(thermal, 0, upper, epsabs=epsabs,
                               epsrel=epsabs, limit=200)
    polynomial = d**3/(3*np.pi)
    result = polynomial-curv/np.pi-therm/np.pi**2
    if details:
        return dict(d=float(d), density=float(result), polynomial=float(polynomial),
                    curvature_contribution=float(-curv/np.pi),
                    circle_contribution=float(-therm/np.pi**2),
                    quadrature_error_estimate=float(curv_error/np.pi+therm_error/np.pi**2))
    return result


def log_g_per_pair(d=None, method='direct'):
    if d is None:
        d = saddle_amplitude()
    if method == 'direct':
        return 4*np.pi**2*direct_density(d)
    if method == 'integrated_gap':
        return 2*free_half_flux_log_g_per_dirac()+4*np.pi**2*potential(d)
    raise ValueError(method)


def log_g_derivative_per_pair(d):
    """Derivative of the same determinant family, including its domain."""
    if d == 0:
        return -2.
    return 4*np.pi*d*gap_function(d)

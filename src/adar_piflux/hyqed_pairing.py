"""Leading pairing response with an external half-flux connection.

All flavors use the same conformal, charge-preserving zero-channel boundary
condition. zero_image=+/-1 are the one-sided standard-quantization limits;
the winding kernel is identical for both. Nonzero channels have standard quantization.
The critical subtraction is fixed by the zero-flux |p|/8 inverse propagator.
"""
from functools import lru_cache
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import roots_legendre, expit, loggamma


@lru_cache(maxsize=16)
def _integration_rule(order, ymax):
    x, w = roots_legendre(order)
    return (x + 1) * ymax / 2, w * ymax / 2


def spinor_coefficients(mass, distance, order=256, ymax=60.):
    """Positive a_m,b_m of the standard massive H2 Dirac Green function.

Euler-integral evaluation avoids the large-m overflow of direct hyp2f1.
The m=0 values are the continuous radial coefficients, not a choice of
the matrix multiplying b0 in the exceptional-channel propagator.
"""
    mass = np.atleast_1d(np.asarray(mass, dtype=float))
    if np.any(mass < 0) or distance <= 0:
        raise ValueError('nonnegative mass and positive distance required')
    a = np.empty_like(mass)
    b = np.empty_like(mass)
    zero = mass == 0
    a[zero] = 1 / (4 * np.pi * np.sinh(distance / 2))
    b[zero] = 1 / (4 * np.pi * np.cosh(distance / 2))
    if np.any(~zero):
        y, w = _integration_rule(order, ymax)
        h = np.tanh(distance / 2)
        logz = -2 * np.log(np.cosh(distance / 2))
        logbase = logz - np.log(1 + h*h + 2*h*np.cosh(y))
        tsum = expit(-np.log(h)-y) + expit(-np.log(h)+y)
        m = mass[~zero]
        weighted = np.exp(m[:, None] * logbase) * w
        a[~zero] = m / (4*np.pi*np.sinh(distance/2)) * (weighted @ (2-tsum))
        b[~zero] = m / (4*np.pi*np.cosh(distance/2)) * (weighted @ tsum)
    return a, b


def vacuum_bubble(distance, angular):
    """Angular transform of 1/[32 pi^2 (cosh(s)-cos(theta))^2]."""
    s = np.asarray(distance)
    ell = abs(int(angular))
    return np.exp(-ell*s)/(16*np.pi) * (
        ell/np.sinh(s)**2 + np.cosh(s)/np.sinh(s)**3)


def vacuum_kernel(nu, angular=0):
    """H2 x S1 transform of the conformally transported |p|/8 operator."""
    ell = abs(int(angular))
    z = np.asarray(nu, dtype=float)*1j
    return .25*np.exp(2*np.real(loggamma((ell+1.5+z)/2)
                               - loggamma((ell+.5+z)/2)))


def pairing_bubbles(distance, max_angular=8, tail=18., order=256,
                    vacuum_check=False, zero_image=-1.):
    """Return Fourier bubbles for L=l_physical-1, L=0..max_angular.

    zero_image=+/-1 specifies S0=a0*gamma_r-i*zero_image*b0*gamma_theta.
    It changes L!=0 by -2*zero_image*b0*b_L/pi. L<0 is obtained by
    reversing zero_image. The equal-flavor zero-zero bubble contains
    a0^2-b0^2, not a0^2+b0^2. zero_image=0 retains a common radial image.
"""
    if abs(zero_image)>1:
        raise ValueError('zero_image must lie between -1 and 1')
    nmax = max(max_angular+2, int(np.ceil(tail/distance))+max_angular)
    aa, bb = spinor_coefficients(np.arange(nmax+1), distance, order=order)
    a = np.concatenate((aa[:0:-1], aa))
    d = np.concatenate((-bb[:0:-1], [0.], bb[1:]))
    result = []
    for ell in range(max_angular+1):
        if ell == 0:
            value = 2*np.sum(aa[1:]**2+bb[1:]**2) + 1/(4*np.pi**2*np.sinh(distance)**2)
        else:
            value = (np.dot(a[ell:], a[:-ell]) + np.dot(d[ell:], d[:-ell])
                     -2*zero_image*bb[0]*bb[ell])
        result.append(value / np.pi)
    reference_error = None
    if vacuum_check:
        av, bv = spinor_coefficients(np.arange(nmax)+.5, distance, order=order)
        reference = 2*np.sum(av*av + bv*bv)/np.pi
        reference_error = reference/vacuum_bubble(distance, 0) - 1
    return np.array(result), reference_error


def _harmonics_with_eigenvalue(distance, lam):
    s = np.asarray(distance)
    lam = np.atleast_1d(np.asarray(lam, dtype=float))
    start = min(1e-6, s[0]/10)
    c2 = -lam/4
    c4 = lam*(lam+2/3)/64
    initial = np.concatenate((1+c2*start**2+c4*start**4,
                              2*c2*start+4*c4*start**3))
    def ode(r, y):
        p, dp = np.split(y, 2)
        return np.concatenate((dp, -dp/np.tanh(r)-lam*p))
    sol = solve_ivp(ode, (start, s[-1]), initial, t_eval=s,
                    method='DOP853', rtol=2e-11, atol=2e-13)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:len(lam)].T


def principal_harmonics(distance, nu):
    """P_{-1/2+i nu}(cosh(s)), normalized to one at s=0."""
    nu = np.atleast_1d(np.asarray(nu,dtype=float))
    return _harmonics_with_eigenvalue(distance,.25+nu*nu)


def dimension_kernel(scan, dimension, angular=0):
    """Analytic continuation before the first two-fermion IR pole.

    Finite smax errors must be tested separately from principal-series scans.
    """
    dim = float(dimension)
    ell = abs(int(angular))
    values=np.array([(ell+dim+1)/2,(ell+2-dim)/2,
                     (ell+dim)/2,(ell+1-dim)/2],dtype=complex)
    if values[3]==0:
        reference=0.
    else:
        logs=loggamma(values)
        reference=float(np.real(.25*np.exp(logs[0]+logs[1]-logs[2]-logs[3])))
    p=_harmonics_with_eigenvalue(scan['s'],[dim*(1-dim)])[:,0]
    return reference-2*np.pi*np.sum(scan['weights']*np.sinh(scan['s'])*
                                   scan['difference'][:,ell]*p)


def kernel_scan(smin=.005, smax=18., radial_order=160, spinor_order=256,
                tail=18., max_angular=8, nu=None, vacuum_check=False, zero_image=-1.):
    if nu is None:
        nu = np.concatenate(([0.], np.linspace(.1, 4, 40), [6., 8., 12., 20.]))
    nu = np.asarray(nu)
    x, weights = roots_legendre(radial_order)
    lo, hi = np.log(smin), np.log(smax)
    rho = (x+1)*(hi-lo)/2+lo
    s = np.exp(rho)
    weights = weights*(hi-lo)/2*s
    bubbles, errors = [], []
    for r in s:
        b, err = pairing_bubbles(r, max_angular, tail, spinor_order, vacuum_check, zero_image)
        bubbles.append(b)
        if err is not None:
            errors.append(err)
    bubbles = np.array(bubbles)
    reference = np.array([vacuum_bubble(s, ell) for ell in range(max_angular+1)]).T
    difference = bubbles-reference
    harmonics = principal_harmonics(s, nu)
    transform = (2*np.pi*weights*np.sinh(s))[:,None]*harmonics
    correction = difference.T @ transform
    kernels = np.array([vacuum_kernel(nu, ell) for ell in range(max_angular+1)])-correction
    return {'s':s, 'weights':weights, 'nu':nu, 'bubbles':bubbles,
            'difference':difference, 'kernels':kernels,
            'harmonics':harmonics,
            'max_vacuum_relative_error':max(abs(np.asarray(errors))) if errors else None}

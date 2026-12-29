"""Leading HYQED axisymmetric photon response at half flux.

The common zero-channel prescription is the linear monodromy family
S_0 = a_0 gamma_r - i c b_0 gamma_theta, c=2 xi-1. This differs from
the unit-magnitude radial image represented by zero_image=0 in the old
pairing exploration. All other angular channels use standard quantization.
The gauge-stationary member of this common-flavor family has c=0.

Convention: Gamma2 = (N/2) A K_A A + N Sigma* K_Sigma Sigma.
Both flat vacuum kernels equal |p|/8 (transverse for the photon).
"""
import numpy as np
from scipy.special import roots_legendre
from .hyqed_pairing import spinor_coefficients, vacuum_bubble, vacuum_kernel, principal_harmonics, _integration_rule


def spinor_norm_difference(mass,distance,order=256):
    """a_m^2-b_m^2 without cancellation at large geodesic separation.

    Algebraically factor the positive Euler integrals for a_m-b_m and
    a_m+b_m before integration. Direct subtraction loses exp(-s) precision.
    """
    m=np.atleast_1d(np.asarray(mass,dtype=float))
    out=np.empty_like(m)
    zero=m==0
    out[zero]=1/(4*np.pi**2*np.sinh(distance)**2)
    if np.any(~zero):
        y,w=_integration_rule(order,60.)
        h=np.tanh(distance/2)
        cy=np.cosh(y)
        den=1+h*h+2*h*cy
        logbase=-2*np.log(np.cosh(distance/2))-np.log(den)
        weighted=np.exp(m[~zero,None]*logbase)*w
        minus=weighted@(2*np.sinh(y/2)**2/den)
        plus=weighted@((cy+1)/den)
        out[~zero]=m[~zero]**2/(4*np.pi**2*np.cosh(distance/2)**4)*minus*plus
    return out


def zero_image_transform(nu):
    """2 pi int sinh(s) b0(s)^2 P_nu(s) ds = sech(pi nu)/4."""
    v = np.pi*np.abs(np.asarray(nu, dtype=float))
    return .5*np.exp(-v)/(1+np.exp(-2*v))


def axisymmetric_bubbles(distance, order=256, tail=22., vacuum_check=False):
    """Return endpoint pairing and photon susceptibilities, plus vacuum error.

    Common c!=+/-1 corrections are added analytically after transformation.
    This keeps the slowly decaying zero-channel tail out of finite-smax errors.
    """
    nmax = int(np.ceil(tail/distance))+2
    a,b = spinor_coefficients(np.arange(nmax+1), distance, order=order)
    z = 1/(4*np.pi**2*np.sinh(distance)**2)
    pair = (z+2*np.sum(a[1:]**2+b[1:]**2))/np.pi
    photon = 2*(z+2*np.sum(spinor_norm_difference(np.arange(1,nmax+1),distance,order)))/np.pi
    err = None
    if vacuum_check:
        check=4*np.sum(spinor_norm_difference(np.arange(nmax)+.5,distance,order))/np.pi
        err=check/vacuum_bubble(distance,1)-1
    return pair,photon,err


def scan(smin=.00125,smax=24.,radial_order=260,spinor_order=512,
         tail=22.,nu=None,c=0.,vacuum_check=True):
    if abs(c)>1:
        raise ValueError('c=2 xi-1 must lie in [-1,1]')
    if nu is None:
        nu=np.concatenate((np.linspace(0,1,101),[1.5,2.,3.,4.,8.,16.]))
    nu=np.asarray(nu,dtype=float)
    x,w=roots_legendre(radial_order)
    lo,hi=np.log(smin),np.log(smax)
    s=np.exp(lo+(x+1)*(hi-lo)/2)
    weights=w*(hi-lo)/2*s
    vals=[axisymmetric_bubbles(r,spinor_order,tail,vacuum_check) for r in s]
    bubbles=np.array([v[:2] for v in vals])
    reference=np.stack((vacuum_bubble(s,0),vacuum_bubble(s,1)),axis=1)
    difference=bubbles-reference
    harmonics=principal_harmonics(s,nu)
    measure=2*np.pi*weights*np.sinh(s)
    endpoints=np.stack((vacuum_kernel(nu,0),vacuum_kernel(nu,1)))-difference.T@(measure[:,None]*harmonics)
    factors=np.array([1.,2.])[:,None]*(1-c*c)/np.pi
    kernels=endpoints-factors*zero_image_transform(nu)[None,:]
    return dict(s=s,weights=weights,nu=nu,bubbles=bubbles,difference=difference,
                endpoint_kernels=endpoints,kernels=kernels,c=c,
                max_vacuum_relative_error=max(abs(v[2]) for v in vals) if vacuum_check else None)


def evaluate(scan_result,nu,sector=1,c=0.):
    """Re-evaluate the harmonic transform, for an independently bracketed root."""
    s=scan_result['s']
    p=principal_harmonics(s,[nu])[:,0]
    k=float(vacuum_kernel([nu],sector)[0]-2*np.pi*np.sum(
        scan_result['weights']*np.sinh(s)*scan_result['difference'][:,sector]*p))
    return k-(sector+1)*(1-c*c)/np.pi*float(zero_image_transform(nu))

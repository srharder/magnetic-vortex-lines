"""Conformal winding-one paired saddles of large-N HYQED.

Sigma_flat=d exp(i theta)/r, a_theta=1/2. Standard radial quantization
for every massive BdG eigenchannel is part of the candidate definition.
This is not an analytic continuation of the unpaired c=0 propagator
with its anomalous boundary data held zero.
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import roots_legendre
from .hyqed_pairing import spinor_coefficients,vacuum_bubble,vacuum_kernel,principal_harmonics
from .hyqed_gauge import spinor_norm_difference


def bose_correction(x):
    """coth(pi x)-1, stably evaluated for positive x."""
    return 2*np.exp(-2*np.pi*x)/(-np.expm1(-2*np.pi*x))


def gap_function(d,epsabs=1e-11,epsrel=1e-11):
    """g(d), with V'(d)=d g(d)/pi; vacuum critical subtraction fixed."""
    if d<=0:
        raise ValueError('positive pairing amplitude required')
    def integrand(lam):
        m=np.hypot(lam,d)
        lam_t=1/np.pi if lam==0 else lam*bose_correction(lam)
        return (lam_t+(lam+lam_t)*bose_correction(m))/m
    correction,error=quad(integrand,0,np.inf,epsabs=epsabs,epsrel=epsrel,limit=200)
    return d-correction


def gap_derivative(d):
    """Positive derivative from the unsplit integral, independently integrated."""
    def integrand(lam):
        m=np.hypot(lam,d)
        lc=1/np.pi if lam==0 else lam/np.tanh(np.pi*lam)
        t=bose_correction(m)
        return d*lc*((1+t)/m**3+np.pi*t*(t+2)/m**2)
    return quad(integrand,0,np.inf,epsabs=1e-11,epsrel=1e-11)[0]


def saddle_amplitude():
    return brentq(gap_function,.1,1.,xtol=5e-14)


def alternate_gap_function(d):
    """Both exceptional BdG eigensectors alternate; admissible for 0<d<1/2.

    The coincident H2 propagator changes by the digamma reflection term.
    Nonzero angular channels remain standard.
    """
    if not 0<d<.5:
        raise ValueError('alternate exceptional-channel range is 0<d<1/2')
    return gap_function(d)+1/np.tan(np.pi*d)


def potential(d):
    """Renormalized density per N and H2 x S1 volume, V(0)=0.

    This reference is the one-sided limit of this same massive-standard
    branch. It is not a comparison of two fixed-core defect free energies.
    """
    if d==0:
        return 0.
    def derivative(x):
        if x==0:
            return -1/(2*np.pi**2)
        return x*gap_function(x)/np.pi
    return quad(derivative,0,d,epsabs=1e-11,epsrel=1e-10)[0]


def paired_bubbles(distance,d,order=384,tail=24.):
    """Amplitude, phase, and azimuthal gauge susceptibilities, angular zero.

    Positive factorization controls a^2-b^2 at large separation.
    Gamma2=N (h Kh h + eta Keta eta) + (N/2) A KA A.
    """
    n=np.arange(int(np.ceil(tail/distance))+3)
    m=np.hypot(n,d)
    a,b=spinor_coefficients(m,distance,order=order)
    dif=spinor_norm_difference(m,distance,order=order)
    degeneracy=np.ones_like(m)*2;degeneracy[0]=1
    amplitude=(dif+2*n*n/m**2*b*b)@degeneracy/np.pi
    phase=(a*a+b*b)@degeneracy/np.pi
    photon=2*dif@degeneracy/np.pi
    return np.array([amplitude,phase,photon])


def scan(d=None,smin=.00125,smax=24.,radial_order=260,spinor_order=512,tail=24.,nu=None):
    if d is None:
        d=saddle_amplitude()
    if nu is None:
        nu=np.concatenate((np.linspace(0,3,61),[4.,6.,10.]))
    nu=np.asarray(nu,dtype=float)
    x,w=roots_legendre(radial_order)
    lo,hi=np.log(smin),np.log(smax)
    s=np.exp(lo+(x+1)*(hi-lo)/2);w=w*(hi-lo)/2*s
    bubbles=np.array([paired_bubbles(r,d,spinor_order,tail) for r in s])
    reference=np.stack((vacuum_bubble(s,0),vacuum_bubble(s,0),vacuum_bubble(s,1)),axis=1)
    difference=bubbles-reference
    p=principal_harmonics(s,nu)
    kv=np.stack((vacuum_kernel(nu,0),vacuum_kernel(nu,0),vacuum_kernel(nu,1)))
    measure=2*np.pi*w*np.sinh(s)
    # Universal flat short-distance term: -2 pi sinh(s) (B-Bvac)
    # tends to d^2/2 in amplitude and azimuthal photon sectors, zero
    # in the phase sector. Restore its integral over [0,smin].
    uv_correction=np.array([1.,0.,1.])*d*d*smin/2
    kernels=kv-difference.T@(measure[:,None]*p)+uv_correction[:,None]
    constant=np.array([0.,0.,.125])-difference.T@measure+uv_correction
    return dict(d=d,s=s,weights=w,nu=nu,bubbles=bubbles,difference=difference,kernels=kernels,
                uv_correction=uv_correction,
                constant_kernels=constant,constant_amplitude_exact=(gap_function(d)+d*gap_derivative(d))/(2*np.pi),
                constant_phase_exact=gap_function(d)/(2*np.pi))

"""Flavor-split exceptional quantizations of the paired HYQED pi defect.

Only n=0 is altered: an orthogonal fraction p of complex flavors uses both
alternate BdG sectors. The other flavors and all |n|>0 are standard. h and
A transforms converge on 0<s<1/2. The phase transform requires s<1/4 for
p>0; divergent tails must not be interpreted as a finite sampled kernel.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, hyp2f1, ellipkm1
from .hyqed_paired import gap_function, gap_derivative, saddle_amplitude, scan
from .hyqed_pairing import principal_harmonics, spinor_coefficients
from .hyqed_gauge import spinor_norm_difference


def gap(s, p):
    if not 0 <= p <= 1 or not 0 < s < .5:
        raise ValueError('require 0<=p<=1 and 0<s<1/2')
    return gap_function(s) + p / np.tan(np.pi*s)


def gap_prime(s, p):
    return gap_derivative(s) - p*np.pi/np.sin(np.pi*s)**2


def saddle(p):
    if not 0 <= p < .5:
        raise ValueError('positive paired branch requires 0<=p<1/2')
    if p == 0:
        return saddle_amplitude()
    return brentq(lambda s:gap(s,p), min(1e-5,(.5-p)/100), saddle_amplitude(), xtol=2e-14)


def signed_spinor(m, ell):
    """Direct hypergeometric coefficients and factored a_m^2-b_m^2.

    Unlike the positive-Euler implementation, admits -1/2<m<0. A contiguous
    identity evaluates the difference without subtracting asymptotic equals.
    """
    if not -.5 < m < .5:
        raise ValueError('exceptional mass must lie in (-1/2,1/2)')
    ell=np.asarray(ell,dtype=float)
    if np.any(ell<=0):
        raise ValueError('distance must be positive')
    z=1/np.cosh(ell/2)**2
    t=np.tanh(ell/2)
    c=np.exp(2*gammaln(1+m)-gammaln(1+2*m))/(4*np.pi)
    fa=np.asarray(hyp2f1(m,m,1+2*m,z))
    fc=np.asarray(hyp2f1(1+m,1+m,2+2*m,z))
    # scipy's connection formula can produce spurious infinities when c-a-b
    # is an integer. Use an independent high-precision continuation near z=1.
    import mpmath as mp
    near=z>.97
    if np.any(near):
        fa=fa.copy();fc=fc.copy()
        with mp.workdps(27):
            mm=mp.mpf(float(m))
            for index in np.ndindex(z.shape):
                if near[index]:
                    zz=mp.sech(mp.mpf(float(ell[index]))/2)**2
                    fa[index]=float(mp.hyp2f1(mm,mm,1+2*mm,zz))
                    fc[index]=float(mp.hyp2f1(1+mm,1+mm,2+2*mm,zz))
    inc=m*z/(1+2*m)*fc
    pref=c*z**m/np.sinh(ell/2)
    a=pref*fa
    b=pref*t*(fa+inc)
    one_minus_t=2*np.exp(-ell)/(1+np.exp(-ell))
    minus=pref*(one_minus_t*fa-t*inc)
    plus=pref*((1+t)*fa+t*inc)
    return a,b,minus*plus


def stable_harmonics(ell, nu):
    """Conical functions without an absolute-tolerance tail contamination."""
    ell=np.asarray(ell);nu=np.atleast_1d(nu)
    result=principal_harmonics(ell,nu)
    import mpmath as mp
    with mp.workdps(27):
        for j,v in enumerate(nu):
            if v == 0:
                z=1/np.cosh(ell/2)**2
                result[:,j]=2/np.pi*np.sqrt(z)*ellipkm1(z)
            else:
                for i in np.where(ell>30)[0]:
                    result[i,j]=float(mp.re(mp.legenp(-mp.mpf('.5')+1j*float(v),0,mp.cosh(float(ell[i])))))
    return result


def phase_tail_integral(s, p, cutoff):
    """Leading exact-asymptotic tail at nu=0; error exponentially smaller.

    Applied at cutoff>=40. Relative subleading terms are O(exp(-cutoff)).
    """
    rate=.5-2*s
    if p==0:return 0.
    if rate<=0:raise ValueError('phase tail diverges for s>=1/4')
    c=np.exp(2*gammaln(1-s)-gammaln(1-2*s))/(4*np.pi)
    pref=16*p*c*c*4**(-2*s)/np.pi
    return pref*np.exp(-rate*cutoff)*((cutoff+2*np.log(2))/rate+1/rate**2)


def kernel_scan(p, s=None, **kwargs):
    """Use standard all-mode result plus exact n=0 quantization correction.

    Columns of bubbles/difference and rows of kernels are h, eta, A.
    For p>0 and s>=1/4 the phase principal kernel is returned as NaN.
    A finite-cutoff phase result is separately retained only as a diagnostic.
    """
    if s is None:s=saddle(p)
    result=scan(d=s, **kwargs)
    ell=result['s'];weights=result['weights'];nu=result['nu']
    ap,bp,dp=signed_spinor(s,ell)
    am,bm,dm=signed_spinor(-s,ell)
    corr=p/np.pi*np.column_stack((dm-dp,am*am+bm*bm-ap*ap-bp*bp,2*(dm-dp)))
    # Correct the base implementation's finite Euler-integral tail at small
    # positive s. Its ymax=60 error matters when s approaches zero.
    order=kwargs.get('spinor_order',512)
    numerical=[(*spinor_coefficients([s],x,order=order),spinor_norm_difference([s],x,order=order)) for x in ell]
    olda=np.array([v[0][0] for v in numerical])
    oldb=np.array([v[1][0] for v in numerical])
    oldd=np.array([v[2][0] for v in numerical])
    corr+=np.column_stack((dp-oldd,ap*ap+bp*bp-olda*olda-oldb*oldb,2*(dp-oldd)))/np.pi
    measure=2*np.pi*weights*np.sinh(ell)
    harmonic=stable_harmonics(ell,nu)
    result['bubbles']+=corr
    result['difference']+=corr
    from .hyqed_pairing import vacuum_kernel
    kv=np.stack((vacuum_kernel(nu,0),vacuum_kernel(nu,0),vacuum_kernel(nu,1)))
    result['kernels']=kv-result['difference'].T@(measure[:,None]*harmonic)+result['uv_correction'][:,None]
    result['phase_finite_cutoff']=result['kernels'][1].copy()
    cutoff=kwargs.get('smax',24.)
    result['phase_tail_at_nu0']=0.
    if p>0 and s<.25 and cutoff>=40:
        result['phase_tail_at_nu0']=phase_tail_integral(s,p,cutoff)
        result['kernels'][1,nu==0]-=result['phase_tail_at_nu0']
    if p>0 and s>=.25:result['kernels'][1]=np.nan
    result['constant_kernels']-=corr.T@measure
    # A constant phase rotation changes the domain and has an IR-divergent
    # fixed-domain bubble for any p>0. Do not apply the standard Ward identity.
    if p>0:result['constant_kernels'][1]=np.nan
    result['constant_amplitude_exact']=(gap(s,p)+s*gap_prime(s,p))/(2*np.pi)
    result['constant_phase_exact']=np.nan if p>0 else result['constant_phase_exact']
    result['p']=p
    result['phase_decay_exponent']=.5-2*s
    return result

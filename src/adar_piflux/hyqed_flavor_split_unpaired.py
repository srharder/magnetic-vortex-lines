"""Local flavor projector domains at the unpaired HYQED half-flux saddle.

The exceptional propagator is a0 gamma_r I - i b0 gamma_theta C, with
C=C^dagger, C^2=I.  Flavor traces are taken only after Wick contraction.
"""
import numpy as np
from scipy.special import roots_legendre
from .hyqed_pairing import (spinor_coefficients, vacuum_bubble, vacuum_kernel,
                           principal_harmonics)
from .hyqed_gauge import spinor_norm_difference, zero_image_transform


def domain_invariants(c, yukawa):
    """Current mean t and Yukawa pairing invariant q, with domain checks."""
    c = np.asarray(c, dtype=complex)
    y = np.asarray(yukawa, dtype=complex)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or c.shape != y.shape:
        raise ValueError('C and Y must be equally sized square matrices')
    size = len(c)
    if size % 2 or not np.allclose(c, c.conj().T):
        raise ValueError('an even number of flavors and Hermitian C are required')
    if not np.allclose(c @ c, np.eye(size)):
        raise ValueError('C must be an involution: no covariance interpolation')
    if not np.allclose(y, y.T) or not np.allclose(y @ y.conj().T, np.eye(size)):
        raise ValueError('Y must be symmetric and unitary')
    # Yukawa convention: action contains psi^T Y psi.  Basis change psi=U chi
    # gives C_chi=U^dagger C U and Y_chi=U^T Y U.
    q = np.trace(c.T @ y @ c @ y.conj().T) / size
    return dict(flavor_count=size, current_mean=float(np.trace(c).real / size),
                pairing_q=float(q.real), q_imaginary_residual=float(abs(q.imag)))


def balanced_original_pairs(n_pairs):
    """Diagonal whole-pair construction in Y=sigma_x tensor I_N basis."""
    if n_pairs <= 0 or n_pairs % 2:
        raise ValueError('this restricted whole-original-pair construction needs even N')
    d = np.diag(np.r_[np.ones(n_pairs // 2), -np.ones(n_pairs // 2)])
    return np.kron(np.eye(2), d), np.kron([[0., 1.], [1., 0.]], np.eye(n_pairs))


def balanced_takagi_domain(n_pairs):
    """A real projector domain exists for every N, including N=1."""
    if n_pairs < 1:
        raise ValueError('N must be positive')
    return np.diag(np.r_[np.ones(n_pairs), -np.ones(n_pairs)]), np.eye(2*n_pairs)


def projector_bubbles(distance, max_angular=24, order=384, tail=22., q=1.):
    """Pairing and azimuthal photon bubbles for Tr C=0 and C^2=I.

    Pairing physical winding is ell=L+1; photon winding is L.  The photon
    L>0 quantity is a quadratic form on A_theta alone, not a full tensor
    eigenvalue.  q changes only the exceptional-exceptional pairing term.
    """
    if not -1-1e-12 <= q <= 1+1e-12:
        raise ValueError('q outside its domain range')
    nmax = max(max_angular+2, int(np.ceil(tail/distance))+max_angular)
    aa, bb = spinor_coefficients(np.arange(nmax+1), distance, order=order)
    a = np.r_[aa[:0:-1], aa]
    bsign = np.r_[-bb[:0:-1], 0., bb[1:]]
    z = 1/(4*np.pi**2*np.sinh(distance)**2)
    pairs, photons = [], []
    for ell in range(max_angular+1):
        if ell == 0:
            pair = z+2*np.sum(aa[1:]**2+bb[1:]**2)+(1-q)*bb[0]**2
            photon = z+2*np.sum(spinor_norm_difference(
                np.arange(1,nmax+1), distance, order))
        else:
            a_product = np.dot(a[ell:], a[:-ell])
            b_product = np.dot(bsign[ell:], bsign[:-ell])
            pair = a_product+b_product
            photon = a_product-b_product
        pairs.append(pair/np.pi)
        photons.append(2*photon/np.pi)
    return np.array(pairs), np.array(photons)


def photon_vacuum_bubble(distance, angular):
    """Angular transform of the vacuum theta-theta current tensor."""
    s = np.asarray(distance)
    ell = abs(int(angular))
    return np.exp(-ell*s)/(16*np.pi)*(ell*ell/np.sinh(s)
        +ell*np.cosh(s)/np.sinh(s)**2+1/np.sinh(s)**3)


def photon_vacuum_difference(distance, angular):
    """B_vac,L-B_vac,0, resolving its 1/s singularity without cancellation."""
    s=np.asarray(distance,dtype=float)
    ell=abs(int(angular))
    if ell==0:
        return np.zeros_like(s)
    out=np.empty_like(s)
    tiny=s*max(1,ell)<.02
    x=s[tiny];L=ell
    out[tiny]=(L*L/(32*x)+(L-L**3)/24
        +x*(3*L**4/128-7*L*L/192)
        +x*x*(-L**5/120+L**3/48-L/80)
        +x**3*(5*L**6/2304-19*L**4/2304+107*L*L/11520)
        +x**4*(-L**7/2240+7*L**5/2880-13*L**3/2880+17*L/6720))/np.pi
    out[~tiny]=photon_vacuum_bubble(s[~tiny],L)-photon_vacuum_bubble(s[~tiny],0)
    return out


def photon_vacuum_kernels(nu,max_angular,radial_order=500):
    """Tensor vacuum reference, with its angular-dependent UV term integrated."""
    x,w=roots_legendre(radial_order)
    epsilon=1e-7
    lo,hi=np.log(epsilon),np.log(40.)
    s=np.exp(lo+(x+1)*(hi-lo)/2)
    weights=w*(hi-lo)/2*s
    p=principal_harmonics(s,nu)
    trans=(2*np.pi*weights*np.sinh(s))[:,None]*p
    result=[]
    for ell in range(max_angular+1):
        correction=photon_vacuum_difference(s,ell)@trans+ell*ell*epsilon/16
        result.append(vacuum_kernel(nu,1)-correction)
    return np.array(result)


def scan(smin=.00125, smax=32., radial_order=260, spinor_order=512,
         tail=22., max_angular=24, nu=(0., .5, 1., 2.), q=1.):
    """Finite angular scan; all-real-nu lower bounds follow bubble positivity.

    The photon local counterterm is independent of angular momentum.  The
    vacuum tensor reference is evaluated separately, including its universal
    L^2/(32 pi s) difference, which otherwise creates a large cutoff artifact.
    """
    x,w=roots_legendre(radial_order)
    lo,hi=np.log(smin),np.log(smax)
    s=np.exp(lo+(x+1)*(hi-lo)/2)
    weights=w*(hi-lo)/2*s
    # Keep the q-dependent long tail analytic.
    values=[projector_bubbles(r,max_angular,spinor_order,tail,q=1.) for r in s]
    pairs=np.array([v[0] for v in values])
    photons=np.array([v[1] for v in values])
    harmonics=principal_harmonics(s,nu)
    transform=(2*np.pi*weights*np.sinh(s))[:,None]*harmonics
    pair_ref=np.array([vacuum_bubble(s,L) for L in range(max_angular+1)]).T
    pair_k=np.array([vacuum_kernel(nu,L) for L in range(max_angular+1)])
    pair_k-= (pairs-pair_ref).T @ transform
    pair_k[0]-=(1-q)/np.pi*zero_image_transform(nu)
    photon_ref=np.array([photon_vacuum_bubble(s,L) for L in range(max_angular+1)]).T
    photon_diff=photons-photon_ref
    photon_k=photon_vacuum_kernels(nu,max_angular)-photon_diff.T @ transform
    return dict(s=s,weights=weights,nu=np.asarray(nu),q=q,
                pairing_kernels=pair_k,photon_azimuthal_forms=photon_k,
                pairing_bubbles=pairs,photon_bubbles=photons,
                pairing_difference=pairs-pair_ref,
                photon_difference=photon_diff,
                settings=dict(smin=smin,smax=smax,radial_order=radial_order,
                    spinor_order=spinor_order,tail=tail,max_angular=max_angular))

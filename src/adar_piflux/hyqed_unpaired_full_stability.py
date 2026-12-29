"""The complete parity-even photon Hessian for a balanced local pi domain.

All kernels are per N in Gamma2=N/2 integral a K a.  The remaining
coexact H2 polarization is renormalized by the L=0 longitudinal Ward
identity, independently of the previously computed theta-theta channel.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import roots_legendre

from .hyqed_pairing import vacuum_bubble, vacuum_kernel
from .hyqed_flavor_split_unpaired import photon_vacuum_bubble


def vector_harmonics(distance, nu):
    """Return P, P'/lambda, and (sinh(r)P''-P')/lambda stably.

    lambda=1/4+nu^2.  A short-distance series prevents the cancellation
    of order-r terms in the third quantity (which starts at order r^3).
    """
    r = np.asarray(distance, dtype=float)
    nu = np.atleast_1d(np.asarray(nu, dtype=float))
    lam = .25 + nu**2
    start = min(1e-7, r[0]/10)
    c2 = -lam/4
    c4 = lam*(3*lam+2)/192
    initial = np.r_[1+c2*start**2+c4*start**4,
                    2*c2*start+4*c4*start**3]

    def ode(s, value):
        p, dp = np.split(value, 2)
        return np.r_[dp, -dp/np.tanh(s)-lam*p]

    sol = solve_ivp(ode, (start, r[-1]), initial, t_eval=r,
                    method='DOP853', rtol=2e-12, atol=2e-15)
    if not sol.success:
        raise RuntimeError(sol.message)
    p, dp = (part.T for part in np.split(sol.y, 2))
    u = dp/lam
    t = -(np.cosh(r)+1)[:, None]*u-np.sinh(r)[:, None]*p
    rr = r[:, None]
    tiny = rr*np.sqrt(lam) < .04
    series_t = (lam*rr**3/8 + (-lam**2+lam)*rr**5/96
        +(lam**3/3072-lam**2/1152+lam/11520)*rr**7
        +(-lam**4/184320+lam**3/36864-lam**2/138240
          +lam/107520)*rr**9)
    series_u = (-rr/2+(3*lam+2)*rr**3/48
        -(5*lam**2+10*lam+8)*rr**5/1920
        +(35*lam**3+140*lam**2+308*lam+272)*rr**7/645120
        -(63*lam**4+420*lam**3+1764*lam**2+4272*lam+3968)
          *rr**9/92897280)
    t = np.where(tiny, series_t, t)
    u = np.where(tiny, series_u, u)
    return p, u, t


def vacuum_d_difference(distance, angular):
    """(h_L-f_L)-(h_0-f_0), with its angular UV series.

    f=B_theta,theta and h=B_H2-perpendicular,H2-perpendicular.
    """
    r = np.asarray(distance, dtype=float)
    ell = abs(int(angular))
    if ell == 0:
        return np.zeros_like(r)
    out = np.empty_like(r)
    tiny = r*max(1, ell) < .015
    s = r[tiny]; l = ell
    out[tiny] = (-3*l*l/(2*s)+(4*l**3-4*l)/3
        +(-5*l**4/8+5*l*l/4)*s
        +(l**5/5-2*l**3/3+7*l/15)*s**2
        +(-7*l**6/144+35*l**4/144-251*l*l/720)*s**3
        +(l**7/105-l**5/15+29*l**3/180-131*l/1260)*s**4)/(16*np.pi)
    s = r[~tiny]
    out[~tiny] = (2*vacuum_bubble(s, ell)-photon_vacuum_bubble(s, ell)
        -2*vacuum_bubble(s, 0)+photon_vacuum_bubble(s, 0))
    return out


def vacuum_coexact(nu, max_angular, radial_order=800, rmax=40.):
    """Finite vacuum vector transform using the longitudinal Ward contact.

    The omitted UV interval has integrand 3(lambda+2 L^2)/64+O(r).
    Its leading term is restored explicitly. No fitted counterterm is used.
    """
    eps = 1e-7
    x, w = roots_legendre(radial_order)
    width = np.log(rmax/eps)
    r = eps*np.exp((x+1)*width/2)
    weights = w*width/2*r
    _, u, t = vector_harmonics(r, nu)
    lam = .25+np.asarray(nu)**2
    f0 = photon_vacuum_bubble(r, 0)
    result, harmonic = [], []
    for ell in range(max_angular+1):
        hl = 2*vacuum_bubble(r, ell)
        diff = vacuum_d_difference(r, ell)
        integrand = (f0+hl)[:, None]*t+diff[:, None]*u
        result.append(2*np.pi*weights@integrand
                      +3*(lam+2*ell*ell)*eps/64)
        harmonic.append(-2*np.pi*np.dot(weights, np.tanh(r/2)*diff)
                        +3*ell*ell*eps/32)
    return np.array(result), np.array(harmonic)


def full_photon_from_scan(scan, vacuum_order=0):
    """Add the coexact polarization, physical electric eigenvalue, harmonics.

    The input is a q=1 balanced scan. Odd tensor structures vanish directly
    in the two-propagator spin trace; the bulk Chern-Simons level is zero.
    """
    r, w, nu = scan['s'], scan['weights'], scan['nu']
    f = scan['photon_bubbles']
    h = 2*scan['pairing_bubbles'].copy()
    h[:, 0] += 4/(np.pi*(4*np.pi*np.cosh(r/2))**2)
    max_l = f.shape[1]-1
    fv = np.stack([photon_vacuum_bubble(r, l) for l in range(max_l+1)], axis=1)
    hv = np.stack([2*vacuum_bubble(r, l) for l in range(max_l+1)], axis=1)
    df, dh = f-fv, h-hv
    p, u, t = vector_harmonics(r, nu)
    if vacuum_order:
        kv, harmonic_v = vacuum_coexact(nu, max_l, radial_order=vacuum_order)
    else:
        # The vacuum coexact transform equals the scalar |p|/8 transform.
        # vacuum_coexact performs an independent tensor-integral verification.
        kv = np.array([vacuum_kernel(nu, ell) for ell in range(max_l+1)])
        harmonic_v = np.arange(max_l+1)/8
    corrections, harmonic_c = [], []
    for ell in range(max_l+1):
        dd = dh[:, ell]-df[:, ell]-dh[:, 0]+df[:, 0]
        integrand = (df[:, 0]+dh[:, ell])[:, None]*t+dd[:, None]*u
        corrections.append(2*np.pi*w@integrand)
        harmonic_c.append(-2*np.pi*np.dot(w, np.tanh(r/2)*dd))
    coexact = kv+np.array(corrections)
    # The n=0 fermion contributes exactly 1/pi^2 to the L=0 coexact
    # principal-series kernel (the AdS2 massless Schwinger term). Restore
    # it analytically rather than truncate its relatively slow IR tail.
    zero_f_plus_h = 1/(4*np.pi**3*np.sinh(r/2)**2)
    zero_truncated = 2*np.pi*(w*zero_f_plus_h)@t
    coexact[0] += 1/np.pi**2-zero_truncated
    lam = .25+nu**2
    ell = np.arange(max_l+1)[:, None]
    electric_old = (lam+ell**2)/lam*scan['photon_azimuthal_forms']
    # Exact vacuum tensor identity and the pure-gauge constant-harmonic
    # Ward value remove the amplified UV residual at large |L|.
    theta = lam/(64*kv)
    theta[0] += 1/(2*np.pi**2)-.125
    theta += df.T @ ((2*np.pi*w*np.sinh(r))[:, None]*(1-p))
    electric = (lam+ell**2)/lam*theta
    return dict(coexact=coexact, electric=electric,
                electric_unadjusted=electric_old, theta=theta,
                harmonic=harmonic_v+harmonic_c,
                vacuum_coexact=kv, vacuum_harmonic=harmonic_v,
                coexact_correction=np.array(corrections),
                h_bubbles=h, f_bubbles=f)


def ward_zero_channel(distance, order=512, step=2e-5):
    """Independent separated-point conservation test h0=-(sinh r f0)'."""
    from .hyqed_flavor_split_unpaired import projector_bubbles
    def at(r):
        pair, photon = projector_bubbles(r, max_angular=0, order=order)
        h = 2*pair[0]+4/(np.pi*(4*np.pi*np.cosh(r/2))**2)
        return photon[0], h
    r = float(distance)
    dr = step*r
    f, h = at(r)
    # Fourth-order derivative: truncation and cancellation independently small.
    vals = [np.sinh(r+j*dr)*at(r+j*dr)[0] for j in [-2, -1, 1, 2]]
    derivative = (vals[0]-8*vals[1]+8*vals[2]-vals[3])/(12*dr)
    return (derivative+h)/h


def mixed_current_bubble(distance, angular, order=512, tail=24.):
    """g_L in B_{r theta}=i g_L; B_{t theta}=B_{tr}=0."""
    from .hyqed_pairing import spinor_coefficients
    ell = abs(int(angular))
    if ell == 0:
        return 0.
    nmax = int(np.ceil(tail/distance))+ell+2
    a0, b0 = spinor_coefficients(np.arange(nmax+1), distance, order)
    a = np.r_[a0[:0:-1], a0]
    d = np.r_[-b0[:0:-1], 0., b0[1:]]
    return np.sign(angular)*4/np.pi*np.dot(d[ell:], a[:-ell])

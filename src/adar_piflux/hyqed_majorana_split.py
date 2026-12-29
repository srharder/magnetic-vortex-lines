"""One alternate Majorana sector in half the HYQED complex flavors.

The two D-related domains have identical bosonic singlet kernels. Only the
exceptional angular channel differs from the standard paired propagator.
The amplitude correction counts individual Majorana sectors; the phase and
azimuthal photon join opposite Majorana sectors and require cross products.
"""
import numpy as np
from scipy.special import gammaln

from .hyqed_flavor_split_paired import (
    gap, gap_prime, kernel_scan as whole_flavor_scan, saddle,
    signed_spinor, stable_harmonics,
)


def exceptional_bubble_shift(s, ell, fraction=.5):
    """Columns h, eta, A; fraction of complex flavors split in Majorana space."""
    if not 0 <= fraction < 1:
        raise ValueError('require 0 <= fraction < 1 for a positive paired root')
    ap, bp, dp = signed_spinor(s, ell)
    am, bm, dm = signed_spinor(-s, ell)
    return fraction / np.pi * np.column_stack((
        (dm - dp) / 2,
        am * ap - bm * bp - ap * ap - bp * bp,
        2 * (am * ap + bm * bp - dp),
    ))


def kernel_scan(fraction=.5, s=None, **kwargs):
    """Axisymmetric diagonal kernels with a fixed, PH-compatible domain.

The A diagonal alone does not decide physical pole stability in the presence
of imaginary photon mixing. Use hyqed_paired_family for the coupled test.
This function only computes diagonal response functions.
The spatially constant A transform diverges in the infrared; it is not an
L2 instability test and is deliberately omitted from the return value.
"""
    if s is None:
        s = saddle(fraction / 2)
    # p=0 supplies the standard background at arbitrary s and the accurate
    # hypergeometric replacement of its exceptional propagator.
    result = whole_flavor_scan(0., s=s, **kwargs)
    ell, nu = result['s'], result['nu']
    corr = exceptional_bubble_shift(s, ell, fraction)
    measure = 2 * np.pi * result['weights'] * np.sinh(ell)
    harmonic = stable_harmonics(ell, nu)
    result['bubbles'] += corr
    result['difference'] += corr
    result['kernels'] -= corr.T @ (measure[:, None] * harmonic)
    cutoff = kwargs.get('smax', 24.)
    cp = np.exp(2*gammaln(1+s)-gammaln(1+2*s))/(4*np.pi)
    cm = np.exp(2*gammaln(1-s)-gammaln(1-2*s))/(4*np.pi)
    # Mixed A bubble has a slow exp(-ell) tail. At nu=0 the remaining
    # transform is explicit; all omitted asymptotic terms are faster.
    gauge_tail = (64*fraction*cp*cm/np.pi *
                  (cutoff+2*np.log(2)+2)*np.exp(-cutoff/2))
    if cutoff >= 24:
        result['kernels'][2,nu == 0] -= gauge_tail
    result['constant_kernels'] -= corr.T @ measure
    result['constant_kernels'][2] = np.nan
    result['constant_amplitude_exact'] = (
        gap(s, fraction / 2) + s * gap_prime(s, fraction / 2)
    ) / (2 * np.pi)
    # A uniform phase rotation changes the prescribed Majorana domain.
    result['constant_phase_exact'] = np.nan
    result['fraction_split_flavors'] = fraction
    result['fraction_alternate_majoranas'] = fraction / 2
    result['phase_tail_at_nu0'] = 0.
    result['gauge_tail_at_nu0'] = gauge_tail if cutoff >= 24 else 0.
    return result


def mapping_and_domain_audit():
    """Independent finite-matrix audit in flavor x Nambu x spin order."""
    eye = np.eye(2)
    sx = np.array([[0, 1], [1, 0]], complex)
    sy = np.array([[0, -1j], [1j, 0]])
    sz = np.diag([1., -1.])
    k = np.kron
    # eta = L psi; D interchanges eta_+ and eta_-.
    L = np.array([[1-1j, 1+1j], [1+1j, 1-1j]]) / 2
    current = k(eye, sx)
    tau1 = k(sx, eye)
    mass = -k(sx, sy)
    reality = k(sx, sx)
    standard, alternate = (np.eye(4)+mass)/2, (np.eye(4)-mass)/2
    majorana_plus, majorana_minus = (np.eye(4)+tau1)/2, (np.eye(4)-tau1)/2
    mixed = alternate @ majorana_plus + standard @ majorana_minus
    flavor_plus, flavor_minus = (eye+sz)/2, (eye-sz)/2
    Qplus = k(flavor_plus, mixed) + k(flavor_minus, standard)
    Qminus = k(flavor_minus, mixed) + k(flavor_plus, standard)
    DD, BB, JJ = k(sx, np.eye(4)), k(eye, reality), k(eye, current)
    TT, MM = k(eye, tau1), k(eye, mass)
    residuals = {
        'flavor_change_unitary': L @ L.conj().T-eye,
        'Yukawa_Takagi': L.conj() @ sx @ L.conj().T-eye,
        'D_exchange_eta': L @ sx @ L.conj().T-sx,
        'original_flavor_involution': L.conj().T @ sz @ L+sy,
        'relative_U1_generator': L @ sz @ L.conj().T-sy,
        'projector': Qplus @ Qplus-Qplus,
        'Hermitian': Qplus.conj().T-Qplus,
        'self_adjoint_domain': Qplus @ JJ @ Qplus,
        'PH_reality': BB @ Qplus.conj() @ BB-Qplus,
        'conformal_powers': Qplus @ MM-MM @ Qplus,
        'D_exchanges_domains': DD @ Qplus @ DD-Qminus,
        'tau1_preserves_domain': TT @ Qplus-Qplus @ TT,
        'tau1_preserves_kinetic': tau1 @ current @ tau1-current,
        'tau1_preserves_amplitude': tau1 @ k(sx,sz) @ tau1-k(sx,sz),
        'tau1_reverses_phase': tau1 @ k(sy,sz) @ tau1+k(sy,sz),
        'tau1_reverses_azimuthal_gauge': tau1 @ k(sz,sy) @ tau1+k(sz,sy),
    }
    return dict(
        residuals={name: float(np.max(np.abs(value))) for name, value in residuals.items()},
        domain_complex_rank=int(np.linalg.matrix_rank(Qplus)),
        alternate_complex_rank=int(np.linalg.matrix_rank(Qplus @ k(eye,alternate))),
        total_independent_Majorana_channels=4,
    )


def trace_audit(ap, bp, am, bm):
    """Direct 4x4 Wick traces for a single split complex flavor.

S(y,x) reverses the geodesic gamma_r term. The two mass image coefficients
are -bm and -bp after making only the positive-mass sector alternate.
"""
    eye = np.eye(2)
    sx = np.array([[0, 1], [1, 0]], complex)
    sy = np.array([[0, -1j], [1j, 0]])
    sz = np.diag([1., -1.])
    plus, minus = (eye+sx)/2, (eye-sx)/2
    aa, dd = am*plus+ap*minus, -bm*plus-bp*minus
    xy = np.kron(aa, sx)+np.kron(dd,eye)
    yx = -np.kron(aa, sx)+np.kron(dd,eye)
    vh, ve, va = np.kron(sx,eye), np.kron(sy,eye), np.kron(sz,sz)
    return np.real(np.array([
        -np.trace(vh@xy@vh@yx)/(4*np.pi),
        -np.trace(ve@xy@ve@yx)/(4*np.pi),
        np.trace(va@xy@va@yx)/(2*np.pi),
    ]))

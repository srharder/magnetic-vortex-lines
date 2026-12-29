
"""refpart.py -- covariant reference part delta_ref_D1(L) from Laplacian eigenvalues only.

F_ref(M, w; L) = sum_f [ sum_k W((lam_k + w^2)/L^2) log P0(lam_k, w) - same over the vacuum eigenvalues ],
delta_ref(L) = 1/2 sum_M (1/pi) int_0^inf dw F_ref(M, w; L)        (all M, both signs, as in ref_parts.py)

Two frequency quadratures:
  'prod'  : the fixed production grid of ref_parts.py (sd.omega_grid, breaks to 81, 8 GL nodes per panel)
  'adapt' : per-eigenvalue composite Gauss-Legendre on [0, w_c], w_c = sqrt(L^2 - lam), with breaks at
            1, 3, 9, 27, 81, 243 and at the taper shoulder w_0 = sqrt(x0 L^2 - lam); ng nodes per panel.
Two theta quadratures for the Laplacian matrix:
  'prod'  : hd.mapped_theta_grid(500, 2)
  'gl'    : Gauss-Legendre in x = cos(theta) with n = lmax + 40 nodes (exact: the integrand is a polynomial
            in x of degree <= 2 lmax + 16 for both saddles, whose g(theta) is a degree-7 polynomial in x).
"""
import os, sys, math, json
import numpy as np
from scipy import special as sps

def logP0_l(l, w):
    """log P0(l, w), P0 = (l^2+w^2) calD(l-1,w) = |Gamma(1+z)/Gamma(1/2+z)|^2 / 4, z = (l + i w)/2."""
    z = 0.5 * (np.asarray(l, float) + 1j * np.asarray(w, float))
    return 2.0 * np.real(sps.loggamma(1.0 + z) - sps.loggamma(0.5 + z)) - math.log(4.0)

def leff(lam):
    return -0.5 + np.sqrt(np.maximum(lam, -0.25) + 0.25)

def taper(x, x0):
    x = np.asarray(x, float)
    t = np.clip((1.0 - x) / (1.0 - x0), 0.0, 1.0)
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        a = np.where(t > 0, np.exp(-1.0 / np.where(t > 0, t, 1)), 0.0)
        b = np.where(t < 1, np.exp(-1.0 / np.where(t < 1, 1 - t, 1)), 0.0)
        return np.where(t >= 1, 1.0, np.where(t <= 0, 0.0, a / (a + b)))

_GL = {}
def gl(n):
    if n not in _GL:
        _GL[n] = np.polynomial.legendre.leggauss(n)
    return _GL[n]

GEO = (1.0, 3.0, 9.0, 27.0, 81.0, 243.0)

def F_adapt(lam, L, x0, ng=16, chunk=4000):
    """(1/pi) int_0^inf dw W((lam+w^2)/L^2) log P0(lam, w) for each lam (< L^2), composite GL per lam."""
    lam = np.asarray(lam, float)
    out = np.zeros(lam.size)
    gx, gw = gl(ng)
    l_e = leff(lam)
    for s in range(0, lam.size, chunk):
        lm = lam[s:s + chunk]; le = l_e[s:s + chunk]
        wc = np.sqrt(np.maximum(L * L - lm, 0.0))
        w0 = np.sqrt(np.maximum(x0 * L * L - lm, 0.0))
        br = np.concatenate([np.zeros((lm.size, 1)), np.minimum(np.array(GEO)[None, :], wc[:, None]),
                             w0[:, None], wc[:, None]], 1)
        br = np.sort(br, 1)                                     # (n, 9)
        a = br[:, :-1]; b = br[:, 1:]                           # (n, 8) panels (some empty)
        h = 0.5 * (b - a)
        nodes = (a + h)[:, :, None] + h[:, :, None] * gx[None, None, :]     # (n, 8, ng)
        wts = h[:, :, None] * gw[None, None, :]
        f = logP0_l(le[:, None, None], nodes) * taper((lm[:, None, None] + nodes ** 2) / (L * L), x0)
        out[s:s + chunk] = (wts * f).reshape(lm.size, -1).sum(1) / math.pi
    return out

def omega_prod():
    import sideB_det as sd
    return sd.omega_grid(breaks=tuple([0.0,0.08,0.35,1.0,2.0,3.5,5.5,8.0,11.0,15.0,20.0,26.0,33.0,41.0,50.0,60.0,70.0,81.0]), ng=8, ntail=0)

def F_fixed(lam, L, x0, om, omw):
    """production-style: fixed omega grid."""
    lam = np.asarray(lam, float)
    f = logP0_l(leff(lam)[:, None], om[None, :]) * taper((lam[:, None] + om[None, :] ** 2) / (L * L), x0)
    return (f @ omw) / math.pi

def theta_grid(kind, lmax):
    if kind == 'prod':
        import hyqed_determinant as hd
        return hd.mapped_theta_grid(500, 2)
    n = int(lmax) + 40
    x, w = gl(n)
    th = np.arccos(x)
    return th, w / np.sin(th)

def sector_eigs(M, lmax, A0, Api, gfun, Afun, grid='gl'):
    """covariant Laplacian eigenvalues (fields s, t) and vacuum eigenvalues for sector M."""
    import sideB_det as sd
    th, wq = theta_grid(grid, lmax)
    out = {}
    for f in ('s', 't'):
        ls, Dm = sd.laplacian_pair(M, lmax, th, wq, A0, Api, gfun, Afun, fld=f)
        lam = np.linalg.eigvalsh(Dm) if ls.size else np.zeros(0)
        l0, D0 = sd.laplacian_pair(M, lmax, th, wq, 0.0, 0.0, None, None, fld=f)
        out[f] = (lam, np.diag(D0).copy(), ls)
    return out

def sector_ref(eigs, Ls, x0s, quad='adapt', ng=16, om=None, omw=None):
    """1/2 (1/pi) int F_ref for one sector; returns array (len(x0s), len(Ls))."""
    res = np.zeros((len(x0s), len(Ls)))
    for f, (lam, lam0, ls) in eigs.items():
        for iL, L in enumerate(Ls):
            lb = lam[lam < L * L]; l0 = lam0[lam0 < L * L]
            for ix, x0 in enumerate(x0s):
                if quad == 'adapt':
                    v = math.fsum(F_adapt(lb, L, x0, ng)) - math.fsum(F_adapt(l0, L, x0, ng))
                else:
                    v = math.fsum(F_fixed(lb, L, x0, om, omw)) - math.fsum(F_fixed(l0, L, x0, om, omw))
                res[ix, iL] += 0.5 * v
    return res

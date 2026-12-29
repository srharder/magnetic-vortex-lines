#!/usr/bin/env python3
"""Core evaluators for the QED3-Gross-Neveu Coleman-Weinberg potential V(alpha, c) on H^2 x S^1.

Normalization (as in the paper, eq:methods-V, eq:methods-conformal, eq:qed-CJ, eq:qedgn-L):
- Variables: holonomy alpha in [0, 1], Gross-Neveu cloud c = r * sigma in R.
- Per flavor, per unit area of H^2 (free-energy density):
      S_eff = N_f * vol(H^2) * V,    log g / N_f = 2*pi * [V(alpha, c) - V(0, 0)] + O(1/N_f).
  We report V_sub(alpha, c) = V_raw(alpha, c) - V_raw(0, 0), so V_sub(0, 0) = 0 and
  log g / N_f = 2*pi * V_sub(alpha, c). Raw scheme value: 2*pi * V_raw(0, 0) = -F_{S^3} of one
  two-component Dirac fermion = -(log 2 / 4 + 3 zeta(3) / (8 pi^2)).
- Derivatives (factor 1): F = dV/dalpha (angular current source), G = dV/dc (condensate source).
- Singular mode j = 1/2 has exponent nu(alpha, c) = sqrt((alpha - 1/2)^2 + c^2):
  * Standard quantization (Delta = 1/2 + nu): exists for all (alpha, c).
        V_std_raw(alpha, c) = V_0(c) + V_w(alpha, c).
  * Alternate quantization (Delta = 1/2 - nu): exists only for nu < 1/2 (unitarity bound Delta > 0;
    reaches a decoupled zero mode with Delta = 0 and 2*pi*Delta F = log 2 at nu = 1/2).
        V_alt(alpha, c) = V_std(alpha, c) + dF_switch(nu),    dF_switch(nu) = int_0^nu x cot(pi x) dx.
- Independent verification methods included:
  * Adaptive scipy.integrate.quad evaluators,
  * Mode-sum (digamma) evaluators for G_std and F_std,
  * Proper-time heat-kernel evaluator for G_std.
"""
from __future__ import annotations

import numpy as np
from scipy import integrate, special

PI = np.pi
LOG2 = np.log(2.0)
ZETA3 = float(special.zeta(3.0, 1.0))
LOGG_QED3 = LOG2 / 4.0 + 7.0 * ZETA3 / (8.0 * PI**2)
F_S3_DIRAC = LOG2 / 4.0 + 3.0 * ZETA3 / (8.0 * PI**2)


def _composite_gl(edges: np.ndarray, n_per_seg: int) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre nodes and weights on intervals defined by edges."""
    x, w = np.polynomial.legendre.leggauss(n_per_seg)
    lo = edges[:-1, None]
    hi = edges[1:, None]
    nodes = 0.5 * (hi - lo) * x[None, :] + 0.5 * (hi + lo)
    weights = 0.5 * (hi - lo) * w[None, :]
    return nodes.ravel(), weights.ravel()


def lam_coth(lam: np.ndarray | float) -> np.ndarray | float:
    """Compute lambda * coth(pi * lambda), smooth at lambda = 0 (-> 1/pi)."""
    arr = np.asarray(lam, dtype=float)
    out = np.empty_like(arr)
    small = np.abs(arr) < 1e-4
    if np.any(small):
        x = PI * arr[small]
        x2 = x * x
        # x coth(x) = 1 + x^2/3 - x^4/45 + 2 x^6/945 - x^8/4725
        out[small] = (1.0 + x2 * (1.0 / 3.0 + x2 * (-1.0 / 45.0 + x2 * (2.0 / 945.0 - x2 / 4725.0)))) / PI
    big = ~small
    if np.any(big):
        ls = arr[big]
        e2 = np.exp(-2.0 * PI * np.abs(ls))
        out[big] = np.abs(ls) * (1.0 + e2) / (1.0 - e2)
    return float(out) if np.ndim(lam) == 0 else out


# Precomputed high-accuracy quadrature grids
_GL_V0_X, _GL_V0_W = _composite_gl(np.array([0.0, 0.05, 0.2, 0.6, 1.5, 4.0, 10.0, 25.0, 45.0]), 48)
_GL_UNIT_X, _GL_UNIT_W = np.polynomial.legendre.leggauss(64)
_GL_UNIT_T = 0.5 * (_GL_UNIT_X + 1.0)
_GL_UNIT_WT = 0.5 * _GL_UNIT_W

# Dense logarithmic + linear grid for lambda in [0, 40] (handles nu down to 1e-10 and log singularity at (1/2,0))
_LAM_EDGES = np.concatenate([
    [0.0],
    np.geomspace(1e-12, 1.0, 38),
    np.array([2.0, 4.0, 8.0, 16.0, 35.0]),
])
_GL_LAM, _GL_LAM_W = _composite_gl(_LAM_EDGES, 32)
_GL_LAM_COTH = lam_coth(_GL_LAM)
_GL_LAM_MAX = float(_LAM_EDGES[-1])

# Finer grid for convergence cross-checks
_LAM_EDGES_FINE = np.concatenate([
    [0.0],
    np.geomspace(1e-13, 1.0, 48),
    np.array([2.0, 4.0, 8.0, 16.0, 35.0, 50.0]),
])
_GL_LAM_FINE, _GL_LAM_W_FINE = _composite_gl(_LAM_EDGES_FINE, 48)
_GL_LAM_COTH_FINE = lam_coth(_GL_LAM_FINE)
_GL_LAM_MAX_FINE = float(_LAM_EDGES_FINE[-1])


def nu_mode(alpha: np.ndarray | float, c: np.ndarray | float) -> np.ndarray | float:
    """Singular-mode exponent nu = sqrt((alpha - 1/2)^2 + c^2) for j = 1/2."""
    return np.hypot(np.asarray(alpha, dtype=float) - 0.5, np.asarray(c, dtype=float))


def dF_switch(nu: np.ndarray | float) -> np.ndarray | float:
    """Switch free-energy density int_0^nu x cot(pi x) dx for 0 <= nu <= 1/2 (alternate minus standard)."""
    scalar = np.ndim(nu) == 0
    arr = np.abs(np.asarray(nu, dtype=float))
    x = arr[..., None] * _GL_UNIT_T  # shape (..., 64)
    # x cot(pi x), regular at x = 0 (-> 1/pi)
    with np.errstate(divide="ignore", invalid="ignore"):
        integrand = np.where(x < 1e-6, 1.0 / PI - PI * x * x / 3.0, x / np.tan(PI * x))
    out = arr * np.sum(integrand * _GL_UNIT_WT, axis=-1)
    return float(out) if scalar else out


def V0_raw(c: np.ndarray | float) -> np.ndarray | float:
    """Zero-winding part V_0(c) = |c|^3/3 - int_0^inf lambda (coth(pi lambda) - 1) sqrt(lambda^2 + c^2) dlambda."""
    scalar = np.ndim(c) == 0
    ac = np.abs(np.asarray(c, dtype=float))
    lam = _GL_V0_X
    # lambda * (coth(pi lambda) - 1) = 2 * lambda / expm1(2 pi lambda)
    pref = np.where(lam < 1e-12, 1.0 / PI, 2.0 * lam / np.expm1(2.0 * PI * lam))
    w = np.hypot(lam[None, :], ac.ravel()[:, None])
    integ = np.sum((pref * _GL_V0_W)[None, :] * w, axis=-1).reshape(ac.shape)
    out = ac**3 / 3.0 - integ
    return float(out) if scalar else out


def Vw_raw(alpha: np.ndarray | float, c: np.ndarray | float, fine: bool = False) -> np.ndarray | float:
    """Winding part V_w(alpha, c) without cancellation near (alpha=1/2, c=0)."""
    scalar = (np.ndim(alpha) == 0) and (np.ndim(c) == 0)
    a_arr, c_arr = np.broadcast_arrays(np.asarray(alpha, dtype=float), np.asarray(c, dtype=float))
    lam = _GL_LAM_FINE if fine else _GL_LAM
    wt = _GL_LAM_W_FINE if fine else _GL_LAM_W
    lc = _GL_LAM_COTH_FINE if fine else _GL_LAM_COTH

    # Process in chunks to keep memory modest
    af = a_arr.ravel()
    cf = np.abs(c_arr.ravel())
    out = np.empty(af.size, dtype=float)
    s2_half = np.sin(PI * (af - 0.5)) ** 2  # cos^2(pi alpha)
    chunk = 256
    for i0 in range(0, af.size, chunk):
        i1 = min(af.size, i0 + chunk)
        w = np.hypot(lam[None, :], cf[i0:i1, None])
        e1 = np.exp(-2.0 * PI * w)
        om = -np.expm1(-2.0 * PI * w)  # 1 - e^{-2 pi w}
        # 1 + 2 cos(2 pi alpha) e1 + e1^2 = (1 - e1)^2 + 4 sin^2(pi(alpha-1/2)) e1
        arg = om * om + 4.0 * s2_half[i0:i1, None] * e1
        # Avoid log(0) only at exact (alpha=1/2, c=0, lam=0); GL nodes have lam > 0
        val = np.log(arg)
        out[i0:i1] = -np.sum((lc * wt)[None, :] * val, axis=-1) / (2.0 * PI)
    out = out.reshape(a_arr.shape)
    return float(out) if scalar else out


V00_RAW = float(V0_raw(0.0) + Vw_raw(0.0, 0.0, fine=True))


def V_std(alpha: np.ndarray | float, c: np.ndarray | float, fine: bool = False) -> np.ndarray | float:
    """Normalized standard-flavor potential V_std(alpha, c) - V(0, 0)."""
    return V0_raw(c) + Vw_raw(alpha, c, fine=fine) - V00_RAW


def F_std(alpha: np.ndarray | float, c: np.ndarray | float, fine: bool = False) -> np.ndarray | float:
    """Standard-flavor angular current F_std(alpha, c) = dV_std/dalpha.

    At exact (alpha=1/2, c=0), F_std has a jump discontinuity from +1/(2pi) (alpha -> 1/2^-)
    to -1/(2pi) (alpha -> 1/2^+); at alpha = 1/2 with c = 0 we return 0.0 (the symmetric average)
    and note the one-sided limits in the documentation.
    """
    scalar = (np.ndim(alpha) == 0) and (np.ndim(c) == 0)
    a_arr, c_arr = np.broadcast_arrays(np.asarray(alpha, dtype=float), np.asarray(c, dtype=float))
    lam = _GL_LAM_FINE if fine else _GL_LAM
    wt = _GL_LAM_W_FINE if fine else _GL_LAM_W
    lc = _GL_LAM_COTH_FINE if fine else _GL_LAM_COTH

    af = a_arr.ravel()
    cf = np.abs(c_arr.ravel())
    out = np.empty(af.size, dtype=float)
    s_half = np.sin(PI * (af - 0.5))
    s2_half = s_half * s_half
    sin2 = -np.sin(2.0 * PI * (af - 0.5))  # = sin(2 pi alpha) accurately near 1/2
    chunk = 256
    for i0 in range(0, af.size, chunk):
        i1 = min(af.size, i0 + chunk)
        w = np.hypot(lam[None, :], cf[i0:i1, None])
        # 1 / (cosh(2 pi w) + cos(2 pi alpha)) = 2 e^{-2 pi w} / ((1 - e^{-2 pi w})^2 + 4 s2_half e^{-2 pi w})
        e1 = np.exp(-2.0 * PI * w)
        om = -np.expm1(-2.0 * PI * w)
        denom = om * om + 4.0 * s2_half[i0:i1, None] * e1
        integ = np.sum((lc * wt)[None, :] * (2.0 * e1 / denom), axis=-1)
        out[i0:i1] = sin2[i0:i1] * integ
    out = out.reshape(a_arr.shape)
    return float(out) if scalar else out


def G_std_over_c(alpha: np.ndarray | float, c: np.ndarray | float, fine: bool = False) -> np.ndarray | float:
    """Compute G_std(alpha, c) / c = -int_0^inf [lambda coth(pi lambda) X_alpha(w) / w - 1] dlambda.

    Cancellation-free as c -> 0 for alpha != 1/2 (gives -min(alpha, 1-alpha) * |tan(pi alpha)| at c=0).
    At alpha = 1/2, c -> 0 this diverges as -1/(2 pi |c|), corresponding to G_std(1/2, 0^+-) = -+ 1/(2 pi).
    """
    scalar = (np.ndim(alpha) == 0) and (np.ndim(c) == 0)
    a_arr, c_arr = np.broadcast_arrays(np.asarray(alpha, dtype=float), np.asarray(c, dtype=float))
    lam = _GL_LAM_FINE if fine else _GL_LAM
    wt = _GL_LAM_W_FINE if fine else _GL_LAM_W
    lc = _GL_LAM_COTH_FINE if fine else _GL_LAM_COTH
    Lmax = _GL_LAM_MAX_FINE if fine else _GL_LAM_MAX

    af = a_arr.ravel()
    cf = np.abs(c_arr.ravel())
    out = np.empty(af.size, dtype=float)
    s2_half = np.sin(PI * (af - 0.5)) ** 2
    chunk = 256
    for i0 in range(0, af.size, chunk):
        i1 = min(af.size, i0 + chunk)
        c_sl = cf[i0:i1]
        w = np.hypot(lam[None, :], c_sl[:, None])
        e1 = np.exp(-2.0 * PI * w)
        om = -np.expm1(-2.0 * PI * w)  # 1 - e^{-2 pi w}
        # X_alpha(w) = (1 - e^{-4 pi w}) / ((1 - e^{-2 pi w})^2 + 4 s2_half e^{-2 pi w})
        #            = om * (1 + e1) / (om^2 + 4 s2_half e1)
        X = om * (1.0 + e1) / (om * om + 4.0 * s2_half[i0:i1, None] * e1)
        integrand = lc[None, :] * X / w - 1.0
        integ = np.sum(wt[None, :] * integrand, axis=-1)
        # Analytic tail int_{Lmax}^inf (lam/w - 1) dlam = Lmax - sqrt(Lmax^2 + c^2)
        tail = Lmax - np.hypot(Lmax, c_sl)
        out[i0:i1] = -(integ + tail)
    out = out.reshape(a_arr.shape)
    return float(out) if scalar else out


def G_std(alpha: np.ndarray | float, c: np.ndarray | float, fine: bool = False) -> np.ndarray | float:
    """Standard-flavor condensate source G_std(alpha, c) = dV_std/dc.

    At exact (alpha=1/2, c=0), G_std has a jump discontinuity from +1/(2pi) (c -> 0^-)
    to -1/(2pi) (c -> 0^+); at c = 0 we return 0.0 (symmetric average).
    """
    scalar = (np.ndim(alpha) == 0) and (np.ndim(c) == 0)
    a_arr, c_arr = np.broadcast_arrays(np.asarray(alpha, dtype=float), np.asarray(c, dtype=float))
    out = np.zeros_like(c_arr)
    nz = c_arr != 0.0
    if np.any(nz):
        out[nz] = c_arr[nz] * G_std_over_c(a_arr[nz], c_arr[nz], fine=fine)
    return float(out) if scalar else out


def J_half_exact(c: float, L: float = 35.0) -> float:
    """Smooth even function J(c) at alpha = 1/2 (independent half-flux representation)."""
    ac = abs(float(c))

    def R_of_w(w: float) -> float:
        if w < 0.05:
            x = PI * w
            return PI * (1.0 / 3.0 - x**2 / 45.0 + 2.0 * x**4 / 945.0 - x**6 / 4725.0)
        return (1.0 / np.tanh(PI * w) - 1.0 / (PI * w)) / w

    def f(lam: float) -> float:
        w = np.hypot(lam, ac)
        return lam_coth(lam) * R_of_w(w) - 1.0 + lam / (PI * (lam * lam + 1.0))

    pts = [p for p in [ac, 0.5, 1.0, 3.0] if 0.0 < p < L]
    v = integrate.quad(f, 0.0, L, points=pts, limit=500, epsabs=1e-14, epsrel=1e-13)[0]
    tail = (L - np.hypot(L, ac)) - np.log((L * L + 1.0) / (L * L + ac * ac)) / (2.0 * PI)
    return v + tail


def G_half_branch(c: float, s: int) -> float:
    """Gap function at alpha = 1/2 along fixed UV phase branch s = +1 (theta=+pi/2) or s = -1 (theta=-pi/2).

    s = +1: standard for c < 0, alternate for 0 < c <= 1/2.
    s = -1: standard for c > 0, alternate for -1/2 <= c < 0.
    s = 0:  standard for all c (c != 0).
    """
    c = float(c)
    mu = abs(c) if s == 0 else -s * c
    if mu <= -0.5 - 1e-15:
        return np.nan
    if abs(mu) < 1e-15:
        return (s / (2.0 * PI)) if s != 0 else 0.0
    Jc = J_half_exact(c)
    return c / (2.0 * PI) * (special.digamma(mu) + special.digamma(1.0 + mu)) - c * Jc


def V_alt(alpha: np.ndarray | float, c: np.ndarray | float, fine: bool = False) -> np.ndarray | float:
    """Normalized alternate-flavor potential V_alt(alpha, c) - V(0, 0); NaN for nu > 1/2."""
    scalar = (np.ndim(alpha) == 0) and (np.ndim(c) == 0)
    a_arr, c_arr = np.broadcast_arrays(np.asarray(alpha, dtype=float), np.asarray(c, dtype=float))
    nu = np.hypot(a_arr - 0.5, c_arr)
    out = np.full(a_arr.shape, np.nan, dtype=float)
    valid = nu <= 0.5 + 1e-15
    if np.any(valid):
        nu_v = np.minimum(nu[valid], 0.5)
        out[valid] = V_std(a_arr[valid], c_arr[valid], fine=fine) + dF_switch(nu_v)
    return float(out) if scalar else out


def F_alt(alpha: np.ndarray | float, c: np.ndarray | float, fine: bool = False) -> np.ndarray | float:
    """Alternate-flavor angular current F_alt(alpha, c) = dV_alt/dalpha; NaN for nu > 1/2."""
    scalar = (np.ndim(alpha) == 0) and (np.ndim(c) == 0)
    a_arr, c_arr = np.broadcast_arrays(np.asarray(alpha, dtype=float), np.asarray(c, dtype=float))
    nu = np.hypot(a_arr - 0.5, c_arr)
    out = np.full(a_arr.shape, np.nan, dtype=float)
    valid = (nu <= 0.5 + 1e-15) & (nu > 0.0)
    if np.any(valid):
        nu_v = np.minimum(nu[valid], 0.5)
        cot = np.where(np.abs(nu_v - 0.5) < 1e-15, 0.0, 1.0 / np.tan(PI * nu_v))
        out[valid] = F_std(a_arr[valid], c_arr[valid], fine=fine) + (a_arr[valid] - 0.5) * cot
    zero_pt = nu == 0.0
    if np.any(zero_pt):
        out[zero_pt] = 0.0
    return float(out) if scalar else out


def G_alt(alpha: np.ndarray | float, c: np.ndarray | float, fine: bool = False) -> np.ndarray | float:
    """Alternate-flavor condensate source G_alt(alpha, c) = dV_alt/dc; NaN for nu > 1/2."""
    scalar = (np.ndim(alpha) == 0) and (np.ndim(c) == 0)
    a_arr, c_arr = np.broadcast_arrays(np.asarray(alpha, dtype=float), np.asarray(c, dtype=float))
    nu = np.hypot(a_arr - 0.5, c_arr)
    out = np.full(a_arr.shape, np.nan, dtype=float)
    valid = (nu <= 0.5 + 1e-15) & (nu > 0.0)
    if np.any(valid):
        nu_v = np.minimum(nu[valid], 0.5)
        cot = np.where(np.abs(nu_v - 0.5) < 1e-15, 0.0, 1.0 / np.tan(PI * nu_v))
        out[valid] = G_std(a_arr[valid], c_arr[valid], fine=fine) + c_arr[valid] * cot
    zero_pt = nu == 0.0
    if np.any(zero_pt):
        out[zero_pt] = 0.0
    return float(out) if scalar else out


def V_mix(alpha: float, c: float, f: float, fine: bool = False) -> float:
    """(1 - f) V_std(alpha, c) + f V_alt(alpha, c) for alternate fraction f = k / N_f."""
    if f == 0.0:
        return float(V_std(alpha, c, fine=fine))
    nu = float(nu_mode(alpha, c))
    if nu > 0.5 + 1e-15:
        return np.nan
    return float(V_std(alpha, c, fine=fine) + f * dF_switch(min(nu, 0.5)))


def F_mix(alpha: float, c: float, f: float, fine: bool = False) -> float:
    """(1 - f) F_std(alpha, c) + f F_alt(alpha, c)."""
    if f == 0.0:
        return float(F_std(alpha, c, fine=fine))
    nu = float(nu_mode(alpha, c))
    if nu > 0.5 + 1e-15:
        return np.nan
    if nu == 0.0:
        return 0.0
    cot = 0.0 if abs(nu - 0.5) < 1e-15 else 1.0 / np.tan(PI * nu)
    return float(F_std(alpha, c, fine=fine) + f * (alpha - 0.5) * cot)


def G_mix(alpha: float, c: float, f: float, fine: bool = False) -> float:
    """(1 - f) G_std(alpha, c) + f G_alt(alpha, c)."""
    if f == 0.0:
        return float(G_std(alpha, c, fine=fine))
    nu = float(nu_mode(alpha, c))
    if nu > 0.5 + 1e-15:
        return np.nan
    if nu == 0.0:
        return 0.0
    cot = 0.0 if abs(nu - 0.5) < 1e-15 else 1.0 / np.tan(PI * nu)
    return float(G_std(alpha, c, fine=fine) + f * c * cot)


def G_mix_over_c(alpha: float, c: float, f: float, fine: bool = False) -> float:
    """G_mix(alpha, c, f) / c, smooth through c = 0 for alpha != 1/2."""
    val = float(G_std_over_c(alpha, c, fine=fine))
    if f > 0.0:
        nu = float(nu_mode(alpha, c))
        if nu > 0.5 + 1e-15:
            return np.nan
        cot = 0.0 if abs(nu - 0.5) < 1e-15 else 1.0 / np.tan(PI * nu)
        val += f * cot
    return val


def hessian_V_mix(alpha: float, c: float, f: float, h: float = 1e-5, fine: bool = False) -> np.ndarray:
    """2x2 Hessian [[d2V/da2, d2V/dadc], [d2V/dadc, d2V/dc2]] via central differences of F and G."""
    # Ensure stencil stays inside domain
    nu = float(nu_mode(alpha, c))
    if f > 0.0 and nu + 2 * h > 0.5:
        h = max(1e-8, 0.25 * (0.5 - nu))
    if abs(alpha - 0.5) < 2 * h and abs(c) < 2 * h:
        raise ValueError("Hessian singular at conical point (1/2, 0)")
    dF_da = (F_mix(alpha + h, c, f, fine=fine) - F_mix(alpha - h, c, f, fine=fine)) / (2 * h)
    dF_dc = (F_mix(alpha, c + h, f, fine=fine) - F_mix(alpha, c - h, f, fine=fine)) / (2 * h)
    dG_da = (G_mix(alpha + h, c, f, fine=fine) - G_mix(alpha - h, c, f, fine=fine)) / (2 * h)
    dG_dc = (G_mix(alpha, c + h, f, fine=fine) - G_mix(alpha, c - h, f, fine=fine)) / (2 * h)
    off = 0.5 * (dF_dc + dG_da)
    return np.array([[dF_da, off], [off, dG_dc]], dtype=float)


# ==============================================================================
# Independent verification methods (mode sum via digamma, proper-time heat kernel)
# ==============================================================================
def G_std_mode_sum(alpha: float, c: float, nmax: int = 4000) -> float:
    """Independent mode-sum evaluator for G_std(alpha, c) via zeta-regularized digamma sum.

    Pairing j = +(n + 1/2) and j = -(n + 1/2) for n >= 0 with nu_j = sqrt((j - alpha)^2 + c^2):
        G_std(alpha, c) = (c / pi) * [log 2 + sum_{n>=0} (h(nu_+) + h(nu_-) - 2 log(n + 1/2))],
    where h(nu) = psi(nu) + 1/(2 nu) = log(nu) - 1/(12 nu^2) + 1/(120 nu^4) + ...
    and the half-integer subtraction constant is -2 zeta'(0, 1/2) = log 2.
    An analytic O(n^-2, n^-4) Hurwitz-zeta tail beyond nmax gives ~1e-13 accuracy.
    """
    if c == 0.0:
        return 0.0
    n = np.arange(0, nmax, dtype=float)
    kp = n + 0.5 - alpha
    km = -(n + 0.5) - alpha
    nup = np.hypot(kp, c)
    num = np.hypot(km, c)
    term = (special.digamma(nup) + 0.5 / nup) + (special.digamma(num) + 0.5 / num) - 2.0 * np.log(n + 0.5)
    c2_coeff = (c * c - alpha * alpha) - 1.0 / 6.0
    c4_coeff = 0.5 * (-alpha**4 - c**4 + 6.0 * alpha**2 * c**2) + (c * c - 3.0 * alpha * alpha) / 6.0 + 1.0 / 60.0
    tail = c2_coeff * special.zeta(2.0, nmax + 0.5) + c4_coeff * special.zeta(4.0, nmax + 0.5)
    return (c / PI) * (np.sum(term) + tail + LOG2)


def F_std_mode_sum(alpha: float, c: float, nmax: int = 4000) -> float:
    """Independent mode-sum evaluator for F_std(alpha, c) via zeta-regularized digamma sum.

    Since d(nu_j)/dalpha = -(j - alpha)/nu_j and dV_j/d(nu_j) = (nu_j/pi)[psi(nu_j) + 1/(2 nu_j)]:
        F_std(alpha, c) = -(1/pi) * sum_{j in Z+1/2} (j - alpha) * [psi(nu_j) + 1/(2 nu_j)].
    Pairing j = +(n+1/2) and -(n+1/2) cancels the leading O(n log n) divergence; subtracting the
    zeta-regularized -2 alpha log(n + 1/2) leaves an absolutely convergent O(n^-2) series!
    """
    n = np.arange(0, nmax, dtype=float)
    kp = n + 0.5 - alpha
    km = -(n + 0.5) - alpha
    nup = np.hypot(kp, c)
    num = np.hypot(km, c)
    # Pairing: kp*[psi(nup)+1/(2nup)] + km*[psi(num)+1/(2num)]
    # Asymptotic as m = n + 1/2 -> inf:
    # kp * log(nup) + km * log(num) = (m - a)[log m - a/m + (c^2 - a^2)/(2 m^2) ...]
    #                                 + (-m - a)[log m + a/m + (c^2 - a^2)/(2 m^2) ...]
    # = -2 a log m - 2 a + ...
    #Wait: sum_{n>=0} (-2a log(n+1/2) - 2a) in zeta reg:
    # zeta(0, 1/2) = 0!! And zeta'(0, 1/2) = -0.5 log 2!!
    # So sum_{n>=0} (-2 a log(n+1/2) - 2a) = 2 a zeta'(0, 1/2) - 2 a zeta(0, 1/2) = -a log 2!
    # Wait: also check O(m^-2) tail!
    # Let u = 1/m:
    # (m - a) [log m + (1/2) log(1 - 2au + (a^2+c^2)u^2) - u^2/(12(1-2au+...))]
    # + (-m - a) [log m + (1/2) log(1 + 2au + (a^2+c^2)u^2) - u^2/(12(1+2au+...))]
    # Even/odd in u:
    # log(1 - 2au + r^2 u^2) = -2au + (r^2 - 2a^2)u^2 + (-8a^3/3 + 2 a r^2)u^3 + ... where r^2 = a^2 + c^2
    # Wait: odd part of 0.5 log(...) is -a u + (a c^2 - a^3/3) u^3
    # Even part of 0.5 log(...) is 0.5 (c^2 - a^2) u^2
    # Multiply by m = 1/u (picks odd part * 2) and by -a (picks even part * 2):
    # 2 m * [-a u + (a c^2 - a^3/3) u^3] - 2 a * [log m + 0.5 (c^2 - a^2) u^2]
    # = -2 a log m - 2 a + [2(a c^2 - a^3/3) - a(c^2 - a^2)] u^2
    # = -2 a log m - 2 a + a (c^2 + a^2/3) u^2!
    # Plus from -1/(12 z^2): (m - a)(-1/12)(1 + 2au) u^2 + (-m - a)(-1/12)(1 - 2au) u^2
    # = -(1/12) u^2 [2 m (2 a u) - 2 a] = -(1/12) u^2 [4 a - 2 a] = -(a/6) u^2!
    # Total O(u^2) coefficient: a * (c^2 + a^2/3 - 1/6)!
    term = kp * (special.digamma(nup) + 0.5 / nup) + km * (special.digamma(num) + 0.5 / num) + 2.0 * alpha * (np.log(n + 0.5) + 1.0)
    c2_coeff = alpha * (c * c + alpha * alpha / 3.0 - 1.0 / 6.0)
    tail = c2_coeff * special.zeta(2.0, nmax + 0.5)
    # Wait: sum_{n>=0} (kp f(nup) + km f(num)) = sum (term) - sum [2 a (log(n+1/2) + 1)]
    # In zeta reg: sum_{n>=0} 2 a log(n+1/2) = -2 a zeta'(0, 1/2) = +a log 2, and sum 2a = 2a zeta(0, 1/2) = 0.
    # So total = sum(term) + tail - a log 2; then multiply by -1/pi!
    return -(np.sum(term) + tail - alpha * LOG2) / PI


def G_std_propertime(alpha: float, c: float) -> float:
    """Independent proper-time heat-kernel evaluator for G_std(alpha, c)."""
    if c == 0.0:
        return 0.0

    def H_pt(t: float) -> float:
        g = lambda l: (l / np.expm1(2.0 * PI * l) if l > 1e-12 else 1.0 / (2.0 * PI)) * np.exp(-t * l * l)
        return 1.0 / (2.0 * PI * t) + (2.0 / PI) * integrate.quad(g, 0.0, 30.0, limit=200, epsabs=1e-15, epsrel=1e-13)[0]

    def S_pt(t: float) -> float:
        if t < 2.0:
            n = np.arange(1, 45)
            return np.sqrt(PI / t) * (1.0 + 2.0 * np.sum((-1.0) ** n * np.exp(-PI**2 * n**2 / t) * np.cos(2.0 * PI * n * alpha)))
        j = np.arange(-60, 61) + 0.5
        return float(np.sum(np.exp(-t * (j - alpha) ** 2)))

    def f(t: float) -> float:
        return np.exp(-t * c * c) * H_pt(t) * S_pt(t) - 0.5 / np.sqrt(PI) * t ** -1.5

    g = lambda x: 2.0 * x * f(x * x)
    v = (integrate.quad(g, 0.0, 3.0, limit=400, epsabs=1e-13, epsrel=1e-12)[0]
         + integrate.quad(g, 3.0, 60.0, limit=400, epsabs=1e-13, epsrel=1e-12)[0])
    return -c * (v - 1.0 / np.sqrt(PI * 3600.0))

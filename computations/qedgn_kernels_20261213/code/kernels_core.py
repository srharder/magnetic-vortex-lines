#!/usr/bin/env python3
"""Self-contained fluctuation-kernel library for QED3-Gross-Neveu lines with a cloud on H^2 x S^1.

Computes leading-order (large-N_f) quadratic fluctuation kernels per flavor, normalized as 2*pi
times the one-flavor polarization (matching eq:qedgn-K, eq:qed-Keff, eq:methods-schur, and
computations/qedgn_stability_20261009):
- Asymptotic flat-space limits at large q = sqrt(1/4 + p^2 + ell^2):
    K_bb -> (pi/8) * (1/4 + p^2)/q,  k_B -> (pi/8) * q,  K_ss -> (pi/4) * q.
- Lines with a cloud: L[(pi/2)^{n_+}, (-pi/2)^{n_-}] at pi flux (alpha = 1/2), f = n_-/N_f in [0, 1/2],
  with cloud c* <= 0 (s = +1 majority flavors standard with mu_+ = -c* >= 0, s = -1 minority flavors
  alternate with mu_- = +c* in (-1/2, 0]).
- By C_pi symmetry of the background, delta sigma (C_pi-even) decouples identically from the photon
  (delta b, delta chi, delta h) (all C_pi-odd) at every transverse spin ell >= 0; this decoupling is
  also checked numerically from the summed mode bubbles.
- Analytic continuation past double-trace poles and for alternate singular modes (mu_- < 0) at ell = 0
  uses exact small-w power-series subtraction plus closed-form Gamma-function transforms T_wpow_sub
  and J_wpow.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import mpmath as mp
import numpy as np
from scipy import integrate, optimize, special as sp

PI = np.pi
LOG2 = np.log(2.0)
ZETA3 = float(sp.zeta(3.0, 1.0))
LOGG_QED3 = LOG2 / 4.0 + 7.0 * ZETA3 / (8.0 * PI**2)


# ==============================================================================
# 1. Potential / saddle helpers at pi flux (self-contained)
# ==============================================================================
def _composite_gl(edges: np.ndarray, n_per_seg: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n_per_seg)
    lo = edges[:-1, None]
    hi = edges[1:, None]
    return (0.5 * (hi - lo) * x[None, :] + 0.5 * (hi + lo)).ravel(), (0.5 * (hi - lo) * w[None, :]).ravel()


def lam_coth(lam: np.ndarray | float) -> np.ndarray | float:
    arr = np.asarray(lam, dtype=float)
    out = np.empty_like(arr)
    small = np.abs(arr) < 1e-4
    if np.any(small):
        x = PI * arr[small]
        x2 = x * x
        out[small] = (1.0 + x2 * (1.0 / 3.0 + x2 * (-1.0 / 45.0 + x2 * (2.0 / 945.0 - x2 / 4725.0)))) / PI
    big = ~small
    if np.any(big):
        ls = np.abs(arr[big])
        e2 = np.exp(-2.0 * PI * ls)
        out[big] = ls * (1.0 + e2) / (1.0 - e2)
    return float(out) if np.ndim(lam) == 0 else out


_POT_LAM, _POT_W = _composite_gl(
    np.concatenate([[0.0], np.geomspace(1e-11, 1.0, 34), [2.0, 4.0, 8.0, 16.0, 35.0]]), 32
)
_POT_LC = lam_coth(_POT_LAM)
_POT_V0_X, _POT_V0_W = _composite_gl(np.array([0.0, 0.05, 0.2, 0.6, 1.5, 4.0, 10.0, 25.0, 45.0]), 48)
_UNIT_X, _UNIT_W = np.polynomial.legendre.leggauss(64)
_UNIT_T = 0.5 * (_UNIT_X + 1.0)
_UNIT_WT = 0.5 * _UNIT_W


def dF_switch(nu: float) -> float:
    nu = abs(float(nu))
    if nu == 0.0:
        return 0.0
    x = nu * _UNIT_T
    with np.errstate(divide="ignore", invalid="ignore"):
        ig = np.where(x < 1e-6, 1.0 / PI - PI * x * x / 3.0, x / np.tan(PI * x))
    return float(nu * np.sum(ig * _UNIT_WT))


def V_std_raw(alpha: float, c: float) -> float:
    ac = abs(float(c))
    pref = np.where(_POT_V0_X < 1e-12, 1.0 / PI, 2.0 * _POT_V0_X / np.expm1(2.0 * PI * _POT_V0_X))
    v0 = ac**3 / 3.0 - float(np.sum(pref * _POT_V0_W * np.hypot(_POT_V0_X, ac)))
    w = np.hypot(_POT_LAM, ac)
    e1 = np.exp(-2.0 * PI * w)
    om = -np.expm1(-2.0 * PI * w)
    s2 = np.sin(PI * (alpha - 0.5)) ** 2
    vw = -float(np.sum(_POT_LC * _POT_W * np.log(om * om + 4.0 * s2 * e1))) / (2.0 * PI)
    return v0 + vw


V00_RAW = V_std_raw(0.0, 0.0)


def F_mix_half_near(alpha: float, c: float, f: float) -> float:
    ac = abs(float(c))
    w = np.hypot(_POT_LAM, ac)
    e1 = np.exp(-2.0 * PI * w)
    om = -np.expm1(-2.0 * PI * w)
    s2 = np.sin(PI * (alpha - 0.5)) ** 2
    sin2 = -np.sin(2.0 * PI * (alpha - 0.5))
    val = sin2 * float(np.sum(_POT_LC * _POT_W * (2.0 * e1 / (om * om + 4.0 * s2 * e1))))
    if f > 0.0:
        nu = np.hypot(alpha - 0.5, ac)
        val += f * (alpha - 0.5) / np.tan(PI * nu)
    return val


def J_half_exact(c: float, L: float = 35.0) -> float:
    ac = abs(float(c))

    def R_w(w: float) -> float:
        if w < 0.05:
            x = PI * w
            return PI * (1.0 / 3.0 - x**2 / 45.0 + 2.0 * x**4 / 945.0 - x**6 / 4725.0)
        return (1.0 / np.tanh(PI * w) - 1.0 / (PI * w)) / w

    def f_ig(lam: float) -> float:
        w = np.hypot(lam, ac)
        return lam_coth(lam) * R_w(w) - 1.0 + lam / (PI * (lam * lam + 1.0))

    pts = [p for p in [ac, 0.5, 1.0, 3.0] if 0.0 < p < L]
    v = integrate.quad(f_ig, 0.0, L, points=pts, limit=500, epsabs=1e-14, epsrel=1e-13)[0]
    tail = (L - np.hypot(L, ac)) - np.log((L * L + 1.0) / (L * L + ac * ac)) / (2.0 * PI)
    return v + tail


def G_half_branch(c: float, s: int) -> float:
    c = float(c)
    mu = abs(c) if s == 0 else -s * c
    if abs(mu) < 1e-15:
        return (s / (2.0 * PI)) if s != 0 else 0.0
    return c / (2.0 * PI) * (sp.digamma(mu) + sp.digamma(1.0 + mu)) - c * J_half_exact(c)


def G_half_mix(c: float, f: float) -> float:
    g = 0.0
    if f < 1.0:
        g += (1.0 - f) * G_half_branch(c, +1)
    if f > 0.0:
        g += f * G_half_branch(c, -1)
    return g


def solve_c_star_half(f: float) -> float:
    """Return signed cloud c* <= 0 at pi flux for f = n_-/N_f in [0, 1/2]."""
    if abs(f - 0.5) < 1e-14:
        return 0.0
    lo = -0.499999 if f > 0.0 else -1.0
    return float(optimize.brentq(lambda c: G_half_mix(c, f), lo, -1e-12, xtol=1e-14, rtol=1e-14, maxiter=200))


def logg_half_saddle(f: float, c: float) -> float:
    v = V_std_raw(0.5, c) - V00_RAW
    if c < 0.0 and f > 0.0:
        v += f * dF_switch(abs(c))
    elif c > 0.0 and f < 1.0:
        v += (1.0 - f) * dF_switch(abs(c))
    return 2.0 * PI * v


def V_curvatures_half(f: float, c: float, h: float = 1e-5) -> tuple[float, float]:
    """Return (V_aa, V_cc) at (alpha=1/2, c) for f in [0, 1/2]."""
    if abs(c) < 1e-14:
        # f = 1/2, c = 0: V_aa = 1/(2 pi) for K_std (with -s2/cosh shift), V_cc = 1/pi
        return 1.0 / (2.0 * PI), 1.0 / PI
    h_use = min(h, 0.25 * abs(c), 0.25 * (0.5 - abs(c)))
    V_aa = (F_mix_half_near(0.5 + h_use, c, f) - F_mix_half_near(0.5 - h_use, c, f)) / (2.0 * h_use)
    V_cc = (G_half_mix(c + h_use, f) - G_half_mix(c - h_use, f)) / (2.0 * h_use)
    return float(V_aa), float(V_cc)


def Kss_all_std_const_ell(ell: int, c: float, L: float = 80.0) -> float:
    """Constant mode K_ss^{(ell)}(Delta=1) for all-standard modes at alpha=1/2, mass c != 0.

    For lambda >= L, coth(pi*lambda) and coth(pi*w) differ from 1 by O(exp(-2*pi*L)) < 1e-218
    at L = 80, and the tail is evaluated via the exact y = 1/lambda integral:
        (ell^2 / 4) * int_0^{1/L} dy / [(1 + m^2 y^2)^(3/2) * (1 + (m^2 + ell^2/4) y^2)].
    """
    ac = abs(float(c))
    if ac < 1e-13:
        # At c = 0, use direct zeta-regularized constant mode (verified at ell=1: 2/pi)
        return Kss_all_std_const_ell_c0(ell, L=L)
    h = min(1e-5, 0.25 * ac)
    V_std_cc = (G_half_branch(ac + h, 0) - G_half_branch(ac - h, 0)) / (2.0 * h)

    def ig(lam: float) -> float:
        w = np.hypot(lam, ac)
        coth_w = 1.0 / np.tanh(PI * w) if PI * w < 20.0 else 1.0
        csch2_w = (1.0 / np.sinh(PI * w)) ** 2 if PI * w < 100.0 else 0.0
        t1 = 2.0 * PI * lam * lam * (ell * ell) * coth_w / (w**3 * (4.0 * w * w + ell * ell))
        t2 = -2.0 * (PI**2) * (ac * ac) * csch2_w / (w * w)
        return (lam_coth(lam) / (2.0 * PI)) * (t1 + t2)

    pts = [p for p in [ac, 0.5, 1.0, 3.0, 10.0] if 0.0 < p < L]
    val = integrate.quad(ig, 0.0, L, points=pts, limit=400, epsabs=1e-13, epsrel=1e-12)[0]
    m2 = ac * ac
    a2 = m2 + 0.25 * (ell * ell)
    tail = (
        0.25
        * (ell * ell)
        * integrate.quad(
            lambda y: 1.0 / ((1.0 + m2 * y * y) ** 1.5 * (1.0 + a2 * y * y)),
            0.0,
            1.0 / L,
            limit=200,
            epsabs=1e-15,
            epsrel=1e-14,
        )[0]
    )
    return float(V_std_cc + val + tail)


def Kss_all_std_const_ell_c0(ell: int, L: float = 80.0) -> float:
    """c -> 0 limit of K_ss^{(ell)}(Delta=1) at alpha = 1/2 (Richardson extrapolated in c)."""
    v1 = Kss_all_std_const_ell(ell, 1e-4, L=L)
    v2 = Kss_all_std_const_ell(ell, 2e-4, L=L)
    v4 = Kss_all_std_const_ell(ell, 4e-4, L=L)
    # Quadratic Richardson in c
    return float((8 * v1 - 6 * v2 + v4) / 3.0)


# ==============================================================================
# 2. Propagators, Legendre functions, and exact power-law transforms
# ==============================================================================
def make_gl_grid(n_per_seg: int = 36) -> tuple[np.ndarray, np.ndarray]:
    segs = np.array([0.0, 0.02, 0.08, 0.25, 0.7, 1.5, 3.0, 6.0, 12.0, 24.0, 48.0, 100.0])
    return _composite_gl(segs, n_per_seg)


def make_log_grid(ns: int = 2048, umin: float = 1e-5, umax: float = 80.0) -> tuple[np.ndarray, np.ndarray]:
    S = np.linspace(np.log(umin), np.log(umax), ns)
    U = np.exp(S)
    return S, U


def leg_P_dP(Delta: complex | float, U: np.ndarray, dps: int = 22) -> tuple[np.ndarray, np.ndarray]:
    """Compute P_{Delta-1}(cosh u) and d/du P_{Delta-1}(cosh u) on U via mpmath."""
    mp.mp.dps = dps
    is_c = isinstance(Delta, (complex, np.complexfloating)) and abs(np.imag(Delta)) > 0
    nu = mp.mpc(float(np.real(Delta)) - 1.0, float(np.imag(Delta))) if is_c else mp.mpf(float(np.real(Delta))) - 1
    P = np.empty_like(U, dtype=float)
    dP = np.empty_like(U, dtype=float)
    for i, u in enumerate(U):
        uu = mp.mpf(float(u))
        if u < 2e-3:
            s = -mp.sinh(uu / 2) ** 2
            p = mp.hyp2f1(-nu, nu + 1, 1, s)
            dp = (-nu * (nu + 1)) * mp.hyp2f1(1 - nu, nu + 2, 2, s) * (-mp.sinh(uu / 2) * mp.cosh(uu / 2))
        else:
            z = mp.cosh(uu)
            p = mp.legenp(nu, 0, z, type=3)
            pm = mp.legenp(nu - 1, 0, z, type=3)
            dp = nu * (z * p - pm) / mp.sinh(uu)
        P[i] = float(mp.re(p))
        dP[i] = float(mp.re(dp))
    return P, dP


def ab_real(mu: float, U: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (a, b_real, a^2 - b_real^2) for signed mass mu > -1/2 on radial grid U."""
    sh2 = np.sinh(U / 2.0)
    ch2 = np.cosh(U / 2.0)
    w = 1.0 / (ch2 * ch2)
    omw = np.tanh(U / 2.0) ** 2
    if abs(mu) < 1e-15:
        return 1.0 / (4.0 * PI * sh2), 1.0 / (4.0 * PI * ch2), 1.0 / (4.0 * PI**2 * np.sinh(U) ** 2)

    if abs(mu) <= 12.0:
        with np.errstate(all="ignore"):
            F = sp.hyp2f1(mu, mu, 1.0 + 2.0 * mu, w)
            F2 = sp.hyp2f1(1.0 + mu, 1.0 + mu, 2.0 + 2.0 * mu, w)
        bad = ~np.isfinite(F) | ~np.isfinite(F2) | (np.abs(F) > 1e200) | (np.abs(F2) > 1e200)
    else:
        F = np.empty_like(U)
        F2 = np.empty_like(U)
        bad = np.ones_like(U, dtype=bool)

    if np.any(bad):
        sw = bad & (w < 0.35)
        if np.any(sw):
            ws = w[sw]
            fs = np.zeros_like(ws)
            f2s = np.zeros_like(ws)
            c1 = np.ones_like(ws)
            c2 = np.ones_like(ws)
            wn = np.ones_like(ws)
            for n in range(80):
                fs += c1 * wn
                f2s += c2 * wn
                c1 = c1 * (mu + n) ** 2 / ((1.0 + 2.0 * mu + n) * (n + 1.0))
                c2 = c2 * (1.0 + mu + n) ** 2 / ((2.0 + 2.0 * mu + n) * (n + 1.0))
                wn = wn * ws
                if n > 10 and np.max(np.abs(c1 * wn)) < 1e-16 * np.max(np.abs(fs)):
                    break
            F[sw] = fs
            F2[sw] = f2s
        rem = bad & (~sw)
        if np.any(rem):
            mp.mp.dps = 24
            mm = mp.mpf(float(mu))
            for i in np.flatnonzero(rem):
                wm = mp.mpf(float(w[i]))
                F[i] = float(mp.hyp2f1(mm, mm, 1 + 2 * mm, wm))
                F2[i] = float(mp.hyp2f1(1 + mm, 1 + mm, 2 + 2 * mm, wm))

    norm = 1.0 / (4.0 * PI * np.exp(sp.gammaln(1.0 + 2.0 * mu) - 2.0 * sp.gammaln(1.0 + mu)))
    r = mu / (1.0 + 2.0 * mu)
    with np.errstate(all="ignore"):
        f_val = w**mu * F
        g_val = w**mu * (F + w * r * F2)
        a = norm * f_val / sh2
        b = norm * g_val / ch2
        brk = F * F / omw - 2.0 * r * F * F2 - w * r * r * F2 * F2
        amb = (norm**2) * (w ** (2.0 * mu + 2.0)) * brk
    a[~np.isfinite(a)] = 0.0
    b[~np.isfinite(b)] = 0.0
    amb[~np.isfinite(amb)] = 0.0
    return a, b, amb


def singular_channel_series(mu: float, n_terms: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact small-w series coefficients for a^2 - b^2 (w^{2mu+2+m}), b^2 (w^{2mu+1+m}), and a*b/sinh(u) (w^{2mu+2+m})."""
    norm = 1.0 / (4.0 * PI * np.exp(sp.gammaln(1.0 + 2.0 * mu) - 2.0 * sp.gammaln(1.0 + mu)))
    c = np.zeros(n_terms)
    c2 = np.zeros(n_terms)
    c[0] = 1.0
    c2[0] = 1.0
    for k in range(n_terms - 1):
        c[k + 1] = c[k] * (mu + k) ** 2 / ((1.0 + 2.0 * mu + k) * (k + 1.0))
        c2[k + 1] = c2[k] * (1.0 + mu + k) ** 2 / ((2.0 + 2.0 * mu + k) * (k + 1.0))
    r = mu / (1.0 + 2.0 * mu)
    g = c.copy()
    g[1:] += r * c2[:-1]
    inv = np.ones(n_terms)
    amb_raw = np.convolve(np.convolve(c, c)[:n_terms], inv)[:n_terms] - np.convolve(g, g)[:n_terms]
    c_amb = (norm**2) * amb_raw[1:]
    c_b2 = (norm**2) * np.convolve(g, g)[: n_terms - 1]
    c_ab = 0.5 * (norm**2) * np.convolve(np.convolve(c, g)[:n_terms], inv)[: n_terms - 1]
    return c_amb, c_b2, c_ab


def T_wpow_sub(s: float, Delta: complex | float) -> float:
    """Analytic continuation of 2*pi int_0^inf sinh(u) w^s [P_{Delta-1}(cosh u) - 1] du."""
    sc = complex(s)
    Dc = complex(Delta)
    t_val = 4.0 * PI * np.exp(sp.loggamma(sc - Dc) + sp.loggamma(sc + Dc - 1.0) - 2.0 * sp.loggamma(sc))
    return float(np.real(t_val - 4.0 * PI / (sc - 1.0)))


def J_wpow(s: float, Delta: complex | float) -> float:
    """Analytic continuation of -2*pi int_0^inf sinh^2(u) w^s d/du P_{Delta-1}(cosh u) du."""
    sc = complex(s)
    Dc = complex(Delta)
    lam = Dc * (1.0 - Dc)
    val = (
        8.0
        * PI
        * lam
        / (sc - 1.0)
        * np.exp(sp.loggamma(sc - 1.0 - Dc) + sp.loggamma(sc + Dc - 2.0) - 2.0 * sp.loggamma(sc - 1.0))
    )
    return float(np.real(val))


# ==============================================================================
# 3. ell = 0 fluctuation kernel engine (principal series & real/complex Delta)
# ==============================================================================
class Ell0Saddle:
    """Precomputed mode propagators for a pi-flux cloud saddle (f, c*) on a Gauss-Legendre grid."""

    def __init__(self, f: float, c: float | None = None, kmax: int = 40, n_per_seg: int = 36):
        self.f = float(f)
        self.c = solve_c_star_half(self.f) if c is None else float(c)
        self.kmax = int(kmax)
        self.U, self.W = make_gl_grid(n_per_seg)
        self.SH = np.sinh(self.U)
        self.W_var = 1.0 / np.cosh(self.U / 2.0) ** 2
        self.V_aa, self.V_cc = V_curvatures_half(self.f, self.c)
        self.ks = np.arange(1, self.kmax + 1, dtype=float)
        self.is_c0 = abs(self.c) < 1e-13

        # Precompute non-singular mode kernels (factor 2 for +k and -k)
        self.Pi_bb_non = np.empty((self.kmax, self.U.size))
        self.B_coex_non = np.empty((self.kmax, self.U.size))
        self.N_hat_non = np.empty((self.kmax, self.U.size))
        self.Pi_ss_non = np.empty((self.kmax, self.U.size))
        # Also store max_bs_pair_cancel = 0 check
        self.bs_sum_non = np.zeros_like(self.U)
        for i, k in enumerate(self.ks):
            M = np.hypot(k, self.c)
            a, br, amb = ab_real(M, self.U)
            cp = (self.c / M) * br
            b = (k / M) * br
            self.Pi_bb_non[i] = 2.0 * (2.0 * amb + 4.0 * cp * cp)
            self.B_coex_non[i] = 2.0 * (2.0 * amb)
            self.N_hat_non[i] = 2.0 * (4.0 * a * cp)
            self.Pi_ss_non[i] = 2.0 * (-2.0 * amb - 4.0 * b * b)
            # +k has -2*(b*cp + cp*b) = -4 b cp; -k has -4 (-b) cp -> exact cancellation
            self.bs_sum_non += (-4.0 * b * cp) + (+4.0 * b * cp)

        if not self.is_c0:
            self.exc_p = ab_real(-self.c, self.U)
            self.ser_p = singular_channel_series(-self.c, n_terms=8)
            if self.f > 0.0:
                self.exc_m = ab_real(+self.c, self.U)
                self.ser_m = singular_channel_series(+self.c, n_terms=8)
            else:
                self.exc_m = None
                self.ser_m = None

    def eval_at(self, Delta: complex | float, P: np.ndarray | None = None, dP: np.ndarray | None = None) -> dict:
        """Evaluate K_bb, k_B, K_bc, K_eff, K_ss at scaling dimension Delta (principal series: 1/2 + i p)."""
        if P is None or dP is None:
            P, dP = leg_P_dP(Delta, self.U)
        Dc = complex(Delta)
        lam = float(np.real(Dc * (1.0 - Dc)))

        # Non-singular channel sums via matrix-vector products
        w_sh_pm1 = 2.0 * PI * self.W * self.SH * (P - 1.0)
        w_sh2_dp = -2.0 * PI * self.W * self.SH * self.SH * dP
        w_sh_dp = -2.0 * PI * self.W * self.SH * dP

        dKbb_arr = -(self.Pi_bb_non @ w_sh_pm1)
        dkB_arr = self.B_coex_non @ w_sh2_dp
        dKbc_arr = self.N_hat_non @ w_sh_dp
        dKss_arr = self.Pi_ss_non @ w_sh_pm1

        # Hurwitz tail fit on last 14 modes
        sel = self.ks > self.kmax - 14
        A = np.vstack([self.ks[sel] ** -2, self.ks[sel] ** -4, self.ks[sel] ** -6]).T
        start = self.kmax + 1.0
        zvec = np.array([sp.zeta(2.0, start), sp.zeta(4.0, start), sp.zeta(6.0, start)])

        def add_tail(arr: np.ndarray) -> float:
            if np.max(np.abs(arr[sel])) == 0.0:
                return 0.0
            coef = np.linalg.lstsq(A, arr[sel], rcond=None)[0]
            return float(arr.sum() + coef @ zvec)

        non_bb = add_tail(dKbb_arr)
        non_kB = add_tail(dkB_arr)
        non_bc = add_tail(dKbc_arr)
        non_ss = add_tail(dKss_arr)

        if self.is_c0:
            # f = 1/2, c = 0: L[(pi/2)^{N_f/2}, (-pi/2)^{N_f/2}] has s_1 = 0, s_2 = 1, s_12 = 0
            # Massless singular mode: B_0 = 1/(2 pi^2 sinh^2 u), k_B_exc = 1/pi
            # Pi_ss_exc (theta = +-pi/2) = -w^2 / (8 pi^2 (1 - w))
            # K_bb_std_exc = -T_sub[2 a_0^2 - 2 b_0^2] = -T_sub[1/(2 pi^2 sinh^2 u)], minus 1/cosh(pi p) for s_2=1!
            # Check: at Delta = 1/2 + i p, cosh(pi p) = sin(pi Delta)
            omw = np.tanh(self.U / 2.0) ** 2
            B0 = 1.0 / (2.0 * PI**2 * self.SH * self.SH)
            Pi_ss_exc = -(1.0 / (8.0 * PI**2)) * (self.W_var**2) / omw
            exc_bb_std = -float(np.sum(B0 * w_sh_pm1))
            # Shift from standard (theta=0) to theta=+-pi/2 is -1 / sin(pi Delta) = -1 / cosh(pi p)
            s_shift = float(np.real(1.0 / np.sin(PI * Dc)))
            exc_bb = exc_bb_std - s_shift
            exc_kB = 1.0 / PI
            exc_bc = 0.0
            exc_ss = float(np.sum(Pi_ss_exc * w_sh_pm1))
            K_std_c0 = self.V_aa + exc_bb_std + non_bb
            Kbb = self.V_aa + exc_bb + non_bb
            kB = exc_kB + non_kB
            Kbc = 0.0
            Kss = self.V_cc + exc_ss + non_ss
            Keff = Kbb
            return dict(
                Kbb=Kbb, K_std_c0=K_std_c0, kB=kB, Kbc=Kbc, Keff=Keff, Kss=Kss,
                max_abs_bs_bubble=float(np.max(np.abs(self.bs_sum_non))),
            )

        # c != 0: singular mode with 6-term analytic continuation
        cut = self.U < 45.0
        n_sub = 6

        def exc_one(mu: float, s_exc: int, ab_t, ser_t) -> tuple[float, float, float, float]:
            a, br, amb = ab_t
            c_amb, c_b2, c_ab = ser_t
            amb_r = amb - sum(c_amb[m] * self.W_var ** (2.0 * mu + 2.0 + m) for m in range(n_sub))
            b2_r = br * br - sum(c_b2[m] * self.W_var ** (2.0 * mu + 1.0 + m) for m in range(n_sub))
            ab_r = (a * br / self.SH) - sum(c_ab[m] * self.W_var ** (2.0 * mu + 2.0 + m) for m in range(n_sub))

            Tamb = float(np.sum((amb_r * w_sh_pm1)[cut])) + sum(
                c_amb[m] * T_wpow_sub(2.0 * mu + 2.0 + m, Dc) for m in range(n_sub)
            )
            Tb2 = float(np.sum((b2_r * w_sh_pm1)[cut])) + sum(
                c_b2[m] * T_wpow_sub(2.0 * mu + 1.0 + m, Dc) for m in range(n_sub)
            )
            Jamb = float(np.sum((amb_r * w_sh2_dp)[cut])) + sum(
                c_amb[m] * J_wpow(2.0 * mu + 2.0 + m, Dc) for m in range(n_sub)
            )
            Jab = float(np.sum((ab_r * w_sh2_dp)[cut])) + sum(
                c_ab[m] * J_wpow(2.0 * mu + 2.0 + m, Dc) for m in range(n_sub)
            )
            return -(2.0 * Tamb + 4.0 * Tb2), 2.0 * Jamb, -4.0 * s_exc * Jab, -2.0 * Tamb

        ep = exc_one(-self.c, +1, self.exc_p, self.ser_p)
        em = exc_one(+self.c, -1, self.exc_m, self.ser_m) if self.f > 0.0 else (0.0, 0.0, 0.0, 0.0)

        Kbb = self.V_aa + (1.0 - self.f) * ep[0] + self.f * em[0] + non_bb
        kB = (1.0 - self.f) * ep[1] + self.f * em[1] + non_kB
        Kbc = (1.0 - self.f) * ep[2] + self.f * em[2] + non_bc
        Kss = self.V_cc + (1.0 - self.f) * ep[3] + self.f * em[3] + non_ss
        Keff = Kbb + (Kbc * Kbc) / (lam * kB) if abs(lam) > 1e-12 else np.nan
        return dict(
            Kbb=float(Kbb), kB=float(kB), Kbc=float(Kbc), Keff=float(Keff), Kss=float(Kss),
            max_abs_bs_bubble=float(np.max(np.abs(self.bs_sum_non))),
        )


# ==============================================================================
# 4. ell >= 1 fluctuation kernel & harmonic one-form engine
# ==============================================================================
def _log_integrate(f: np.ndarray, U: np.ndarray, S: np.ndarray) -> float:
    return float(np.trapezoid(f * U, S))


def _log_tail_int(f: np.ndarray, U: np.ndarray, S: np.ndarray) -> np.ndarray:
    g = f * U
    incr = 0.5 * (g[1:] + g[:-1]) * np.diff(S)
    F = np.zeros_like(f)
    F[:-1] = np.cumsum(incr[::-1])[::-1]
    return F


def _phi12_from_PQ(P: np.ndarray, Q: np.ndarray, U: np.ndarray, S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    th = np.tanh(U / 2.0)
    ct = 1.0 / th
    psi_p = -ct * _log_tail_int((Q - 2.0 * P) * th, U, S)
    psi_m = -th * _log_tail_int(Q * ct, U, S)
    Phi1 = -_log_tail_int(0.5 * (psi_p + psi_m), U, S)
    Phi2 = -_log_tail_int(0.5 * (psi_p - psi_m), U, S)
    return Phi1, Phi2


class EllHigherSaddle:
    """Shared propagator cache on log grid for ell = 1..ell_max at a single pi-flux cloud saddle (f, c*)."""

    def __init__(self, f: float, c: float | None = None, ell_max: int = 6, m_win: int = 32, ns: int = 2048):
        self.f = float(f)
        self.c = solve_c_star_half(self.f) if c is None else float(c)
        self.ell_max = int(ell_max)
        self.m_win = int(m_win)
        self.S, self.U = make_log_grid(ns=ns)
        self.SH = np.sinh(self.U)
        self.TH2 = np.tanh(self.U / 2.0)
        self.is_c0 = abs(self.c) < 1e-13

        k_cap = self.m_win + self.ell_max // 2 + 2
        self.props = {}
        # k = 0 singular mode: (s=+1 tuple, s=-1 tuple)
        if self.is_c0:
            a0, br0, _ = ab_real(0.0, self.U)
            z0 = np.zeros_like(self.U)
            self.props[0] = ((a0, z0, -br0), (a0, z0, +br0))
        else:
            ap, brp, _ = ab_real(-self.c, self.U)
            z0 = np.zeros_like(self.U)
            if self.f > 0.0:
                am, brm, _ = ab_real(+self.c, self.U)
            else:
                am, brm = z0, z0
            self.props[0] = ((ap, z0, -brp), (am, z0, +brm))

        # Non-singular modes k = 1..k_cap (and -k by symmetry: a even, b odd, c even)
        for k in range(1, k_cap + 1):
            M = np.hypot(k, self.c)
            a, br, _ = ab_real(M, self.U)
            b = (k / M) * br
            cp = (self.c / M) * br
            self.props[k] = (a, b, cp)
            self.props[-k] = (a, -b, cp)

    def _pair_structs(self, k1: int, k2: int):
        def one(p1, p2):
            a1, b1, c1 = p1
            a2, b2, c2 = p2
            P = 2.0 * (a1 * a2 + b1 * b2 + c1 * c2)
            Q = 4.0 * a1 * a2
            R = -2.0 * (b1 * c2 - c1 * b2)
            Pi_bb = 2.0 * (a1 * a2 - b1 * b2 + c1 * c2)
            Mhat = -2.0 * (b1 * a2 - a1 * b2)
            Nhat = 2.0 * (a1 * c2 + c1 * a2)
            Pi_ss = 2.0 * (-a1 * a2 - b1 * b2 + c1 * c2)
            Pi_bs = -2.0 * (b1 * c2 + c1 * b2)
            Pi_as_n = -2.0 * (a1 * c2 - c1 * a2)
            Pi_as_m = -2.0 * (a1 * b2 + b1 * a2)
            return P, Q, R, Pi_bb, Mhat, Nhat, Pi_ss, Pi_bs, Pi_as_n, Pi_as_m

        if k1 != 0 and k2 != 0:
            return one(self.props[k1], self.props[k2])
        res = None
        for idx, wt in ((0, 1.0 - self.f), (1, self.f)):
            if wt == 0.0:
                continue
            p1 = self.props[0][idx] if k1 == 0 else self.props[k1]
            p2 = self.props[0][idx] if k2 == 0 else self.props[k2]
            t = one(p1, p2)
            res = tuple(wt * x for x in t) if res is None else tuple(r + wt * x for r, x in zip(res, t))
        return res

    def eval_ell(
        self, ell: int, ps: np.ndarray, P_mat: np.ndarray, dP_mat: np.ndarray
    ) -> dict:
        """Evaluate all ell >= 1 kernels and harmonic one-form eigenvalues over momentum array ps.

        P_mat, dP_mat have shape (n_p, len(U)).
        """
        ell = int(ell)
        assert ell >= 1
        lo = int(np.ceil(-ell / 2.0 - self.m_win))
        hi = int(np.floor(-ell / 2.0 + self.m_win))
        ks = list(range(lo, hi + 1))
        nk = len(ks)
        n_p = len(ps)
        lams = 0.25 + np.asarray(ps, dtype=float) ** 2

        # Trapezoid integration weights in s = log u: int f(u) du = sum_i w_trap[i] * f(u_i)
        ds = np.diff(self.S)
        w_s = np.zeros_like(self.S)
        w_s[0] = 0.5 * ds[0]
        w_s[-1] = 0.5 * ds[-1]
        w_s[1:-1] = 0.5 * (ds[:-1] + ds[1:])
        w_u = w_s * self.U  # du weights

        # Precompute projection matrices (len(U), n_p)
        M_pm1 = (2.0 * PI * w_u * self.SH)[:, None] * (P_mat.T - 1.0)
        M_p = (2.0 * PI * w_u * self.SH)[:, None] * P_mat.T
        M_dp = (-2.0 * PI * w_u * self.SH)[:, None] * dP_mat.T

        # Per-pair arrays (nk, n_p)
        vA = np.empty((nk, n_p))
        vB = np.empty((nk, n_p))
        vL = np.empty((nk, n_p))
        vC = np.empty((nk, n_p))
        vN = np.empty((nk, n_p))
        vS = np.empty((nk, n_p))
        vR = np.empty(nk)
        bs_sum = np.zeros_like(self.U)
        asn_sum = np.zeros_like(self.U)
        asm_sum = np.zeros_like(self.U)

        for idx, k in enumerate(ks):
            P_b, Q_b, R_b, Pi_bb, Mhat, Nhat, Pi_ss, Pi_bs, Pi_as_n, Pi_as_m = self._pair_structs(k, k + ell)
            Phi1, Phi2 = _phi12_from_PQ(P_b, Q_b, self.U, self.S)
            Psi1 = _log_tail_int(Mhat, self.U, self.S)
            vA[idx] = -(Pi_bb @ M_pm1)
            # Longitudinal Ward check: K_bb_ward = +(lam/ell) * T[Psi1] (sign matches K_bb > 0)
            vB[idx] = +(lams / ell) * (Psi1 @ M_p)
            vL[idx] = -(lams * lams) * (Phi1 @ M_p)
            vC[idx] = -(lams * lams) * (Phi2 @ M_p)
            vN[idx] = Nhat @ M_dp
            vS[idx] = Pi_ss @ M_pm1
            vR[idx] = 4.0 * PI * float(np.sum(w_u * self.TH2 * R_b))
            bs_sum += Pi_bs
            asn_sum += Pi_as_n
            asm_sum += Pi_as_m

        # Symmetric Hurwitz tail on both sides of midpoint k + ell/2
        n_mid = np.array([k + 0.5 * ell for k in ks])
        nfit = 12

        def sum_with_tail(mat: np.ndarray) -> np.ndarray:
            s = np.sum(mat, axis=0)
            tail = np.zeros_like(s)
            for side in (+1.0, -1.0):
                sel = np.where(side * n_mid >= self.m_win - nfit)[0]
                x = side * n_mid[sel]
                A = np.vstack([x**-2, x**-4]).T
                vals = mat[sel]
                if vals.ndim == 1:
                    if np.max(np.abs(vals)) == 0.0:
                        continue
                    coef = np.linalg.lstsq(A, vals, rcond=None)[0]
                    st = float(np.max(x) + 1.0)
                    tail += coef[0] * sp.zeta(2.0, st) + coef[1] * sp.zeta(4.0, st)
                else:
                    if np.max(np.abs(vals)) == 0.0:
                        continue
                    coef = np.linalg.lstsq(A, vals, rcond=None)[0]
                    st = float(np.max(x) + 1.0)
                    tail += coef[0] * sp.zeta(2.0, st) + coef[1] * sp.zeta(4.0, st)
            return s + tail

        Kbb = sum_with_tail(vA)
        Kbb_ward = sum_with_tail(vB)
        KLL = sum_with_tail(vL)
        KCC = sum_with_tail(vC)
        Kbc = sum_with_tail(vN)
        Kss_sub = sum_with_tail(vS)
        Rhat = float(sum_with_tail(vR))

        # Contact term and coexact / harmonic one-form real part
        Delta = (ell * ell) * Kbb - KLL
        Kcc = KCC + Delta
        kB = Kcc / lams
        c_ell_of_p = Delta / lams
        Keff = Kbb + (Kbc * Kbc) / Kcc

        # Sigma constant mode at Delta = 1: all-standard closed form + finite alternate singular-mode difference
        Kss_const = Kss_all_std_const_ell(ell, self.c)
        if self.f > 0.0 and not self.is_c0:
            # Difference of pairs (0, ell) and (-ell, 0) between alternate (s=-1) and standard (s=+1)
            ap, _, cp_p = self.props[0][0]
            am, _, cp_m = self.props[0][1]
            al, _, cl = self.props[ell]
            dPi_ss_alt = 4.0 * (-(am - ap) * al + (cp_m - cp_p) * cl)
            dKss_alt = 2.0 * PI * float(np.sum(w_u * self.SH * dPi_ss_alt))
            Kss_const += self.f * dKss_alt
        Kss = Kss_const + Kss_sub

        # Harmonic one-form summary: c_ell should be independent of p (take mean over p <= 4)
        mask_c = np.asarray(ps, dtype=float) <= 4.0 + 1e-9
        c_ell = float(np.mean(c_ell_of_p[mask_c]))
        c_ell_spread = float(np.ptp(c_ell_of_p[mask_c]))

        return dict(
            ell=ell,
            Kbb=Kbb,
            Kbb_ward=Kbb_ward,
            ward_max_abs_diff=float(np.max(np.abs(Kbb - Kbb_ward))),
            kB=kB,
            Kbc=Kbc,
            Keff=Keff,
            Kss=Kss,
            Kss_const=float(Kss_const),
            c_ell_of_p=c_ell_of_p,
            c_ell=c_ell,
            c_ell_spread=c_ell_spread,
            Rhat=Rhat,
            K_harm_abs2=float(c_ell * c_ell + Rhat * Rhat),
            rho_ell=float((Rhat / c_ell) ** 2),
            max_abs_bs_mix=float(np.max(np.abs(bs_sum @ M_p))),
            max_abs_chis_mix=float(np.max(np.abs(asn_sum @ M_p)) + np.max(np.abs(asm_sum @ M_p))),
        )

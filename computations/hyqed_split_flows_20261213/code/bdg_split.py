"""Radial Bogoliubov-de Gennes lattice solver for Higgs-Yukawa-QED vortex lines destabilized by Phi.

Self-contained extension of computations/hyqed_defect_rg_20261025/code/solver/{bdg_radial,saddle}.py
for Stage A (L[(0)^N, (pi)^N]) and Stage B (U(N) family (0, Delta_theta) and partially split lines).

Normalizations match section 7 of the paper (eq:hyqed-L, eq:hyqed-radial, eq:hyqed-gap):
  - N_f = 2N Dirac flavors paired by Y = sigma_x (x) 1_N; leading order in 1/N_f.
  - Units y^2 = 1, rho = log(y^2 r), critical point M = (m_Phi^2 - m_c^2)/y^2 = 0 unless stated.
  - Radial ansatz: a^(1) = (1/2) d phi, Phi = (s(r)/r) e^{i phi} (relative winding c = 0, real s(r)).
  - Conformal paired root: s_0 = 0.3135855777...
  - Gap equation in conformal units:
      R_f[s](rho) + C s(rho) + 2 M r s(rho) + (2 / (y^2 r)) [ -(s'' - 2 s' + s) + 2 (lam4/y^2) s^3 ] = 0,
    where R_f = e^rho (d E_f / d s) / (2 pi) per N, and G[r] = -(R_f + C s)/2 in eq:hyqed-gap.
  - Boundary-condition mapping for a Yukawa pair (psi_1, psi_2) with normal phases (theta_1, theta_2)
    (eq:uv-W, eq:qed-onepoint: theta=pi is L[pi], theta=0 is L[0], theta=-pi/2 is Gamma=+Phi):
    At frozen a_phi = 1/2, a_tau = 0, the axial rotation exp(beta i sigma_2 (x) tau_3) commutes with
    the kappa = 0 BdG Hamiltonian for any real profile s(rho), so the gap equation depends only on
    Delta_theta = theta_2 - theta_1. Rotating to theta_1' + theta_2' = pi decouples the two Majorana
    sectors (+s, -s) with identical wall condition Gamma_pm = t Phi_pm, t = -tan((pi - Delta_theta)/4).
    Special cases:
      * L[(0)^N, (pi)^N] (Delta_theta = pi): t = 0 (Gamma_pm = 0) in both sectors.
      * L[-pi/2] (Delta_theta = 0, theta = -pi/2): t = +1 in both sectors.
      * L[+pi/2] (Delta_theta = 0, theta = +pi/2): t = -1 in both sectors.
      * Cross-paired T-family L[(-pi/2)^N, (+pi/2)^N] ('case 7'): unfolded two-chain channel
        Phi_+ = Gamma_-, Phi_- = Gamma_+.
"""
from __future__ import annotations
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.optimize import brentq
from scipy.special import erf, loggamma


# ---------------------------------------------------------------------------- continuum conformal roots
def _bose_correction(x):
    return 2.0 * np.exp(-2.0 * np.pi * x) / (-np.expm1(-2.0 * np.pi * x))


def continuum_gap_function(d, epsabs=1e-12, epsrel=1e-12):
    """Continuum conformal gap function g(d) for p=0 paired line; V'(d) = d g(d) / pi."""
    if d <= 0:
        raise ValueError("d must be positive")
    def integrand(lam):
        m = np.hypot(lam, d)
        lam_t = 1.0 / np.pi if lam == 0.0 else lam * _bose_correction(lam)
        return (lam_t + (lam + lam_t) * _bose_correction(m)) / m
    corr, _ = quad(integrand, 0.0, np.inf, epsabs=epsabs, epsrel=epsrel, limit=250)
    return float(d - corr)


def continuum_conformal_root(p=0.0):
    """Exact continuum conformal root s(p) solving g(s) + p cot(pi s) = 0 for 0 <= p < 1/2."""
    if not (0.0 <= p < 0.5):
        raise ValueError("p must be in [0, 0.5)")
    if p == 0.0:
        return float(brentq(continuum_gap_function, 0.1, 0.49, xtol=1e-14))
    return float(brentq(lambda d: continuum_gap_function(d) + p / np.tan(np.pi * d), 1e-4, 0.499, xtol=1e-14))


# ---------------------------------------------------------------------------- staggered lattice
class Lattice:
    def __init__(self, rho_min, rho_max, h, kc_fac=0.5, ws=1.5):
        self.delta = h / 2.0
        self.h = float(h)
        N = int(round((rho_max - rho_min) / self.delta)) + 1
        if N % 2 == 1:
            N += 1
        self.N = N
        self.rho = rho_min + self.delta * np.arange(N)
        self.W = np.exp(self.rho)
        self.kc = kc_fac / self.delta
        self.ws = float(ws)
        self.kc_fac = float(kc_fac)

    def weight(self, k):
        return 0.5 * (erf((k + self.kc) / self.ws) - erf((k - self.kc) / self.ws))

    def kappas(self, half):
        kmax = int(np.ceil(self.kc + 6 * self.ws))
        if kmax >= 1.0 / self.delta:
            raise ValueError("angular regulator reaches the lattice band edge")
        ks = np.arange(-kmax, kmax + 1) + (0.5 if half else 0.0)
        w = self.weight(ks)
        sel = w > 1e-15
        return ks[sel], w[sel]

    def info(self):
        return dict(
            rho_min=float(self.rho[0]),
            rho_max=float(self.rho[-1]),
            h=self.h,
            sites=self.N,
            kc=float(self.kc),
            ws=self.ws,
        )


def link_rho(lat):
    return 0.5 * (lat.rho[:-1] + lat.rho[1:])


def tail_roots(A, B, m):
    T = (A * A + B * B + m * m) / (A * B)
    disc = np.sqrt(max(T * T - 4.0, 0.0))
    return (T + disc) / 2.0, (T - disc) / 2.0


def build_channel(lat, kappa, m, bc='std', kappa_links=None):
    """Tridiagonal staggered channel K = -i sigma_2 d_rho + kappa sigma_1 + m sigma_3.

    Even sites hold Phi, odd sites hold Gamma. For kappa_wall == 0:
      - bc = ('fixed', t) sets ghost Gamma_{-1} = t Phi_0 (so t=0 is Gamma=0, t=+-1 is Gamma=+-Phi);
      - bc = ('fixed_phi0',) starts the chain at Gamma site 1 (Phi_0 = 0, i.e. t -> infinity);
      - bc = 'std' / 'alt' matches the zero-energy tail for the local wall mass m[0].
    Returns (i0, i1, d, e, dd0).
    """
    N = lat.N
    dl = lat.delta
    kl = np.full(N - 1, float(kappa)) if kappa_links is None else np.asarray(kappa_links, float)
    n = np.arange(N)
    dfull = ((-1.0) ** n) * m
    efull = ((-1.0) ** (np.arange(N - 1) + 1)) / (2.0 * dl) + kl / 2.0
    kin, kout = kl[0], kl[-1]
    if kin == 0.0 and isinstance(bc, tuple) and bc[0] == 'fixed_phi0':
        i0 = 1
        i1 = N - 1
        d = dfull[i0:i1 + 1].copy()
        e = efull[i0:i1].copy()
        return i0, i1, d, e, 0.0
    i0 = 1 if kin > 0 else 0
    i1 = N - 2 if kout > 0 else N - 1
    d = dfull[i0:i1 + 1].copy()
    e = efull[i0:i1].copy()
    A = 1.0 / (2.0 * dl) + kin / 2.0
    B = 1.0 / (2.0 * dl) - kin / 2.0
    m0 = m[i0]
    if kin > 0:
        def corr(mm):
            ls, _ = tail_roots(A, B, mm)
            return -B * mm / (A * ls - B)
    elif kin < 0:
        def corr(mm):
            ls, _ = tail_roots(A, B, mm)
            return A * mm / (B * ls - A)
    else:
        if isinstance(bc, tuple) and bc[0] == 'fixed':
            t = float(bc[1])
            def corr(mm):
                return A * t
        else:
            def corr(mm):
                if mm == 0:
                    raise ValueError("std/alt boundary condition undefined at zero mass")
                ls, la = tail_roots(A, B, mm)
                lam = ls if bc == 'std' else la
                return A * mm / (B * lam - A)
    c0 = corr(m0)
    if isinstance(bc, tuple) and kin == 0:
        dd0 = 0.0
    else:
        eps = 1e-6 * max(1e-3, abs(m0))
        dd0 = (corr(m0 + eps) - corr(m0 - eps)) / (2.0 * eps)
    d[0] += c0
    return i0, i1, d, e, dd0


# ---------------------------------------------------------------------------- resolvents
def _pivots(a, e2):
    Nw, N = a.shape
    alpha = np.empty((Nw, N), complex)
    beta = np.empty((Nw, N), complex)
    alpha[:, 0] = a[:, 0]
    for n in range(1, N):
        alpha[:, n] = a[:, n] - e2[n - 1] / alpha[:, n - 1]
    beta[:, N - 1] = a[:, N - 1]
    for n in range(N - 2, -1, -1):
        beta[:, n] = a[:, n] - e2[n] / beta[:, n + 1]
    return alpha, beta


def omega_grid(lat, i0, i1, du=0.3, pad_u=10.0):
    umin = -lat.rho[i1] - pad_u
    umax = -lat.rho[i0] + np.log(1.0 / lat.delta) + pad_u
    us = np.arange(umin, umax + du, du)
    return np.exp(us), du


def sign_density(lat, i0, i1, d, e, du=0.3, pad_u=10.0):
    """[f f^T sign(E)]_nn = (2/pi) int_0^inf dw Re[(K - i w W)^{-1}]_nn."""
    W = lat.W[i0:i1 + 1]
    om, duu = omega_grid(lat, i0, i1, du, pad_u)
    a = d[None, :] - 1j * om[:, None] * W[None, :]
    alpha, beta = _pivots(a, e * e)
    G = 1.0 / (alpha + beta - a)
    val = (2.0 / np.pi) * duu * (om[:, None] * G.real).sum(axis=0)
    val += (2.0 / np.pi) * d / (W * W * om[-1])
    return val


def spectral_asymmetry_density(lat, i0, i1, d, e, du=0.3, pad_u=10.0):
    """Site-resolved contribution to sum_n sign(E_n) (weighted by W_n * f_n^2) = W_n * sign_density_n."""
    W = lat.W[i0:i1 + 1]
    return W * sign_density(lat, i0, i1, d, e, du, pad_u)


def resolvent_column(lat, i0, i1, d, e, pos, du=0.3, pad_u=10.0):
    W = lat.W[i0:i1 + 1]
    om, duu = omega_grid(lat, i0, i1, du, pad_u)
    a = d[None, :] - 1j * om[:, None] * W[None, :]
    alpha, beta = _pivots(a, e * e)
    N = len(d)
    col = np.empty((len(om), N), complex)
    col[:, pos] = 1.0 / (alpha[:, pos] + beta[:, pos] - a[:, pos])
    for l in range(pos + 1, N):
        col[:, l] = col[:, l - 1] * (-e[l - 1] / beta[:, l])
    for l in range(pos - 1, -1, -1):
        col[:, l] = col[:, l + 1] * (-e[l] / alpha[:, l])
    return om, duu, col


# ---------------------------------------------------------------------------- line specs
class LineSpec:
    """Line specification for the kappa = 0 channel (mapped to mass +s).

    sectors: list of (weight, bc) with sum(weights) == 1 (per Yukawa pair / per N).
    For gauge calculations, pair_bcs gives list of (weight, bc_plus, bc_minus) in (+s, -s) sectors.
    """
    def __init__(self, sectors, half=False, name='', cross=False, pair_bcs=None):
        self.sectors = list(sectors)
        self.half = half
        self.name = name
        self.cross = cross
        self.pair_bcs = pair_bcs


P_LINE = LineSpec([(1.0, 'std')], name='P (conformal paired)', pair_bcs=[(1.0, 'std', 'std')])
VACUUM = LineSpec([(1.0, 'std')], half=True, name='vacuum')


def split_0pi_spec():
    """L[(0)^N, (pi)^N]: every Yukawa pair at (0, pi). Decoupled Majorana sectors with Gamma_pm = 0 (t=0)."""
    return LineSpec(
        [(1.0, ('fixed', 0.0))],
        name='L[(0)^N, (pi)^N]',
        pair_bcs=[(1.0, ('fixed', 0.0), ('fixed', 0.0))],
    )


def split_pi0_spec():
    """L[(pi)^N, (0)^N]: D-image of L[(0)^N, (pi)^N], Phi_pm = 0 (t -> inf)."""
    return LineSpec(
        [(1.0, ('fixed_phi0',))],
        name='L[(pi)^N, (0)^N]',
        pair_bcs=[(1.0, ('fixed_phi0',), ('fixed_phi0',))],
    )


def case7_spec():
    """Cross-paired T-family L[(-pi/2)^N, (+pi/2)^N] ('case 7', unfolded two-chain kappa=0)."""
    return LineSpec([(1.0, 'std')], name='case7 L[(-pi/2)^N, (+pi/2)^N]', cross=True)


def un_family_spec(dtheta_deg):
    """U(N) family (theta_j, theta_{N+j}) = (0, Delta_theta) at frozen holonomy 1/2.

    Equivalent via axial rotation to C_pi pair (theta1', pi - theta1') with theta1' = (pi - dtheta)/2,
    t = -tan(theta1'/2) = -tan((pi - dtheta)/4) in both (+s, -s) sectors -> (+t, -t) in +s convention.
    """
    dth = np.deg2rad(dtheta_deg)
    t = float(-np.tan((np.pi - dth) / 4.0))
    if abs(t) < 1e-14:
        return LineSpec(
            [(1.0, ('fixed', 0.0))],
            name=f'U(N) dtheta={dtheta_deg:g} deg',
            pair_bcs=[(1.0, ('fixed', 0.0), ('fixed', 0.0))],
        )
    return LineSpec(
        [(0.5, ('fixed', t)), (0.5, ('fixed', -t))],
        name=f'U(N) dtheta={dtheta_deg:g} deg',
        pair_bcs=[(1.0, ('fixed', t), ('fixed', t))],
    )


def partial_split_spec(frac_split):
    """Partially split current-free line at frozen holonomy 1/2:
    fraction f = k/N of pairs at (0, pi) and (1-f) split equally between (+pi/2, +pi/2) and (-pi/2, -pi/2).
    """
    f = float(frac_split)
    if not (0.0 <= f <= 1.0):
        raise ValueError("frac_split must be in [0, 1]")
    secs = []
    pbcs = []
    if f > 0.0:
        secs.append((f, ('fixed', 0.0)))
        pbcs.append((f, ('fixed', 0.0), ('fixed', 0.0)))
    if f < 1.0:
        u = 1.0 - f
        secs.append((0.5 * u, ('fixed', 1.0)))
        secs.append((0.5 * u, ('fixed', -1.0)))
        pbcs.append((0.5 * u, ('fixed', 1.0), ('fixed', 1.0)))
        pbcs.append((0.5 * u, ('fixed', -1.0), ('fixed', -1.0)))
    return LineSpec(secs, name=f'partial split k/N={f:g}', pair_bcs=pbcs)


# ---------------------------------------------------------------------------- unfolded case 7 channel
def unfolded_channel(lat, m):
    N = lat.N
    dl = lat.delta
    n = np.arange(N)
    dp = ((-1.0) ** n) * m
    dm = -((-1.0) ** n) * m
    e1 = ((-1.0) ** (np.arange(N - 1) + 1)) / (2.0 * dl)
    d = np.concatenate((dm[::-1], dp))
    e = np.concatenate((e1[::-1], [1.0 / (2.0 * dl)], e1))
    W = np.concatenate((lat.W[::-1], lat.W))
    return d, e, W


def unfolded_density(lat, m, du=0.3, pad_u=10.0):
    d, e, W = unfolded_channel(lat, m)
    N = lat.N
    umin = -lat.rho[-1] - pad_u
    umax = -lat.rho[0] + np.log(1.0 / lat.delta) + pad_u
    us = np.arange(umin, umax + du, du)
    om = np.exp(us)
    a = d[None, :] - 1j * om[:, None] * W[None, :]
    alpha, beta = _pivots(a, e * e)
    G = 1.0 / (alpha + beta - a)
    val = (2.0 / np.pi) * du * (om[:, None] * G.real).sum(axis=0) + (2.0 / np.pi) * d / (W * W * om[-1])
    sg = (-1.0) ** np.arange(N)
    plus = val[N:]
    minus = val[:N][::-1]
    return -0.5 * sg * (plus - minus)


# ---------------------------------------------------------------------------- gradients and calibration
def site_gradient(lat, m, spec, du=0.3, pad_u=10.0, kappa0_links=None):
    ks, ws = lat.kappas(spec.half)
    grad = np.zeros(lat.N)
    for k, w in zip(ks, ws):
        if k == 0 and spec.cross:
            grad += w * unfolded_density(lat, m, du, pad_u)
            continue
        secs = spec.sectors if k == 0 else [(1.0, 'std')]
        for wsec, bc in secs:
            kl = kappa0_links if (k == 0 and kappa0_links is not None) else None
            i0, i1, d, e, dd0 = build_channel(lat, k, m, bc, kl)
            dens = sign_density(lat, i0, i1, d, e, du, pad_u)
            sg = (-1.0) ** np.arange(i0, i1 + 1)
            g = -w * wsec * sg * dens
            g[0] += -w * wsec * dd0 * dens[0]
            grad[i0:i1 + 1] += g
    return grad


def conformal_density(lat, grad):
    return lat.W * grad / (2.0 * np.pi * lat.delta)


def smooth3(x):
    y = x.copy()
    y[1:-1] = 0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:]
    return y


def center_value(lat, R, window=1.0, center=None):
    c = 0.5 * (lat.rho[0] + lat.rho[-1]) if center is None else center
    sel = np.abs(lat.rho - c) < window
    return float(R[sel].mean())


def vacuum_counterterm(lat, s=1e-3):
    vals = []
    for ss in (s, 2.0 * s):
        g = site_gradient(lat, ss * np.ones(lat.N), VACUUM)
        vals.append(center_value(lat, conformal_density(lat, g)) / ss)
    return float(-(2.0 * vals[0] - vals[1]))


def conformal_lattice_data(h, p=0.0):
    """Critical counterterm C and conformal lattice root s_lat(p) at spacing h."""
    lat = Lattice(-12.0, 12.0, h)
    C = vacuum_counterterm(lat)
    spec = LineSpec([(1.0 - p, 'std')] + ([(p, 'alt')] if p > 0.0 else []))
    def f(s):
        g = site_gradient(lat, s * np.ones(lat.N), spec)
        return center_value(lat, conformal_density(lat, g)) + C * s
    s_cont = continuum_conformal_root(p)
    lo = max(0.02, s_cont - 0.08)
    hi = min(0.48, s_cont + 0.08)
    s_lat = float(brentq(f, lo, hi, xtol=1e-12))
    return C, s_lat


# ---------------------------------------------------------------------------- Galerkin-Newton saddle solver
class FieldGrid:
    """Galerkin basis on [rho_a, rho_b] with node spacing H.

    basis='phi' (recommended whenever y^2 kinetic term is active): hat functions in phi(rho) = e^{-rho} s(rho),
      i.e. b_j(rho) = hat_j(rho) * exp(rho - rho_j). This represents the exact UV kinetic zero mode
      s(rho) = c_1 (rho - rho_a) e^rho with zero discretization error, eliminating the O(e^{-2 rho_a} H^2)
      kink error of linear s-hats at the UV core.
    basis='s': original piecewise-linear hat functions in s(rho) (as in saddle.py), kept for regression checks.
    free_ir=True: adds a plateau basis function that ramps on [rho_b - H, rho_b] and equals 1 for rho >= rho_b,
      letting the IR asymptote float freely without pinning.
    """
    def __init__(self, lat, rho_a, rho_b, H, free_ir=False, basis='phi'):
        self.nodes = np.arange(rho_a, rho_b + 1e-9, H)
        self.H = float(H)
        self.free_ir = bool(free_ir)
        self.basis = str(basis)
        x = lat.rho
        nod = self.nodes
        B_int = np.maximum(0.0, 1.0 - np.abs((x[:, None] - nod[None, 1:-1]) / H))
        B_int[(x < nod[0]) | (x > nod[-1])] = 0.0
        if basis == 'phi':
            B_int = B_int * np.exp(x[:, None] - nod[None, 1:-1])
        elif basis != 's':
            raise ValueError(f"unknown basis {basis!r}")
        if not free_ir:
            B = B_int
        else:
            b_ir = np.zeros_like(x)
            ramp = (x >= nod[-2]) & (x <= nod[-1])
            b_ir[ramp] = (x[ramp] - nod[-2]) / H
            if basis == 'phi':
                b_ir[ramp] *= np.exp(x[ramp] - nod[-1])
            b_ir[x > nod[-1]] = 1.0
            B = np.column_stack([B_int, b_ir])
        self.B = B
        self.n = B.shape[1]
        self.norm = 2.0 * np.pi * lat.delta * (np.exp(-x)[:, None] * B).sum(axis=0)

    def pinned_ir_background(self, lat, s_ir):
        """Clean IR-pinning background: strictly 0 for rho <= rho_b - H, smooth basis ramp to s_ir on
        [rho_b - H, rho_b], and constant s_ir for rho >= rho_b. Injects zero core artifact at rho_a."""
        x = lat.rho
        nod = self.nodes
        bg = np.zeros(lat.N)
        ramp = (x >= nod[-2]) & (x <= nod[-1])
        bg[ramp] = s_ir * (x[ramp] - nod[-2]) / self.H
        if self.basis == 'phi':
            bg[ramp] *= np.exp(x[ramp] - nod[-1])
        bg[x > nod[-1]] = s_ir
        return bg

    def profile(self, c, background):
        return background + self.B @ c


def _fd_col_worker(args):
    prob, c, j, eps = args
    cp = c.copy(); cp[j] += eps
    cm = c.copy(); cm[j] -= eps
    gp = prob.galerkin(cp)[0]
    gm = prob.galerkin(cm)[0]
    return j, (gp - gm) / (2.0 * eps)


class Problem:
    def __init__(self, lat, spec, C, M=0.0, y2=1.0, lam4=0.0, field=None, background=None,
                 du=0.3, pad_u=10.0):
        self.lat = lat
        self.spec = spec
        self.C = float(C)
        self.M = float(M)
        self.y2 = y2
        self.lam4 = float(lam4)
        self.field = field
        self.bg = np.zeros(lat.N) if background is None else np.asarray(background, float)
        self.du = du
        self.pad_u = pad_u
        self.calls = 0

    def tree_site_gradient(self, m):
        lat = self.lat
        dl = lat.delta
        x = lat.rho
        g = 2.0 * np.pi * dl * 2.0 * self.M * m
        g += 2.0 * np.pi * dl * self.C * np.exp(-x) * m
        if self.y2 is not None:
            xm = 0.5 * (x[1:] + x[:-1])
            wgt = np.exp(-2.0 * xm) / self.y2
            D = (m[1:] - m[:-1]) / dl - 0.5 * (m[1:] + m[:-1])
            t = 2.0 * np.pi * dl * 2.0 * wgt * D
            g[1:] += t * (1.0 / dl - 0.5)
            g[:-1] += t * (-1.0 / dl - 0.5)
            if self.lam4:
                g += 2.0 * np.pi * dl * (self.lam4 / self.y2 ** 2) * np.exp(-2.0 * x) * 4.0 * m ** 3
        return g

    def site_total_gradient(self, m):
        self.calls += 1
        gf = site_gradient(self.lat, m, self.spec, du=self.du, pad_u=self.pad_u)
        return gf, gf + self.tree_site_gradient(m)

    def galerkin(self, c):
        m = self.field.profile(c, self.bg)
        gf, gt = self.site_total_gradient(m)
        return self.field.B.T @ gt, m, gf, gt

    def local_residual(self, m, gt):
        return smooth3(conformal_density(self.lat, gt))

    def jacobian_fd(self, c, eps=1e-5, verbose=False, n_workers=1):
        n = len(c)
        J = np.zeros((n, n))
        t0 = time.time()
        if n_workers > 1:
            tasks = [(self, c, j, eps) for j in range(n)]
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                for j, col in ex.map(_fd_col_worker, tasks):
                    J[:, j] = col
            self.calls += 2 * n
        else:
            for j in range(n):
                cp = c.copy(); cp[j] += eps
                cm = c.copy(); cm[j] -= eps
                J[:, j] = (self.galerkin(cp)[0] - self.galerkin(cm)[0]) / (2.0 * eps)
                if verbose and j % 15 == 0:
                    print(f"   jac col {j}/{n}  {time.time() - t0:.1f}s", flush=True)
        return J

    def metric_matrix(self):
        return 2.0 * np.pi * self.lat.delta * (self.field.B.T * np.exp(-self.lat.rho)) @ self.field.B

    def tree_kinetic_matrix(self):
        """Exact quadratic tree-level kinetic Hessian B^T H_kin B (positive semidefinite)."""
        lat = self.lat
        dl = lat.delta
        x = lat.rho
        xm = 0.5 * (x[1:] + x[:-1])
        wgt = np.exp(-2.0 * xm) / self.y2 if self.y2 is not None else np.zeros_like(xm)
        # D(B) = (B[1:] - B[:-1])/dl - 0.5*(B[1:] + B[:-1])
        DB = (self.field.B[1:] - self.field.B[:-1]) / dl - 0.5 * (self.field.B[1:] + self.field.B[:-1])
        return 4.0 * np.pi * dl * (DB.T * wgt) @ DB

    def gradient_flow_warmup(self, c0, steps=40, dt=0.8, nonnegative=True, verbose=False):
        """Preconditioned gradient flow c <- c - dt * (H_kin + 0.5*M)^{-1} g.
        Strictly decreases energy along the unstable s=0 hilltop without computing any Jacobians,
        landing cleanly in the basin of the nodeless ground-state saddle.
        """
        c = np.asarray(c0, float).copy()
        P = self.tree_kinetic_matrix() + 0.5 * self.metric_matrix()
        for it in range(steps):
            g, m, _, _ = self.galerkin(c)
            rn = float(np.abs(g / self.field.norm).max())
            if verbose and (it % 5 == 0 or it == steps - 1):
                print(f"  gflow it {it:2d}: max|r|={rn:.3e} max(s)={m.max():.5f} min(s)={m.min():.5f}", flush=True)
            step = np.linalg.solve(P, -g)
            # Cap step so quartic/fermion nonlinearity never overshoots
            sc = min(1.0, 0.08 / max(float(np.abs(step).max()), 1e-12))
            c = c + dt * sc * step
            if nonnegative:
                c = np.maximum(c, 0.0)
            if rn < 5e-3 and it >= 8:
                break
        return c

    def hessian_spectrum(self, c, eps=1e-5, n_workers=1):
        J = self.jacobian_fd(c, eps=eps, n_workers=n_workers)
        asym = float(np.abs(J - J.T).max() / max(np.abs(J).max(), 1e-30))
        Js = 0.5 * (J + J.T)
        Mm = self.metric_matrix()
        mu, V = eigh(Js, Mm)
        return mu, V, Js, asym

    def newton(self, c0, J=None, tol=1e-10, maxit=50, verbose=True, refresh_every=12, n_workers=1,
               nonnegative=False, descent=False):
        c = np.asarray(c0, float).copy()
        if J is None:
            J = self.jacobian_fd(c, verbose=verbose, n_workers=n_workers)
        Mm = self.metric_matrix() if descent else None
        hist = []
        g, m, gf, gt = self.galerkin(c)
        r = g / self.field.norm
        for it in range(maxit):
            rn = float(np.abs(r).max())
            hist.append(rn)
            if verbose:
                print(f"  newton it {it}: max|r| = {rn:.3e}  max|s| = {np.abs(m).max():.5f}", flush=True)
            if rn < tol:
                break
            if descent:
                Js = 0.5 * (J + J.T)
                mu_min = float(eigh(Js, Mm, eigvals_only=True)[0])
                J_use = Js + max(0.0, 0.05 - mu_min) * Mm
                step = np.linalg.solve(J_use, -g)
            else:
                mu_min = 1.0
                try:
                    step = np.linalg.solve(J, -g)
                except np.linalg.LinAlgError:
                    J = self.jacobian_fd(c, verbose=False, n_workers=n_workers)
                    step = np.linalg.solve(J, -g)
            # When rolling off an unstable hilltop (mu_min < 0), |r| initially increases before
            # falling into the valley, so take a capped descent step directly instead of residual backtracking.
            max_step = float(np.abs(step).max())
            if descent and mu_min < 0.01:
                lam = min(1.0, 0.08 / max(max_step, 1e-12))
                ct = c + lam * step
                if nonnegative:
                    ct = np.maximum(ct, 0.0)
                gt_, mt, gft, gtt = self.galerkin(ct)
                rt = gt_ / self.field.norm
                rtn = float(np.abs(rt).max())
            else:
                lam = min(1.0, 0.15 / max(max_step, 1e-12)) if (descent and max_step > 0.15) else 1.0
                best = None
                for _ in range(10):
                    ct = c + lam * step
                    if nonnegative:
                        ct = np.maximum(ct, 0.0)
                    gt_, mt, gft, gtt = self.galerkin(ct)
                    rt = gt_ / self.field.norm
                    rtn = float(np.abs(rt).max())
                    if best is None or rtn < best[0]:
                        best = (rtn, ct, gt_, mt, gft, gtt, rt)
                    if rtn < rn or lam < 0.01:
                        break
                    lam *= 0.5
                rtn, ct, gt_, mt, gft, gtt, rt = best
            dc = ct - c
            dg = gt_ - g
            denom = float(dc @ dc)
            if denom > 1e-30:
                J = J + np.outer(dg - J @ dc, dc) / denom
            c, g, m, gf, gt, r = ct, gt_, mt, gft, gtt, rt
            if refresh_every and (it + 1) % refresh_every == 0 and rtn >= tol:
                J = self.jacobian_fd(c, verbose=False, n_workers=n_workers)
        return dict(c=c, m=m, gf=gf, gt=gt, r=r, hist=hist, J=J, calls=self.calls)


# ---------------------------------------------------------------------------- gauge & flavor diagnostics
def gauge_rows_pair(lat, m, k0_bcs, half, pos_link, pos_site, du=0.3, pad_u=10.0):
    """Static gauge susceptibility rows for one pair spec k0_bcs = (bc_plus, bc_minus)."""
    ks, ws = lat.kappas(half)
    AA = np.zeros(lat.N); AE = np.zeros(lat.N); EE = np.zeros(lat.N); EA = np.zeros(lat.N)
    for k, w in zip(ks, ws):
        bc1, bc2 = k0_bcs if k == 0 else ('std', 'std')
        i0, i1, d1, e1, _ = build_channel(lat, k, m, bc1)
        j0, j1, d2, e2, _ = build_channel(lat, k, -m, bc2)
        if (i0, i1) != (j0, j1):
            raise ValueError("sector chains differ in length")
        p = pos_link - i0
        q = pos_site - i0
        Nn = i1 - i0 + 1
        if p < 0 or p > Nn - 2 or q < 0 or q > Nn - 1:
            continue
        W = lat.W[i0:i1 + 1]
        om, duu = omega_grid(lat, i0, i1, du, pad_u)
        cols = {}
        for tag, d, e in (('1', d1, e1), ('2', d2, e2)):
            a = d[None, :] - 1j * om[:, None] * W[None, :]
            alpha, beta = _pivots(a, e * e)
            for qq in {p, p + 1, q}:
                col = np.empty((len(om), Nn), complex)
                col[:, qq] = 1.0 / (alpha[:, qq] + beta[:, qq] - a[:, qq])
                for l in range(qq + 1, Nn):
                    col[:, l] = col[:, l - 1] * (-e[l - 1] / beta[:, l])
                for l in range(qq - 1, -1, -1):
                    col[:, l] = col[:, l + 1] * (-e[l] / alpha[:, l])
                cols[(tag, qq)] = col
        A1p, A1q, A2p, A2q = cols[('1', p)], cols[('1', p + 1)], cols[('2', p)], cols[('2', p + 1)]
        S1, S2 = cols[('1', q)], cols[('2', q)]
        integ = lambda t: (2.0 / np.pi) * duu * (om[:, None] * t.real).sum(axis=0)
        tAA = 0.25 * (A1q[:, :-1] * A2p[:, 1:] + A1p[:, :-1] * A2q[:, 1:]
                      + A1q[:, 1:] * A2p[:, :-1] + A1p[:, 1:] * A2q[:, :-1])
        tAE = 0.5 * (A1p * A2q + A1q * A2p)
        tEE = S1 * S2
        tEA = 0.5 * (S1[:, :-1] * S2[:, 1:] + S1[:, 1:] * S2[:, :-1])
        AA[i0:i1] += w * integ(tAA)
        AE[i0:i1 + 1] += w * integ(tAE)
        EE[i0:i1 + 1] += w * integ(tEE)
        EA[i0:i1] += w * integ(tEA)
    return AA, AE, EE, EA


def vacuum_gauge_c_uv(h):
    """Vacuum regulator subtraction constant c_UV (R units) at spacing h."""
    lv = Lattice(-20.0, 20.0, h)
    pl = lv.N // 2
    AAv = gauge_rows_pair(lv, np.zeros(lv.N), ('std', 'std'), True, pl, pl)[0]
    xl = link_rho(lv)
    c1 = float((0.25 * np.exp(2.0 * loggamma(1.25) - 2.0 * loggamma(0.75))).real)
    resp = float(np.exp(xl[pl]) * (AAv[:len(xl)] @ np.exp(0.5 * (xl - xl[pl]))) / (2.0 * np.pi * lv.delta))
    return float(resp - c1)


def _gauge_channel_contrib(args):
    lat, m, k, w, pair_bcs, BL, BS = args
    nf = BL.shape[1]
    HAA = np.zeros((nf, nf))
    HAE = np.zeros((nf, nf))
    HEE = np.zeros((nf, nf))
    bcs_list = pair_bcs if k == 0 else [(1.0, 'std', 'std')]
    for wp, bc1, bc2 in bcs_list:
        out = []
        for mm, bc in ((m, bc1), (-m, bc2)):
            i0, i1, d, e, _ = build_channel(lat, k, mm, bc)
            Wd = lat.W[i0:i1 + 1]
            sw = np.sqrt(Wd)
            E, g = eigh_tridiagonal(d / Wd, e / (sw[:-1] * sw[1:]), lapack_driver='stev')
            out.append((i0, i1, E, g / sw[:, None]))
        (i0, i1, E1, F), (j0, j1, E2, G) = out
        if (i0, i1) != (j0, j1):
            raise ValueError("sector chains differ in gauge Hessian")
        pos1, neg1 = E1 > 0, E1 < 0
        pos2, neg2 = E2 > 0, E2 < 0
        bl = BL[i0:i1]
        bs = BS[i0:i1 + 1]
        for s1, s2 in ((pos1, neg2), (neg1, pos2)):
            n1 = int(np.sum(s1))
            n2 = int(np.sum(s2))
            if n1 == 0 or n2 == 0:
                continue
            F1 = F[:, s1]
            G2 = G[:, s2]
            VA = np.zeros((nf, n1 * n2))
            VE = np.zeros((nf, n1 * n2))
            for j in range(nf):
                sl = np.nonzero(bl[:, j])[0]
                ss = np.nonzero(bs[:, j])[0]
                if len(sl) > 0:
                    bj = bl[sl, j]
                    VA[j] = (-0.5 * ((F1[sl, :] * bj[:, None]).T @ G2[sl + 1, :]
                                     + (F1[sl + 1, :] * bj[:, None]).T @ G2[sl, :])).ravel()
                if len(ss) > 0:
                    VE[j] = (-((F1[ss, :] * bs[ss, j][:, None]).T @ G2[ss, :])).ravel()
            den = (np.abs(E1[s1])[:, None] + np.abs(E2[s2])[None, :]).ravel()
            wt = 1.0 / den
            HAA += -2.0 * w * wp * (VA * wt) @ VA.T
            HAE += -2.0 * w * wp * (VA * wt) @ VE.T
            HEE += -2.0 * w * wp * (VE * wt) @ VE.T
    return HAA, HAE, HEE


def full_gauge_hessian(lat, m, spec, ga, gb, HG, lams, c_UV=None, n_workers=1, y2=1.0, include_higgs=True):
    """Full static gauge-fluctuation Hessian (a_phi, r a_tau) on a decoupled-sector saddle.

    In per-Yukawa-pair units (E / N, eq:hyqed-L):
      E_Max / N   = (2 pi / lam) int e^{-2 rho} [ (a_phi')^2 + ((r a_tau)' - r a_tau)^2 ] d rho
                    -> second variation has prefactor 4 pi / lam.
      E_Higgs / N = (2 pi / y^2) int e^{-2 rho} [ 4 s^2 (delta a_phi)^2 + 4 s^2 (r delta a_tau)^2 ] d rho
                    -> second variation has prefactor 16 pi / y^2 (positive in both H_AA and K_tau).
    Reports eigenvalues both with (when include_higgs=True) and without the tree-level Higgs terms.
    """
    if spec.pair_bcs is None:
        raise ValueError("spec.pair_bcs required for full_gauge_hessian")
    x = lat.rho
    xl = link_rho(lat)
    dl = lat.delta
    gn = np.arange(ga, gb + 1e-9, HG)
    def hats(xx):
        Bm = np.maximum(0.0, 1.0 - np.abs((xx[:, None] - gn[None, 1:-1]) / HG))
        Bm[(xx < gn[0]) | (xx > gn[-1])] = 0.0
        return Bm
    BL = hats(xl)
    BS = hats(x)
    nf = BL.shape[1]
    if c_UV is None:
        c_UV = vacuum_gauge_c_uv(lat.h)
    ks, ws = lat.kappas(False)
    tasks = [(lat, m, float(k), float(w), spec.pair_bcs, BL, BS) for k, w in zip(ks, ws)]
    HAA = np.zeros((nf, nf)); HAE = np.zeros((nf, nf)); HEE = np.zeros((nf, nf))
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for dAA, dAE, dEE in ex.map(_gauge_channel_contrib, tasks):
                HAA += dAA; HAE += dAE; HEE += dEE
    else:
        for task in tasks:
            dAA, dAE, dEE = _gauge_channel_contrib(task)
            HAA += dAA; HAE += dAE; HEE += dEE

    MA = 2.0 * np.pi * dl * (BL.T * np.exp(-xl)) @ BL
    MS = 2.0 * np.pi * dl * (BS.T * np.exp(-x)) @ BS
    HAA_phys = HAA - c_UV * MA
    dBL = np.diff(BL, axis=0) / dl
    xm = 0.5 * (xl[1:] + xl[:-1])
    MaxA = 4.0 * np.pi * dl * (dBL.T * np.exp(-2.0 * xm)) @ dBL
    dBS = np.diff(BS, axis=0) / dl - 0.5 * (BS[1:] + BS[:-1])
    xs = 0.5 * (x[1:] + x[:-1])
    MaxT = 4.0 * np.pi * dl * (dBS.T * np.exp(-2.0 * xs)) @ dBS
    Ktau = -HEE

    # Tree-level Higgs Meissner and electric screening terms from (N/y^2) |D_mu Phi|^2
    ml = 0.5 * (m[1:] + m[:-1])
    HiggsA = (16.0 * np.pi * dl / y2) * (BL.T * (np.exp(-2.0 * xl) * ml * ml)) @ BL if (include_higgs and y2 is not None) else np.zeros_like(HAA_phys)
    HiggsT = (16.0 * np.pi * dl / y2) * (BS.T * (np.exp(-2.0 * x) * m * m)) @ BS if (include_higgs and y2 is not None) else np.zeros_like(Ktau)

    res = {
        "c_UV": float(c_UV),
        "gauge_grid": [float(ga), float(gb), float(HG)],
        "n_gauge_unknowns": int(nf),
        "include_higgs": bool(include_higgs),
        "y2": None if y2 is None else float(y2),
        "mixing_norm_rel": float(np.abs(HAE).max() / max(np.abs(HAA_phys).max(), 1e-30)),
        "lowest_holonomy_only_lambda_inf": [float(v) for v in eigh(0.5 * (HAA_phys + HAA_phys.T) + HiggsA, MA, eigvals_only=True)[:4]],
        "lowest_holonomy_only_lambda_inf_no_higgs": [float(v) for v in eigh(0.5 * (HAA_phys + HAA_phys.T), MA, eigvals_only=True)[:4]],
        "lowest_electric_lambda_inf": [float(v) for v in eigh(0.5 * (Ktau + Ktau.T) + HiggsT, MS, eigvals_only=True)[:4]],
        "lowest_electric_lambda_inf_no_higgs": [float(v) for v in eigh(0.5 * (Ktau + Ktau.T), MS, eigvals_only=True)[:4]],
        "lambda_scan": {},
    }
    for lam in list(lams) + [np.inf]:
        HA_no = HAA_phys + (0.0 if np.isinf(lam) else MaxA / lam)
        HT_no = Ktau + (0.0 if np.isinf(lam) else MaxT / lam)
        Heff_no = 0.5 * ((HA_no + HAE @ np.linalg.solve(HT_no, HAE.T)) + (HA_no + HAE @ np.linalg.solve(HT_no, HAE.T)).T)
        mu_no, V_no = eigh(Heff_no, MA)
        muT_no, _ = eigh(0.5 * (HT_no + HT_no.T), MS)

        HA = HA_no + HiggsA
        HT = HT_no + HiggsT
        Heff = HA + HAE @ np.linalg.solve(HT, HAE.T)
        Heff = 0.5 * (Heff + Heff.T)
        mu, V = eigh(Heff, MA)
        muT, VT = eigh(0.5 * (HT + HT.T), MS)
        res["lambda_scan"][str(lam)] = {
            "lowest_effective_holonomy": [float(v) for v in mu[:4]],
            "lowest_mode_peak_rho": float(gn[1:-1][np.argmax(np.abs(V[:, 0]))]),
            "lowest_electric": [float(v) for v in muT[:3]],
            "lowest_electric_peak_rho": float(gn[1:-1][np.argmax(np.abs(VT[:, 0]))]),
            "lowest_effective_holonomy_no_higgs": [float(v) for v in mu_no[:4]],
            "lowest_mode_peak_rho_no_higgs": float(gn[1:-1][np.argmax(np.abs(V_no[:, 0]))]),
            "lowest_electric_no_higgs": [float(v) for v in muT_no[:3]],
        }
    return res


def flavor_charge_density(lat, m, spec, du=0.3, pad_u=10.0):
    """Site-resolved U(1)_j flavor charge density Q_j(rho) = -(1/2) sum_n sign(E_n) |f_n(rho)|^2
    summed over the two Majorana sectors (+m, -m) of a decoupled pair spec.

    In the Nambu basis Psi = (psi_1, C bar{psi}_2^T)^T, q_j = +1 on both components, so the
    total U(1)_j charge is Q_j = -(1/2) eta(H_BdG) = -(1/2) sum_{sec=+,-} sum_n sign(E_n).
    For kappa != 0 with std BCs, sector +m and -m have opposite spectra (sigma_3 maps +m to -m
    with opposite kappa, and kappa <-> -kappa cancels), so the entire asymmetry comes from kappa = 0.
    Returns dict with per-site density (summed over + and - sectors at kappa=0), cumulative integral,
    and k != 0 cancellation check.
    """
    if spec.pair_bcs is None:
        raise ValueError("spec.pair_bcs required")
    q_sites = np.zeros(lat.N)
    w0 = float(lat.weight(0.0))
    for wp, bc1, bc2 in spec.pair_bcs:
        i0, i1, d1, e1, _ = build_channel(lat, 0.0, m, bc1)
        j0, j1, d2, e2, _ = build_channel(lat, 0.0, -m, bc2)
        s1 = spectral_asymmetry_density(lat, i0, i1, d1, e1, du, pad_u)
        s2 = spectral_asymmetry_density(lat, j0, j1, d2, e2, du, pad_u)
        # Note: each site sum_n W_n f_n^2 = 1 for normalized eigenstates, so sum_n s1_n = sum_k sign(E_k).
        q_sites[i0:i1 + 1] += -0.5 * w0 * wp * s1
        q_sites[j0:j1 + 1] += -0.5 * w0 * wp * s2
    # Pair even+odd sites to remove staggering: Q_cell per cell of width h = 2 delta
    q_cell = q_sites[0::2] + q_sites[1::2]
    rho_cell = 0.5 * (lat.rho[0::2] + lat.rho[1::2])
    return dict(
        rho_cell=rho_cell,
        q_cell=q_cell,
        q_per_drho=q_cell / lat.h,
        q_cum=np.cumsum(q_cell),
        q_total=float(q_sites.sum()),
    )


# ---------------------------------------------------------------------------- singular-mode boundary flow
def reflection_matrix_exact(theta1, theta2, I_vals):
    """Exact zero-energy 4x4 singular-mode reflection blocks W(rho), V(rho) for a Yukawa pair
    with initial normal phases (theta1, theta2) at a_phi = 1/2, a_tau = 0, and integrated profile
    I(rho) = int_{rho_0}^rho s(rho') d rho'.

    Basis: (chi_{1,+}, chi_{2,+}, chi_{1,+}^*, chi_{2,+}^*) = [[W, V], [V^*, W^*]] (chi_{1,-}, ...).
    """
    I = np.asarray(I_vals, float)
    dth = theta2 - theta1
    sh = np.sinh(I)
    ch = np.cosh(I)
    fac = 1.0 - np.exp(-1j * dth)
    denom = 1.0 + fac * sh * sh
    W11 = np.exp(1j * theta1) / denom
    W22 = np.exp(1j * theta2) / np.conj(denom)
    V12 = -fac * sh * ch / denom
    V21 = -np.conj(fac) * sh * ch / np.conj(denom)
    return dict(W11=W11, W22=W22, V12=V12, V21=V21, norm_W=np.abs(W11), norm_V=np.abs(V12))


def integrate_nambu_ode_pair(theta1, theta2, rho_grid, s_grid, E=0.0):
    """Independent check: integrate the 4-component radial Nambu ODE at a_phi=1/2 directly
    for a Yukawa pair with initial normal condition (theta1, theta2) at rho_grid[0],
    with the conventions of an earlier computation of the ultraviolet core flows (not included).

    In log-radius rho = log r, with u_1 = (P_1, G_1)^T, u_2 = (P_2, G_2)^T:
      -i sigma_2 d_rho u_1 - i s(rho) sigma_3 u_2 = E e^rho u_1
      -i sigma_2 d_rho u_2 + i s(rho) sigma_3 u_1 = E e^rho u_2
    i.e.
      d_rho u_1 = (i sigma_2) [ E e^rho u_1 + i s(rho) sigma_3 u_2 ]
      d_rho u_2 = (i sigma_2) [ E e^rho u_2 - i s(rho) sigma_3 u_1 ].
    Returns arrays W11(rho), W22(rho), V12(rho), V21(rho) on rho_grid.
    """
    rho_grid = np.asarray(rho_grid, float)
    s_grid = np.asarray(s_grid, float)

    def s_of(rho):
        return float(np.interp(rho, rho_grid, s_grid))

    is2 = np.array([[0.0, 1.0], [-1.0, 0.0]], complex)
    s3 = np.array([[1.0, 0.0], [0.0, -1.0]], complex)
    is2_s3 = is2 @ s3  # = -sigma_1? Check: [[0,1],[-1,0]]@[[1,0],[0,-1]] = [[0,-1],[-1,0]] = -sigma_1!

    def rhs(rho, y):
        Y = y.view(complex).reshape(4, 2)
        u1 = Y[:2]
        u2 = Y[2:]
        s = s_of(rho)
        er = E * np.exp(rho)
        du1 = er * (is2 @ u1) + 1j * s * (is2_s3 @ u2)
        du2 = er * (is2 @ u2) - 1j * s * (is2_s3 @ u1)
        return np.vstack([du1, du2]).ravel().view(float)

    # Initial 2-column basis satisfying the normal BC at rho_grid[0]:
    #   u1: G1 + i P1 = -e^{i theta1} (G1 - i P1)  =>  P1 = -cos(theta1/2), G1 = sin(theta1/2)
    #   u2: G2 + i P2 = +e^{-i theta2} (G2 - i P2) =>  P2 = -sin(theta2/2), G2 = cos(theta2/2)
    Y0 = np.zeros((4, 2), complex)
    Y0[0, 0] = -np.cos(theta1 / 2.0)
    Y0[1, 0] = np.sin(theta1 / 2.0)
    Y0[2, 1] = -np.sin(theta2 / 2.0)
    Y0[3, 1] = np.cos(theta2 / 2.0)

    sol = solve_ivp(
        rhs,
        [rho_grid[0], rho_grid[-1]],
        Y0.ravel().view(float).copy(),
        t_eval=rho_grid,
        method='DOP853',
        rtol=1e-11,
        atol=1e-13,
    )
    W11 = np.empty(len(rho_grid), complex)
    W22 = np.empty(len(rho_grid), complex)
    V12 = np.empty(len(rho_grid), complex)
    V21 = np.empty(len(rho_grid), complex)
    for k in range(len(rho_grid)):
        Y = np.ascontiguousarray(sol.y[:, k]).view(complex).reshape(4, 2)
        P1, G1, P2, G2 = Y[0], Y[1], Y[2], Y[3]
        # chi_{1,+} = i(G1 + i P1), chi_{1,-} = -i(G1 - i P1)
        # chi_{2,+}^* = -i(G2 + i P2), chi_{2,-}^* = -i(G2 - i P2)
        Xout = np.vstack([1j * (G1 + 1j * P1), -1j * (G2 + 1j * P2)])
        Xin = np.vstack([-1j * (G1 - 1j * P1), -1j * (G2 - 1j * P2)])
        M = Xout @ np.linalg.inv(Xin)
        W11[k] = M[0, 0]
        V12[k] = M[0, 1]
        V21[k] = np.conj(M[1, 0])
        W22[k] = np.conj(M[1, 1])
    return dict(W11=W11, W22=W22, V12=V12, V21=V21, norm_W=np.abs(W11), norm_V=np.abs(V12))


def lattice_zero_energy_flow(lat, m, bc_plus, bc_minus):
    """Zero-energy lattice recurrence in the two decoupled Majorana sectors (+m, -m) at kappa = 0.
    Returns link rho and (Phi_+/Gamma_+, Phi_-/Gamma_-) -> W11, V12 reconstructed from the lattice!
    """
    out = []
    for mm, bc in ((m, bc_plus), (-m, bc_minus)):
        i0, i1, d, e, _ = build_channel(lat, 0.0, mm, bc)
        f = np.zeros(i1 - i0 + 1)
        f[0] = 1.0
        f[1] = -d[0] * f[0] / e[0]
        for n in range(1, len(f) - 1):
            f[n + 1] = -(e[n - 1] * f[n - 1] + d[n] * f[n]) / e[n]
            sc = abs(f[n + 1]) + abs(f[n])
            if sc > 1e100:
                f[:n + 2] /= sc
        idx = np.arange(i0, i0 + len(f))
        rho_l = 0.5 * (lat.rho[idx[:-1]] + lat.rho[idx[1:]])
        even = (idx[:-1] % 2 == 0)
        Phi = np.where(even, f[:-1], f[1:])
        Gam = np.where(even, f[1:], f[:-1])
        out.append((rho_l, Phi, Gam))
    rho_l, Pp, Gp = out[0]
    _, Pm, Gm = out[1]
    # Sector + has P_+/G_+ = r_+, Sector - has P_-/G_- = r_-.
    # For real r_+ = P_+/G_+, r_- = P_-/G_-:
    # From c_1 + i c_2 ... reconstruct reflection ratio for decoupled C_pi pair:
    # For L[(0)^N, (pi)^N] (t=0): initially G_+ = G_- = 0 -> r_+ = r_- = inf.
    # As s > 0, in + sector: (Phi_+/Gamma_+) -> +1 (paired P: Phi_+ = +Gamma_+);
    # in - sector: (Phi_-/Gamma_-) -> -1 (paired P: Phi_- = -Gamma_-).
    th_p = np.mod(np.pi + 2.0 * np.arctan2(Pp, Gp), 2.0 * np.pi)
    th_m = np.mod(np.pi + 2.0 * np.arctan2(Pm, Gm), 2.0 * np.pi)
    # Normal reflection amplitude |W| from sector ratios:
    # For G_pm = 0 at core, P_+/G_+ = coth(I), P_-/G_- = -coth(I), so |W| = sech(2I) = (r_+^2 - 1)/(r_+^2 + 1) = -cos(th_p)!
    # More generally, with r_+ = tan((th_p - pi)/2), r_- = tan((th_m - pi)/2),
    # for a pair with decoupled sectors (theta_1 + theta_2 = pi):
    # W11 = (1 + i r_+)(1 - i r_-) ... let's compute directly via (P_pm, G_pm) -> (f_1, f_2)!
    # Basis vectors: col 0 has (xi_+, xi_-) = (u_+, 0), col 1 has (0, u_-):
    # f_1 = (xi_+ + xi_-)/sqrt(2), f_2 = i(xi_+ - xi_-)/sqrt(2).
    Xout = np.empty((len(rho_l), 2, 2), complex)
    Xin = np.empty((len(rho_l), 2, 2), complex)
    # normalize (Pp, Gp) and (Pm, Gm) pointwise
    np_ = np.hypot(Pp, Gp); Pp, Gp = Pp / np_, Gp / np_
    nm_ = np.hypot(Pm, Gm); Pm, Gm = Pm / nm_, Gm / nm_
    # col 0: f1 = u_+, f2 = i u_+; col 1: f1 = u_-, f2 = -i u_-
    for col, (P, G, sgn) in enumerate(((Pp, Gp, 1.0), (Pm, Gm, -1.0))):
        P1, G1 = P, G
        P2, G2 = 1j * sgn * P, 1j * sgn * G
        Xout[:, 0, col] = 1j * (G1 + 1j * P1)
        Xout[:, 1, col] = -1j * (G2 + 1j * P2)
        Xin[:, 0, col] = -1j * (G1 - 1j * P1)
        Xin[:, 1, col] = -1j * (G2 - 1j * P2)
    M = np.einsum('nij,njk->nik', Xout, np.linalg.inv(Xin))
    return dict(rho=rho_l, theta_plus=th_p, theta_minus=th_m,
                W11=M[:, 0, 0], V12=M[:, 0, 1], norm_W=np.abs(M[:, 0, 0]), norm_V=np.abs(M[:, 0, 1]))

"""Radial Bogoliubov saddle lattice for half-flux lines of large-N HYQED (leading order in 1/N_f).

Geometry and fields
- Weyl frame rho = log r.  Static, rotation-invariant line along tau.  a_theta = 1/2 and a_tau = 0 frozen.
- In the singular gauge the winding-one cloud Delta = (Sigma(r)/r) e^{i theta} becomes real and the fermions
  become antiperiodic, so every Takagi flavor psi' = (chi_1 + i chi_2)/sqrt 2 splits into two Majorana fields
  with masses +Sigma and -Sigma (conformal units), angular channels kappa in Z (kappa in Z + 1/2 without the line).
- Channel operator (real symmetric):  K = -i s2 d_rho + kappa s1 + m s3,  eigenproblem  K f = E e^rho f,
  E = single-particle energy in flat units.  Staggered lattice: Phi = f_1 on even sites, Gamma = f_2 on odd sites,
  site spacing delta = h/2; kappa on links (dimerization), m on sites (staggered potential).
  The zero-energy equation is f' = (-kappa s3 + m s1) f, i.e. the (Phi, Gamma) equations of the 2026-10-22 W flow
  with nu = kappa;  boundary phase theta = pi + 2 arctan(Phi/Gamma).
- Energy per N and per unit line length:  E_f/N = - sum_sectors w_sec sum_kappa w_kappa sum_n |E_n|.
  The paired line P = one sector of weight 1 (mass +Sigma, standard boundary condition, Phi = Gamma for Sigma > 0).
  w_kappa = (erf((kappa+kc)/ws) - erf((kappa-kc)/ws))/2 is a smooth angular regulator (kc = kc_fac/delta).
- Conformal-unit gap density R(rho) = e^rho (dE/dSigma(rho))/(2 pi); for a constant profile R = V'(Sigma),
  V'(d) = d g(d)/pi with g the conformal gap function of src/adar_piflux/hyqed_paired.py.
- Critical subtraction: counterterm E_ct/N = pi C int drho e^{-rho} Sigma^2, C = -lim R_vacuum/Sigma (Sigma -> 0)
  at the center of a large box without the line (kappa in Z + 1/2), same lattice and regulator.
- Tree level terms per N (DNT large-N Lagrangian, Delta = y phi/sqrt N):
  E_tree/N = 2 pi int drho [ M Sigma^2 + (1/y^2) e^{-2 rho} (Sigma' - Sigma)^2 + (lambda_4/y^4) e^{-2 rho} Sigma^4 ],
  M = (m_phi^2 - m_c^2)/y^2 (DNT's lambda);  the phi propagator is 1/(p^2 + y^2 |p|/8).
Gap equation (conformal units):  R_f + C Sigma + 2 M r Sigma + (2/(y^2 r)) [ -(S'' - 2S' + S) + 2 (lambda_4/y^2) S^3 ] = 0.
"""
from __future__ import annotations
import numpy as np
from scipy.special import erf
from scipy.linalg import eigh_tridiagonal


# ----------------------------------------------------------------------------------------------- lattice
class Lattice:
    def __init__(self, rho_min, rho_max, h, kc_fac=0.5, ws=1.5):
        self.delta = h / 2.0
        self.h = h
        N = int(round((rho_max - rho_min) / self.delta)) + 1
        if N % 2 == 1:
            N += 1
        self.N = N
        self.rho = rho_min + self.delta * np.arange(N)
        self.W = np.exp(self.rho)
        self.kc = kc_fac / self.delta
        self.ws = ws
        self.kc_fac = kc_fac

    def weight(self, k):
        return 0.5 * (erf((k + self.kc) / self.ws) - erf((k - self.kc) / self.ws))

    def kappas(self, half):
        kmax = int(np.ceil(self.kc + 6 * self.ws))
        if kmax >= 1 / self.delta:
            raise ValueError("angular regulator reaches the lattice band edge")
        ks = np.arange(-kmax, kmax + 1) + (0.5 if half else 0.0)
        w = self.weight(ks)
        sel = w > 1e-15
        return ks[sel], w[sel]

    def info(self):
        return dict(rho_min=float(self.rho[0]), rho_max=float(self.rho[-1]), h=self.h, sites=self.N,
                    kc=self.kc, ws=self.ws)


def tail_roots(A, B, m):
    T = (A * A + B * B + m * m) / (A * B)
    disc = np.sqrt(max(T * T - 4.0, 0.0))
    return (T + disc) / 2.0, (T - disc) / 2.0


def build_channel(lat, kappa, m, bc='std', kappa_links=None):
    """Tridiagonal K for one channel.  kappa_links (len N-1) overrides the constant kappa (gauge profiles).
    Inner wall: zero-energy tail matching.  kappa_wall > 0: start on a Gamma site (ghost Phi_0 = r Gamma_1);
    kappa_wall <= 0: start on Phi site 0 (ghost Gamma_{-1} = t Phi_0).  For kappa_wall = 0 the boundary
    condition bc is 'std' / 'alt' (standard / alternate falloff for the local mass) or ('fixed', t).
    Outer wall: parity chosen by the sign of the outer kappa so that no spurious edge state appears.
    Returns (i0, i1, d, e, dd0): sites i0..i1 inclusive, diag, offdiag, d(diag[0])/dm at the wall site."""
    N = lat.N
    dl = lat.delta
    kl = np.full(N - 1, float(kappa)) if kappa_links is None else np.asarray(kappa_links, float)
    n = np.arange(N)
    dfull = ((-1.0) ** n) * m
    efull = ((-1.0) ** (np.arange(N - 1) + 1)) / (2 * dl) + kl / 2.0
    kin, kout = kl[0], kl[-1]
    i0 = 1 if kin > 0 else 0
    i1 = N - 2 if kout > 0 else N - 1      # kout>0: end on Phi site (even); else on Gamma site (odd)
    d = dfull[i0:i1 + 1].copy()
    e = efull[i0:i1].copy()
    A = 1 / (2 * dl) + kin / 2
    B = 1 / (2 * dl) - kin / 2
    m0 = m[i0]
    if kin > 0:
        def corr(mm):
            ls, la = tail_roots(A, B, mm)
            return -B * mm / (A * ls - B)
    elif kin < 0:
        def corr(mm):
            ls, la = tail_roots(A, B, mm)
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
    eps = 1e-6 * max(1e-3, abs(m0))
    if isinstance(bc, tuple) and kin == 0:
        dd0 = 0.0
    else:
        dd0 = (corr(m0 + eps) - corr(m0 - eps)) / (2 * eps)
    d[0] += c0
    return i0, i1, d, e, dd0


# ----------------------------------------------------------------------------------------------- resolvents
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
    umax = -lat.rho[i0] + np.log(1 / lat.delta) + pad_u
    us = np.arange(umin, umax + du, du)
    return np.exp(us), du


def sign_density(lat, i0, i1, d, e, du=0.3, pad_u=10.0):
    """[f f^T sign(E)]_nn = (2/pi) int_0^inf dw Re[(K - i w W)^{-1}]_nn  (trapezoid in u = log w)."""
    W = lat.W[i0:i1 + 1]
    om, du = omega_grid(lat, i0, i1, du, pad_u)
    a = d[None, :] - 1j * om[:, None] * W[None, :]
    alpha, beta = _pivots(a, e * e)
    G = 1.0 / (alpha + beta - a)
    val = (2 / np.pi) * du * (om[:, None] * G.real).sum(axis=0)
    val += (2 / np.pi) * d / (W * W * om[-1])
    return val


def resolvent_column(lat, i0, i1, d, e, pos, du=0.3, pad_u=10.0):
    W = lat.W[i0:i1 + 1]
    om, du = omega_grid(lat, i0, i1, du, pad_u)
    a = d[None, :] - 1j * om[:, None] * W[None, :]
    alpha, beta = _pivots(a, e * e)
    N = len(d)
    col = np.empty((len(om), N), complex)
    col[:, pos] = 1.0 / (alpha[:, pos] + beta[:, pos] - a[:, pos])
    for l in range(pos + 1, N):
        col[:, l] = col[:, l - 1] * (-e[l - 1] / beta[:, l])
    for l in range(pos - 1, -1, -1):
        col[:, l] = col[:, l + 1] * (-e[l] / alpha[:, l])
    return om, du, col


# ----------------------------------------------------------------------------------------------- line data
class LineSpec:
    """sectors: list of (weight, bc) for the kappa = 0 channel; all sectors carry mass +Sigma.
    P = [(1,'std')];  Andreev core with fixed condition = [(1,('fixed',1))];  L[+-pi/2] = [(.5,('fixed',1)),(.5,('fixed',-1))];
    alternate fraction p: [(1-p,'std'),(p,'alt')]."""
    def __init__(self, sectors, half=False, name=''):
        self.sectors = sectors
        self.half = half
        self.name = name


P_LINE = LineSpec([(1.0, 'std')], name='P (standard, tail matched)')
VACUUM = LineSpec([(1.0, 'std')], half=True, name='no line')


def site_gradient(lat, m, spec, du=0.3, pad_u=10.0, kappa0_links=None):
    """dE_f/dm_n per N (no counterterm)."""
    ks, ws = lat.kappas(spec.half)
    grad = np.zeros(lat.N)
    for k, w in zip(ks, ws):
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
    return lat.W * grad / (2 * np.pi * lat.delta)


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
    for ss in (s, 2 * s):
        g = site_gradient(lat, ss * np.ones(lat.N), VACUUM)
        vals.append(center_value(lat, conformal_density(lat, g)) / ss)
    return -(2 * vals[0] - vals[1])


def hessian_row(lat, m, spec, pos_site, du=0.3, pad_u=10.0):
    """H[pos, l] = d^2 E_f/dm_pos dm_l per N (wall tail-matching second derivatives neglected)."""
    ks, ws = lat.kappas(spec.half)
    row = np.zeros(lat.N)
    for k, w in zip(ks, ws):
        secs = spec.sectors if k == 0 else [(1.0, 'std')]
        for wsec, bc in secs:
            i0, i1, d, e, dd0 = build_channel(lat, k, m, bc)
            pos = pos_site - i0
            if pos < 0 or pos > i1 - i0:
                continue
            om, duu, col = resolvent_column(lat, i0, i1, d, e, pos, du, pad_u)
            val = (2 / np.pi) * duu * (om[:, None] * (col * col).real).sum(axis=0)
            sg = (-1.0) ** np.arange(i0, i1 + 1)
            row[i0:i1 + 1] += w * wsec * sg[pos] * sg * val
    return row


# ----------------------------------------------------------------------------------------------- cross-paired core (q = -1)
# Yukawa pair (psi_a, psi_b) with boundary data t_a = +1, t_b = -1 (thetas -pi/2, +pi/2: 'case 7', U(N) assignment of the
# T-family at 90 degrees).  Nambu field Psi = (psi_a, psi_b^c); in the basis of the two mass sectors (+Sigma, -Sigma) the
# kappa = 0 boundary condition couples the sectors: Phi_+ = Gamma_-, Phi_- = Gamma_+ at the wall.  Unfolding the two
# chains through the wall gives one tridiagonal chain: sites [- chain reversed | + chain], junction hopping 1/(2 delta).
# Energy per N:  -(1/2) w_0 sum |E_unfolded|  for kappa = 0;  kappa != 0 channels as for P (regular conditions).
def unfolded_channel(lat, m):
    N = lat.N
    dl = lat.delta
    n = np.arange(N)
    dp = ((-1.0) ** n) * m
    dm = -((-1.0) ** n) * m
    e1 = ((-1.0) ** (np.arange(N - 1) + 1)) / (2 * dl)
    d = np.concatenate((dm[::-1], dp))
    e = np.concatenate((e1[::-1], [1 / (2 * dl)], e1))
    W = np.concatenate((lat.W[::-1], lat.W))
    return d, e, W


def unfolded_density(lat, m, du=0.3, pad_u=10.0):
    """d(-(1/2) sum|E|)/dm_n for the unfolded kappa = 0 chain (per unit weight)."""
    d, e, W = unfolded_channel(lat, m)
    N = lat.N
    umin = -lat.rho[-1] - pad_u
    umax = -lat.rho[0] + np.log(1 / lat.delta) + pad_u
    us = np.arange(umin, umax + du, du)
    om = np.exp(us)
    a = d[None, :] - 1j * om[:, None] * W[None, :]
    alpha, beta = _pivots(a, e * e)
    G = 1.0 / (alpha + beta - a)
    val = (2 / np.pi) * du * (om[:, None] * G.real).sum(axis=0) + (2 / np.pi) * d / (W * W * om[-1])
    sg = (-1.0) ** np.arange(N)
    plus = val[N:]
    minus = val[:N][::-1]
    return -0.5 * sg * (plus - minus)


class CrossPairedSpec(LineSpec):
    def __init__(self, name='cross-paired core q=-1 (case 7)'):
        super().__init__([(1.0, 'std')], half=False, name=name)
        self.cross = True


def site_gradient_any(lat, m, spec, du=0.3, pad_u=10.0):
    if getattr(spec, 'cross', False):
        ks, ws = lat.kappas(False)
        grad = np.zeros(lat.N)
        for k, w in zip(ks, ws):
            if k == 0:
                grad += w * unfolded_density(lat, m, du, pad_u)
            else:
                i0, i1, d, e, dd0 = build_channel(lat, k, m, 'std')
                dens = sign_density(lat, i0, i1, d, e, du, pad_u)
                sg = (-1.0) ** np.arange(i0, i1 + 1)
                g = -w * sg * dens
                g[0] += -w * dd0 * dens[0]
                grad[i0:i1 + 1] += g
        return grad
    return site_gradient(lat, m, spec, du, pad_u)


def hessian_row_unfolded(lat, m, pos_site, du=0.3, pad_u=10.0):
    """kappa = 0 contribution of the cross-paired core to d^2E/dm_pos dm_l (per N, weight w_0 included)."""
    d, e, W = unfolded_channel(lat, m)
    N = lat.N
    w0 = lat.weight(0.0)
    umin = -lat.rho[-1] - pad_u
    umax = -lat.rho[0] + np.log(1 / lat.delta) + pad_u
    us = np.arange(umin, umax + du, du)
    om = np.exp(us)
    a = d[None, :] - 1j * om[:, None] * W[None, :]
    alpha, beta = _pivots(a, e * e)
    rows = []
    for p in (N + pos_site, N - 1 - pos_site):
        col = np.empty((len(om), 2 * N), complex)
        col[:, p] = 1.0 / (alpha[:, p] + beta[:, p] - a[:, p])
        for l in range(p + 1, 2 * N):
            col[:, l] = col[:, l - 1] * (-e[l - 1] / beta[:, l])
        for l in range(p - 1, -1, -1):
            col[:, l] = col[:, l + 1] * (-e[l] / alpha[:, l])
        rows.append(col)
    cp, cm = rows                       # columns at the + site and at the - site of pos
    sg = (-1.0) ** np.arange(N)
    s0 = sg[pos_site]
    # V_n = (-1)^n (P_{+n} - P_{-n}),  Tr(G V_p G V_l) = s_p s_l [G(+p,+l)^2 - G(+p,-l)^2 - G(-p,+l)^2 + G(-p,-l)^2]
    gp_plus = cp[:, N:]
    gp_minus = cp[:, :N][:, ::-1]
    gm_plus = cm[:, N:]
    gm_minus = cm[:, :N][:, ::-1]
    tr = gp_plus ** 2 - gp_minus ** 2 - gm_plus ** 2 + gm_minus ** 2
    val = (2 / np.pi) * du * (om[:, None] * tr.real).sum(axis=0)
    return 0.5 * w0 * s0 * sg * val


# ----------------------------------------------------------------------------------------------- gauge fluctuations
# Nambu form in the Majorana-sector basis: K (x) 1 + Sigma s3 (x) t3 - da_theta s1 (x) t1 - A_0 1 (x) t1.
# Sector 1: mass +Sigma, sector 2: mass -Sigma (same kappa).  E/N = -(1/2) sum_kappa w_kappa sum |E^(4)|.
# Second variation:  d^2E/N = (2/pi) sum_kappa w_kappa int_0^inf dw Re Tr[G_1 V G_2 V'].
# a_theta enters every channel as kappa -> kappa - da_theta (link vertex -1/2 between the sectors);
# A_0 couples sector 1 and sector 2 on every site (vertex 1).
def gauge_hessian_row(lat, m, k0_bcs, half, pos, kind='holonomy', du=0.3, pad_u=10.0):
    """Row pos of d^2(E/N)/dX dX' for X = a_theta on links ('holonomy') or A_0 on sites ('electric').
    k0_bcs = (bc_sector1, bc_sector2) for the kappa = 0 channel (sector 1 mass +m, sector 2 mass -m)."""
    ks, ws = lat.kappas(half)
    row = np.zeros(lat.N)
    for k, w in zip(ks, ws):
        bc1, bc2 = k0_bcs if k == 0 else ('std', 'std')
        i0, i1, d1, e1, _ = build_channel(lat, k, m, bc1)
        j0, j1, d2, e2, _ = build_channel(lat, k, -m, bc2)
        if (i0, i1) != (j0, j1):
            raise ValueError("sector chains differ")
        p = pos - i0
        Nn = i1 - i0 + 1
        if p < 0 or p > Nn - 2:
            continue
        W = lat.W[i0:i1 + 1]
        om, duu = omega_grid(lat, i0, i1, du, pad_u)
        cols = {}
        for tag, d, e in (('1', d1, e1), ('2', d2, e2)):
            a = d[None, :] - 1j * om[:, None] * W[None, :]
            alpha, beta = _pivots(a, e * e)
            for q in ((p, p + 1) if kind == 'holonomy' else (p,)):
                col = np.empty((len(om), Nn), complex)
                col[:, q] = 1.0 / (alpha[:, q] + beta[:, q] - a[:, q])
                for l in range(q + 1, Nn):
                    col[:, l] = col[:, l - 1] * (-e[l - 1] / beta[:, l])
                for l in range(q - 1, -1, -1):
                    col[:, l] = col[:, l + 1] * (-e[l] / alpha[:, l])
                cols[(tag, q)] = col
        if kind == 'holonomy':
            # Tr[G1 v_l G2 v_p] = (1/4)[G1(p+1,l)G2(l+1,p) + G1(p,l)G2(l+1,p+1) + G1(p+1,l+1)G2(l,p) + G1(p,l+1)G2(l,p+1)]
            A1p, A1q = cols[('1', p)], cols[('1', p + 1)]
            A2p, A2q = cols[('2', p)], cols[('2', p + 1)]
            tr = np.zeros((len(om), Nn - 1), complex)
            tr += A1q[:, :-1] * A2p[:, 1:]
            tr += A1p[:, :-1] * A2q[:, 1:]
            tr += A1q[:, 1:] * A2p[:, :-1]
            tr += A1p[:, 1:] * A2q[:, :-1]
            tr *= 0.25
            val = (2 / np.pi) * duu * (om[:, None] * tr.real).sum(axis=0)
            row[i0:i1] += w * val
        else:
            tr = cols[('1', p)] * cols[('2', p)]
            val = (2 / np.pi) * duu * (om[:, None] * tr.real).sum(axis=0)
            row[i0:i1 + 1] += w * val
    return row


def link_rho(lat):
    return 0.5 * (lat.rho[:-1] + lat.rho[1:])


def gauge_rows(lat, m, k0_bcs, half, pos_link, pos_site, du=0.3, pad_u=10.0):
    """All four static gauge rows in one pass:
    AA[l] = d2E/da(p)da(l) (links), AE[n] = d2E/da(p)dA0(n) (sites), EE[n] = d2E/dA0(q)dA0(n), EA[l] = d2E/dA0(q)da(l),
    with p = pos_link, q = pos_site; per N, vertices -1/2 (link) and -1 (site) between the two Majorana sectors."""
    ks, ws = lat.kappas(half)
    AA = np.zeros(lat.N); AE = np.zeros(lat.N); EE = np.zeros(lat.N); EA = np.zeros(lat.N)
    for k, w in zip(ks, ws):
        bc1, bc2 = k0_bcs if k == 0 else ('std', 'std')
        i0, i1, d1, e1, _ = build_channel(lat, k, m, bc1)
        j0, j1, d2, e2, _ = build_channel(lat, k, -m, bc2)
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
        integ = lambda t: (2 / np.pi) * duu * (om[:, None] * t.real).sum(axis=0)
        tAA = 0.25 * (A1q[:, :-1] * A2p[:, 1:] + A1p[:, :-1] * A2q[:, 1:] + A1q[:, 1:] * A2p[:, :-1] + A1p[:, 1:] * A2q[:, :-1])
        tAE = 0.5 * (A1p * A2q + A1q * A2p)
        tEE = S1 * S2
        tEA = 0.5 * (S1[:, :-1] * S2[:, 1:] + S1[:, 1:] * S2[:, :-1])
        AA[i0:i1] += w * integ(tAA)
        AE[i0:i1 + 1] += w * integ(tAE)
        EE[i0:i1 + 1] += w * integ(tEE)
        EA[i0:i1] += w * integ(tEA)
    return AA, AE, EE, EA


def power_response(lat, row, pos, a, on_links_row, on_links_pos):
    """e^{rho_pos} sum_x row(x) e^{(1-a)(rho_x - rho_pos)} / (2 pi delta)."""
    xl = link_rho(lat)
    xr = xl if on_links_row else lat.rho
    xp = xl[pos] if on_links_pos else lat.rho[pos]
    n = len(xr)
    return float(np.exp(xp) * (row[:n] @ np.exp((1 - a) * (xr - xp))) / (2 * np.pi * lat.delta))


# ----------------------------------------------------------------------------------------------- eigen (energies)
def channel_spectrum(lat, kappa, m, bc='std', kappa_links=None):
    i0, i1, d, e, dd0 = build_channel(lat, kappa, m, bc, kappa_links)
    W = lat.W[i0:i1 + 1]
    sw = np.sqrt(W)
    E, g = eigh_tridiagonal(d / W, e / (sw[:-1] * sw[1:]), lapack_driver='stev')
    return i0, i1, E, g / sw[:, None]


# ----------------------------------------------------------------------------------------------- zero energy
def zero_energy_solution(lat, kappa_links, m, bc='std'):
    """Lattice solution of K f = 0 from the inner wall outward (channel with link profile kappa_links)."""
    i0, i1, d, e, dd0 = build_channel(lat, 0.0, m, bc, kappa_links)
    f = np.zeros(i1 - i0 + 1)
    f[0] = 1.0
    f[1] = -d[0] * f[0] / e[0]
    for n in range(1, len(f) - 1):
        f[n + 1] = -(e[n - 1] * f[n - 1] + d[n] * f[n]) / e[n]
        s = abs(f[n + 1]) + abs(f[n])
        if s > 1e100:
            f[:n + 2] /= s
    return i0, i1, f


def boundary_phase(lat, i0, f):
    """theta = pi + 2 arctan(Phi/Gamma) on links, Phi from even sites, Gamma from odd sites (neighbor pairs)."""
    idx = np.arange(i0, i0 + len(f))
    rho_l = 0.5 * (lat.rho[idx[:-1]] + lat.rho[idx[1:]])
    even = (idx[:-1] % 2 == 0)
    Phi = np.where(even, f[:-1], f[1:])
    Gam = np.where(even, f[1:], f[:-1])
    th = np.pi + 2 * np.arctan2(Phi, Gam)
    return rho_l, np.mod(th, 2 * np.pi)

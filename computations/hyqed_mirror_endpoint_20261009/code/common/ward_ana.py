r"""
ward_ana.py  --  analysis for audit items 1 (Ward test / a_tau(00)) and 7d (static Hessian)
==========================================================================================
Reference construction follows ana.build_reference / sideA_cov_driver.ward_analysis exactly,
generalised to bases that contain a_tau(l=0) and longitudinal E modes:
  gauge fields (tau, E, B):  P  = hyqed_determinant.vacuum_exact_matrix (incl. the tau-E mixing;
                                  tau at l = 0 -> 0 identically),
                             P^Lam = vacuum regulated kernel (from a vacuum run with the same fields),
                                  l-diagonal and M-independent (checked), tau-E 2x2 blocks per l;
  pairing (s, t):            P = P0(Delta_X), P^Lam = P0(Delta_X) + C^Lam(Delta_X), covariant Laplacian
                                  of the saddle (sideB_det.laplacian_pair), C^Lam splined in l_eff
                                  from the vacuum run's pairing diagonals.
  K_X = P + Rich_{Lam_b}[K_X^Lam - P^Lam]   (ana.richardson, sets A/F/H/B).
"""
import math
import pickle
import numpy as np
from scipy.interpolate import CubicSpline

import hyqed_determinant as hd
import sideB_det as sd
import ana
import ward_ext as we

RICH = {'A': ([10, 12, 14, 16, 20], 3), 'F': ([12, 14, 16, 20], 3), 'H': ([10, 12, 14, 16, 20], 4),
        'B': ([8, 10, 12, 14, 16, 20], 4), 'C': ([12, 14, 16, 20], 2)}


def load(group):
    return pickle.load(open(f'res_{group}.pkl', 'rb'))[0]


def lab_key(f, l):
    return (f, float(l) if f in ('s', 't') else int(round(l)))


class VacRef:
    """Vacuum regulated reference built from vacuum raw kernels (worker_full_part format) at the
    same frequencies.  Stores tau/E 2x2 blocks and B diagonals per l, pairing diagonals per l."""

    def __init__(self, groups):
        self.blk = {}
        self.Bd = {}
        self.pd = {}
        self.chk = dict(Mdep=0.0, offl=0.0, st=0.0)
        for g in groups:
            r = load(g) if isinstance(g, str) else g
            self.Lams = list(r['Lams']); self.om = np.asarray(r['omegas'], float)
            lab = [lab_key(f, l) for f, l in r['labels']]
            K = r['K']
            idx = {k: i for i, k in enumerate(lab)}
            # off-l-diagonal size in the gauge block (should vanish in vacuum)
            gi = [i for i, (f, l) in enumerate(lab) if f in ('tau', 'E', 'B')]
            for a in gi:
                for b in gi:
                    la, lb = lab[a][1], lab[b][1]
                    if la != lb:
                        self.chk['offl'] = max(self.chk['offl'], float(np.abs(K[:, :, a, b]).max()))
            ls = sorted(set(l for (f, l) in lab if f in ('tau', 'E', 'B')))
            for l in ls:
                b = np.zeros(K.shape[:2] + (2, 2), complex)
                for i, f1 in enumerate(('tau', 'E')):
                    for j, f2 in enumerate(('tau', 'E')):
                        if (f1, l) in idx and (f2, l) in idx:
                            b[..., i, j] = K[:, :, idx[(f1, l)], idx[(f2, l)]]
                if l in self.blk:
                    have = [(i, j) for i, f1 in enumerate(('tau', 'E')) for j, f2 in enumerate(('tau', 'E'))
                            if (f1, l) in idx and (f2, l) in idx]
                    for (i, j) in have:
                        self.chk['Mdep'] = max(self.chk['Mdep'], float(np.abs(b[..., i, j] - self.blk[l][..., i, j]).max()))
                        self.blk[l][..., i, j] = b[..., i, j]
                else:
                    self.blk[l] = b
                if ('B', l) in idx:
                    d = K[:, :, idx[('B', l)], idx[('B', l)]]
                    if l in self.Bd:
                        self.chk['Mdep'] = max(self.chk['Mdep'], float(np.abs(d - self.Bd[l]).max()))
                    self.Bd[l] = d
            for (f, l), i in idx.items():
                if f in ('s', 't'):
                    li = int(round(l))
                    d = np.real(K[:, :, i, i])
                    if li in self.pd:
                        self.chk['st'] = max(self.chk['st'], float(np.abs(d - self.pd[li]).max()))
                    else:
                        self.pd[li] = d
        lp = sorted(self.pd)
        self.lp = np.array(lp, float)
        C = np.array([self.pd[l] - ana.P0_exact_l(l, self.om)[None, :] for l in lp])
        self.Cspl = CubicSpline(self.lp, C, axis=0)

    def Cp(self, lam):
        return self.Cspl(float(ana.leff(lam)))


def build_ref_full(labels, M, vr, A0, Api, theta, wq, gfun=None, Afun=None, om=None):
    """P (nw, nb, nb) complex, PL (nL, nw, nb, nb) complex, eig {s/t: (lam, V, idx)}."""
    om = vr.om if om is None else np.asarray(om, float)
    assert np.allclose(om, vr.om)
    nL = len(vr.Lams); nw = om.size; nb = len(labels)
    P = np.zeros((nw, nb, nb), complex); PL = np.zeros((nL, nw, nb, nb), complex)
    lab = [lab_key(f, l) for f, l in labels]
    gidx = [i for i, (f, l) in enumerate(lab) if f in ('tau', 'E', 'B')]
    fake = [(lab[i][0], lab[i][1], None) for i in gidx]
    Pg = hd.vacuum_exact_matrix(fake, om)
    for a, i in enumerate(gidx):
        for b, j in enumerate(gidx):
            P[:, i, j] = Pg[:, a, b]
            (f1, l1), (f2, l2) = lab[i], lab[j]
            if l1 != l2:
                continue
            if f1 == 'B' and f2 == 'B':
                PL[:, :, i, j] = vr.Bd[l1]
            elif f1 in ('tau', 'E') and f2 in ('tau', 'E'):
                PL[:, :, i, j] = vr.blk[l1][..., ('tau', 'E').index(f1), ('tau', 'E').index(f2)]
    eig = {}
    for f in ('s', 't'):
        idx = [i for i, (ff, l) in enumerate(lab) if ff == f]
        if not idx:
            continue
        ls, Dm = sd.laplacian_pair(M, lab[idx[-1]][1], theta, wq, A0, Api, gfun, Afun, fld=f)
        assert len(ls) == len(idx) and np.allclose(ls, [lab[i][1] for i in idx])
        lam, V = np.linalg.eigh(Dm)
        eig[f] = (lam, V, idx)
        Pd = np.array([ana.P0_lam(x, om) for x in lam])
        Cd = np.array([vr.Cp(x) for x in lam])
        ii = np.ix_(idx, idx)
        for iw in range(nw):
            P[iw][ii] = (V * Pd[:, iw]) @ V.T
            for iL in range(nL):
                PL[iL, iw][ii] = (V * (Pd[:, iw] + Cd[:, iL, iw])) @ V.T
    return P, PL, eig


def rich(DL, Lams, key):
    sub, nt = RICH[key]
    return ana.richardson(DL, list(Lams), sub, nt)


def subset(labels, keep):
    """indices of labels satisfying keep(field, l)."""
    return [i for i, (f, l) in enumerate(labels) if keep(f, l)]


# ----------------------------------------------------------------------------- gauge orbits
def ylm(l, M, theta):
    return math.sqrt((2 * l + 1) / (4 * math.pi)) * hd.wigner_d_table([l], M, 0, x=np.cos(theta))[0]


def dylm(l, M, theta):
    """d/dtheta Y_lM(theta) (the phi-independent profile), from the E-mode vector harmonic of
    hyqed_determinant.fluct_basis: E_theta = N_l (d^l_{M,-1} - d^l_{M,1})/2 = dY/dtheta / sqrt(l(l+1))."""
    if l == 0:
        return np.zeros_like(theta)
    x = np.cos(theta)
    Nl = math.sqrt((2 * l + 1) / (4 * math.pi))
    dp = hd.wigner_d_table([l], M, 1, x=x)[0]
    dm = hd.wigner_d_table([l], M, -1, x=x)[0]
    return math.sqrt(l * (l + 1)) * Nl * (dm - dp) / 2


def lam_funcs(kind, M, theta, ls):
    """gauge parameters lambda(theta) e^{iM phi} and d lambda/d theta:
       'sin2'  : sin^2 th Y_lM            (vanishes at both poles; stored Ward test, l >= max(|M|,1))
       'north' : sin^2(th/2) Y_lM         (vanishes at the north pole only; admissible on D1)
       'plain' : Y_lM                     (nonzero at the core for M = 0: non-normalizable orbit)"""
    out = []
    s, c = np.sin(theta), np.cos(theta)
    for l in ls:
        Y, dY = ylm(l, M, theta), dylm(l, M, theta)
        if kind == 'sin2':
            g, dg = s * s, 2 * s * c
        elif kind == 'north':
            g, dg = 0.5 * (1 - c), 0.5 * s
        elif kind == 'plain':
            g, dg = np.ones_like(theta), np.zeros_like(theta)
        else:
            raise ValueError(kind)
        out.append((g * Y, g * dY + dg * Y))
    return out


def orbit_matrix(basis, M, w, theta, wq, lamf, Sp):
    return hd.gauge_orbit_general(basis, M, w, theta, wq, lamf, Sprime=Sp)


def ward_res(K, R):
    KR = K @ R
    agg = float(np.linalg.norm(KR) / (np.linalg.norm(K) * np.linalg.norm(R)))
    per = [float(np.linalg.norm(KR[:, k]) / (np.linalg.norm(K) * np.linalg.norm(R[:, k]))) for k in range(R.shape[1])]
    return agg, per


# ----------------------------------------------------------------------------- assembled kernels
def assembled(group, vr, A0, Api, theta, wq, gfun=None, Afun=None, keys=('A',), keep=None, lcut=None):
    """Return dict with labels, Kx[key] (nw, nb, nb), Kreg (nL, nw, nb, nb) = P + K^Lam - P^Lam, P, PL, eig."""
    r = load(group) if isinstance(group, str) else group
    labels = [lab_key(f, l) for f, l in r['labels']]
    sel = list(range(len(labels)))
    if keep is not None:
        sel = [i for i in sel if keep(*labels[i])]
    if lcut is not None:
        sel = [i for i in sel if labels[i][1] <= lcut + (0.5 if labels[i][0] in ('s', 't') else 0.0) + 1e-9]   # production convention (make_basis_nat lmax)
    lab2 = [labels[i] for i in sel]
    KL = r['K'][:, :, sel][:, :, :, sel]
    P, PL, eig = build_ref_full(lab2, r['M'], vr, A0, Api, theta, wq, gfun, Afun, r['omegas'])
    DL = KL - PL
    Kx = {k: P + rich(DL, r['Lams'], k) for k in keys}
    return dict(labels=lab2, Kx=Kx, Kreg=P[None] + DL, P=P, PL=PL, eig=eig, M=r['M'], om=np.asarray(r['omegas']),
                Lams=list(r['Lams']), sel=sel)


# ----------------------------------------------------------------------------- a_tau(00) sector (M = 0)
from scipy.linalg import null_space


def schur(K, keep, elim):
    A = K[np.ix_(keep, keep)]
    if not elim:
        return A
    Bm = K[np.ix_(keep, elim)]; C = K[np.ix_(elim, keep)]; D = K[np.ix_(elim, elim)]
    return A - Bm @ np.linalg.solve(D, C)


def g0_basis(lg, cores):
    """Orthonormal basis (columns) of {c in R^{lg+1}: sum_l c_l Y_l0(core) = 0 for each core},
    cores in {'N','S'}; Y_l0(N) = sqrt((2l+1)/4pi), Y_l0(S) = (-1)^l sqrt((2l+1)/4pi)."""
    ls = np.arange(lg + 1)
    rows = []
    for c in cores:
        rows.append(np.sqrt((2 * ls + 1) / (4 * math.pi)) * (1.0 if c == 'N' else (-1.0) ** ls))
    return null_space(np.array(rows)) if rows else np.eye(lg + 1)


def fp_metric(lg, cores):
    """sqrt(det g) of the L^2 metric on g_0 in the 'pivot' parametrisation used by the Coulomb-type
    slice (D1: lambda_0 dependent; DD: lambda_0, lambda_1 dependent):  D1: (lg+1)^2;
    DD: (sum_even (2l+1)) (sum_odd (2l+1)) / 3."""
    ls = np.arange(lg + 1)
    if cores == ('N',):
        return float(1 + np.sum(2 * ls[1:] + 1))
    se = float(np.sum(2 * ls[ls % 2 == 0] + 1)); so = float(np.sum(2 * ls[ls % 2 == 1] + 1))
    return se * so / 3.0


def orbit_from_coeffs(basis, M, w, theta, wq, Sp, Cmat):
    """Orbit columns for lambda = sum_l C[l,k] Y_l0 (M = 0), exact derivatives."""
    lg = Cmat.shape[0] - 1
    Ys = np.array([ylm(l, 0, theta) for l in range(lg + 1)])
    dYs = np.array([dylm(l, 0, theta) for l in range(lg + 1)])
    lamf = [(Cmat[:, k] @ Ys, Cmat[:, k] @ dYs) for k in range(Cmat.shape[1])]
    return hd.gauge_orbit_general(basis, M, w, theta, wq, lamf, Sprime=Sp)

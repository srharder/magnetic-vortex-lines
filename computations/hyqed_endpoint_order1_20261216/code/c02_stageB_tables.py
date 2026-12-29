"""c02_stageB_tables.py -- Stage B: per-L pieces of the order-N^0 determinant from the raw kernels of run r2.

For DD, D1A, D1B and every M it assembles the October-scheme kernel K = P + Rich_{Lambda_b}[K^Lam - P^Lam]
(ward_ana.assembled) with the Coulomb fields l <= lg, and integrates over frequency, for each outer cutoff L and taper x0,
   (a)  Re Tr[W log(P^-1/2 K P^-1/2)]            (October production prescription)
   (b)  Re Tr[W log K] - Tr[W log P]              (the production trace)
on the Coulomb block (a_tau l>=1, B, s, t).  At M = 0 it adds the gauge rows of G_0 in two ways:
   split : W(w^2/L^2) f(w),  f = log(w^2 Keff_00,D1) - (1/2) log(w^2 det Keff_(00,E10),DD) + (1/2) log 6   (October)
   full  : the rows a_tau(00) [and E_10] inside the matrix logarithm of (b), weights W(w^2/L^2) and W((2+w^2)/L^2),
           measure terms W_0 log w^2 (D1, DD) and -(1/2)(W_0+W_E) log 6 (DD).
All integrals are (1/2pi) int_0^inf dw on the 95-node grid stored with the kernels.  Sector weights: 1 (M=0), 2 (M>0).
Output: data/c02_tables_<prefix>_lg<lg>.json   (per conf, key, x0, M: lists over L; the combination is made in c03).
Usage: python c02_stageB_tables.py <dir with k_<prefix>_*.pkl> <prefix> <lg> [Lmax] [sets]
   sets: name in RICH_SETS (default: the prefix if it is a name there, else 'r2'); other sets add '_<sets>' to the file name.
"""
import json, math, os, pickle, sys, time
import numpy as np
import b02_common as bc
from b02_common import hd, ana, wa

# Richardson sets in 1/Lambda_b: name -> (list of Lambda_b, polynomial degree).  'S..' = one Lambda_b, no extrapolation.
RICH_SETS = {
    'r2': {'A': ([10, 12, 14, 16, 20], 3), 'R24': ([12, 14, 16, 20, 24], 3), 'R30': ([14, 16, 20, 24, 30], 3),
           'R30w': ([10, 12, 14, 16, 20, 24, 30], 4)},
    'r2s': {'A': ([10, 12, 14, 16, 20], 3), 'R24': ([12, 14, 16, 20, 24], 3), 'Q24': ([14, 16, 20, 24], 2),
            'S12': ([12], 0), 'S16': ([16], 0), 'S20': ([20], 0), 'S24': ([24], 0)},
    'r2all': {'S10': ([10], 0), 'S12': ([12], 0), 'S14': ([14], 0), 'S16': ([16], 0), 'S20': ([20], 0), 'S24': ([24], 0), 'S30': ([30], 0)},
    'r3all': {'S12': ([12], 0), 'S14': ([14], 0), 'S16': ([16], 0), 'S20': ([20], 0), 'S24': ([24], 0), 'S30': ([30], 0), 'S36': ([36], 0)},
    'r3': {'R24': ([12, 14, 16, 20, 24], 3), 'R30': ([14, 16, 20, 24, 30], 3), 'R36': ([16, 20, 24, 30, 36], 3),
           'R36w': ([12, 14, 16, 20, 24, 30, 36], 4), 'Q36': ([20, 24, 30, 36], 2),
           'S16': ([16], 0), 'S24': ([24], 0), 'S30': ([30], 0), 'S36': ([36], 0)},
    'r4': {'R36': ([16, 20, 24, 30, 36], 3), 'R42': ([20, 24, 30, 36, 42], 3), 'R48': ([24, 30, 36, 42, 48], 3),
           'R56': ([30, 36, 42, 48, 56], 3)},
    'r4q': {'U42': ([16, 20, 24, 30, 36, 42], 4), 'U48': ([20, 24, 30, 36, 42, 48], 4), 'U56': ([24, 30, 36, 42, 48, 56], 4),
            'W56': ([20, 24, 30, 36, 42, 48, 56], 4), 'V56': ([16, 20, 24, 30, 36, 42, 48, 56], 5), 'Q56': ([36, 42, 48, 56], 2)},
    'r4all': {'S16': ([16], 0), 'S20': ([20], 0), 'S24': ([24], 0), 'S30': ([30], 0), 'S36': ([36], 0), 'S42': ([42], 0),
              'S48': ([48], 0), 'S56': ([56], 0)},
}
RICH = dict(RICH_SETS['r2'])
X0S = (0.3, 0.5)


def frame(labels, eig):
    """Orthogonal U diagonalising the reference and the taper argument, and the angular eigenvalue of each column."""
    nb = len(labels); U = np.eye(nb); wl = np.zeros(nb)
    for i, (f, l) in enumerate(labels):
        if f in ('tau', 'B', 'E'):
            wl[i] = l * (l + 1)
    for f, (lam, V, idx) in eig.items():
        U[np.ix_(idx, idx)] = V; wl[list(idx)] = lam
    return U, wl


def logdiag(A):
    """Real part of the diagonal of the matrix logarithm, and the smallest real part of the eigenvalues.
    Hermitian kernels: eigh.  Side B's kernel is not Hermitian (filled zero modes), then the general
    eigen-decomposition is used, as in October's sideB_cov_analysis._logm_diag."""
    if np.linalg.norm(A - A.conj().T) < 1e-10 * np.linalg.norm(A):
        lam, Q = np.linalg.eigh(0.5 * (A + A.conj().T))
        return np.real(np.einsum('ik,k,ik->i', Q, np.log(lam), Q.conj())), float(lam.min())
    lam, Q = np.linalg.eig(A)
    return np.real(np.diag((Q * np.log(lam)) @ np.linalg.inv(Q))), float(np.min(lam.real))


def tapers(wl, w, Ls, x0):
    """Taper weights, shape (nL, nb), for angular eigenvalues wl at frequency w."""
    x = (wl[None, :] + w * w) / (Ls[:, None] ** 2)
    return np.asarray(hd.taper(x.ravel(), x0)).reshape(x.shape)


def sector(r, vr, conf, lg, Ls, om, ow):
    """All integrated pieces of one (conf, M): dict key -> x0 -> lists over L, plus diagnostics."""
    A0, Api = bc.AAP[conf]; gfun, Afun = bc.profile_funcs(conf)
    th, wq = hd.mapped_theta_grid(int(r['nth']), 2)
    aa = wa.assembled(r, vr, A0, Api, th, wq, gfun, Afun, keys=tuple(RICH), lcut=lg)
    lab = aa['labels']; M = r['M']; U, wl = frame(lab, aa['eig'])
    C = [i for i, (f, l) in enumerate(lab) if f in ('B', 's', 't') or (f == 'tau' and l >= 1)]
    extra = []
    if M == 0:
        extra = [lab.index(('tau', 0))] + ([lab.index(('E', 1))] if conf == 'DD' else [])
    full = extra + C
    UC = U[np.ix_(C, C)]; UF = U[np.ix_(full, full)]; wC = wl[C]; wF = wl[full]
    out = dict(M=M, nb=len(C), a={}, b={}, fullb={}, keff={}, diag={})
    cw = 0.5 / math.pi * ow
    for key in RICH:
        Fa = {x0: np.zeros(len(Ls)) for x0 in X0S}; Fb = {x0: np.zeros(len(Ls)) for x0 in X0S}; Ff = {x0: np.zeros(len(Ls)) for x0 in X0S}
        keff = []; mn = np.inf; offP = 0.0; herm = 0.0
        for iw, w in enumerate(om):
            K = aa['Kx'][key][iw]; P = aa['P'][iw]
            Pt = UC.T @ P[np.ix_(C, C)] @ UC; p = np.real(np.diag(Pt)).copy()
            offP = max(offP, float(np.linalg.norm(Pt - np.diag(p)) / np.linalg.norm(Pt)))
            KC = K[np.ix_(C, C)]; herm = max(herm, float(np.linalg.norm(KC - KC.conj().T) / np.linalg.norm(KC)))
            Kt = UC.T @ KC @ UC
            dK, m1 = logdiag(Kt); s = 1 / np.sqrt(p); dR, m2 = logdiag(s[:, None] * Kt * s[None, :]); mn = min(mn, m1)
            lp = np.log(p)
            if extra:
                dF, m3 = logdiag(UF.T @ K[np.ix_(full, full)] @ UF); mn = min(mn, m3)
                Se = wa.schur(K, extra, C); keff.append(float(np.abs(np.linalg.det(Se))))
            for x0 in X0S:
                W = tapers(wC, w, Ls, x0)
                Fa[x0] += cw[iw] * (W @ dR); Fb[x0] += cw[iw] * (W @ (dK - lp))
                if extra:
                    WF = tapers(wF, w, Ls, x0); ne = len(extra)
                    g = WF @ dF - W @ lp + WF[:, 0] * math.log(w * w)
                    if ne == 2:
                        g = g - 0.5 * (WF[:, 0] + WF[:, 1]) * math.log(6.0)
                    Ff[x0] += cw[iw] * g
        out['a'][key] = {str(x0): Fa[x0].tolist() for x0 in X0S}; out['b'][key] = {str(x0): Fb[x0].tolist() for x0 in X0S}
        if extra:
            out['fullb'][key] = {str(x0): Ff[x0].tolist() for x0 in X0S}; out['keff'][key] = keff
        out['diag'][key] = dict(mineig=mn, offdiagP=offP, herm=herm)
    return out


def main():
    raw, pre, lg = sys.argv[1], sys.argv[2], int(sys.argv[3])
    Lmax = float(sys.argv[4]) if len(sys.argv) > 4 else math.floor(4 * math.sqrt(lg * (lg + 1))) / 4
    sets = sys.argv[5] if len(sys.argv) > 5 else (pre if pre in RICH_SETS else 'r2')
    RICH.clear(); RICH.update(RICH_SETS[sets]); tag = '' if sets == pre or (sets == 'r2' and pre not in RICH_SETS) else '_' + sets
    Ls = np.arange(4.0, min(Lmax, 16.5) + 1e-9, 0.25)
    ld = lambda tag: pickle.load(open(os.path.join(raw, f'k_{tag}.pkl'), 'rb'))[0]
    vr = wa.VacRef([ld(f'{pre}_vac_M0'), ld(f'{pre}_vac_M1')]); wa.RICH.update(RICH)
    res = dict(prefix=pre, lg=lg, L=Ls.tolist(), x0=list(X0S), keys=list(RICH), vac_chk={k: float(v) for k, v in vr.chk.items()} if isinstance(vr.chk, dict) else float(vr.chk))
    t0 = time.time()
    for conf in ('DD', 'D1A', 'D1B'):
        res[conf] = {}
        for M in range(-1, 17):
            fn = os.path.join(raw, f'k_{pre}_{conf}_M{M}.pkl')
            if not os.path.exists(fn) or abs(M) > lg:
                continue
            r = ld(f'{pre}_{conf}_M{M}'); om = np.asarray(r['omegas']); ow = np.asarray(r['weights'])
            res[conf][str(M)] = sector(r, vr, conf, lg, Ls, om, ow)
            print(conf, M, 'nb', res[conf][str(M)]['nb'], 'mineig', '%.2e' % res[conf][str(M)]['diag'][next(iter(RICH))]['mineig'], '%.0f s' % (time.time() - t0), flush=True)
        res['omega'] = om.tolist(); res['weights'] = ow.tolist()
    fn = os.path.join(bc.HERE, '..', 'data', f'c02_tables_{pre}_lg{lg}{tag}.json')
    json.dump(res, open(fn, 'w')); print('wrote', fn)


if __name__ == '__main__':
    main()

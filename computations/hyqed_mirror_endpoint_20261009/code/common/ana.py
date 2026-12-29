
import numpy as np, math, pickle
import hyqed_determinant as hd, sideB_det as sd
from scipy.interpolate import CubicSpline

def load_res(tag, M):
    return pickle.load(open(f'res_{tag}_M{M}.pkl', 'rb'))[0]

def P0_exact_l(l, w):
    """vacuum pairing kernel at (possibly non-integer) l >= 0 (l=0 continued)."""
    w = np.asarray(w, float)
    if abs(l) < 1e-12:
        z = 1j * w / 2
        return np.real(np.exp(hd.sp.loggamma(1 + z) + hd.sp.loggamma(1 - z) - hd.sp.loggamma(0.5 + z) - hd.sp.loggamma(0.5 - z)) / 4.0)
    return hd.vac_D(l, w)

def leff(lam):
    return -0.5 + np.sqrt(np.maximum(lam, -0.25) + 0.25)

def P0_lam(lam, w):
    return P0_exact_l(float(leff(lam)), w)

def Ktau_exact(l, w):
    w = np.asarray(w, float); L2 = l * (l + 1)
    return L2 * hd.calD(l, w)

def KB_exact(l, w):
    w = np.asarray(w, float)
    return (l * l + w ** 2) * hd.calD(l - 1, w)

class VacCache:
    def __init__(self, tag='vac', Ms=(-1, 1)):
        self.diag = {}
        for M in Ms:
            r = load_res(tag, M)
            self.Lams, self.om = r['Lams'], r['omegas']
            for i, (f, l) in enumerate(r['labels']):
                key = ('p' if f in ('s', 't') else f, int(round(l)))
                d = r['K'][:, :, i, i]
                if key in self.diag:
                    self.chk = max(getattr(self, 'chk', 0.0), float(np.max(np.abs(d - self.diag[key]))))
                else:
                    self.diag[key] = d
        lp = sorted(l for (f, l) in self.diag if f == 'p')
        self.lp = np.array(lp, float)
        # C^Lam(l, w) = P0^Lam - P0 for pairing, splined in l (per Lam, w)
        C = np.array([np.real(self.diag[('p', l)]) - P0_exact_l(l, self.om)[None, :] for l in lp])  # (nl, nL, nw)
        self.Cspl = CubicSpline(self.lp, C, axis=0)
    def Cp(self, lam):
        return self.Cspl(float(leff(lam)))          # (nL, nw)

def reference(X, vc, A0, Api, gfun=None, Afun=None, theta=None, wq=None):
    """Build per-basis reference: returns dict with P (nw, nb, nb), PL (nL, nw, nb, nb), Wfun(L) -> (nw, nb, nb),
    and pairing eigen-data per field."""
    pass

def build_reference(labels, M, vc, A0, Api, theta, wq, gfun=None, Afun=None):
    om = vc.om; nL = len(vc.Lams); nw = om.size; nb = len(labels)
    P = np.zeros((nw, nb, nb)); PL = np.zeros((nL, nw, nb, nb))
    eig = {}
    lamvec = np.zeros(nb)      # 'covariant eigenvalue' for diagonal taper of gauge fields
    blocks = {}
    for i, (f, l) in enumerate(labels):
        if f == 'tau':
            P[:, i, i] = Ktau_exact(int(l), om); PL[:, :, i, i] = np.real(vc.diag[('tau', int(l))])
        elif f == 'B':
            P[:, i, i] = KB_exact(int(l), om); PL[:, :, i, i] = np.real(vc.diag[('B', int(l))])
        else:
            blocks.setdefault(f, []).append(i)
    for f, idx in blocks.items():
        ls, Dm = sd.laplacian_pair(M, labels[idx[-1]][1], theta, wq, A0, Api, gfun, Afun, fld=f)
        assert len(ls) == len(idx) and np.allclose(ls, [labels[i][1] for i in idx])
        lam, V = np.linalg.eigh(Dm)
        eig[f] = (lam, V, idx)
        Pd = np.array([P0_lam(x, om) for x in lam])               # (k, nw)
        Cd = np.array([vc.Cp(x) for x in lam])                     # (k, nL, nw)
        ii = np.ix_(idx, idx)
        for iw in range(nw):
            P[iw][ii] = (V * Pd[:, iw]) @ V.T
            for iL in range(nL):
                PL[iL, iw][ii] = (V * (Pd[:, iw] + Cd[:, iL, iw])) @ V.T
    return P, PL, eig

def richardson(DL, Lams, subset, nterms):
    x = 1.0 / np.asarray(Lams, float)
    sel = [Lams.index(L) for L in subset]
    X = np.stack([x[sel] ** k for k in range(nterms + 1)], 1)
    Wt = np.linalg.pinv(X)[0]
    return np.tensordot(Wt, DL[sel], axes=1)

def taper_mats(labels, eig, om, L, x0):
    nb = len(labels); nw = om.size
    Wm = np.zeros((nw, nb, nb))
    for i, (f, l) in enumerate(labels):
        if f in ('tau', 'B'):
            Wm[:, i, i] = hd.taper((l * (l + 1) + om ** 2) / L ** 2, x0)
    for f, (lam, V, idx) in eig.items():
        ii = np.ix_(idx, idx)
        for iw in range(nw):
            Wm[iw][ii] = (V * hd.taper((lam + om[iw] ** 2) / L ** 2, x0)) @ V.T
    return Wm

def relative_part(K, P, labels, eig, om, Ls, x0):
    """F_rel(w; L) = Re Tr[W log(P^-1/2 K P^-1/2)] for each L. K, P: (nw, nb, nb)."""
    nw = om.size
    out = np.zeros((len(Ls), nw)); herm = 0.0; mineig = np.inf; maxim = 0.0
    for iw in range(nw):
        ev, U = np.linalg.eigh(P[iw])
        Pm = (U / np.sqrt(ev)) @ U.T
        R = Pm @ K[iw] @ Pm
        herm = max(herm, np.linalg.norm(R - R.conj().T) / np.linalg.norm(R))
        if np.linalg.norm(R - R.conj().T) < 1e-10 * np.linalg.norm(R):
            Rh = 0.5 * (R + R.conj().T)
            lam, Q = np.linalg.eigh(Rh)
            mineig = min(mineig, lam.min())
            logR = (Q * np.log(lam)) @ Q.conj().T
        else:
            lam, Q = np.linalg.eig(R)
            mineig = min(mineig, np.min(lam.real)); maxim = max(maxim, np.max(np.abs(lam.imag)))
            logR = (Q * np.log(lam)) @ np.linalg.inv(Q)
        for iL, L in enumerate(Ls):
            Wm = taper_mats(labels, eig, om[iw:iw + 1], L, x0)[0]
            out[iL, iw] = np.real(np.trace(Wm @ logR))
    return out, dict(herm=herm, mineig_R=mineig, max_imag_eig=maxim)

def reference_part(M, A0, Api, om, Ls, x0, lmax_ref, theta, wq, gfun=None, Afun=None):
    """F_ref(w; L) = sum_fields [sum_k W(lam_k+w^2) log P0(lam_k) - vacuum sum]."""
    out = np.zeros((len(Ls), om.size))
    for f in ('s', 't'):
        ls, Dm = sd.laplacian_pair(M, lmax_ref, theta, wq, A0, Api, gfun, Afun, fld=f)
        lam = np.linalg.eigvalsh(Dm)
        l0, D0 = sd.laplacian_pair(M, lmax_ref, theta, wq, 0.0, 0.0, None, None, fld=f)
        lam0 = np.diag(D0)
        for iL, L in enumerate(Ls):
            assert lam.max() > 1.1 * (L * L) and lam0.max() > 1.1 * L * L
            for (lv, sg) in ((lam, 1.0), (lam0, -1.0)):
                for x in lv:
                    if x >= L * L:
                        continue
                    W = hd.taper((x + om ** 2) / L ** 2, x0)
                    out[iL] += sg * W * np.log(P0_lam(x, om))
    return out


RICH_SETS = {'A': ([10, 12, 14, 16, 20], 3), 'B': ([8, 10, 12, 14, 16, 20], 4), 'C': ([12, 14, 16, 20], 2), 'D': ([8, 10, 12, 14, 16, 20], 3)}

def assemble_M(tags, M, vc, A0, Api, theta, wq, gfun=None, Afun=None, Ls=(2,3,4,5,6,7,8), x0s=(0.3, 0.5), rich='A', return_K=False):
    rs = [load_res(t, M) for t in tags]
    labels = rs[0]['labels']
    for r in rs[1:]:
        assert r['labels'] == labels
    KL = sum(r['K'] for r in rs)
    Lams = rs[0]['Lams']; om = rs[0]['omegas']
    P, PL, eig = build_reference(labels, M, vc, A0, Api, theta, wq, gfun, Afun)
    DL = KL - PL[:, :, :, :]
    out = dict(M=M, labels=labels)
    Ks = {}
    for key in (rich if isinstance(rich, (list, tuple)) else [rich]):
        sub, nt = RICH_SETS[key]
        D = richardson(DL, Lams, sub, nt)
        Ks[key] = P + D
    out['Ks'] = Ks if return_K else None
    out['Frel'] = {}
    out['diag'] = {}
    for key, K in Ks.items():
        for x0 in x0s:
            F, dg = relative_part(K, P, labels, eig, om, list(Ls), x0)
            out['Frel'][(key, x0)] = F
            out['diag'][key] = dg
    # Hermitian part min eigenvalue of the Coulomb kernel itself (stability)
    K0 = Ks[list(Ks)[0]]
    out['mineig_K'] = float(min(np.linalg.eigvalsh(0.5 * (K0[i] + K0[i].conj().T))[0] for i in range(om.size)))
    out['P'] = P if return_K else None
    out['eig'] = eig if return_K else None
    return out

def delta_from(Mres, weights, om_w, Ls, key, x0):
    tot = np.zeros(len(Ls))
    for M, r in Mres.items():
        tot += 0.5 * weights[M] * (r['Frel'][(key, x0)] @ om_w) / math.pi
    return tot

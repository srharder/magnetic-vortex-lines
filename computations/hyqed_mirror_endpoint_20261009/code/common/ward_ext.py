r"""
ward_ext.py  --  extension of the covariant O(N^0) engine for audit items 1 and 7d
==================================================================================
New code only; it imports the engine modules sideB_det and hyqed_determinant unchanged.

* make_basis_full(M, lmax, theta, A0, Api, fields, tau0, Esel)
      natural fluctuation basis of sideB_det.make_basis_nat, but (i) a_tau at l = 0 (M = 0) is
      KEPT when tau0=True and (ii) longitudinal E modes can be included (all, or a subset Esel of l).
      With fields=('tau','B','s','t') and tau0=False it is identical to make_basis_nat
      (production Coulomb basis); with fields=('tau','E','B','s','t') and tau0=False it is the
      basis of the stored Ward test.
* bubble_exact(sec, M, rf, omegas, Lams, ...)
      the kernel of sideB_det.bubble4 (same pair selection, pruning, zero-mode weights, regulator
      R(E_a)R(E_b)), but the frequency factor h_ab(-w) is evaluated EXACTLY at each requested w
      (no Chebyshev interpolation in eps), including w = 0 (static Hessian): hR = -(c1+c2)/eps,
      hI = 0.  Zero-zero pairs: (c1-c2)/w (principal value); at w = 0 they must vanish (checked).
* worker_full_part(task)
      subprocess worker: task keys fn_X, M, lmax, A0, Api, Lams, omegas, emax, fields, tau0, Esel,
      mode ('cheb' -> sideB_det.bubble4 | 'exact' -> bubble_exact), mlist (fermion sectors), tag.
      Output format = sideB_det.worker_raw (labels, K (nL, nw, nb, nb) complex, ...), so parts are
      merged with sideA_cov_det_ext.merge_parts.
"""
import os
import math
import time
import numpy as np

import hyqed_determinant as hd
import sideB_det as sd


# ----------------------------------------------------------------------------- bases
def make_basis_full(M, lmax, theta, A0, Api, fields=('tau', 'E', 'B', 's', 't'), tau0=True, Esel=None,
                    lmax_gauge=None):
    x = np.cos(theta)
    out = []
    lg = int(lmax if lmax_gauge is None else lmax_gauge)
    for fld in fields:
        if fld in ('tau', 'E', 'B'):
            b = hd.fluct_basis(M, lg, theta, (fld,), 0)
            if fld == 'tau' and not tau0:
                b = [bb for bb in b if bb[1] != 0]
            if fld == 'E' and Esel is not None:
                b = [bb for bb in b if bb[1] in Esel]
            out += b
        elif fld in ('s', 't'):
            a_s, a_t, bb = sd.natural_ab(M, A0, Api)
            a = a_s if fld == 's' else a_t
            lmin = max(abs(a), abs(bb))
            ls = np.arange(lmin, lmax + 0.75, 1.0)
            if ls.size == 0:
                continue
            d = hd.wigner_d_table(ls, a, bb, x=x)
            for i, l in enumerate(ls):
                Nl = math.sqrt((2 * l + 1) / (4 * math.pi))
                out.append((fld, float(l), [(hd.V_S if fld == 's' else hd.V_T, Nl * d[i])]))
        else:
            raise ValueError(fld)
    return out




def ghat_fast(Ua, Ub, F, used, nbas):
    """Same contraction as sideB_det.ghat_pair, organised as BLAS-3 products:
    G[ip,b,a] = sum_{s,t} R_v[s,t] sum_x (F_v[ip,x] Ub[b,x,s]) Ua[a,x,t]."""
    na, nx, _ = Ua.shape
    nbm = Ub.shape[0]
    G = np.zeros((nbas, nbm, na))
    UaT = [np.ascontiguousarray(Ua[:, :, t].T) for t in range(4)]        # (nx, na)
    Ubs = [np.ascontiguousarray(Ub[:, :, s]) for s in range(4)]          # (nbm, nx)
    for v, rows in used.items():
        if rows.size == 0:
            continue
        R = sd.RV[v][1]
        A = F[v][rows]                                                   # (nr, nx)
        acc = np.zeros((rows.size * nbm, na))
        for s in range(4):
            ts = np.nonzero(R[s])[0]
            if ts.size == 0:
                continue
            Bs = (A[:, None, :] * Ubs[s][None, :, :]).reshape(rows.size * nbm, nx)
            for t in ts:
                acc += R[s, t] * (Bs @ UaT[t])
        G[rows] += acc.reshape(rows.size, nbm, na)
    return G



def sel_matrix_elements(Ua, Ub, Ea, Eb, bi, ai, F, used, nbas):
    """Ghat[:, p] for the selected pairs p = (bi[p], ai[p]) of one sector pair, evaluated with
    sideB_det.ghat_pair on the two opposite-sign blocks only ((E_a >= 0, E_b <= 0) and the rest,
    which has E_a <= 0, E_b >= 0): about half the work of the full block used by bubble4."""
    Gp = np.empty((nbas, bi.size))
    s1 = (Ea[ai] >= 0) & (Eb[bi] <= 0)
    for mask in (s1, ~s1):
        if not mask.any():
            continue
        a_i, b_i = ai[mask], bi[mask]
        ua_, ub_ = np.unique(a_i), np.unique(b_i)
        Gb = sd.ghat_pair(np.asarray(Ua[ua_]), np.asarray(Ub[ub_]), F, used, nbas)
        Gp[:, mask] = Gb[:, np.searchsorted(ub_, b_i), np.searchsorted(ua_, a_i)]
    return Gp

# ----------------------------------------------------------------------------- exact-frequency bubble
def bubble_exact(sec, M, basis_rf, omegas, Lams, emax=None, rcut=1e-13, gtol=1e-9, chunk=6000,
                 occ_override=None, gprune=1e-11, force=None):
    """Same kernel as sideB_det.bubble4 with the frequency factors evaluated exactly at `omegas`
    (any w >= 0, w = 0 allowed).  Returns KR, KI (nL, nw, nb, nb), stats."""
    ph, eta, F, used = basis_rf
    nbas = ph.size
    iu = np.triu_indices(nbas)
    npk = iu[0].size
    om = np.asarray(omegas, float)
    Lams = list(Lams)
    nL, nw = len(Lams), om.size
    KRp = np.zeros((nL, npk, nw)); KIp = np.zeros((nL, npk, nw))
    E2cut = [-2.0 * Lam ** 2 * math.log(rcut) for Lam in Lams]
    stats = dict(npairs=0, ngroups=0, direct_sectors=0, group_sectors=0, zz_pairs=0)
    for m, (Ea, Ua, oa) in sec.sectors.items():
        if (m + M) not in sec.sectors:
            continue
        Eb, Ub, ob = sec.sectors[m + M]
        if emax is not None:
            ka, kb = np.abs(Ea) <= emax, np.abs(Eb) <= emax
            Ea, Ua, oa, Eb, Ub, ob = Ea[ka], Ua[ka], oa[ka], Eb[kb], Ub[kb], ob[kb]
        if Ea.size == 0 or Eb.size == 0:
            continue
        if occ_override is not None:
            oa = np.where(Ea == 0, occ_override.get(m, 0.5), np.nan)
            ob = np.where(Eb == 0, occ_override.get(m + M, 0.5), np.nan)
        pa, ma = sd._weights(Ea, oa)
        pb, mb = sd._weights(Eb, ob)
        w1 = pa[None, :] * mb[:, None]
        w2 = ma[None, :] * pb[:, None]
        E2m = Eb[:, None] ** 2 + Ea[None, :] ** 2
        sel = ((w1 + w2) > 0) & (E2m < max(E2cut))
        bi, ai = np.nonzero(sel)
        if bi.size == 0:
            continue
        Gp = sel_matrix_elements(Ua, Ub, Ea, Eb, bi, ai, F, used, nbas)
        gmax = np.max(np.abs(Gp), axis=0)
        ok = gmax > gprune * max(gmax.max(), 1e-300)
        bi, ai, Gp = bi[ok], ai[ok], Gp[:, ok]
        if bi.size == 0:
            continue
        stats['npairs'] += bi.size
        aa, ab = np.abs(Ea[ai]), np.abs(Eb[bi])
        c1, c2 = w1[bi, ai], w2[bi, ai]
        e = aa + ab
        E2 = aa ** 2 + ab ** 2
        zz = e == 0
        if zz.any():
            stats['zz_pairs'] += int(zz.sum())
            Gz = Gp[:, zz]
            Az = (Gz * (c1[zz] - c2[zz])) @ Gz.T
            if np.any(om == 0):
                assert np.max(np.abs(Az)) == 0.0, 'zero-zero pairs with c1 != c2 at w = 0'
            inv = np.where(om > 0, 1.0 / np.where(om > 0, om, 1.0), 0.0)
            KIp += (Az[iu])[None, :, None] * inv[None, None, :]
            nz = ~zz
            Gp, aa, ab, c1, c2, e, E2 = Gp[:, nz], aa[nz], ab[nz], c1[nz], c2[nz], e[nz], E2[nz]
            if e.size == 0:
                continue
        key = (np.round(aa / gtol).astype(np.int64) * 1000003 + np.round(ab / gtol).astype(np.int64)) * 4096 \
            + np.round(c1 * 63).astype(np.int64) * 64 + np.round(c2 * 63).astype(np.int64)
        order = np.argsort(key, kind='stable')
        ks = key[order]
        starts = np.concatenate([[0], np.nonzero(np.diff(ks))[0] + 1])
        ng = starts.size
        npr = e.size
        stats['ngroups'] += ng
        use_groups = (force == 'groups') or (force is None and ng < 0.35 * npr)
        if use_groups:
            stats['group_sectors'] += 1
            Gs = Gp[:, order]
            Ag = np.empty((npk, ng))
            for s0 in range(0, ng, max(1, chunk // 4)):
                g1 = min(ng, s0 + max(1, chunk // 4))
                p0 = starts[s0]; p1 = starts[g1] if g1 < ng else npr
                Y = sd._packed_products(Gs[:, p0:p1])
                Ag[:, s0:g1] = np.add.reduceat(Y, starts[s0:g1] - p0, axis=1)
            og = order[starts]
            ge, gE2, g1_, g2_ = e[og], E2[og], c1[og], c2[og]
            den = 1.0 / (ge[:, None] ** 2 + om[None, :] ** 2)
            fR = -ge[:, None] * den; fI = om[None, :] * den
            for iL, Lam in enumerate(Lams):
                okr = gE2 < E2cut[iL]
                if not okr.any():
                    continue
                r = np.exp(-0.5 * gE2[okr] / Lam ** 2)
                A = Ag[:, okr]
                KRp[iL] += A @ (((g1_ + g2_)[okr] * r)[:, None] * fR[okr])
                KIp[iL] += A @ (((g1_ - g2_)[okr] * r)[:, None] * fI[okr])
        else:
            stats['direct_sectors'] += 1
            o2 = np.argsort(E2)
            Gp, e, E2, c1, c2 = Gp[:, o2], e[o2], E2[o2], c1[o2], c2[o2]
            nmax = [int(np.searchsorted(E2, c)) for c in E2cut]
            den = 1.0 / (e[:, None] ** 2 + om[None, :] ** 2)            # (npr, nw)
            fR = -e[:, None] * den
            fI = om[None, :] * den
            for s0 in range(0, npr, chunk):
                s1 = min(npr, s0 + chunk)
                Y = sd._packed_products(Gp[:, s0:s1])
                for iL, Lam in enumerate(Lams):
                    n1 = min(s1, nmax[iL]) - s0
                    if n1 <= 0:
                        continue
                    sl = slice(s0, s0 + n1)
                    r = np.exp(-0.5 * E2[sl] / Lam ** 2)
                    Wm = np.concatenate([fR[sl] * ((c1[sl] + c2[sl]) * r)[:, None],
                                         fI[sl] * ((c1[sl] - c2[sl]) * r)[:, None]], 1)
                    Bc = Y[:, :n1] @ Wm
                    KRp[iL] += Bc[:, :nw]
                    KIp[iL] += Bc[:, nw:]
    KR = np.zeros((nL, nw, nbas, nbas)); KI = np.zeros((nL, nw, nbas, nbas))
    for iL in range(nL):
        T = KRp[iL].T
        KR[iL][:, iu[0], iu[1]] = T; KR[iL][:, iu[1], iu[0]] = T
        T = KIp[iL].T
        KI[iL][:, iu[0], iu[1]] = T; KI[iL][:, iu[1], iu[0]] = T
    return KR, KI, stats


# ----------------------------------------------------------------------------- Chebyshev bubble (production path)
# verbatim copy of sideB_det.bubble4 except for the matrix-element call (sel_matrix_elements)
def bubble4_split(sec, M, basis_rf, omegas, Lams, emax=None, rcut=1e-13, gtol=1e-9, ncheb=None,
            logrange=None, chunk=6000, force=None, zero_filter=None, occ_override=None, gprune=1e-11):
    """Optimised bubble3 (identical output): matrix elements only for selected pairs, group sums
    by np.add.reduceat on packed products, Chebyshev path restricted per Lambda to pairs with
    r > rcut (pairs sorted by E_a^2 + E_b^2)."""
    ph, eta, F, used = basis_rf
    nbas = ph.size
    iu = np.triu_indices(nbas)
    npk = iu[0].size
    om = np.asarray(omegas, float)
    Lams = list(Lams)
    nL, nw = len(Lams), om.size
    KRp = np.zeros((nL, npk, nw)); KIp = np.zeros((nL, npk, nw))
    if logrange is None:
        Emx = max(float(np.max(np.abs(E))) for (E, U, o) in sec.sectors.values())
        if emax is not None:
            Emx = min(Emx, emax)
        logrange = (math.log(0.5), math.log(2.05 * Emx + 1.0))
    if ncheb is None:
        ncheb = int(np.ceil(12 + 6.2 * (logrange[1] - logrange[0])))
    un, wb = sd._cheb_nodes(logrange[0], logrange[1], ncheb)
    en = np.exp(un)
    denn = 1.0 / (en[:, None] ** 2 + om[None, :] ** 2)
    fRn = -en[:, None] * denn
    fIn = om[None, :] * denn
    BR = np.zeros((nL, npk, ncheb)); BI = np.zeros((nL, npk, ncheb))
    Lmax = max(Lams)
    E2cut = [-2.0 * Lam ** 2 * math.log(rcut) for Lam in Lams]
    stats = dict(npairs=0, ngroups=0, cheb_sectors=0, group_sectors=0)
    for m, (Ea, Ua, oa) in sec.sectors.items():
        if (m + M) not in sec.sectors:
            continue
        Eb, Ub, ob = sec.sectors[m + M]
        if emax is not None:
            ka, kb = np.abs(Ea) <= emax, np.abs(Eb) <= emax
            Ea, Ua, oa, Eb, Ub, ob = Ea[ka], Ua[ka], oa[ka], Eb[kb], Ub[kb], ob[kb]
        if Ea.size == 0 or Eb.size == 0:
            continue
        if occ_override is not None:
            oa = np.where(Ea == 0, occ_override.get(m, 0.5), np.nan)
            ob = np.where(Eb == 0, occ_override.get(m + M, 0.5), np.nan)
        pa, ma = sd._weights(Ea, oa)
        pb, mb = sd._weights(Eb, ob)
        w1 = pa[None, :] * mb[:, None]
        w2 = ma[None, :] * pb[:, None]
        E2m = Eb[:, None] ** 2 + Ea[None, :] ** 2
        sel = ((w1 + w2) > 0) & (E2m < max(E2cut))
        if zero_filter is not None:
            zpair = (Ea[None, :] == 0) | (Eb[:, None] == 0)
            sel &= (~zpair) if zero_filter == 'nozero' else zpair
        bi, ai = np.nonzero(sel)
        if bi.size == 0:
            continue
        Gp = sel_matrix_elements(Ua, Ub, Ea, Eb, bi, ai, F, used, nbas)
        gmax = np.max(np.abs(Gp), axis=0)
        ok = gmax > gprune * max(gmax.max(), 1e-300)
        bi, ai, Gp = bi[ok], ai[ok], Gp[:, ok]
        if bi.size == 0:
            continue
        stats['npairs'] += bi.size
        aa, ab = np.abs(Ea[ai]), np.abs(Eb[bi])
        c1, c2 = w1[bi, ai], w2[bi, ai]
        e = aa + ab
        E2 = aa ** 2 + ab ** 2
        zz = e == 0
        if zz.any():
            Gz = Gp[:, zz]
            Az = (Gz * (c1[zz] - c2[zz])) @ Gz.T
            KIp += (Az[iu])[None, :, None] * (1.0 / om)[None, None, :]
            nz = ~zz
            Gp, aa, ab, c1, c2, e, E2 = Gp[:, nz], aa[nz], ab[nz], c1[nz], c2[nz], e[nz], E2[nz]
            if e.size == 0:
                continue
        key = (np.round(aa / gtol).astype(np.int64) * 1000003 + np.round(ab / gtol).astype(np.int64)) * 4096 \
            + np.round(c1 * 63).astype(np.int64) * 64 + np.round(c2 * 63).astype(np.int64)
        order = np.argsort(key, kind='stable')
        ks = key[order]
        starts = np.concatenate([[0], np.nonzero(np.diff(ks))[0] + 1])
        ng = starts.size
        npr = e.size
        stats['ngroups'] += ng
        use_groups = (force == 'groups') or (force is None and ng < 0.35 * npr)
        if use_groups:
            stats['group_sectors'] += 1
            Gs = Gp[:, order]
            Ag = np.empty((npk, ng))
            for s0 in range(0, ng, max(1, chunk // 4)):
                g1 = min(ng, s0 + max(1, chunk // 4))
                p0 = starts[s0]; p1 = starts[g1] if g1 < ng else npr
                Y = sd._packed_products(Gs[:, p0:p1])
                Ag[:, s0:g1] = np.add.reduceat(Y, starts[s0:g1] - p0, axis=1)
            og = order[starts]
            ge, gE2, g1_, g2_ = e[og], E2[og], c1[og], c2[og]
            den = 1.0 / (ge[:, None] ** 2 + om[None, :] ** 2)
            fR = -ge[:, None] * den; fI = om[None, :] * den
            for iL, Lam in enumerate(Lams):
                okr = gE2 < E2cut[iL]
                if not okr.any():
                    continue
                r = np.exp(-0.5 * gE2[okr] / Lam ** 2)
                A = Ag[:, okr]
                KRp[iL] += A @ (((g1_ + g2_)[okr] * r)[:, None] * fR[okr])
                KIp[iL] += A @ (((g1_ - g2_)[okr] * r)[:, None] * fI[okr])
        else:
            stats['cheb_sectors'] += 1
            o2 = np.argsort(E2)
            Gp, e, E2, c1, c2 = Gp[:, o2], e[o2], E2[o2], c1[o2], c2[o2]
            u = np.log(e)
            assert u.min() >= logrange[0] - 1e-12 and u.max() <= logrange[1] + 1e-12, (e.min(), e.max())
            Lg = sd._lagrange_matrix(un, wb, u)
            nmax = [int(np.searchsorted(E2, c)) for c in E2cut]
            for s0 in range(0, npr, chunk):
                s1 = min(npr, s0 + chunk)
                Y = sd._packed_products(Gp[:, s0:s1])
                for iL, Lam in enumerate(Lams):
                    n1 = min(s1, nmax[iL]) - s0
                    if n1 <= 0:
                        continue
                    sl = slice(s0, s0 + n1)
                    r = np.exp(-0.5 * E2[sl] / Lam ** 2)
                    W = np.concatenate([Lg[sl] * ((c1[sl] + c2[sl]) * r)[:, None],
                                        Lg[sl] * ((c1[sl] - c2[sl]) * r)[:, None]], 1)
                    Bc = Y[:, :n1] @ W
                    BR[iL] += Bc[:, :ncheb]
                    BI[iL] += Bc[:, ncheb:]
    for iL in range(nL):
        KRp[iL] += BR[iL] @ fRn
        KIp[iL] += BI[iL] @ fIn
    KR = np.zeros((nL, nw, nbas, nbas)); KI = np.zeros((nL, nw, nbas, nbas))
    for iL in range(nL):
        T = KRp[iL].T
        KR[iL][:, iu[0], iu[1]] = T; KR[iL][:, iu[1], iu[0]] = T
        T = KIp[iL].T
        KI[iL][:, iu[0], iu[1]] = T; KI[iL][:, iu[1], iu[0]] = T
    return KR, KI, stats


# ----------------------------------------------------------------------------- subprocess worker
class _SubDict(dict):
    def __init__(self, full, sel):
        super().__init__(full)
        self._sel = set(sel)

    def items(self):
        return [(m, v) for m, v in super().items() if m in self._sel]


def worker_full_part(task):
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ.setdefault(v, '1')
    t0 = time.time()
    X = sd._load(task['fn_X'])
    Xall = X
    if task.get('mlist') is not None:
        X = sd.Sectors(X.theta, X.wq, _SubDict(X.sectors, task['mlist']))
    M = task['M']
    basis = make_basis_full(M, task['lmax'], X.theta, task['A0'], task['Api'],
                            fields=tuple(task.get('fields', ('tau', 'E', 'B', 's', 't'))),
                            tau0=task.get('tau0', True), Esel=task.get('Esel'), lmax_gauge=task.get('lmax_gauge'))
    rf = sd.basis_real_form(basis, X.wq)
    npk = len(basis) * (len(basis) + 1) // 2
    oo = task.get('occ_override')
    oo = {int(m): float(o) for m, o in oo} if oo else None
    mode = task.get('mode', 'cheb')
    if mode == 'cheb':
        # logrange / ncheb from ALL sectors, exactly as the unsplit production call
        Emx = max(float(np.max(np.abs(E))) for (E, U, o) in Xall.sectors.values())
        if task.get('emax') is not None:
            Emx = min(Emx, task['emax'])
        logrange = (math.log(0.5), math.log(2.05 * Emx + 1.0))
        KR, KI, st = bubble4_split(X, M, rf, task['omegas'], task['Lams'], emax=task.get('emax'), chunk=sd._chunk_for(npk),
                                occ_override=oo, logrange=logrange)
    else:
        KR, KI, st = bubble_exact(X, M, rf, task['omegas'], task['Lams'], emax=task.get('emax'),
                                  chunk=sd._chunk_for(npk), occ_override=oo)
    K = sd.assemble(KR, KI, rf)
    return dict(M=M, tag=task.get('tag'), labels=[(b[0], b[1]) for b in basis], K=K, stats=st,
                Lams=list(task['Lams']), omegas=np.asarray(task['omegas']), lmax=task['lmax'],
                A0=task['A0'], Api=task['Api'], zero_filter=None, occ_override=task.get('occ_override'),
                mlist=task.get('mlist'), with_E=('E' in task.get('fields', ('tau', 'E', 'B', 's', 't'))),
                tau0=task.get('tau0', True), mode=mode, time=time.time() - t0)

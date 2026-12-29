"""sideB_cov_det_ext: kernel workers for the Side B (|q_M| = 3/2) covariant-scheme rebuild.

Adapted from common/sideA_cov_det_ext.py (m-partitioned worker) and from the Ward track's
common/ward_ext.py (make_basis_full, sel_matrix_elements, bubble4_split, bubble_exact):

* make_basis_full(M, lmax, theta, A0, Api, fields, tau0, Esel)   [verbatim from ward_ext]
      natural basis of sideB_det.make_basis_nat; a_tau(l=0, M=0) kept if tau0=True, E modes optional.
      fields=('tau','B','s','t'), tau0=False is identical to make_basis_nat (production Coulomb basis).
* bubble4B  = ward_ext.bubble4_split (= sideB_det.bubble4 with the matrix elements computed on the two
      opposite-sign blocks only; reproduces bubble4 to 1e-25) with ONE change: the zero-zero (eps = 0)
      principal-value term (c1 - c2) G G / w is set to 0 at a w = 0 node instead of dividing by zero,
      and its residue matrix is returned in stats['zz_residue_packed'] (must vanish for a finite
      static kernel; for Side B's filling the M = +-1 pairs 0->+1 and -1->0 cancel by T').
      For w > 0 the arithmetic is bitwise that of bubble4_split.
* bubble_exactB = ward_ext.bubble_exact (exact frequency factors, w = 0 allowed; cheap for few w),
      with the same zero-zero treatment (the ward_ext assertion Az == 0 at w = 0 replaced by the
      recorded residue, so that cancelling pairs are allowed).
* worker_rawB_part(task): task keys fn_X, M, lmax, A0, Api, Lams, omegas, emax, fields, tau0, Esel,
      lmax_gauge, mode ('cheb' | 'exact'), zero_filter, occ_override, mlist, tag.
      Output = sideB_det.worker_raw format (labels, K (nL, nw, nb, nb) complex, ...); parts are merged
      with merge_parts (sums K and the zero-zero residue exactly).
"""
import os
import math
import time
import numpy as np

import hyqed_determinant as hd
import sideB_det as sd
from sideA_cov_det_ext import partition_m, _SubDict


# ----------------------------------------------------------------------------- bases (ward_ext)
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


# ----------------------------------------------------------------------------- exact-frequency bubble (ward_ext.bubble_exact, w=0 PV change)
def bubble_exactB(sec, M, basis_rf, omegas, Lams, emax=None, rcut=1e-13, gtol=1e-9, chunk=6000,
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
    zzres = np.zeros(npk)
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
            zzres += Az[iu]                     # residue of the 1/w pole (PV); w = 0 node gets 0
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
    stats['zz_residue_maxabs'] = float(np.max(np.abs(zzres))) if npk else 0.0
    stats['zz_residue_packed'] = zzres
    return KR, KI, stats



# ----------------------------------------------------------------------------- Chebyshev bubble (ward_ext.bubble4_split, w=0 PV change)
def bubble4B(sec, M, basis_rf, omegas, Lams, emax=None, rcut=1e-13, gtol=1e-9, ncheb=None,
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
    zzres = np.zeros(npk)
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
            zzres += Az[iu]                     # residue of the 1/w pole (PV); w = 0 node gets 0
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
    stats['zz_residue_maxabs'] = float(np.max(np.abs(zzres))) if npk else 0.0
    stats['zz_residue_packed'] = zzres
    return KR, KI, stats




# ----------------------------------------------------------------------------- subprocess worker
def worker_rawB_part(task):
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ.setdefault(v, '1')
    t0 = time.time()
    X = sd._load(task['fn_X'])
    Xall = X
    if task.get('mlist') is not None:
        X = sd.Sectors(X.theta, X.wq, _SubDict(X.sectors, task['mlist']))
    M = task['M']
    fields = tuple(task.get('fields', ('tau', 'B', 's', 't')))
    basis = make_basis_full(M, task['lmax'], X.theta, task['A0'], task['Api'], fields=fields,
                            tau0=task.get('tau0', False), Esel=task.get('Esel'), lmax_gauge=task.get('lmax_gauge'))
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
        KR, KI, st = bubble4B(X, M, rf, task['omegas'], task['Lams'], emax=task.get('emax'), chunk=sd._chunk_for(npk),
                              occ_override=oo, logrange=logrange, zero_filter=task.get('zero_filter'))
    else:
        assert task.get('zero_filter') is None
        KR, KI, st = bubble_exactB(X, M, rf, task['omegas'], task['Lams'], emax=task.get('emax'),
                                   chunk=sd._chunk_for(npk), occ_override=oo)
    K = sd.assemble(KR, KI, rf)
    return dict(M=M, tag=task.get('tag'), labels=[(b[0], b[1]) for b in basis], K=K, stats=st,
                Lams=list(task['Lams']), omegas=np.asarray(task['omegas']), lmax=task['lmax'],
                A0=task['A0'], Api=task['Api'], zero_filter=task.get('zero_filter'), occ_override=task.get('occ_override'),
                mlist=task.get('mlist'), fields=list(fields), with_E=('E' in fields), tau0=bool(task.get('tau0', False)),
                Esel=task.get('Esel'), mode=mode, time=time.time() - t0)


def merge_parts(parts):
    """Sum partial kernels (same labels, Lams, omegas) into one worker_raw-format dict."""
    r0 = dict(parts[0])
    for r in parts[1:]:
        assert r['labels'] == r0['labels'] and list(r['Lams']) == list(r0['Lams'])
        assert np.allclose(r['omegas'], r0['omegas'])
    r0['K'] = sum(r['K'] for r in parts)
    st = {}
    for r in parts:
        for k, v in r['stats'].items():
            if k == 'zz_residue_maxabs':
                continue
            st[k] = st.get(k, 0) + v
    st['zz_residue_maxabs'] = float(np.max(np.abs(st['zz_residue_packed']))) if np.size(st.get('zz_residue_packed', 0)) else 0.0
    r0['stats'] = st
    r0['time'] = float(sum(r['time'] for r in parts))
    r0['nparts'] = len(parts)
    r0['mlist'] = None
    return r0


# ----------------------------------------------------------------------------- SO(3) reference kernels (validation)
def worker_so3(task):
    """Exact SO(3) l-diagonal kernels of the q_M monopole at the given omegas (hd.SO3Kernels, J, Lmax).
    task: kind ('gauge' | 'pair'), qM, J, Lmax, ls, omegas.  Returns {'tau'|'B'|'s': {l: K(w) real}}."""
    t0 = time.time()
    kq = hd.SO3Kernels(task['qM'], task['J'], task['Lmax'], task['kind'])
    om = np.asarray(task['omegas'], float)
    out = {}
    for l in task['ls']:
        if task['kind'] == 'gauge':
            _, K = kq.kernel(l, om, keys=[('tau', 'tau'), ('E', 'E'), ('B', 'B')], alpha=hd.ALPHA_EXACT)
            out[('tau', int(l))] = np.real(K[('tau', 'tau')]); out[('E', int(l))] = np.real(K[('E', 'E')])
            out[('B', int(l))] = np.real(K[('B', 'B')])
        else:
            if l < task['qM']:
                continue
            _, K = kq.kernel(l, om, keys=[('P', 'P')], alpha=hd.ALPHA_EXACT)
            out[('s', int(l))] = np.real(K[('P', 'P')])
    return dict(tag=task.get('tag'), kind=task['kind'], qM=task['qM'], J=task['J'], Lmax=task['Lmax'], omegas=om,
                K=out, time=time.time() - t0)


# ----------------------------------------------------------------------------- generic call (non-kernel jobs in the queue)
def worker_call(task):
    """task: module, func, kwargs -> {'result': ..., 'time': ...} (module importable from the stage folder)."""
    import importlib
    t0 = time.time()
    mod = importlib.import_module(task['module'])
    res = getattr(mod, task['func'])(**task.get('kwargs', {}))
    return dict(tag=task.get('tag'), result=res, time=time.time() - t0)

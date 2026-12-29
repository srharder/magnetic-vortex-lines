r"""
sideB_det
=========
Optimised axial (J'-sector) O(N_f^0) engine for HYQED backgrounds on S^2 x R, built on the
conventions of ``hyqed_determinant`` (Phase 2).  Differences from hyqed_determinant.bubble_multi:

* real arithmetic throughout (solver / monopole eigenvectors are real, every fluctuation basis
  tensor is phase x real), vertex-factorised matrix elements, dgemm accumulation;
* per-mode zero-mode occupations (array ``occ``), and zero-zero pairs are KEPT: they give
  h(-w) = -(w1 - w2)/(i w) (principal value; the delta(w) piece drops out of int log det,
  Dupuis et al.).  For occupations 1/2 they vanish identically;
* grouped evaluation for degenerate spectra (vacuum, monopole, straight line);
* many regulators Lam and frequencies per call.

Kernel per Nambu doublet (prefactor 1), exactly as hyqed_determinant.bubble_M:
   K_{BA}(M,w) = sum_m sum_{a in m, b in m+M} h_ab(-w) eta_B conj(G^B_ba) G^A_ba R(E_a) R(E_b)
   h(-w) = -c1/(eps + i w) - c2/(eps - i w),  c1 = p_a m_b, c2 = m_a p_b  (p = 'empty', m = 'filled')
   R(E) = exp(-E^2 / 2 Lam^2).
With G^A = ph_A * Ghat^A (Ghat real):  K = Phi o (Khat_R + i Khat_I),  Phi_BA = eta_B conj(ph_B) ph_A,
   Khat_R = sum_p hR_p Ghat^B_p Ghat^A_p,  hR = -(c1+c2) eps/(eps^2+w^2)
   Khat_I = sum_p hI_p Ghat^B_p Ghat^A_p,  hI =  (c1-c2) w  /(eps^2+w^2)
"""
import math
import os
import numpy as np

import hyqed_determinant as hd

# ---------------------------------------------------------------------------
# real vertex factors: V = ph * R
# ---------------------------------------------------------------------------
_s0 = np.eye(2)
_s1 = np.array([[0., 1.], [1., 0.]])
_s3 = np.diag([1., -1.])
_eps2 = np.array([[0., 1.], [-1., 0.]])      # -sigma2 = i * _eps2
_tp = np.array([[0., 1.], [0., 0.]])
RV = {
    'tau': (-1j, np.kron(_s0, _s3)),          # V_TAU = -i tau3
    'th': (1j, np.kron(_eps2, _s3)),          # V_TH = -sigma2 tau3 = i (eps2 x tau3)
    'ph': (1.0 + 0j, -np.kron(_s1, _s3)),     # V_PH = -sigma1 tau3
    's': (1.0 + 0j, np.kron(_s3, _tp)),
    't': (1.0 + 0j, np.kron(_s3, _tp.T)),
}
for _k, (_p, _R) in RV.items():
    assert np.allclose(_p * _R, hd.VERTICES[_k]), _k
VNAME = {id(hd.V_TAU): 'tau', id(hd.V_TH): 'th', id(hd.V_PH): 'ph', id(hd.V_S): 's', id(hd.V_T): 't'}


def basis_real_form(basis, wq):
    """Convert a fluct_basis list into (phases (nb,), eta (nb,), {vertex: Fhat (nb, nx)}) with
    T_ip(x) = ph_ip * sum_v Fhat_v[ip, x] R_v  (Fhat includes the quadrature weight wq)."""
    nb = len(basis)
    nx = wq.size
    F = {k: np.zeros((nb, nx)) for k in RV}
    ph = np.zeros(nb, complex)
    eta = np.array([-1.0 if b[0] == 'tau' else 1.0 for b in basis])
    for ip, (fld, l, terms) in enumerate(basis):
        cs = []
        for (V, f) in terms:
            v = VNAME[id(V)]
            cs.append((v, RV[v][0] * np.asarray(f, complex)))
        # overall phase from the largest entry
        allv = np.concatenate([c for _, c in cs])
        k = np.argmax(np.abs(allv))
        p0 = allv[k] / abs(allv[k])
        for v, c in cs:
            cr = c / p0
            assert np.max(np.abs(cr.imag)) <= 1e-12 * max(1e-300, np.max(np.abs(cr))), (fld, l)
            F[v][ip] += wq * cr.real
        ph[ip] = p0
    used = {k: np.nonzero(np.any(F[k] != 0, axis=1))[0] for k in F}
    return ph, eta, F, used


# ---------------------------------------------------------------------------
# sector data container (numpy arrays; picklable / npz-able)
# ---------------------------------------------------------------------------
class Sectors:
    """sectors: dict m -> (E (n,), U (n, nx, 4) real, occ (n,)).  occ is used only for E == 0
    (exact protected zero modes); nonzero modes are empty/filled by the sign of E."""

    def __init__(self, theta, wq, sectors, info=None):
        self.theta, self.wq, self.sectors, self.info = theta, wq, sectors, info or {}

    def save(self, fn):
        d = dict(theta=self.theta, wq=self.wq, ms=np.array(sorted(self.sectors)))
        for m, (E, U, occ) in self.sectors.items():
            d['E_%d' % m] = E
            d['U_%d' % m] = U
            d['o_%d' % m] = occ
        np.savez(fn, **d)

    @staticmethod
    def load(fn):
        z = np.load(fn)
        sec = {int(m): (z['E_%d' % m], z['U_%d' % m], z['o_%d' % m]) for m in z['ms']}
        return Sectors(z['theta'], z['wq'], sec)


def from_hd(data, occ_zero=0.5):
    """Convert a hyqed_determinant.SectorData (complex U, single n0) into Sectors (real U)."""
    sec = {}
    for m, (E, U) in data.sectors.items():
        assert np.max(np.abs(U.imag)) == 0
        occ = np.where(E == 0, occ_zero, np.nan)
        sec[m] = (np.asarray(E, float), np.ascontiguousarray(U.real), occ)
    return Sectors(data.theta, data.wq, sec)


# ---------------------------------------------------------------------------
# matrix elements for one sector pair
# ---------------------------------------------------------------------------
def ghat_pair(Ua, Ub, F, used, nbas):
    """Ghat[ip, b, a] = sum_x sum_st Fhat_v[ip,x] Ub[b,x,s] R_v[s,t] Ua[a,x,t]  (real)."""
    na, nx, _ = Ua.shape
    nbm = Ub.shape[0]
    G = np.zeros((nbas, nbm * na))
    UbT = np.ascontiguousarray(Ub.transpose(1, 0, 2))           # (nx, nbm, 4)
    for v, rows in used.items():
        if rows.size == 0:
            continue
        R = RV[v][1]
        W = np.einsum('axt,st->xsa', Ua, R)                       # (nx, 4, na)
        P = np.matmul(UbT, W).reshape(nx, nbm * na)              # (nx, nbm*na)
        G[rows] += F[v][rows] @ P
    return G.reshape(nbas, nbm, na)


def _weights(E, occ):
    z = (E == 0)
    oc = np.where(z, np.nan_to_num(occ, nan=0.5), 0.0)
    p = np.where(z, 1.0 - oc, (E > 0) * 1.0)
    mm = np.where(z, oc, (E < 0) * 1.0)
    return p, mm


def bubble(sec, M, basis_rf, omegas, Lams, emax=None, rcut=1e-13, grouped=False, gtol=1e-9):
    """Khat_R, Khat_I arrays (nL, nw, nbas, nbas) for J'-sector M (see module docstring).
    grouped=True pre-sums pairs with equal eps (rounded to gtol) once per Lam (degenerate
    spectra); otherwise each frequency is accumulated directly."""
    ph, eta, F, used = basis_rf
    nbas = ph.size
    om = np.asarray(omegas, float)
    Lams = list(Lams)
    nL, nw = len(Lams), om.size
    KR = np.zeros((nL, nw, nbas, nbas))
    KI = np.zeros((nL, nw, nbas, nbas))
    groups = [dict() for _ in Lams] if grouped else None
    Lmax = max(Lams)
    npairs = 0
    for m, (Ea, Ua, oa) in sec.sectors.items():
        if (m + M) not in sec.sectors:
            continue
        Eb, Ub, ob = sec.sectors[m + M]
        if emax is not None:
            ka, kb = np.abs(Ea) <= emax, np.abs(Eb) <= emax
            Ea, Ua, oa, Eb, Ub, ob = Ea[ka], Ua[ka], oa[ka], Eb[kb], Ub[kb], ob[kb]
        if Ea.size == 0 or Eb.size == 0:
            continue
        pa, ma = _weights(Ea, oa)
        pb, mb = _weights(Eb, ob)
        w1 = pa[None, :] * mb[:, None]
        w2 = ma[None, :] * pb[:, None]
        rmax = np.exp(-0.5 * (Eb[:, None] ** 2 + Ea[None, :] ** 2) / Lmax ** 2)
        sel = ((w1 + w2) > 0) & (rmax > rcut)
        bi, ai = np.nonzero(sel)
        if bi.size == 0:
            continue
        G = ghat_pair(Ua, Ub, F, used, nbas)
        Gp = G[:, bi, ai]                                          # (nbas, npair)
        npairs += bi.size
        e = np.abs(Ea[ai]) + np.abs(Eb[bi])
        c1 = w1[bi, ai]
        c2 = w2[bi, ai]
        E2 = Ea[ai] ** 2 + Eb[bi] ** 2
        for iL, Lam in enumerate(Lams):
            r = np.exp(-0.5 * E2 / Lam ** 2)
            ok = r > rcut
            if not ok.any():
                continue
            Gk = Gp[:, ok]
            ek, s1, s2 = e[ok], (c1[ok] + c2[ok]) * r[ok], (c1[ok] - c2[ok]) * r[ok]
            if grouped:
                key = np.round(ek / gtol).astype(np.int64)
                order = np.argsort(key, kind='stable')
                key, ek, s1, s2, Gk = key[order], ek[order], s1[order], s2[order], Gk[:, order]
                starts = np.concatenate([[0], np.nonzero(np.diff(key))[0] + 1, [key.size]])
                gd = groups[iL]
                for g0, g1 in zip(starts[:-1], starts[1:]):
                    Gg = Gk[:, g0:g1]
                    A1 = (Gg * s1[g0:g1]) @ Gg.T
                    A2 = (Gg * s2[g0:g1]) @ Gg.T
                    k = int(key[g0])
                    if k in gd:
                        gd[k][1] += A1
                        gd[k][2] += A2
                    else:
                        gd[k] = [float(ek[g0]), A1, A2]
            else:
                for iw, wv in enumerate(om):
                    den = 1.0 / (ek * ek + wv * wv)
                    hR = -s1 * ek * den
                    hI = s2 * wv * den
                    KR[iL, iw] += (Gk * hR) @ Gk.T
                    KI[iL, iw] += (Gk * hI) @ Gk.T
    if grouped:
        for iL in range(nL):
            for k, (eg, A1, A2) in groups[iL].items():
                den = 1.0 / (eg * eg + om * om)
                KR[iL] += (-eg * den)[:, None, None] * A1[None]
                KI[iL] += (om * den)[:, None, None] * A2[None]
    return KR, KI, npairs


def bubble2(sec, M, basis_rf, omegas, Lams, emax=None, rcut=1e-13, gtol=1e-9, chunk=6000,
            gtol_abs=None):
    """Same kernel as bubble(), organised for speed: pairs with equal (|E_a|, |E_b|, c1, c2) are
    pre-summed (sparse) into packed-symmetric rank-sums A_g (Lambda independent), then all
    (Lambda, w) are obtained with one dgemm per Lambda:  Khat(Lam, w) = sum_g r_g(Lam) h_g(w) A_g.
    Zero-zero pairs (eps = 0) give hI = (c1 - c2)/w (principal value), hR = 0."""
    import scipy.sparse as sps
    ph, eta, F, used = basis_rf
    nbas = ph.size
    iu = np.triu_indices(nbas)
    npk = iu[0].size
    om = np.asarray(omegas, float)
    Lams = list(Lams)
    nL, nw = len(Lams), om.size
    KRp = np.zeros((nL, npk, nw))
    KIp = np.zeros((nL, npk, nw))
    Lmax = max(Lams)
    npairs = 0
    ngroups = 0
    for m, (Ea, Ua, oa) in sec.sectors.items():
        if (m + M) not in sec.sectors:
            continue
        Eb, Ub, ob = sec.sectors[m + M]
        if emax is not None:
            ka, kb = np.abs(Ea) <= emax, np.abs(Eb) <= emax
            Ea, Ua, oa, Eb, Ub, ob = Ea[ka], Ua[ka], oa[ka], Eb[kb], Ub[kb], ob[kb]
        if Ea.size == 0 or Eb.size == 0:
            continue
        pa, ma = _weights(Ea, oa)
        pb, mb = _weights(Eb, ob)
        w1 = pa[None, :] * mb[:, None]
        w2 = ma[None, :] * pb[:, None]
        E2m = Eb[:, None] ** 2 + Ea[None, :] ** 2
        sel = ((w1 + w2) > 0) & (np.exp(-0.5 * E2m / Lmax ** 2) > rcut)
        bi, ai = np.nonzero(sel)
        if bi.size == 0:
            continue
        G = ghat_pair(Ua, Ub, F, used, nbas)
        Gp = G[:, bi, ai]
        # drop pairs with negligible matrix elements
        gmax = np.max(np.abs(Gp), axis=0)
        ok = gmax > 1e-14 * max(gmax.max(), 1e-300)
        bi, ai, Gp = bi[ok], ai[ok], Gp[:, ok]
        npairs += bi.size
        aa, ab = np.abs(Ea[ai]), np.abs(Eb[bi])
        c1, c2 = w1[bi, ai], w2[bi, ai]
        # group keys
        kk = np.stack([np.round(aa / gtol), np.round(ab / gtol), np.round(c1 * 64), np.round(c2 * 64)], 1).astype(np.int64)
        uk, inv = np.unique(kk, axis=0, return_inverse=True)
        inv = inv.ravel()
        ng = uk.shape[0]
        ngroups += ng
        ge = np.zeros(ng); gE2 = np.zeros(ng); g1 = np.zeros(ng); g2 = np.zeros(ng)
        ge[inv] = aa + ab; gE2[inv] = aa ** 2 + ab ** 2; g1[inv] = c1; g2[inv] = c2
        Ag = np.zeros((npk, ng))
        for s0 in range(0, bi.size, chunk):
            sl = slice(s0, s0 + chunk)
            Y = Gp[iu[0], sl] * Gp[iu[1], sl]                           # (npk, nchunk)
            S = sps.csr_matrix((np.ones(Y.shape[1]), (np.arange(Y.shape[1]), inv[sl])), shape=(Y.shape[1], ng))
            Ag += (S.T @ Y.T).T
        # frequency factors
        zz = ge == 0
        den = 1.0 / (ge[:, None] ** 2 + om[None, :] ** 2)
        fR = -ge[:, None] * den
        fI = om[None, :] * den
        if zz.any():
            fR[zz] = 0.0
            fI[zz] = 1.0 / om[None, :]
        for iL, Lam in enumerate(Lams):
            r = np.where(zz, 1.0, np.exp(-0.5 * gE2 / Lam ** 2))
            okr = r > rcut
            if not okr.any():
                continue
            s1 = ((g1 + g2) * r)[okr]
            s2 = ((g1 - g2) * r)[okr]
            A = Ag[:, okr]
            KRp[iL] += A @ (s1[:, None] * fR[okr])
            KIp[iL] += A @ (s2[:, None] * fI[okr])
    KR = np.zeros((nL, nw, nbas, nbas)); KI = np.zeros((nL, nw, nbas, nbas))
    for iL in range(nL):
        T = KRp[iL].T                                                  # (nw, npk)
        KR[iL][:, iu[0], iu[1]] = T; KR[iL][:, iu[1], iu[0]] = T
        T = KIp[iL].T
        KI[iL][:, iu[0], iu[1]] = T; KI[iL][:, iu[1], iu[0]] = T
    return KR, KI, (npairs, ngroups)


def _cheb_nodes(a, b, n):
    k = np.arange(n)
    x = np.cos(np.pi * k / (n - 1))                     # Chebyshev points of the 2nd kind
    wb = np.ones(n); wb[0] = wb[-1] = 0.5
    wb *= (-1.0) ** k
    return 0.5 * (a + b) + 0.5 * (b - a) * x, wb


def _lagrange_matrix(xn, wb, xp):
    """Barycentric Lagrange basis L[p, k] at points xp."""
    d = xp[:, None] - xn[None, :]
    exact = np.isclose(d, 0.0, atol=1e-15)
    d = np.where(exact, 1.0, d)
    T = wb[None, :] / d
    L = T / T.sum(1, keepdims=True)
    rows = exact.any(1)
    if rows.any():
        L[rows] = exact[rows].astype(float)
    return L


def bubble3(sec, M, basis_rf, omegas, Lams, emax=None, rcut=1e-13, gtol=1e-9, ncheb=40,
            logrange=(math.log(0.7), math.log(110.0)), chunk=8000, force=None):
    """Fast version of bubble() (same output).  Per sector pair: pairs with equal
    (|E_a|,|E_b|,c1,c2) are grouped; if grouping is effective (degenerate spectra) the group
    rank-sums are accumulated directly for all (Lam, w); otherwise the frequency factor is
    interpolated by barycentric Chebyshev interpolation in log(eps) (ncheb nodes on logrange;
    max relative interpolation error ~1e-9 for ncheb=34) and all (Lam, node) columns are
    accumulated with one dgemm on packed pair products.  Zero-zero pairs (eps = 0) are added
    exactly: hR = 0, hI = (c1-c2)/w."""
    ph, eta, F, used = basis_rf
    nbas = ph.size
    iu = np.triu_indices(nbas)
    npk = iu[0].size
    om = np.asarray(omegas, float)
    Lams = list(Lams)
    nL, nw = len(Lams), om.size
    KRp = np.zeros((nL, npk, nw)); KIp = np.zeros((nL, npk, nw))
    un, wb = _cheb_nodes(logrange[0], logrange[1], ncheb)
    en = np.exp(un)
    denn = 1.0 / (en[:, None] ** 2 + om[None, :] ** 2)
    fRn = -en[:, None] * denn                       # (ncheb, nw)
    fIn = om[None, :] * denn
    BR = np.zeros((nL, npk, ncheb)); BI = np.zeros((nL, npk, ncheb))
    Lmax = max(Lams)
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
        pa, ma = _weights(Ea, oa)
        pb, mb = _weights(Eb, ob)
        w1 = pa[None, :] * mb[:, None]
        w2 = ma[None, :] * pb[:, None]
        E2m = Eb[:, None] ** 2 + Ea[None, :] ** 2
        sel = ((w1 + w2) > 0) & (np.exp(-0.5 * E2m / Lmax ** 2) > rcut)
        bi, ai = np.nonzero(sel)
        if bi.size == 0:
            continue
        G = ghat_pair(Ua, Ub, F, used, nbas)
        Gp = np.ascontiguousarray(G[:, bi, ai])
        gmax = np.max(np.abs(Gp), axis=0)
        ok = gmax > 1e-13 * max(gmax.max(), 1e-300)
        bi, ai, Gp = bi[ok], ai[ok], np.ascontiguousarray(Gp[:, ok])
        npr = bi.size
        if npr == 0:
            continue
        stats['npairs'] += npr
        aa, ab = np.abs(Ea[ai]), np.abs(Eb[bi])
        c1, c2 = w1[bi, ai], w2[bi, ai]
        e = aa + ab
        E2 = aa ** 2 + ab ** 2
        zz = e == 0
        if zz.any():                                 # zero-zero pairs: exact, Lambda independent
            Gz = Gp[:, zz]
            Az = (Gz * (c1[zz] - c2[zz])) @ Gz.T
            KIp += (Az[iu])[None, :, None] * (1.0 / om)[None, None, :]
            nz = ~zz
            Gp, aa, ab, c1, c2, e, E2 = Gp[:, nz], aa[nz], ab[nz], c1[nz], c2[nz], e[nz], E2[nz]
            npr = e.size
            if npr == 0:
                continue
        key = (np.round(aa / gtol).astype(np.int64) * 1000003 + np.round(ab / gtol).astype(np.int64)) * 4096 \
            + np.round(c1 * 63).astype(np.int64) * 64 + np.round(c2 * 63).astype(np.int64)
        order = np.argsort(key, kind='stable')
        ks = key[order]
        starts = np.concatenate([[0], np.nonzero(np.diff(ks))[0] + 1, [ks.size]])
        ng = starts.size - 1
        stats['ngroups'] += ng
        use_groups = (force == 'groups') or (force is None and ng < 0.35 * npr)
        if use_groups:
            stats['group_sectors'] += 1
            Gs = Gp[:, order]
            Ag = np.empty((npk, ng))
            for g, (g0, g1) in enumerate(zip(starts[:-1], starts[1:])):
                Gg = Gs[:, g0:g1]
                Ag[:, g] = (Gg @ Gg.T)[iu]
            og = order[starts[:-1]]
            ge, gE2, g1_, g2_ = e[og], E2[og], c1[og], c2[og]
            den = 1.0 / (ge[:, None] ** 2 + om[None, :] ** 2)
            fR = -ge[:, None] * den; fI = om[None, :] * den
            for iL, Lam in enumerate(Lams):
                r = np.exp(-0.5 * gE2 / Lam ** 2)
                okr = r > rcut
                if not okr.any():
                    continue
                A = Ag[:, okr]
                KRp[iL] += A @ (((g1_ + g2_) * r)[okr][:, None] * fR[okr])
                KIp[iL] += A @ (((g1_ - g2_) * r)[okr][:, None] * fI[okr])
        else:
            stats['cheb_sectors'] += 1
            u = np.log(e)
            assert u.min() >= logrange[0] - 1e-12 and u.max() <= logrange[1] + 1e-12, (e.min(), e.max())
            Lg = _lagrange_matrix(un, wb, u)                        # (npr, ncheb)
            for s0 in range(0, npr, chunk):
                sl = slice(s0, s0 + chunk)
                Gc = Gp[:, sl]
                Y = Gc[iu[0]] * Gc[iu[1]]                          # (npk, nc)
                cols = []
                for iL, Lam in enumerate(Lams):
                    r = np.exp(-0.5 * E2[sl] / Lam ** 2)
                    cols.append(Lg[sl] * ((c1[sl] + c2[sl]) * r)[:, None])
                    cols.append(Lg[sl] * ((c1[sl] - c2[sl]) * r)[:, None])
                W = np.concatenate(cols, 1)                          # (nc, 2 nL ncheb)
                Bc = Y @ W
                for iL in range(nL):
                    BR[iL] += Bc[:, (2 * iL) * ncheb:(2 * iL + 1) * ncheb]
                    BI[iL] += Bc[:, (2 * iL + 1) * ncheb:(2 * iL + 2) * ncheb]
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


def assemble(KR, KI, basis_rf):
    """Complex kernel K = Phi o (KR + i KI)."""
    ph, eta, _, _ = basis_rf
    Phi = (eta * np.conj(ph))[:, None] * ph[None, :]
    return Phi * (KR + 1j * KI)


# ---------------------------------------------------------------------------
# frequency grid for (1/pi) int_0^inf dw
# ---------------------------------------------------------------------------
def omega_grid(breaks=(0.0, 0.08, 0.35, 1.0, 2.0, 3.5, 5.5, 8.0, 12.0, 18.0), ng=6, ntail=8,
               sqrt_first=True):
    """Gauss-Legendre panels on [breaks]; first panel with w = b1 t^2 (integrable log w
    singularity of zero-zero pair kernels); tail [b_last, inf) with w = b_last/u.
    Returns nodes, weights for int_0^inf dw (NOT divided by pi)."""
    gx, gw = np.polynomial.legendre.leggauss(ng)
    xs, ws = [], []
    for i, (a, b) in enumerate(zip(breaks[:-1], breaks[1:])):
        if i == 0 and sqrt_first:
            t = 0.5 * (gx + 1); wt = 0.5 * gw            # t in (0,1), w = b t^2
            xs.append(b * t * t); ws.append(2 * b * t * wt)
        else:
            xs.append(0.5 * (b - a) * gx + 0.5 * (a + b)); ws.append(0.5 * (b - a) * gw)
    if ntail:
        tx, tw = np.polynomial.legendre.leggauss(ntail)
        u = 0.5 * (tx + 1); uw = 0.5 * tw
        W = breaks[-1]
        xs.append(W / u); ws.append(W / u ** 2 * uw)
    return np.concatenate(xs), np.concatenate(ws)


# ---------------------------------------------------------------------------
# per-M worker: regularised kernels, Coulomb log det relative to the vacuum
# ---------------------------------------------------------------------------
_CACHE = {}


def _load(fn):
    if fn not in _CACHE:
        _CACHE[fn] = Sectors.load(fn)
    return _CACHE[fn]


def coulomb_fields(M, lmax, with_E=False):
    return ('tau', 'E', 'B', 's', 't') if with_E else ('tau', 'B', 's', 't')


def make_basis(M, lmax, theta, c_shift=0, with_E=False, fields=None):
    flds = fields or coulomb_fields(M, lmax, with_E)
    basis = hd.fluct_basis(M, lmax, theta, flds, c_shift=c_shift)
    # Coulomb gauge: drop a_tau at l = 0 (M = 0) -- residual time-dependent gauge freedom
    basis = [b for b in basis if not (b[0] == 'tau' and b[1] == 0)]
    return basis


def worker_M(task):
    """task: dict(fn_X, fn_vac, M, lmax(L)->int or int, Lams, omegas, emax, grouped_X, c_shift,
    fields, with_E, ward).  Returns dict with per (Lam, w): logdet_rel, min eig, hermiticity."""
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ.setdefault(v, '1')
    import time
    t0 = time.time()
    X = _load(task['fn_X'])
    V = _load(task['fn_vac'])
    M = task['M']
    om = np.asarray(task['omegas'], float)
    Lams = list(task['Lams'])
    lmax = task['lmax']
    basis = make_basis(M, lmax, X.theta, task.get('c_shift', 0), task.get('with_E', False), task.get('fields'))
    rf = basis_real_form(basis, X.wq)
    KRx, KIx, npx = bubble(X, M, rf, om, Lams, emax=task.get('emax'), grouped=task.get('grouped_X', False))
    KRv, KIv, npv = bubble(V, M, rf, om, Lams, emax=task.get('emax'), grouped=True)
    Kex = hd.vacuum_exact_matrix(basis, om)                         # (nw, nb, nb)
    KX = assemble(KRx, KIx, rf)
    KV = assemble(KRv, KIv, rf)
    labels = [(b[0], b[1]) for b in basis]
    keepC = [i for i, b in enumerate(basis) if b[0] != 'E']
    nL, nw = len(Lams), om.size
    out = dict(M=M, labels=labels, npairs=(npx, npv), Lams=Lams, omegas=om.tolist())
    ld = np.zeros((nL, nw)); ldi = np.zeros((nL, nw)); mineig = np.zeros((nL, nw)); herm = np.zeros((nL, nw))
    # field-block decompositions (S = 0 decoupling checks): gauge (tau,B) and pairing (s,t)
    gidx = [i for i in keepC if basis[i][0] in ('tau', 'B')]
    pidx = [i for i in keepC if basis[i][0] in ('s', 't')]
    ldg = np.zeros((nL, nw)); ldp = np.zeros((nL, nw))
    ward = np.full((nL, nw), np.nan)
    for iw in range(nw):
        K0 = Kex[iw][np.ix_(keepC, keepC)]
        s0, l0 = np.linalg.slogdet(K0)
        K0g = Kex[iw][np.ix_(gidx, gidx)] if gidx else None
        K0p = Kex[iw][np.ix_(pidx, pidx)] if pidx else None
        l0g = np.linalg.slogdet(K0g)[1] if gidx else 0.0
        l0p = np.linalg.slogdet(K0p)[1] if pidx else 0.0
        for iL in range(nL):
            K = Kex[iw] + KX[iL, iw] - KV[iL, iw]
            Kc = K[np.ix_(keepC, keepC)]
            s, l = np.linalg.slogdet(Kc)
            ld[iL, iw] = l - l0
            ldi[iL, iw] = np.angle(s)
            Hc = 0.5 * (Kc + Kc.conj().T)
            mineig[iL, iw] = np.linalg.eigvalsh(Hc)[0] if Hc.size else np.nan
            herm[iL, iw] = np.linalg.norm(Kc - Kc.conj().T) / max(np.linalg.norm(Kc), 1e-300)
            if gidx:
                ldg[iL, iw] = np.linalg.slogdet(K[np.ix_(gidx, gidx)])[1] - l0g
            if pidx:
                ldp[iL, iw] = np.linalg.slogdet(K[np.ix_(pidx, pidx)])[1] - l0p
            if task.get('ward') and 'Sprime' in task:
                pass
    out.update(logdet=ld, phase=ldi, mineig=mineig, herm=herm, logdet_gauge=ldg, logdet_pair=ldp,
               time=time.time() - t0, nbasis=len(basis))
    if task.get('return_K'):
        out['K'] = (Kex, KX, KV)
    return out


def run_parallel(tasks, n_workers=14):
    from concurrent.futures import ProcessPoolExecutor
    res = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(worker_M, t) for t in tasks]
        for f in futs:
            res.append(f.result())
    return res


# ---------------------------------------------------------------------------
# vacuum regulated kernel cache (diagonal, M independent in the c = 0 basis; verified)
# ---------------------------------------------------------------------------
def build_vac_cache(fn_vac, lmax_big, Lams, omegas, emax, fn_out):
    V = Sectors.load(fn_vac)
    om = np.asarray(omegas, float)
    out = dict(Lams=np.asarray(Lams, float), omegas=om, lmax=lmax_big)
    for M in (-1, 1):
        basis = make_basis(M, lmax_big, V.theta)
        rf = basis_real_form(basis, V.wq)
        KR, KI, st = bubble3(V, M, rf, om, Lams, emax=emax)
        K = assemble(KR, KI, rf)
        for i, b in enumerate(basis):
            key = '%s_%d' % (b[0], b[1])
            if key not in out:
                out[key] = K[:, :, i, i]
    np.savez(fn_out, **out)
    return out


def _chunk_for(npk):
    return int(max(400, min(8000, 4e7 / npk)))


def worker_M2(task):
    """Regularised kernels K = K_vac^exact + K_X^Lam - K_vac^Lam for J'-sector M and Coulomb-gauge
    log det relative to K_vac^exact, for every (Lam, w), plus truncation diagnostics.
    task keys: fn_X, fn_vaccache, M, lmax, Lams, omegas, emax, lcuts (list), fields (optional)."""
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ.setdefault(v, '1')
    import time
    t0 = time.time()
    X = _load(task['fn_X'])
    vc = np.load(task['fn_vaccache'])
    M = task['M']
    om = np.asarray(task['omegas'], float)
    Lams = list(task['Lams'])
    assert np.allclose(vc['omegas'], om) and np.allclose(vc['Lams'], Lams)
    lmax = task['lmax']
    basis = make_basis(M, lmax, X.theta, 0, False, task.get('fields'))
    rf = basis_real_form(basis, X.wq)
    npk = len(basis) * (len(basis) + 1) // 2
    KRx, KIx, st = bubble4(X, M, rf, om, Lams, emax=task.get('emax'), chunk=_chunk_for(npk))
    KX = assemble(KRx, KIx, rf)
    Kex = hd.vacuum_exact_matrix(basis, om)
    nL, nw, nb = len(Lams), om.size, len(basis)
    KV = np.zeros((nL, nw, nb, nb), complex)
    for i, b in enumerate(basis):
        KV[:, :, i, i] = vc['%s_%d' % (b[0], b[1])]
    lcuts = sorted(set(list(task.get('lcuts', [])) + [lmax]))
    lab = np.array([b[1] for b in basis])
    fld = [b[0] for b in basis]
    gsel = np.array([f in ('tau', 'B') for f in fld])
    psel = ~gsel
    res = {}
    for name, extra in (('all', np.ones(nb, bool)), ('gauge', gsel), ('pair', psel)):
        for lc in lcuts:
            idx = np.nonzero(extra & (lab <= lc))[0]
            ld = np.zeros((nL, nw)); ph_ = np.zeros((nL, nw)); me = np.full((nL, nw), np.nan)
            if idx.size:
                for iw in range(nw):
                    l0 = np.linalg.slogdet(Kex[iw][np.ix_(idx, idx)])[1]
                    for iL in range(nL):
                        Kc = (Kex[iw] + KX[iL, iw] - KV[iL, iw])[np.ix_(idx, idx)]
                        s, l = np.linalg.slogdet(Kc)
                        ld[iL, iw] = l - l0
                        ph_[iL, iw] = np.angle(s)
                        if name == 'all' and lc == lmax:
                            me[iL, iw] = np.linalg.eigvalsh(0.5 * (Kc + Kc.conj().T))[0]
            res[(name, lc)] = dict(logdet=ld, phase=ph_, mineig=me)
    herm = 0.0
    for iL in range(nL):
        for iw in range(nw):
            Kc = Kex[iw] + KX[iL, iw] - KV[iL, iw]
            herm = max(herm, np.linalg.norm(Kc - Kc.conj().T) / np.linalg.norm(Kc))
    out = dict(M=M, lmax=lmax, Lams=Lams, omegas=om, nbasis=nb, stats=st, herm=herm, res=res,
               time=time.time() - t0)
    if task.get('return_K'):
        out['K'] = (Kex, KX, KV, [(b[0], b[1]) for b in basis])
    return out


def run_tasks(tasks, n_workers=14, worker=None):
    from concurrent.futures import ProcessPoolExecutor
    worker = worker or worker_M2
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(worker, t) for t in tasks]
        return [f.result() for f in futs]


def ghat_sel(Ua, Ub, bi, ai, F, used, nbas):
    """Ghat[ip, p] for selected pairs p = (bi[p], ai[p]) only."""
    nx = Ua.shape[1]
    G = np.zeros((nbas, bi.size))
    Ubs = Ub[bi]                                                    # (np, nx, 4)
    for v, rows in used.items():
        if rows.size == 0:
            continue
        R = RV[v][1]
        W = np.einsum('pxt,st->pxs', Ua[ai], R)                     # (np, nx, 4)
        P = np.einsum('pxs,pxs->xp', Ubs, W)                        # (nx, np)
        G[rows] += F[v][rows] @ P
    return G


def bubble4(sec, M, basis_rf, omegas, Lams, emax=None, rcut=1e-13, gtol=1e-9, ncheb=None,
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
    un, wb = _cheb_nodes(logrange[0], logrange[1], ncheb)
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
        pa, ma = _weights(Ea, oa)
        pb, mb = _weights(Eb, ob)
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
        ua_, ub_ = np.unique(ai), np.unique(bi)
        Gfull = ghat_pair(Ua[ua_], Ub[ub_], F, used, nbas)
        Gp = Gfull[:, np.searchsorted(ub_, bi), np.searchsorted(ua_, ai)]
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
                Y = _packed_products(Gs[:, p0:p1])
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
            Lg = _lagrange_matrix(un, wb, u)
            nmax = [int(np.searchsorted(E2, c)) for c in E2cut]
            for s0 in range(0, npr, chunk):
                s1 = min(npr, s0 + chunk)
                Y = _packed_products(Gp[:, s0:s1])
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


def _packed_products(Gc):
    """Y[(i<=j), p] = Gc[i,p] Gc[j,p] in np.triu_indices order (row loop, memory friendly)."""
    Gc = np.ascontiguousarray(Gc)
    nb = Gc.shape[0]
    offs = np.concatenate([[0], np.cumsum(np.arange(nb, 0, -1))])
    Y = np.empty((offs[-1], Gc.shape[1]))
    for i in range(nb):
        np.multiply(Gc[i], Gc[i:], out=Y[offs[i]:offs[i + 1]])
    return Y


# ---------------------------------------------------------------------------
# configuration-adapted ("natural") fluctuation bases and covariant Laplacian of dS'
# ---------------------------------------------------------------------------
def natural_ab(M, A0, Api):
    """(a_s, a_t, b) for dS' / dS'^* bases N_l d^l_{a,b}: north exponent |a-b| and south
    exponent |a+b| equal those of the charge-(+-2) covariant Laplacian
    -(1/sin) d sin d + (M +- 1 -+ 2A)^2/sin^2 with A(0)=A0, A(pi)=Api."""
    qM = Api - A0
    return M + 1 - A0 - Api, -M + 1 - A0 - Api, -qM


def make_basis_nat(M, lmax, theta, A0, Api, fields=('tau', 'B', 's', 't'), with_E=False):
    x = np.cos(theta)
    out = []
    flds = list(fields)
    if with_E and 'E' not in flds:
        flds.insert(1, 'E')
    for fld in flds:
        if fld in ('tau', 'E', 'B'):
            b = hd.fluct_basis(M, int(lmax), theta, (fld,), 0)
            if fld == 'tau':
                b = [bb for bb in b if bb[1] != 0]
            out += b
        elif fld in ('s', 't'):
            a_s, a_t, bb = natural_ab(M, A0, Api)
            a = a_s if fld == 's' else a_t
            lmin = max(abs(a), abs(bb))
            ls = np.arange(lmin, lmax + 0.75, 1.0)
            if ls.size == 0:
                continue
            d = hd.wigner_d_table(ls, a, bb, x=x)
            for i, l in enumerate(ls):
                Nl = math.sqrt((2 * l + 1) / (4 * math.pi))
                out.append((fld, float(l), [(hd.V_S if fld == 's' else hd.V_T, Nl * d[i])]))
    return out


def laplacian_pair(M, lmax, theta, wq, A0, Api, gfun=None, Afun=None, fld='s'):
    """Matrix of the covariant Laplacian of dS' (fld='s') or dS'^* (fld='t') in the natural basis
    (l >= lmin, l <= lmax).  Delta = Delta_ab + V, Delta_ab diagonal with l(l+1) - b^2;
    V_s = -4 g (M + 1 - A - A_eff), V_t = 4 g (M - 1 + A + A_eff), g = (A - A_eff)/sin^2,
    A_eff = (A0 + Api - qM cos th)/2.  gfun(theta), Afun(theta) callables (None: A = A_eff)."""
    a_s, a_t, bb = natural_ab(M, A0, Api)
    a = a_s if fld == 's' else a_t
    lmin = max(abs(a), abs(bb))
    ls = np.arange(lmin, lmax + 0.75, 1.0)
    D = np.diag(ls * (ls + 1) - bb * bb)
    if gfun is not None:
        x = np.cos(theta)
        d = hd.wigner_d_table(ls, a, bb, x=x)
        Nl = np.sqrt((2 * ls + 1) / (4 * math.pi))
        f = Nl[:, None] * d
        qM = Api - A0
        Aeff = 0.5 * (A0 + Api - qM * x)
        A = Afun(theta)
        g = gfun(theta)
        V = -4 * g * (M + 1 - A - Aeff) if fld == 's' else 4 * g * (M - 1 + A + Aeff)
        D = D + 2 * math.pi * (f * (wq * np.sin(theta) * V)[None, :]) @ f.T
    return ls, 0.5 * (D + D.T)


def worker_raw(task):
    """Raw regulated kernels K_X^Lam(M, w) in the natural basis of (A0, Api).
    task: fn_X, M, lmax, A0, Api, Lams, omegas, emax, with_E, zero_filter, occ_override(list of
    [m, occ]), tag.  Returns dict with labels, K (nL, nw, nb, nb) complex, stats, time."""
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ.setdefault(v, '1')
    import time
    t0 = time.time()
    X = _load(task['fn_X'])
    M = task['M']
    basis = make_basis_nat(M, task['lmax'], X.theta, task['A0'], task['Api'], with_E=task.get('with_E', False))
    rf = basis_real_form(basis, X.wq)
    npk = len(basis) * (len(basis) + 1) // 2
    oo = task.get('occ_override')
    oo = {int(m): float(o) for m, o in oo} if oo else None
    KR, KI, st = bubble4(X, M, rf, task['omegas'], task['Lams'], emax=task.get('emax'), chunk=_chunk_for(npk),
                         zero_filter=task.get('zero_filter'), occ_override=oo)
    K = assemble(KR, KI, rf)
    return dict(M=M, tag=task.get('tag'), labels=[(b[0], b[1]) for b in basis], K=K, stats=st,
                Lams=list(task['Lams']), omegas=np.asarray(task['omegas']), lmax=task['lmax'],
                A0=task['A0'], Api=task['Api'], zero_filter=task.get('zero_filter'), occ_override=task.get('occ_override'),
                time=time.time() - t0)


def save_mmap(sec, dirn):
    os.makedirs(dirn, exist_ok=True)
    np.save(os.path.join(dirn, 'theta.npy'), sec.theta); np.save(os.path.join(dirn, 'wq.npy'), sec.wq)
    ms = sorted(sec.sectors)
    np.save(os.path.join(dirn, 'ms.npy'), np.array(ms))
    for m in ms:
        E, U, o = sec.sectors[m]
        np.save(os.path.join(dirn, 'E_%d.npy' % m), E); np.save(os.path.join(dirn, 'o_%d.npy' % m), o)
        np.save(os.path.join(dirn, 'U_%d.npy' % m), np.ascontiguousarray(U))


def load_mmap(dirn):
    th = np.load(os.path.join(dirn, 'theta.npy')); wq = np.load(os.path.join(dirn, 'wq.npy'))
    sec = {}
    for m in np.load(os.path.join(dirn, 'ms.npy')):
        m = int(m)
        sec[m] = (np.load(os.path.join(dirn, 'E_%d.npy' % m)), np.load(os.path.join(dirn, 'U_%d.npy' % m), mmap_mode='r'),
                  np.load(os.path.join(dirn, 'o_%d.npy' % m)))
    return Sectors(th, wq, sec)


def _load(fn):
    if fn not in _CACHE:
        _CACHE[fn] = load_mmap(fn) if os.path.isdir(fn) else Sectors.load(fn)
    return _CACHE[fn]

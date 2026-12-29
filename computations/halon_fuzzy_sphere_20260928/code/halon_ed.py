"""Fuzzy-sphere ED for the 3D O(2) Wilson-Fisher CFT with a spin-1/2 impurity (the halon).

Bulk model: three-flavour O(2) model of Guo-Zhou-Wei-He (arXiv:2512.02234) in the charge basis
(flavours "0", "+", "-"), ported line by line from an earlier Julia exact-diagonalization code, not included
(same matrix elements, couplings, radius
R = sqrt(2s+1), velocity from the lowest neutral L=2 level set to Delta_T = 3).

    H = h0 N_0 + density (2s+1) sum_{l,m} n_{lm}^T n_{lm}
        + u_order sum_{l,m} l(l+1) [O^-_{lm}{}^T O^-_{lm} + O^+_{lm}{}^T O^+_{lm}]

Impurity (halon, Komargodski-Popov-Rayhaun arXiv:2508.14963): spin-1/2 S coupled to the O(2)
order parameter at a pole,  H_imp = h [S^- phi_+(pole) + S^+ phi_-(pole)],
phi_+ = c^dag_{+,top} c_{0,top} + c^dag_{0,top} c_{-,top}. The pole orbital is m = +s (north) or
m = -s (south). This preserves U(1) (Q_f + S^z), C (+<->-, S^z -> -S^z) and L_z, so the halon
point gamma* = 0 is protected by C and needs no tuning.

Sectors: one pole  -> endpoint (defect-creation) operators, Q_tot half-integer;
         two poles -> defect operators on the infinite line, Q_tot integer.
"""
import itertools
import math
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh

FLAVORS = ("0", "+", "-")
CHARGE = {"0": 0, "+": 1, "-": -1}


def phase(n):
    return -1.0 if (n % 2) else 1.0


@lru_cache(maxsize=None)
def logfact(n):
    return math.lgamma(n + 1)


@lru_cache(maxsize=None)
def wigner_3j(j1, j2, j3, m1, m2, m3):
    """Wigner 3j symbol with all arguments doubled (port of the Julia routine)."""
    if m1 + m2 + m3 != 0:
        return 0.0
    for j, m in ((j1, m1), (j2, m2), (j3, m3)):
        if abs(m) > j or (j + m) % 2:
            return 0.0
    if j1 + j2 < j3 or j1 + j3 < j2 or j2 + j3 < j1 or (j1 + j2 + j3) % 2:
        return 0.0
    a = (j1 + j2 - j3) // 2
    b = (j1 - j2 + j3) // 2
    c = (-j1 + j2 + j3) // 2
    d = (j1 + j2 + j3) // 2 + 1
    log_pref = 0.5 * (logfact(a) + logfact(b) + logfact(c) - logfact(d))
    for j, m in ((j1, m1), (j2, m2), (j3, m3)):
        log_pref += 0.5 * (logfact((j + m) // 2) + logfact((j - m) // 2))
    pref = phase((j1 - j2 - m3) // 2) * math.exp(log_pref)
    k_min = max(0, -((-(j2 - j3 - m1)) // 2), -((-(j1 + m2 - j3)) // 2))
    k_max = min((j1 + j2 - j3) // 2, (j1 - m1) // 2, (j2 + m2) // 2)
    total = 0.0
    for k in range(k_min, k_max + 1):
        args = (k, (j1 + j2 - j3) // 2 - k, (j1 - m1) // 2 - k, (j2 + m2) // 2 - k,
                (j3 - j2 + m1) // 2 + k, (j3 - j1 - m2) // 2 + k)
        if min(args) < 0:
            continue
        total += phase(k) * math.exp(-sum(logfact(x) for x in args))
    return pref * total


def m_values(j2):
    return list(range(-j2, j2 + 1, 2))


def tensor_mode(jbra2, jket2, l2, m2):
    rows, cols = m_values(jbra2), m_values(jket2)
    out = np.zeros((len(rows), len(cols)))
    if not (abs(jbra2 - jket2) <= l2 <= jbra2 + jket2) or (l2 - abs(jbra2 - jket2)) % 2:
        return out
    if abs(m2) > l2 or (l2 + m2) % 2:
        return out
    scale = math.sqrt(l2 + 1.0)
    for r, mb in enumerate(rows):
        for c, mk in enumerate(cols):
            v = wigner_3j(jbra2, l2, jket2, -mb, m2, mk)
            if v != 0.0:
                out[r, c] = phase((jbra2 - mb) // 2) * scale * v
    return out


def mode_form_factor(base_s2, jbra2, jket2, l2):
    q2 = jbra2 - jket2
    if abs(q2) > l2 or (l2 + q2) % 2:
        return 0.0
    field_norm = math.sqrt((jbra2 + 1.0) * (jket2 + 1.0)) / (base_s2 + 1.0)
    return field_norm * wigner_3j(jbra2, l2, jket2, -jbra2, q2, jket2) / math.sqrt(4.0 * math.pi)


def laplacian(l2, q_flux):
    return 0.25 * (l2 * (l2 + 2) - q_flux * q_flux)


class Model:
    def __init__(self, s2, q_flux=0):
        assert abs(q_flux) <= s2
        self.s2, self.q = s2, q_flux
        self.ne = s2 + 1
        self.j2 = {"0": s2, "+": s2 + q_flux, "-": s2 - q_flux}
        self.offset, self.orb = {}, []
        for f in FLAVORS:
            self.offset[f] = len(self.orb)
            for m2 in m_values(self.j2[f]):
                self.orb.append((f, m2))
        self.norb = len(self.orb)
        assert self.norb <= 62
        self._basis = {}

    def site(self, f, m2):
        return self.offset[f] + (m2 + self.j2[f]) // 2

    # ---------- basis ----------
    def _flavor_table(self, f):
        """{count: {m2sum: np.array(masks)}} for one flavour."""
        key = ("tab", f)
        if key in self._basis:
            return self._basis[key]
        ms = m_values(self.j2[f])
        off = self.offset[f]
        tab = {}
        for k in range(len(ms) + 1):
            d = {}
            for comb_ in itertools.combinations(range(len(ms)), k):
                msum = sum(ms[i] for i in comb_)
                mask = 0
                for i in comb_:
                    mask |= 1 << (off + i)
                d.setdefault(msum, []).append(mask)
            tab[k] = {s: np.array(v, dtype=np.uint64) for s, v in d.items()}
        self._basis[key] = tab
        return tab

    def basis(self, charge, M2):
        key = (charge, M2)
        if key in self._basis:
            return self._basis[key]
        t0, tp, tm = (self._flavor_table(f) for f in FLAVORS)
        chunks = []
        for nm_ in range(len(tm)):
            np_ = nm_ + charge
            n0 = self.ne - np_ - nm_
            if np_ < 0 or np_ >= len(tp) or n0 < 0 or n0 >= len(t0):
                continue
            for mm, masks_m in tm[nm_].items():
                for mp, masks_p in tp[np_].items():
                    m0 = M2 - mm - mp
                    if m0 not in t0[n0]:
                        continue
                    masks_0 = t0[n0][m0]
                    comb_ = (masks_0[:, None, None] | masks_p[None, :, None] | masks_m[None, None, :]).ravel()
                    chunks.append(comb_)
        arr = np.sort(np.concatenate(chunks)) if chunks else np.zeros(0, dtype=np.uint64)
        self._basis[key] = arr
        return arr

    # ---------- one-body terms ----------
    def one_body_terms(self, bra, ket, l2, m2):
        jb, jk = self.j2[bra], self.j2[ket]
        if not (abs(jb - jk) <= l2 <= jb + jk) or (l2 - abs(jb - jk)) % 2:
            return []
        ff = mode_form_factor(self.s2, jb, jk, l2)
        mat = ff * tensor_mode(jb, jk, l2, m2)
        out = []
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                if abs(mat[r, c]) > 1e-13:
                    out.append((mat[r, c], self.offset[bra] + r, self.offset[ket] + c))
        return out


def apply_terms(src, dst, terms):
    """Sparse matrix (len(dst) x len(src)) of sum_t coef_t c^dag_{create} c_{annih}."""
    rows, cols, vals = [], [], []
    idx_src = np.arange(len(src))
    for coef, cr, an in terms:
        ba, bc = np.uint64(1) << np.uint64(an), np.uint64(1) << np.uint64(cr)
        sel = (src & ba) != 0
        m = src[sel]
        s1 = np.bitwise_count(m & (ba - np.uint64(1))) & 1
        m1 = m ^ ba
        ok = (m1 & bc) == 0
        m1, s1, ii = m1[ok], s1[ok], idx_src[sel][ok]
        s2_ = np.bitwise_count(m1 & (bc - np.uint64(1))) & 1
        new = m1 | bc
        pos = np.searchsorted(dst, new)
        pos = np.minimum(pos, len(dst) - 1)
        hit = dst[pos] == new
        rows.append(pos[hit]); cols.append(ii[hit])
        vals.append(coef * (1.0 - 2.0 * ((s1 + s2_)[hit] & 1)))
    if not rows:
        return sp.csr_matrix((len(dst), len(src)))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(len(dst), len(src)))


class BulkSector:
    """Bulk Hamiltonian restricted to one (charge, M2) sector, as a list of A^T A pieces."""

    def __init__(self, model, charge, M2, density=1.0, u_order=0.270, h0=-0.084):
        self.model, self.charge, self.M2 = model, charge, M2
        src = model.basis(charge, M2)
        self.dim = len(src)
        n0 = np.zeros(self.dim)
        off, w = model.offset["0"], model.j2["0"] + 1
        for i in range(w):
            n0 += ((src >> np.uint64(off + i)) & np.uint64(1)).astype(float)
        self.diag = h0 * n0
        self.ops = []  # (scale, A) with H += scale A^T A
        s2, q = model.s2, model.q
        if density != 0.0:
            max_l2 = max(2 * model.j2[f] for f in FLAVORS)
            for l2 in range(0, max_l2 + 1, 2):
                for mm in range(-l2, l2 + 1, 2):
                    terms = []
                    for f in FLAVORS:
                        terms += model.one_body_terms(f, f, l2, mm)
                    if not terms:
                        continue
                    A = apply_terms(src, model.basis(charge, M2 + mm), terms)
                    if A.nnz:
                        self.ops.append((density * (s2 + 1.0), A))
        if u_order != 0.0:
            max_l2 = max(model.j2[a] + model.j2[b] for a, b in (("0", "+"), ("-", "0")))
            for l2 in range(abs(q), max_l2 + 1, 2):
                lam = laplacian(l2, q)
                if lam <= 1e-14:
                    continue
                for mm in range(-l2, l2 + 1, 2):
                    down = model.one_body_terms("0", "+", l2, mm) + model.one_body_terms("-", "0", l2, mm)
                    up = model.one_body_terms("+", "0", l2, mm) + model.one_body_terms("0", "-", l2, mm)
                    for terms, dq in ((down, -1), (up, +1)):
                        if not terms:
                            continue
                        A = apply_terms(src, model.basis(charge + dq, M2 + mm), terms)
                        if A.nnz:
                            self.ops.append((u_order * lam, A))
        self.H = self._assemble()

    def _assemble(self):
        # All scales are positive, so H = diag + B^T B with B the stacked sqrt(scale) A:
        # one sparse product instead of hundreds of sparse additions.
        assert all(s > 0 for s, _ in self.ops)
        H = sp.diags(self.diag).tocsr()
        chunk = 24  # bounded memory: never stack more than `chunk` operators at once
        for i in range(0, len(self.ops), chunk):
            B = sp.vstack([np.sqrt(s) * A for s, A in self.ops[i:i + chunk]]).tocsr()
            H = H + (B.T @ B).tocsr()
        self.ops = None
        return H.tocsr()


def pole_phi_plus(model, src_charge, M2, pole):
    """phi_+ at a pole, from sector (src_charge, M2) to (src_charge+1, M2)."""
    terms = []
    for bra, ket in (("+", "0"), ("0", "-")):
        mb = model.j2[bra] if pole == "N" else -model.j2[bra]
        mk = model.j2[ket] if pole == "N" else -model.j2[ket]
        terms.append((1.0, model.site(bra, mb), model.site(ket, mk)))
    return apply_terms(model.basis(src_charge, M2), model.basis(src_charge + 1, M2), terms)


def lowest(H, k):
    k = min(k, H.shape[0] - 1) if H.shape[0] > 1 else 1
    if H.shape[0] <= 1500:
        w = np.linalg.eigvalsh(H.toarray())
        return w[:k]
    w = eigsh(H, k=k, which="SA", return_eigenvectors=False, tol=1e-10, ncv=max(2 * k + 1, 40))
    return np.sort(w)


class Cache:
    def __init__(self, s2, density=1.0, u_order=0.270, h0=-0.084):
        self.model = Model(s2, 0)
        self.pars = dict(density=density, u_order=u_order, h0=h0)
        self._H = {}

    def H(self, charge, M2):
        key = (charge, M2)
        if key not in self._H:
            self._H[key] = BulkSector(self.model, charge, M2, **self.pars).H
        return self._H[key]


def one_pole_H(cache, q_low, M2, h, pole="N"):
    """Q_tot = q_low + 1/2. Blocks: (Q_f=q_low, Sz=+1/2) and (Q_f=q_low+1, Sz=-1/2)."""
    Ha, Hb = cache.H(q_low, M2), cache.H(q_low + 1, M2)
    P = pole_phi_plus(cache.model, q_low, M2, pole)  # a -> b
    return sp.bmat([[Ha, h * P.T], [h * P, Hb]]).tocsr()


def ground(H):
    """Lowest eigenpair (dense for small matrices)."""
    if H.shape[0] <= 1500:
        w, V = np.linalg.eigh(H.toarray())
        return w[0], V[:, 0]
    w, V = eigsh(H, k=1, which="SA", tol=1e-12)
    return w[0], V[:, 0]


def C_perm(model, Qf, M2):
    """Index map and fermionic sign for C (+ <-> - flavour swap): sector (Qf,M2) -> (-Qf,M2)."""
    src, dst = model.basis(Qf, M2), model.basis(-Qf, M2)
    op, om, w = model.offset["+"], model.offset["-"], model.j2["+"] + 1
    blk = np.uint64((1 << w) - 1)
    P = (src >> np.uint64(op)) & blk
    Mm = (src >> np.uint64(om)) & blk
    rest = src & ~((blk << np.uint64(op)) | (blk << np.uint64(om)))
    new = rest | (Mm << np.uint64(op)) | (P << np.uint64(om))
    sign = 1.0 - 2.0 * ((np.bitwise_count(P) * np.bitwise_count(Mm)) & 1)
    idx = np.searchsorted(dst, new)
    assert np.all(dst[idx] == new)
    return idx, sign


def c_parity_two_pole(cache, M2, vecs):
    """<v|C|v> for two-pole Q_tot = 0 eigenvectors (C also flips both impurity spins)."""
    m = cache.model
    n_m1, n0 = cache.H(-1, M2).shape[0], cache.H(0, M2).shape[0]
    offs = [0, n_m1, n_m1 + n0, n_m1 + 2 * n0]
    i_m1, s_m1 = C_perm(m, -1, M2)
    i_p1, s_p1 = C_perm(m, 1, M2)
    i_0, s_0 = C_perm(m, 0, M2)
    out = []
    for k in range(vecs.shape[1]):
        x = vecs[:, k]
        uu, ud, du, dd = x[offs[0]:offs[1]], x[offs[1]:offs[2]], x[offs[2]:offs[3]], x[offs[3]:]
        y = np.zeros_like(x)
        y[offs[3] + i_m1] = s_m1 * uu
        y[offs[0] + i_p1] = s_p1 * dd
        y[offs[2] + i_0] = s_0 * ud
        y[offs[1] + i_0] = s_0 * du
        out.append(float(x @ y))
    return out


def g_function_overlaps(cache, h, M2=0):
    """g = (<p0|00>/<p0|pp>)^2 (Zhou-Gaiotto-He-Zou). South impurity frozen to up in 00 and p0,
    north impurity frozen to down in 00, so all three states sit in Q_tot = 0."""
    E00, v00 = ground(cache.H(0, M2))
    Ep0, vp0 = ground(one_pole_H(cache, -1, M2, h, "N"))  # (Qf=-1, N up) + (Qf=0, N down)
    Epp, vpp = ground(two_pole_H(cache, 0, M2, h))       # uu(Qf=-1), ud(0), du(0), dd(+1)
    na, n0 = cache.H(-1, M2).shape[0], cache.H(0, M2).shape[0]
    a, b = vp0[:na], vp0[na:]
    ov_p000 = float(b @ v00)
    ov_p0pp = float(a @ vpp[:na] + b @ vpp[na + n0:na + 2 * n0])
    return dict(g=(ov_p000 / ov_p0pp) ** 2, ov_p000=ov_p000, ov_p0pp=ov_p0pp, E00=E00, Ep0=Ep0, Epp=Epp)


def two_pole_H(cache, Q, M2, h):
    """Q_tot = Q. Blocks: uu (Q_f=Q-1), ud and du (Q_f=Q), dd (Q_f=Q+1)."""
    m = cache.model
    H_m1, H_0, H_p1 = cache.H(Q - 1, M2), cache.H(Q, M2), cache.H(Q + 1, M2)
    PN_a = pole_phi_plus(m, Q - 1, M2, "N")  # Q-1 -> Q
    PS_a = pole_phi_plus(m, Q - 1, M2, "S")
    PN_b = pole_phi_plus(m, Q, M2, "N")      # Q -> Q+1
    PS_b = pole_phi_plus(m, Q, M2, "S")
    # order: uu, ud, du, dd ;  S_N^- phi_N^+ : (u,x)->(d,x) ; S_S^- phi_S^+ : (x,u)->(x,d)
    Z = None
    blocks = [[H_m1, h * PS_a.T, h * PN_a.T, Z],
              [h * PS_a, H_0, Z, h * PN_b.T],
              [h * PN_a, Z, H_0, h * PS_b.T],
              [Z, h * PN_b, h * PS_b, H_p1]]
    return sp.bmat(blocks).tocsr()

#!/usr/bin/env python3
"""Stage 5, part 2: the collective photon kernel at nonzero circle momentum ell, on the current-free variety at half flux.

Fields at momentum ell: holonomy b, exact potential lambda (gauged to zero), coexact potential chi; unit-normalized
coexact photon B = sqrt(lambda_p) chi.  Channel pairs (kappa, kappa + ell), kappa in Z.  Pair bitensors (x-frame, S_1 =
a_1 g^u - i b_1 g^phi + c_1, S_2(y,x) = -a_2 g^u - i b_2 g^phi + c_2):
    Pi^{phi phi} = 2 (a1 a2 - b1 b2 + c1 c2)
    Pi^{phi a}   = M n^a + N m^a  with  M = -2i (b1 a2 - a1 b2),  N = 2i (a1 c2 + c1 a2)   (n = grad u, m = eps n)
    Pi_{ab'}     = P g_{ab'} + Q n_a n_{b'} + R eps_{ab'},  P = 2(a1 a2 + b1 b2 + c1 c2), Q = 4 a1 a2, R = -2 (b1 c2 - c1 b2).
On the variety <cos theta> = 0: b_e -> 0 in all cross terms; c_e = sin(theta)/(4 pi cosh(u/2)) enters N and R linearly.
Potentials:  Pi^{phi}_{b'} = grad Psi_1 + star d Psi_2 with Psi_1' = M, Psi_2' = N (signs fixed below),
    K_{b chi}(p) = -lambda_p T[Psi_2](p) ... (sign irrelevant: enters the determinant squared);
    Pi_{ab'} = grad grad Phi_1 + (star d)(star d) Phi_2 + mixed;  psi_± = Phi_1' ± Phi_2':
    psi_+' + psi_+/sinh u = Q - 2P,   psi_-' - psi_-/sinh u = Q,   decaying solutions;  K_{chi chi} = -lambda_p^2 T[Phi_2].
Holonomy block: K_bb^ell = K_std(p) - sum_j T[Pi^{phi phi}_{j,j+ell} - Pi^{phi phi}_{j,j}|std](p)  (contact term is ell independent);
cross-check from the Ward identity K_{b lambda} = -i ell K_bb with K_{b lambda} = T[(sinh u M)'/sinh u] + contact.
Grid: uniform in s = log u, trapezoid; conical functions from mpmath (cached)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.special import gamma as Gamma, hyp2f1

REPO = Path(__file__).resolve().parents[4]        # <repo>/computations/qed3_orbit_space_20261007/code/old/<file>.py
OUT = REPO / "computations" / "qed3_orbit_space_20261007" / "data" / "cache"   # conical-function caches (rebuilt on first use, not shipped)
OUT.mkdir(parents=True, exist_ok=True)
NS = 4096
S = np.linspace(np.log(1e-6), np.log(300.0), NS)
U = np.exp(S)
DU = np.gradient(U)  # for trapezoid: integrate f du = f u ds
K_MAX = 30
SH = np.sinh(U / 2); CH = np.cosh(U / 2); W = 1.0 / CH ** 2


def integrate(f):
    """Int_0^inf f du on the log grid (trapezoid in s)."""
    return np.trapezoid(f * U, S)


def tail_integral(f):
    """F(u_i) = Int_{u_i}^inf f(v) dv for f on the grid (trapezoid in s, cumulative from the right)."""
    g = f * U
    incr = 0.5 * (g[1:] + g[:-1]) * np.diff(S)
    F = np.zeros_like(f); F[:-1] = np.cumsum(incr[::-1])[::-1]
    return F


def conical_table(ps, cache=OUT / "conical_log_grid.npz"):
    ps = [float(p) for p in ps]
    table = {}
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        if d["U"].shape == U.shape and np.allclose(d["U"], U):
            table = {float(k): v for k, v in zip(d["ps"], d["vals"])}
    mp.mp.dps = 18
    new = False
    for p in ps:
        if p in table:
            continue
        vals = np.empty_like(U)
        for i, u in enumerate(U):
            vals[i] = float(mp.re(mp.legenp(-mp.mpf(1) / 2 + 1j * p, 0, mp.cosh(mp.mpf(u)))))
        table[p] = vals; new = True
    if new:
        np.savez(cache, ps=np.array(list(table.keys())), vals=np.array(list(table.values())), U=U)
    return {p: table[p] for p in ps}


def transform(k, Pfull):
    """T[k](p) = 2 pi Int sinh u k(u) P_p(cosh u) du."""
    return 2 * np.pi * integrate(np.sinh(U) * k * Pfull)


# ---------------------------------------------------------------- propagators (standard branch, kappa >= 0)
def _series_fD(k, nmax=80):
    """f and D = f - g for the standard branch from the hypergeometric series (w small)."""
    f = np.zeros_like(W); D = np.zeros_like(W); c = 1.0; wn = np.ones_like(W)
    for n in range(nmax):
        f += c * wn; D += (n / k) * c * wn if k > 0 else 0
        c *= (k + n) * (k + n) / ((1 + 2 * k + n) * (n + 1)); wn = wn * W
    return W ** k * f, -W ** k * D


class Channels:
    """Tables f_k, g_k, D_k = f - g (normalized, standard branch) for kappa = 0..K_MAX on the grid; a = f/sinh(u/2),
    b = sigma g/cosh(u/2) with sigma = sign(kappa).  kappa = 0: f = 1/(4 pi), g = 0 on the variety (b_e averaged out)."""

    def __init__(self):
        self.f = {}; self.g = {}; self.D = {}
        self.f[0] = np.full_like(U, 1 / (4 * np.pi)); self.g[0] = np.zeros_like(U); self.D[0] = self.f[0].copy()
        for k in range(1, K_MAX + 1):
            F = hyp2f1(k, k, 1 + 2 * k, W); dF = (k * k / (1 + 2 * k)) * hyp2f1(1 + k, 1 + k, 2 + 2 * k, W)
            bad = ~np.isfinite(F) | ~np.isfinite(dF)
            if np.any(bad):
                mp.mp.dps = 18
                for i in np.flatnonzero(bad):
                    F[i] = float(mp.hyp2f1(k, k, 1 + 2 * k, mp.mpf(float(W[i])))); dF[i] = float(mp.hyp2f1(1 + k, 1 + k, 2 + 2 * k, mp.mpf(float(W[i]))))
            f = W ** k * F; g = (W / k) * (k * W ** (k - 1) * F + W ** k * dF)
            D = f - g
            fs, Ds = _series_fD(k)
            small = W < 0.3
            f[small] = fs[small]; D[small] = Ds[small]; g = f - D
            norm = Gamma(1 + k) ** 2 / (4 * np.pi * Gamma(1 + 2 * k))
            self.f[k] = norm * f; self.g[k] = norm * g; self.D[k] = norm * D

    def ab(self, kappa):
        k = abs(int(kappa)); s = 1 if kappa >= 0 else -1
        return self.f[k] / SH, s * self.g[k] / CH

    def products(self, k1, k2):
        """Cancellation-free a1 a2 - b1 b2, a1 a2 + b1 b2, a1 a2, and b1 a2 - a1 b2 for channels k1, k2 (integers)."""
        f1, g1, D1 = self.f[abs(k1)], self.g[abs(k1)], self.D[abs(k1)]
        f2, g2, D2 = self.f[abs(k2)], self.g[abs(k2)], self.D[abs(k2)]
        s1 = 1 if k1 >= 0 else -1; s2 = 1 if k2 >= 0 else -1
        ss = s1 * s2
        ff = f1 * f2
        # f1 f2 - g1 g2 = D1 f2 + g1 D2 (cancellation-free); f1 f2 + g1 g2 direct
        fmg = D1 * f2 + g1 * D2; fpg = ff + g1 * g2
        if ss == 1:
            amb = (ff + fmg * SH ** 2) / (SH ** 2 * CH ** 2); apb = (ff + fpg * SH ** 2) / (SH ** 2 * CH ** 2)
        else:
            amb = (ff + fpg * SH ** 2) / (SH ** 2 * CH ** 2); apb = (ff + fmg * SH ** 2) / (SH ** 2 * CH ** 2)
        aa = ff / SH ** 2
        # b1 a2 - a1 b2 = (s1 g1 f2 - s2 f1 g2)/(sh ch)
        if ss == 1:
            bam = s1 * (g1 * f2 - f1 * g2) / (SH * CH)   # g1 f2 - f1 g2 = -D1 f2 + f1 D2
            bam = s1 * (-D1 * f2 + f1 * D2) / (SH * CH)
        else:
            bam = (s1 * g1 * f2 - s2 * f1 * g2) / (SH * CH)
        return amb, apb, aa, bam


if __name__ == "__main__":
    t0 = time.time(); ch = Channels(); print(f"channel tables built ({time.time()-t0:.1f}s)")
    # reproduce the ell = 0 blocks on this grid: K_std(0) = 0.235960, k_B(0) = 0.357106 (constant-mode regularization needs
    # dF/dalpha = 1/(2 pi) and the standard exceptional channel b_0 = 1/(4 pi cosh)).
    ps = [0.0, 0.5, 1.0, 2.0]
    P = conical_table(ps)
    Kstd = {}; kB = {}
    for p in ps:
        Pm1 = P[p] - 1
        rem = 0.0
        for k in range(-K_MAX, K_MAX + 1):
            if k == 0:
                Pi = 2 * (1 / (4 * np.pi * SH) ** 2 - 1 / (4 * np.pi * CH) ** 2)
            else:
                amb, apb, aa, bam = ch.products(k, k); Pi = 2 * amb
            rem += -transform(Pi * Pm1, np.ones_like(U))
        Kstd[p] = 1 / (2 * np.pi) + rem
        # coexact via the co-exact potential Phi' = sinh u (Q - P), P - Q = 2 (b^2 - a^2) (+ 2 c^2)
        tot = 0.0
        for k in range(-K_MAX, K_MAX + 1):
            if k == 0:
                PmQ = -2 * (1 / (4 * np.pi * SH) ** 2 - 1 / (4 * np.pi * CH) ** 2)
            else:
                amb, apb, aa, bam = ch.products(k, k); PmQ = -2 * amb
            Phi = tail_integral(np.sinh(U) * PmQ)
            tot += -(0.25 + p * p) * transform(Phi, P[p])
        kB[p] = tot
        print(f"p={p}: K_std = {Kstd[p]:.6f} (Gauss-grid value at p=0: 0.235960, tail missing beyond K_MAX)   k_B = {kB[p]:.6f} (0.357106 at p=0)")


# ---------------------------------------------------------------- ell != 0 blocks on the current-free variety
from scipy.special import zeta as hurwitz  # noqa: E402

A_COTH = None


def _AC():
    global A_COTH
    if A_COTH is None:
        A_COTH = (1 / np.tanh(U), -1 / np.sinh(U))
    return A_COTH


def pair_structures(ch, k1, k2):
    """P, Q (Allen-Jacobson), Pi_phiphi, M-hat (M/i) for the pair (k1, k2) with b_0 -> 0 for the exceptional channel."""
    amb, apb, aa, bam = ch.products(k1, k2)
    Pi_phiphi = 2 * amb
    P = 2 * apb; Q = 4 * aa
    Mhat = -2 * bam            # M = -2i (b1 a2 - a1 b2) = i * Mhat
    return P, Q, Pi_phiphi, Mhat


def phi2_from_PQ(P, Q):
    """Co-exact potential Phi_2 of the (non-conserved) H^2 bitensor P g + Q n n':
    psi_+' + psi_+/sinh u = Q - 2P, psi_-' - psi_-/sinh u = Q, decaying; Phi_2' = (psi_+ - psi_-)/2, Phi_2(inf) = 0."""
    th = np.tanh(U / 2); ct = 1 / th
    psi_p = -ct * tail_integral((Q - 2 * P) * th)
    psi_m = -th * tail_integral(Q * ct)
    return -tail_integral(0.5 * (psi_p - psi_m))


def channel_tail(values, ks, order=2):
    """Fit c2/k^2 + c4/k^4 to the last entries and sum beyond max(ks) with Hurwitz zeta."""
    ks = np.array(ks, float); vals = np.array(values, float)
    A = np.vstack([ks ** -2, ks ** -4]).T
    c = np.linalg.lstsq(A, vals, rcond=None)[0]
    start = ks.max() + 1
    return c[0] * hurwitz(2, start) + c[1] * hurwitz(4, start)


class EllBlocks:
    """K_bb^ell (two ways), k_B^ell = K_chichi/lambda, and the theta-linear mixing coefficient c_ell at half flux."""

    def __init__(self, ell, ps):
        assert ell != 0
        self.ell = int(ell); self.ps = [float(p) for p in ps]
        self.ch = Channels(); self.P = conical_table(self.ps)
        self.kappas = list(range(-K_MAX, K_MAX - self.ell + 1)) if self.ell > 0 else list(range(-K_MAX - self.ell, K_MAX + 1))

    def evaluate(self):
        ell = self.ell; res = {p: {} for p in self.ps}
        # exceptional pairs (0, ell) and (-ell, 0): theta-linear mixing N = 2i(a1 c2 + c1 a2) with c_e = sin(theta)/(4 pi cosh(u/2))
        chat = 1 / (4 * np.pi * CH)
        a_l = self.ch.f[abs(ell)] / SH
        Nhat = 2 * (chat * a_l) * 2          # both pairs; N = i * Nhat * sin(theta)
        Psi2 = tail_integral(Nhat)
        per_pair = {}
        for k in self.kappas:
            per_pair[k] = pair_structures(self.ch, k, k + ell)
        for p in self.ps:
            Pp = self.P[p]; lam = 0.25 + p * p
            # [A] K_bb from the phi-phi bubble with zero constant mode
            vals_A = {k: -transform(per_pair[k][2] * (Pp - 1), np.ones_like(U)) for k in self.kappas}
            # [B] from the Ward identity: K_bb = (i/ell) lambda T[Psi_1], Psi_1 = Int_u^inf M = i Int Mhat
            vals_B = {k: -(lam / ell) * transform(tail_integral(per_pair[k][3]), Pp) for k in self.kappas}
            # coexact
            vals_C = {k: -lam * lam * transform(phi2_from_PQ(per_pair[k][0], per_pair[k][1]), Pp) for k in self.kappas}
            def total(vals):
                s = sum(vals.values())
                pos = [k for k in self.kappas if k >= 12]; neg = [k for k in self.kappas if k + ell <= -12]
                tail = 0.0
                if len(pos) >= 4:
                    tail += channel_tail([vals[k] for k in pos], [k + ell / 2 for k in pos])
                if len(neg) >= 4:
                    tail += channel_tail([vals[k] for k in neg], [-(k + ell / 2) for k in neg])
                return s + tail
            KbbA = total(vals_A); KbbB = total(vals_B); Kcc = total(vals_C)
            c_mix = -lam * transform(Psi2, Pp)   # K_{b chi} = i sin(theta) c_mix (sign immaterial)
            res[p] = {"K_bb_A": KbbA, "K_bb_B": KbbB, "K_chichi": Kcc, "k_B": Kcc / lam, "c_mix": c_mix,
                      "ratio_mix": c_mix * c_mix / (KbbA * Kcc) if KbbA * Kcc != 0 else float("nan")}
        return res


if __name__ == "__main__" and True:
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "ell":
        ps = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
        for ell in (1, 2, 3):
            t0 = time.time(); E = EllBlocks(ell, ps); r = E.evaluate()
            print(f"ell = {ell} ({time.time()-t0:.0f}s): flat estimate (pi/8) sqrt(p^2+1/4+ell^2)")
            for p in ps:
                q = np.sqrt(p * p + 0.25 + ell * ell)
                print(f"   p={p:<4} K_bb[A]={r[p]['K_bb_A']:+.5f} K_bb[B]={r[p]['K_bb_B']:+.5f}  k_B={r[p]['k_B']:+.5f}  flat={np.pi/8*q:.5f}  c_mix={r[p]['c_mix']:+.5f}  mix ratio s1^2*={r[p]['ratio_mix']:.5f}")
            json.dump({str(p): r[p] for p in ps}, open(OUT / f"ell_blocks_test_ell{ell}.json", "w"), indent=1)


def phi12_from_PQ(P, Q):
    """Both potentials of the H^2 block (decaying particular solutions): returns (Phi_1, Phi_2)."""
    th = np.tanh(U / 2); ct = 1 / th
    psi_p = -ct * tail_integral((Q - 2 * P) * th)
    psi_m = -th * tail_integral(Q * ct)
    Phi1 = -tail_integral(0.5 * (psi_p + psi_m)); Phi2 = -tail_integral(0.5 * (psi_p - psi_m))
    return Phi1, Phi2


class EllBlocksFixed(EllBlocks):
    """EllBlocks with the contact term of the H^2 block fixed by the Ward identity K_lambda-lambda = ell^2 K_bb."""

    def evaluate(self):
        ell = self.ell; res = {p: {} for p in self.ps}
        chat = 1 / (4 * np.pi * CH); a_l = self.ch.f[abs(ell)] / SH
        Psi2 = tail_integral(2 * (chat * a_l) * 2)
        per_pair = {k: pair_structures(self.ch, k, k + ell) for k in self.kappas}
        pots = {k: phi12_from_PQ(per_pair[k][0], per_pair[k][1]) for k in self.kappas}
        for p in self.ps:
            Pp = self.P[p]; lam = 0.25 + p * p
            vals_A = {k: -transform(per_pair[k][2] * (Pp - 1), np.ones_like(U)) for k in self.kappas}
            vals_L = {k: -lam * lam * transform(pots[k][0], Pp) for k in self.kappas}   # K_lambda-lambda (decaying)
            vals_C = {k: -lam * lam * transform(pots[k][1], Pp) for k in self.kappas}   # K_chi-chi (decaying)
            def total(vals):
                s = sum(vals.values())
                pos = [k for k in self.kappas if k >= 12]; neg = [k for k in self.kappas if k + ell <= -12]
                t = 0.0
                if len(pos) >= 4: t += channel_tail([vals[k] for k in pos], [k + ell / 2 for k in pos])
                if len(neg) >= 4: t += channel_tail([vals[k] for k in neg], [-(k + ell / 2) for k in neg])
                return s + t
            Kbb = total(vals_A); KLL = total(vals_L); KCC = total(vals_C)
            Delta = ell * ell * Kbb - KLL                 # contact correction, same for both blocks
            kB = (KCC + Delta) / lam
            c_mix = -lam * transform(Psi2, Pp)
            res[p] = {"K_bb": Kbb, "K_LL_dec": KLL, "K_CC_dec": KCC, "contact_over_lambda": Delta / lam, "k_B": kB, "c_mix": c_mix,
                      "ratio_mix": c_mix * c_mix / (Kbb * (KCC + Delta))}
        return res


if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "fixed":
    ps = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
    old_coexact_per_pair = {1: 0.13249380450402123, 2: 0.25311254437918723, 3: 0.3774418665757445, 4: 0.5021422636259457}
    for ell in (1, 2, 3, 4):
        t0 = time.time(); r = EllBlocksFixed(ell, ps).evaluate()
        print(f"ell = {ell} ({time.time()-t0:.0f}s)   Sep 20 coexact at p=0 (x pi): {np.pi*old_coexact_per_pair[ell]:.5f}")
        for p in ps:
            q = np.sqrt(p * p + 0.25 + ell * ell)
            print(f"   p={p:<4} K_bb={r[p]['K_bb']:+.5f} (flat {np.pi/8*p*p/q:.5f})  contact/lambda={r[p]['contact_over_lambda']:+.5f}  k_B={r[p]['k_B']:+.5f} (flat {np.pi/8*q:.5f})  c_mix={r[p]['c_mix']:+.5f}  s1^2 coeff={r[p]['ratio_mix']:.5f}")
        json.dump({str(p): r[p] for p in ps}, open(OUT / f"ell_blocks_fixed_ell{ell}.json", "w"), indent=1)

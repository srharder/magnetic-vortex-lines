#!/usr/bin/env python3
"""Stage 3, step A: the diagonal holonomy block K_bb(p) of the collective photon kernel at circle momentum zero.

Per flavor, Gamma^(2) = (1/2) <b, K_bb b> for the S^1-independent holonomy fluctuation b(x) = delta a_phi on H^2,
    K_bb(p) = dF/dalpha  +  sum_j [ B_j(p) - B_j(const) ],       B_j(p) = -T[ Pi_j ](p),
    Pi_j(u) = tr[ S_j gamma^phi S_j gamma^phi ] = 2 (a_j^2 - b_j^2 + c_j^2),
with T the spherical transform on H^2, T[k](p) = 2 pi Int_0^inf du sinh u k(u) P_{-1/2+ip}(cosh u), the constant mode
(p = i/2, P = 1) supplied by the closed-form holonomy susceptibility dF/dalpha, and the remainders
B_j(p) - B_j(const) = -T[Pi_j (P_p - 1)] absolutely convergent channel by channel.  Channels with |kappa| > K_MAX are
summed with a fitted inverse-power tail (Hurwitz zeta).  At half flux the exceptional channel (kappa = 0) with boundary
condition theta adds the exact finite piece  -sin^2(theta)/cosh(pi p)  (transform of 2 c^2 - 2 (b_0^2 - b_theta^2)).
Normalization: K here equals 2 pi times the 3d polarization Pi(q) of one two-component fermion (Pi -> |q|/16 in flat
space), because the circle integral is included.  All standard channels: exact for alpha in (0,1); alternate block at
generic alpha handled through the exceptional channel's alternate propagator."""
from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.special import gamma as Gamma, hyp2f1, zeta as hurwitz

REPO = Path(__file__).resolve().parents[4]        # <repo>/computations/qed3_orbit_space_20261007/code/old/<file>.py
OUT = REPO / "computations" / "qed3_orbit_space_20261007" / "data" / "cache"   # conical-function caches (rebuilt on first use, not shipped)
OUT.mkdir(parents=True, exist_ok=True)
SEGMENTS = [0.0, 0.05, 0.15, 0.4, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 120.0, 300.0]
NODES = 48
K_MAX = 36


def gauss_grid():
    """Composite Gauss-Legendre nodes and weights on the segments."""
    x, w = np.polynomial.legendre.leggauss(NODES)
    us, ws = [], []
    for lo, hi in zip(SEGMENTS[:-1], SEGMENTS[1:]):
        us.append(0.5 * (hi - lo) * x + 0.5 * (hi + lo)); ws.append(0.5 * (hi - lo) * w)
    return np.concatenate(us), np.concatenate(ws)


U, W = gauss_grid()


def conical_table(ps, cache=OUT / "conical_table.npz"):
    """P_{-1/2+ip}(cosh u) - 1 on the grid for each p (mpmath, cached)."""
    ps = [float(p) for p in ps]
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        table = {float(k): v for k, v in zip(d["ps"], d["vals"])}
        if all(p in table for p in ps) and d["U"].shape == U.shape and np.allclose(d["U"], U):
            return {p: table[p] for p in ps}
    else:
        table = {}
    mp.mp.dps = 20
    for p in ps:
        if p in table:
            continue
        vals = np.empty_like(U)
        for i, u in enumerate(U):
            vals[i] = float(mp.re(mp.legenp(-mp.mpf(1) / 2 + 1j * p, 0, mp.cosh(mp.mpf(u))))) - 1.0
        table[p] = vals
    np.savez(cache, ps=np.array(list(table.keys())), vals=np.array(list(table.values())), U=U)
    return {p: table[p] for p in ps}


def safe_hyp2f1(a, b, c, w):
    """scipy hyp2f1 with an mpmath fallback where scipy fails (large non-integer parameters near w = 1)."""
    out = hyp2f1(a, b, c, w)
    bad = ~np.isfinite(out) | (np.abs(out) > 1e300)
    if np.any(bad):
        mp.mp.dps = 20
        for i in np.flatnonzero(bad):
            out[i] = float(mp.hyp2f1(a, b, c, mp.mpf(float(w[i]))))
    return out


def propagator_std(kappa):
    """(a, b) of the standard channel |kappa| on the grid; b flips sign for kappa < 0 (bubble unaffected)."""
    k = abs(float(kappa))
    w = 1.0 / np.cosh(U / 2) ** 2
    if k == 0:
        a = 1.0 / (4 * np.pi * np.sinh(U / 2)); b = 1.0 / (4 * np.pi * np.cosh(U / 2))
        return a, b
    F = safe_hyp2f1(k, k, 1 + 2 * k, w); dF = (k * k / (1 + 2 * k)) * safe_hyp2f1(1 + k, 1 + k, 2 + 2 * k, w)
    f = w ** k * F; g = (w / k) * (k * w ** (k - 1) * F + w ** k * dF)
    norm = Gamma(1 + k) ** 2 / (4 * np.pi * Gamma(1 + 2 * k))
    return norm * f / np.sinh(U / 2), norm * g / np.cosh(U / 2)


def propagator_alt(kappa):
    """Alternate branch f_- for 0 < kappa < 1/2: (f, g) with w^{-k} 2F1(-k,-k;1-2k;w).  Evaluated with mpmath
    throughout: the small third parameter 1 - 2k makes scipy's hyp2f1 inaccurate for k >= 0.3."""
    k = float(kappa); assert 0 < k < 0.5
    w = 1.0 / np.cosh(U / 2) ** 2
    mp.mp.dps = 20
    F = np.array([float(mp.hyp2f1(-k, -k, 1 - 2 * k, mp.mpf(float(x)))) for x in w])
    dF = (k * k / (1 - 2 * k)) * np.array([float(mp.hyp2f1(1 - k, 1 - k, 2 - 2 * k, mp.mpf(float(x)))) for x in w])
    f = w ** (-k) * F; g = (w / k) * (-k * w ** (-k - 1) * F + w ** (-k) * dF)
    norm = Gamma(1 - k) ** 2 / (4 * np.pi * Gamma(1 - 2 * k))
    return norm * f / np.sinh(U / 2), norm * g / np.cosh(U / 2)


def _series_fg(kappa, sign, w, nmax=60):
    """f_± and the small combination f - sign*g on small w from the hypergeometric series,
    f = w^{s k} sum c_n w^n, g = (w/k) df/dw = w^{s k} sum (s k + n) c_n w^n / k, s = sign:
    f - s g = -s w^{s k} sum_n (n/k) c_n w^n  (starts at n = 1: no cancellation)."""
    k = float(kappa); sk = sign * k
    c = 1.0; f = 0.0; d = 0.0
    for n in range(nmax):
        term = c * w ** n
        f = f + term
        d = d + (n / k) * term
        c = c * (sk + n) * (sk + n) / ((1 + 2 * sk + n) * (n + 1))
    return w ** sk * f, -sign * w ** sk * d


def a2_minus_b2(kappa, quantization="standard"):
    """a^2 - b^2 on the grid without catastrophic cancellation:
    a^2 - b^2 = [f^2 + (f^2 - g^2) sinh^2(u/2)] / (sinh^2(u/2) cosh^2(u/2)),  f^2 - g^2 = D (2 f - D) with D = f - s g."""
    k = abs(float(kappa))
    if k == 0:
        return 1.0 / (4 * np.pi ** 2 * np.sinh(U) ** 2)
    sign = 1 if quantization == "standard" else -1
    w = 1.0 / np.cosh(U / 2) ** 2
    if sign == 1:
        norm = Gamma(1 + k) ** 2 / (4 * np.pi * Gamma(1 + 2 * k))
        F = safe_hyp2f1(k, k, 1 + 2 * k, w); dF = (k * k / (1 + 2 * k)) * safe_hyp2f1(1 + k, 1 + k, 2 + 2 * k, w)
        f = w ** k * F; g = (w / k) * (k * w ** (k - 1) * F + w ** k * dF)
    else:
        norm = Gamma(1 - k) ** 2 / (4 * np.pi * Gamma(1 - 2 * k))
        mp.mp.dps = 20
        F = np.array([float(mp.hyp2f1(-k, -k, 1 - 2 * k, mp.mpf(float(x)))) for x in w])
        dF = (k * k / (1 - 2 * k)) * np.array([float(mp.hyp2f1(1 - k, 1 - k, 2 - 2 * k, mp.mpf(float(x)))) for x in w])
        f = w ** (-k) * F; g = (w / k) * (-k * w ** (-k - 1) * F + w ** (-k) * dF)
    D = f - sign * g
    small = w < 0.3
    if np.any(small):
        fs, Ds = _series_fg(k, sign, w[small])
        f = f.copy(); D = D.copy(); f[small] = fs; D[small] = Ds
    f2g2 = D * (2 * f - D)
    sh2 = np.sinh(U / 2) ** 2; ch2 = np.cosh(U / 2) ** 2
    return norm * norm * (f * f + f2g2 * sh2) / (sh2 * ch2)


def bubble(a, b, c=None):
    """Pi(u) = 2 (a^2 - b^2 + c^2)."""
    return 2 * (a * a - b * b + (0 if c is None else c * c))


def remainder(Pi, Pm1):
    """B(p) - B(const) = -2 pi Int sinh u Pi (P_p - 1) du."""
    return -2 * np.pi * np.sum(W * np.sinh(U) * Pi * Pm1)


def dF_dalpha_std(alpha):
    """d/dalpha of (1-4a^2) tan(pi a)/8 for all channels standard; the limit 1/(2 pi) at a = 1/2."""
    a = float(alpha)
    if abs(a - 0.5) < 1e-12:
        return 1 / (2 * np.pi)
    return (-8 * a * np.tan(np.pi * a) + (1 - 4 * a * a) * np.pi / np.cos(np.pi * a) ** 2) / 8


def dF_dalpha_alt_exceptional(alpha):
    """Extra susceptibility of the alternate exceptional channel: d/dalpha [(alpha - 1/2) tan(pi alpha)]."""
    a = float(alpha)
    return np.tan(np.pi * a) + (a - 0.5) * np.pi / np.cos(np.pi * a) ** 2


class HolonomyKernel:
    """K_bb(p) for a flux alpha with a fraction f_alt of flavors alternate in the exceptional channel (generic alpha), or
    at half flux with a spectrum of exceptional phases {(theta_i, weight_i)}."""

    def __init__(self, alpha, ps, f_alt=0.0, thetas=None):
        self.alpha = float(alpha); self.ps = [float(p) for p in ps]; self.f_alt = float(f_alt)
        self.thetas = thetas or []  # list of (theta, weight), weights sum to 1
        self.Pm1 = conical_table(self.ps)
        self.channels = self._channels()

    def _channels(self):
        """List of (kappa, multiplicity) for |kappa| <= K_MAX, kappa_j = j - alpha, j in Z + 1/2."""
        ch = []
        j = 0.5
        while True:
            k = j - self.alpha
            if abs(k) > K_MAX:
                break
            ch.append(k); j += 1
        j = -0.5
        while True:
            k = j - self.alpha
            if abs(k) > K_MAX:
                break
            ch.append(k); j -= 1
        return ch

    def exceptional_kappa(self):
        return 0.5 - self.alpha

    def evaluate(self):
        t0 = time.time()
        res = {p: {} for p in self.ps}
        # explicit channels, standard quantization
        Pi_by_k = {}
        for k in self.channels:
            Pi_by_k[k] = 2 * a2_minus_b2(k, "standard")
        # large-|kappa| asymptotic fit for the tail, using the largest explicit channels (positive kappa side)
        for p in self.ps:
            Pm1 = self.Pm1[p]
            explicit = sum(remainder(Pi_by_k[k], Pm1) for k in self.channels)
            # tail: fit r(k) = c2/k^2 + c4/k^4 + c6/k^6 on |kappa| in [K_MAX-14, K_MAX] (positive side), then Hurwitz sums
            ks = np.array(sorted(k for k in self.channels if k > K_MAX - 14))
            rs = np.array([remainder(Pi_by_k[k], Pm1) for k in ks])
            A = np.vstack([ks ** -2, ks ** -4, ks ** -6]).T
            c = np.linalg.lstsq(A, rs, rcond=None)[0]
            # remaining channels: positive side kappa = k_pos_max + n (n>=1), negative side |kappa| = k_neg_max + n
            kpos = max(k for k in self.channels if k > 0); kneg = max(-k for k in self.channels if k < 0)
            tail = 0.0
            for start in (kpos + 1, kneg + 1):
                tail += c[0] * hurwitz(2, start) + c[1] * hurwitz(4, start) + c[2] * hurwitz(6, start)
            const = (1 - self.f_alt) * dF_dalpha_std(self.alpha) + self.f_alt * (dF_dalpha_std(self.alpha) + dF_dalpha_alt_exceptional(self.alpha))
            K_std = dF_dalpha_std(self.alpha) + explicit + tail
            res[p]["K_all_standard"] = K_std
            res[p]["tail"] = tail; res[p]["tail_fit"] = c.tolist()
            # alternate block at generic alpha: replace the exceptional channel's remainder and constant mode
            if self.f_alt > 0 and abs(self.alpha - 0.5) > 1e-12:
                ke = self.exceptional_kappa()
                delta_rem = remainder(2 * a2_minus_b2(ke, "alternate"), Pm1) - remainder(Pi_by_k[ke], Pm1)
                res[p]["K_config"] = const + explicit + tail + self.f_alt * delta_rem
            # half flux with a spectrum of exceptional phases
            if self.thetas:
                shift = -sum(wt * np.sin(th) ** 2 for th, wt in self.thetas) / np.cosh(np.pi * p)
                res[p]["K_config"] = K_std + shift
        self.seconds = time.time() - t0
        return res


if __name__ == "__main__":
    ps = [0.0, 0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0]
    out = {}
    # (i) half flux, all standard (= balanced split) and the symmetric current-free line theta = pi/2
    Kh = HolonomyKernel(0.5, ps, thetas=[(np.pi / 2, 1.0)])
    rh = Kh.evaluate()
    print(f"half flux ({Kh.seconds:.0f}s): K_all_standard(p=0) = {rh[0.0]['K_all_standard']:.9f}  target 2pi*0.0375542413 = {2*np.pi*0.037554241336682406:.9f}")
    print("   theta=pi/2 line: K(p=0) =", f"{rh[0.0]['K_config']:.9f}", " target 2pi*(-0.1216007) =", f"{2*np.pi*(-0.2432014623/2):.7f}")
    print("   tail at p=0:", rh[0.0]["tail"], " fit coefficients:", rh[0.0]["tail_fit"])
    for p in ps:
        print(f"   p={p:<5} K_std={rh[p]['K_all_standard']:+.7f}   K_pi/2={rh[p]['K_config']:+.7f}")
    out["half_flux"] = {str(p): rh[p] for p in ps}
    # (ii) vacuum alpha = 0: positivity and the flat-space slope pi p / 8 = 2 pi * p/16
    Kv = HolonomyKernel(0.0, ps); rv = Kv.evaluate()
    print(f"vacuum ({Kv.seconds:.0f}s): K(p)/p at p = 2, 4, 6:", [f"{rv[p]['K_all_standard']/p:.5f}" for p in (2.0, 4.0, 6.0)], " pi/8 =", np.pi / 8, "; K(0) =", rv[0.0]["K_all_standard"])
    out["vacuum"] = {str(p): rv[p] for p in ps}
    # (iii) generic alpha with the current-free alternate fraction (1+2alpha)/4: p=0 value vs the Sep 10 K_split(0)*2pi
    for alpha, target in ((0.3, 0.03729210196856231), (0.45, 0.0375181827491641)):
        Kg = HolonomyKernel(alpha, [0.0, 0.5, 1.0], f_alt=(1 + 2 * alpha) / 4); rg = Kg.evaluate()
        print(f"alpha={alpha}: K_config(0) = {rg[0.0]['K_config']:.7f}  target 2pi*K_split = {2*np.pi*target:.7f}   (all-standard K(0) = {rg[0.0]['K_all_standard']:.7f})")
        out[f"alpha_{alpha}"] = {str(p): rg[p] for p in (0.0, 0.5, 1.0)}
    # (iv) large-|kappa| scaling of the remainders at p = 0 and p = 1 (should be ~ c/kappa^2 with smooth corrections)
    Kd = HolonomyKernel(0.5, [0.0, 1.0]); Pm1 = Kd.Pm1
    diag = {}
    for k in (8, 12, 16, 24, 32, 36):
        Pi = 2 * a2_minus_b2(k, "standard")
        diag[k] = {str(p): remainder(Pi, Pm1[p]) * k * k for p in (0.0, 1.0)}
    print("remainder * kappa^2 at p=0,1:", diag)
    out["tail_diagnostic_remainder_times_kappa2"] = diag
    json.dump(out, open(OUT / "stageA_holonomy_block.json", "w"), indent=1)

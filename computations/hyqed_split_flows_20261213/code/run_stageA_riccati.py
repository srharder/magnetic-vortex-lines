"""Independent Riccati transfer-matrix cross-check of Stage A profiles for L[(0)^(N_f/2), (pi)^(N_f/2)].

Uses the continuum-calibrated Riccati transfer-matrix method with exponential kinetic differences
(adapted from computations/qedgn_radial_flows_20261213/code/radial.py) at frozen holonomy a_phi = 1/2,
a_tau = 0, where each Majorana sector of L[(0)^N, (pi)^N] satisfies the identical radial Dirac equation
to QED3-Gross-Neveu with phases (0, pi) and s_HYQED = -S_GN.

Runs locally (2 threads) in ~3-5 minutes.
Usage:
  python run_stageA_riccati.py [--out-file ../data/stageA_riccati.json]
"""
from __future__ import annotations
import argparse
from functools import lru_cache
import json
import os
import signal
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np
from numpy import pi
from scipy.interpolate import CubicSpline
from scipy.linalg import solve
from scipy.optimize import brentq
from scipy.special import digamma, polygamma

signal.alarm(2400)


def step(b, t, h):
    q = np.sqrt(t * t + np.abs(b) ** 2)
    u = h * np.where(np.abs(q * h) < 1e-7, 1.0, np.tanh(h * q) / np.where(q == 0, 1.0, h * q))
    return (1.0 - t * u) / (1.0 + t * u), b * u / (1.0 + t * u), np.conj(b) * u / (1.0 + t * u)


def advance(z, a, b, c):
    return (b + a * z) / (1.0 + c * z)


def D_func(q):
    return (digamma(1.0 + q) - 0.5 / q) / pi


@lru_cache(None)
def calibration(h, K, low, high):
    q = np.linspace(0.0, K + 2.0, 80 * (K + 2) + 1)[:, None]
    w = np.exp(h * np.arange(-low, high + 1))
    z = np.ones_like(q)
    zs = []
    for f in w:
        z = advance(z, *step(q, f * np.exp(-h / 2.0), h))
        zs.append(z.copy())
    p = np.zeros_like(q)
    val = np.zeros_like(q)
    for f, z in zip(w[::-1], zs[::-1]):
        p = advance(p, *step(-q, f * np.exp(h / 2.0), h))
        val -= (h / pi) * f * (z - p) / (1.0 - z * p)
    adj = ((q * digamma(1.0 + q) - 0.5) / pi - val).ravel()
    adj[0] = 0.0
    return CubicSpline(q.ravel(), adj)


class RiccatiGrid:
    def __init__(self, phases, quart=0.0, M=0.0, xmin=-8.0, xmax=20.0,
                 h=0.25, K=6, pad=8.0, low=23.0, high=5.0, sub=1):
        self.x = np.arange(xmin, xmax + h / 2.0, h)
        self.r = np.exp(self.x)
        self.n = len(self.x)
        self.h = float(h)
        self.K = int(K)
        self.quart = float(quart)
        self.M = float(M)
        self.phases = list(phases)
        self.pad = int(round(pad / h))
        self.sub = int(sub)
        t = h / sub
        lo, hi = int(round(low / t)), int(round(high / t))
        self.adj = calibration(t, K, lo, hi)
        self.w = np.exp(t * np.arange(-lo, hi + 1))
        self.j = np.r_[np.zeros(len(phases)), np.arange(1, K + 1), -np.arange(1, K + 1)][:, None]
        self.weights = np.r_[[wt for _, wt in phases], np.ones(2 * K)][:, None]
        self.z0 = np.r_[np.exp(1j * pi * (np.array([th for th, _ in phases]) - 1.0)),
                        np.ones(K), -np.ones(K)][:, None]
        self.z0.real[np.abs(self.z0.real) < 1e-14] = 0.0
        self.z0.imag[np.abs(self.z0.imag) < 1e-14] = 0.0
        k = np.arange(1, K + 1, dtype=float)
        self.gc = -2.0 * np.sum(D_func(k)) + (1.0 + np.euler_gamma) / pi
        self.tail = polygamma(1, K + 1) / pi

    def source_G(self, s_gn):
        """Given S_GN = -s_HYQED, return pairing source G(x) (same convention as radial.py)."""
        t = self.h / self.sub
        n = self.pad
        X = np.pad(s_gn, (n, n), mode='edge')
        X[:n] = 0.0
        if self.sub > 1:
            xx = np.arange(len(X))
            X = CubicSpline(xx, X)(np.arange((len(xx) - 1) * self.sub + 1) / self.sub)
        n *= self.sub
        mid = 0.5 * (X[1:] + X[:-1])
        b = self.j + 1j * mid[None, :]
        w = self.w
        z = np.broadcast_to(self.z0, (len(self.j), len(w))).copy()
        zs = []
        for i in range(len(X) - 1):
            z[:, 1:] = z[:, :-1]
            if i < n:
                z[:, 0] = self.z0[:, 0]
            z = advance(z, *step(b[:, i, None], w * np.exp(-t / 2.0), t))
            if n <= i + 1 < len(X) - n and (i + 1 - n) % self.sub == 0:
                zs.append(z.copy())
        p = np.zeros_like(z)
        out = []
        for i in range(len(X) - 2, -1, -1):
            p[:, :-1] = p[:, 1:]
            p[:, -1] = 0.0
            p = advance(p, *step(-b[:, i, None].conj(), w * np.exp(t / 2.0), t))
            if not (n <= i < len(X) - n and (i - n) % self.sub == 0):
                continue
            z = zs.pop()
            fac = (w * t / pi * self.weights) / (1.0 - z * p)
            G = -((z + p) * fac).imag.sum()
            v = np.hypot(self.j, X[i])
            corr = self.weights * self.adj(v) / np.maximum(v, 1e-12)
            G += X[i] * (self.gc + corr.sum() + self.tail * X[i] ** 2)
            out.append(float(G))
        return np.array(out[::-1])

    def residual(self, s_gn, G=None):
        if G is None:
            G = self.source_G(s_gn)
        h = self.h
        lap = (np.exp(-h) * s_gn[2:] + np.exp(h) * s_gn[:-2] - 2.0 * s_gn[1:-1]) / (h * h)
        R = np.empty_like(s_gn)
        R[1:-1] = G[1:-1] + 2.0 * pi * ((-lap + 2.0 * self.quart * s_gn[1:-1] ** 3) / self.r[1:-1]
                                        + self.M * self.r[1:-1] * s_gn[1:-1])
        R[0] = s_gn[0]
        R[-1] = s_gn[-1] - s_gn[-2]
        return R


class FineRiccati(RiccatiGrid):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        kw2 = dict(kw)
        kw2["sub"] = 2 * self.sub
        self.fine = RiccatiGrid(*args, **kw2)

    def source_G(self, s_gn):
        return (4.0 * self.fine.source_G(s_gn) - super().source_G(s_gn)) / 3.0

    def jac(self, s_gn, eps=1e-6):
        coarse = RiccatiGrid(self.phases, self.quart, self.M, self.x[0], self.x[-1], self.h, min(4, self.K))
        base = coarse.residual(s_gn)
        J = np.empty((self.n, self.n))
        for i in range(self.n):
            T = s_gn.copy()
            T[i] += eps
            J[:, i] = (coarse.residual(T) - base) / eps
        return J

    def solve(self, s0_guess, tol=1e-9, maxit=35):
        s = s0_guess.copy()
        R = self.residual(s)
        hist = [float(np.max(np.abs(R)))]
        J = self.jac(s)
        for _ in range(maxit):
            if hist[-1] < tol:
                break
            ds = solve(J, -R)
            t = min(1.0, 0.4 / max(float(np.max(np.abs(ds))), 1e-12))
            for _ in range(10):
                T = s + t * ds
                v = self.residual(T)
                if np.linalg.norm(v) < np.linalg.norm(R):
                    break
                t *= 0.5
            else:
                break
            J = J + np.outer(v - R - t * (J @ ds), ds) / (t * float(ds @ ds))
            s, R = T, v
            hist.append(float(np.max(np.abs(R))))
        return s, hist


def run_case(label, lam4, xmin, xmax, h, K, sub, s0=0.3135855777):
    t0 = time.time()
    g = FineRiccati([(0.0, 0.5), (1.0, 0.5)], quart=lam4, M=0.0, xmin=xmin, xmax=xmax, h=h, K=K, sub=sub, pad=8.0)
    rho_on = 3.5 + 0.5 * np.log1p(lam4)
    guess = -s0 / (1.0 + np.exp(-(g.x - rho_on)))
    guess[0] = 0.0
    s_gn, hist = g.solve(guess, tol=1e-9, maxit=35)
    s = -s_gn
    cs = CubicSpline(g.x, s)
    rh = float(brentq(lambda z: cs(z) - 0.5 * s0, xmin + 0.5, xmax - 1.0))

    # IR fits against continuum s0
    ir_fits = {}
    for wa, wb in ((10.0, 15.0), (12.0, 17.0), (14.0, 19.0)):
        if wb > xmax - 1.5:
            continue
        sel = (g.x >= wa) & (g.x <= wb)
        dev = s0 - s[sel]
        if np.sum(dev > 1e-8) >= 5:
            ok = dev > 1e-8
            rn, dn = g.x[sel][ok], dev[ok]
            slope, intercept = np.polyfit(rn, np.log(dn), 1)
            A2 = np.column_stack([np.exp(-0.90915 * rn), np.exp(-1.0 * rn)])
            coef2, _, _, _ = np.linalg.lstsq(A2, dn, rcond=None)
            res2 = float(np.max(np.abs(A2 @ coef2 - dn)) / np.max(dn))
            ir_fits[f"[{wa:g},{wb:g}]"] = {
                "effective_exponent": float(-slope),
                "two_term_c_amp": float(coef2[0]),
                "two_term_c_kin": float(coef2[1]),
                "two_term_rel_res": res2,
            }
    dt = time.time() - t0
    rec = {
        "label": label,
        "lam4_over_y2": lam4,
        "rho_c": xmin,
        "rho_b": xmax,
        "h": h,
        "K": K,
        "sub": sub,
        "residual": hist[-1],
        "rho_half": rh,
        "y2r_half": float(np.exp(rh)),
        "s_end": float(s[-1]),
        "s_at_4": float(cs(4.0)),
        "ir_fits": ir_fits,
        "nodes": g.x.tolist(),
        "s_nodes": s.tolist(),
        "runtime_s": float(dt),
    }
    print(f"[riccati] {label:20s} {dt:5.1f}s res={hist[-1]:.1e} rho_h={rh:.5f} (y2r={np.exp(rh):.3f}) s_end={s[-1]:.7f}", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--out-file", default=os.path.join(here, "..", "data", "stageA_riccati.json"))
    args = ap.parse_args()
    t0 = time.time()
    out = {"method": "Riccati transfer matrix + exponential kinetic differences", "cases": {}}
    specs = [
        # K-convergence at lam4=0, rho_c=-8
        ("L0_K6_h25", 0.0, -8.0, 20.0, 0.25, 6, 1),
        ("L0_K10_h25", 0.0, -8.0, 20.0, 0.25, 10, 1),
        ("L0_K14_h25", 0.0, -8.0, 20.0, 0.25, 14, 1),
        ("L0_K18_h25", 0.0, -8.0, 20.0, 0.25, 18, 1),
        ("L0_K14_h125", 0.0, -8.0, 20.0, 0.125, 14, 1),
        # lam4 = 1, 10 at K=14 and K=18
        ("L1_K14_h25", 1.0, -8.0, 20.0, 0.25, 14, 1),
        ("L1_K18_h25", 1.0, -8.0, 20.0, 0.25, 18, 1),
        ("L10_K14_h25", 10.0, -8.0, 22.0, 0.25, 14, 1),
        ("L10_K18_h25", 10.0, -8.0, 22.0, 0.25, 18, 1),
        # tube-radius scan at K=14, h=0.25
        ("L0_rcm4_K14", 0.0, -4.0, 20.0, 0.25, 14, 1),
        ("L0_rcm6_K14", 0.0, -6.0, 20.0, 0.25, 14, 1),
        ("L0_rcm10_K14", 0.0, -10.0, 20.0, 0.25, 14, 1),
        ("L0_rcm12_K14", 0.0, -12.0, 20.0, 0.25, 14, 1),
        ("L1_rcm6_K14", 1.0, -6.0, 20.0, 0.25, 14, 1),
        ("L1_rcm10_K14", 1.0, -10.0, 20.0, 0.25, 14, 1),
        ("L10_rcm6_K14", 10.0, -6.0, 22.0, 0.25, 14, 1),
        ("L10_rcm10_K14", 10.0, -10.0, 22.0, 0.25, 14, 1),
    ]
    for sp in specs:
        rec = run_case(*sp)
        out["cases"][sp[0]] = rec
        with open(args.out_file, "w") as fh:
            json.dump(out, fh, indent=1)
    out["total_runtime_s"] = float(time.time() - t0)
    with open(args.out_file, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"=== Stage A Riccati COMPLETE in {out['total_runtime_s']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

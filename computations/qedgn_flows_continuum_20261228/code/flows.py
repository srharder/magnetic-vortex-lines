#!/usr/bin/env python3
"""Radial flows of the pi-flux lines of Gross-Neveu-QED3 for figures 12(b) and 13, converged in the angular modes.

Fields on x = log(y^2 r): a = a_phi, S = Sigma, U = r A_0. For each channel b = j + 1/2 - a + i S and frequency w, with
W = w r + i U, the ratios z (from the tube) and p (from infinity) of the two spinor components obey
    dz/dx = b - 2 W z - conj(b) z^2 ,      dp/dx = conj(b) + 2 W p - b p^2 .
The sources of Ampere's law, the gap equation and Gauss's law are sums over j of integrals over w of
    F: Re (z-p)/(1-zp),   G: -Im (z+p)/(1-zp),   Q: 2 Im 1/(1-zp) - U/(r dw),
times r/pi. LSODA integrates in continuous x (no transfer matrices). The integrand of the constant fields (a(r), S(r))
is subtracted with Bessel functions and its exact sum added back. The sum over |j| <= K, which converges like 1/K, is
extrapolated from K/4, K/2, K. The grid form of the classical terms and the Newton preconditioner come from
qedgn_radial_flows_20261213/code/radial.py.

Usage: python flows.py NAME H K      (NAME in CASES; writes ../data/NAME_hH_KK.npz)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import ive, kve

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.join(HERE, "..", "..", "qedgn_radial_flows_20261213")
sys.path.insert(0, os.path.join(OLD, "code"))
from radial import Grid, uniform  # noqa: E402

# name: stored start profile, lambda/y^2, [(theta/pi, weight)], fields that are nonzero
CASES = {
    "condensate_0.01": ("slow_refined_0.npz", 0.01, [(1.0, 1.0)], (0, 1, 2)),
    "screen_0.01": ("profiles/screen_0.01_0.0_0.5_0.0_0.npz", 0.01, [(1.0, 1.0)], (0,)),
    "screen_1": ("profiles/screen_1.0_0.0_0.5_0.0_1.npz", 1.0, [(1.0, 1.0)], (0,)),
    "split": ("profiles/split_1.0_0.0_0.5_0.0_1.npz", 1.0, [(1.0, 0.5), (0.0, 0.5)], (1,)),
    "quarter": ("profiles/quarter_1.0_0.0_0.5_0.0_1.npz", 1.0, None, (1,)),
}
DLOGW, RTOL, PAD = 0.5, 1e-8, 8.0


# Ratios z, p of the regular solution at constant real v = |b| > 0 (z for the standard singular mode as well).
def constant_ratios(v, wr):
    small = ((wr < 1e-4) & (v > 1.5)) | ((wr < 0.1) & (v > 20))          # Bessel functions over- or underflow
    arg, size = np.where(small, 1.0, wr), np.where(small, v, 1.0)
    s, d = ive(v - 0.5, arg), ive(v + 0.5, arg)
    ks, kd = kve(abs(v - 0.5), arg), kve(v + 0.5, arg)
    q, qk = wr / (2 * size + 1), wr / (2 * size - 1)
    return (np.where(small, (1 - q) / (1 + q), (s - d) / (s + d)),
            np.where(small, -(1 - qk) / (1 + qk), (ks - kd) / (ks + kd)))


# Pack complex channels as interleaved real and imaginary parts, so that the Jacobian is tridiagonal.
def pack(c):
    return np.column_stack([c.real, c.imag]).ravel()


# The sources (F, G, Q) of a profile Y = (a, S, U) for a set of singular-mode phases.
class Sources:
    def __init__(self, x, phases, K):
        self.x, self.K, self.ns = x, K, len(phases)
        logw = np.arange(-40 - x[-1] + 12, 9 - x[0], DLOGW)
        j = np.r_[np.zeros(self.ns), np.arange(1, K + 1), -np.arange(1, K + 1)]
        weight = np.r_[[w for _, w in phases], np.ones(2 * K)]
        start = np.r_[np.exp(1j * np.pi * (np.array([t for t, _ in phases]) - 1)), np.ones(K), -np.ones(K)]
        self.nw = len(logw)
        self.j, self.weight, self.start = [np.repeat(v, self.nw) for v in (j, weight, start)]
        self.logw = np.tile(logw, len(j))

    def __call__(self, Y):
        x, a0 = self.x, Y[0, 0]
        spline = CubicSpline(x, Y, axis=1, bc_type="natural")

        def fields(t):
            if t < x[0]:
                return a0, 0.0, Y[2, 0] * np.exp(t - x[0])               # tube: no condensate, constant voltage
            return spline(min(t, x[-1]))

        def channel(t):
            a, s, u = fields(t)
            return self.j + 0.5 - a + 1j * s, np.minimum(np.exp(self.logw + t), 1e6) + 1j * u

        def dz(t, y):
            z = y[::2] + 1j * y[1::2]
            b, W = channel(t)
            return pack(b - 2 * W * z - b.conj() * z * z)

        def dp(t, y):
            p = y[::2] + 1j * y[1::2]
            b, W = channel(-t)
            return pack(-(b.conj() + 2 * W * p - b * p * p))

        opts = dict(method="LSODA", lband=1, uband=1, rtol=RTOL, atol=RTOL * 1e-2, max_step=0.125)
        left = x[0] - PAD
        b, W = channel(left)
        wr = W.real
        z0 = np.where(wr < 1e-6, self.start, 0)                          # large wr: quasi-static start, forgets it at once
        mid = wr >= 1e-6
        z0[mid] = np.where(self.j == 0, self.start / (1 + 2 * wr), np.sign(b.real) * constant_ratios(np.maximum(abs(b), 1e-12), np.minimum(wr, 600))[0])[mid]
        z = solve_ivp(dz, (left, x[-1]), pack(z0), t_eval=x, **opts).y
        bN, WN = channel(x[-1])
        v = np.maximum(abs(bN), 1e-12)
        p0 = np.where(WN.real > 600, -v / (2 * np.maximum(WN.real, 1e-9)), constant_ratios(v, np.clip(WN.real, 1e-25, 600))[1])
        p = solve_ivp(dp, (-x[-1], -x[0]), pack(p0 * bN.conj() / v), t_eval=-x[::-1], **opts).y[:, ::-1]
        z, p = z[::2] + 1j * z[1::2], p[::2] + 1j * p[1::2]
        cut = np.array([self.K // 4, self.K // 2, self.K])
        out = np.empty((3, len(x), 3))
        for i, t in enumerate(x):
            a, s, u = Y[:, i]
            b = self.j + 0.5 - a + 1j * s
            v = np.maximum(abs(b), 1e-12)
            wr = np.exp(self.logw + t)
            m = (wr < 6000) & (wr > 1e-20)
            zc, pc = constant_ratios(v[m], wr[m])
            f0 = (zc - pc) / (1 - zc * pc)
            den = 1 - z[m, i] * p[m, i]
            g = np.zeros((3, len(wr)))
            g[0, m] = ((z[m, i] - p[m, i]) / den).real - b.real[m] / v[m] * f0
            g[1, m] = -((z[m, i] + p[m, i]) / den).imag + s / v[m] * f0
            g[2, m] = 2 * (1 / den).imag
            g *= wr * self.weight * DLOGW / np.pi
            per = g.reshape(3, -1, self.nw).sum(2)
            per[2] -= self.weight[::self.nw] * u / np.pi
            exact = uniform(a, s)
            for n, k in enumerate(cut):
                keep = np.r_[np.arange(self.ns), self.ns + np.arange(k), self.ns + self.K + np.arange(k)]
                out[n, i] = per[:, keep].sum(1) + np.array([exact[0], exact[1], 0.0])
        self.raw = out
        inverse = np.linalg.inv(np.vander(1 / (cut + 0.5), 3, increasing=True))[0]
        return np.tensordot(inverse, out, 1).T


# lambda r at which the holonomy is 1/4, and the peak of the condensate.
def summary(x, Y, lam):
    rs = np.nan
    if Y[0].min() < 0.25:
        i = np.where((Y[0][:-1] > 0.25) & (Y[0][1:] <= 0.25))[0][0]
        rs = lam * np.exp(brentq(CubicSpline(x, Y[0] - 0.25), x[i], x[i + 1]))
    return "lambda r_s %.4f  peak |Sigma| %.5f  end (a, S) %.5f %.5f" % (rs, abs(Y[1]).max(), Y[0, -1], Y[1, -1])


# Quasi-Newton solution on spacing h with the preconditioner of the old lattice solver.
def solve(name, h, K, tol=2e-6, maxit=14):
    stored, lam, phases, active = CASES[name]
    d = np.load(os.path.join(OLD, "data", stored))
    phases = phases or [tuple(v) for v in d["ph"]]
    x = np.arange(d["x"][0], d["x"][-1] + h / 2, h)
    Y = CubicSpline(d["x"], d["Y"], axis=1)(x)
    for f in range(3):
        if f not in active:
            Y[f] = 0.5 if f == 0 else 0.0
    opts = dict(lam=lam, xmin=x[0], xmax=x[-1], h=h)
    grid, sources, ids = Grid(phases, K=5, **opts), Sources(x, phases, K), np.array(active)
    t0 = time.time()
    J = grid.jac(Y, active)
    print(name, "h", h, "K", K, "phases", phases, "| start:", summary(x, Y, lam), "| Jacobian %.0fs" % (time.time() - t0), flush=True)
    R = grid.residual(Y, sources(Y))[ids].ravel()
    for it in range(maxit):
        step = np.linalg.solve(J, -R)
        step *= min(1.0, 0.2 / abs(step).max())
        Y[ids] += step.reshape(len(ids), -1)
        new = grid.residual(Y, sources(Y))[ids].ravel()
        J += np.outer(new - R - J @ step, step) / (step @ step)
        R = new
        print("  %2d |R| %.1e |step| %.1e " % (it, abs(R).max(), abs(step).max()), summary(x, Y, lam), "%.0fs" % (time.time() - t0), flush=True)
        if abs(R).max() < tol or (abs(step).max() < 1e-6):
            break
    np.savez_compressed(os.path.join(HERE, "..", "data", "%s_h%g_K%d.npz" % (name, h, K)), x=x, Y=Y, residual=abs(R).max(), lam=lam, ph=np.array(phases))


if __name__ == "__main__":
    solve(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]))

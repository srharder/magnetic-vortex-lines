#!/usr/bin/env python3
"""Continuum profile of L[pi] in QED3 (figures 9 and 16(c)) and its screening radius lambda r_s = 21.77(1).

F[r] is evaluated without a radial lattice and without transfer matrices. For each channel b = j + 1/2 - a_phi(r) and
frequency w, the ratios z (regular at the line) and p (decaying) of the two spinor components obey
    dz/dx = b (1 - z^2) - 2 w r z ,    dp/dx = b (1 - p^2) + 2 w r p ,    x = log(lambda r) ,
and F = sum_j int dw (r/pi) (z - p)/(1 - z p). LSODA integrates them in continuous x. The integrand of the constant
holonomy a_phi(r) (Bessel functions) is subtracted and its exact current (eq:qed-CJ) added back. The sum over
|j| <= K converges like 1/K and is extrapolated. Newton steps use the grid form of the Maxwell term of qed3_solver.py.
The profiles at h = 1/8 and 1/16 are extrapolated in h^2.

Usage: python refined_Lpi.py      (about one minute on two cores; writes ../data/qed3_Lpi_continuum.npz)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
from multiprocessing import Pool

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import ive, kve

from qed3_solver import QED3Fine

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
K, DLOGW, RTOL = 24, 0.5, 1e-8
CHANNEL, LOGW = [v.ravel() for v in np.meshgrid(np.arange(-K, K + 1.0), np.arange(-46, 12, DLOGW), indexing="ij")]


# Current of one standard flavor at constant holonomy (eq:qed-CJ).
def constant_current(a):
    return 1 / (2 * np.pi) if abs(a - 0.5) < 1e-9 else (1 - 4 * a * a) * np.tan(np.pi * a) / 8


# Ratios z, p at constant b; the singular channel j = 0 has the standard boundary condition.
def constant_ratios(b, wr, singular):
    standard = (b > 0) | singular
    small = ((wr < 1e-4) & (abs(b) > 1.5)) | ((wr < 0.1) & (abs(b) > 20))      # Bessel functions over- or underflow
    arg, size = np.where(small, 1.0, wr), np.where(small, abs(b), 1.0)
    s, d = ive(np.where(standard, b - 0.5, 0.5 - b), arg), ive(np.where(standard, b + 0.5, -b - 0.5), arg)
    ks, kd = kve(abs(b - 0.5), arg), kve(abs(b + 0.5), arg)
    q, qk = wr / (2 * size + 1), wr / (2 * size - 1)
    z = np.where(small, np.sign(b) * (1 - q) / (1 + q), (s - d) / (s + d))
    p = np.where(small, -np.sign(b) * (1 - qk) / (1 + qk), (ks - kd) / (ks + kd))
    return z, p


# F[r] on the grid x for the profile a, extrapolated in the number of channels.
def current(x, a):
    spline, singular = CubicSpline(x, a, bc_type="natural"), CHANNEL == 0
    holonomy = lambda t: a[0] if t <= x[0] else (a[-1] if t >= x[-1] else float(spline(t)))
    wr = lambda t: np.minimum(np.exp(LOGW + t), 1e6)
    z0, _ = constant_ratios(CHANNEL + 0.5 - a[0], np.clip(np.exp(LOGW + x[0]), 1e-25, 600), singular)
    b_end, wr_end = CHANNEL + 0.5 - a[-1], np.exp(LOGW + x[-1])
    _, p0 = constant_ratios(b_end, np.clip(wr_end, 1e-25, 600), singular)
    p0 = np.where(wr_end > 600, -b_end / (2 * wr_end), p0)
    opts = dict(method="LSODA", lband=0, uband=0, rtol=RTOL, atol=RTOL * 1e-2, max_step=0.125)
    z = solve_ivp(lambda t, z: (CHANNEL + 0.5 - holonomy(t)) * (1 - z * z) - 2 * wr(t) * z,
                  (x[0], x[-1]), z0, t_eval=x, **opts).y
    p = solve_ivp(lambda t, p: -(CHANNEL + 0.5 - holonomy(-t)) * (1 - p * p) - 2 * wr(-t) * p,
                  (-x[-1], -x[0]), p0, t_eval=-x[::-1], **opts).y[:, ::-1]
    cutoffs = np.array([K // 4, K // 2, K])
    sums = np.empty((len(x), 3))
    for i, t in enumerate(x):
        y = np.exp(LOGW + t)
        m = (y < 6000) & (y > 1e-20)
        zc, pc = constant_ratios(CHANNEL[m] + 0.5 - a[i], y[m], singular[m])
        g = np.zeros_like(y)
        g[m] = y[m] * ((z[m, i] - p[m, i]) / (1 - z[m, i] * p[m, i]) - (zc - pc) / (1 - zc * pc)) * DLOGW / np.pi
        per_channel = g.reshape(2 * K + 1, -1).sum(1)
        sums[i] = [per_channel[K - k:K + k + 1].sum() + constant_current(a[i]) for k in cutoffs]
    return np.linalg.solve(np.vander(1 / (cutoffs + 0.5), 3, increasing=True), sums.T)[0]


# Solve Ampere's law on spacing h, starting from the lattice profile of compute_flows.py.
def solve_profile(h):
    d = np.load(os.path.join(DATA, "qed3_fig9_fig16c_flows.npz"))
    x = np.arange(d["x"][0], d["x"][-1] + h / 2, h)
    a = CubicSpline(d["x"], d["a_Lpi"])(x)
    a[0] = 0.5
    grid = QED3Fine([(1.0, 1.0)], alpha=0.5, xmin=x[0], xmax=x[-1], h=h, K=3, sub=1)
    jacobian = grid.jac_a(a)
    for _ in range(3):
        residual = grid.residual_a(a, F=current(x, a))
        a = a - np.linalg.solve(jacobian, residual)
    return x, a, float(np.max(np.abs(residual)))


# Radius at which the holonomy is 1/4.
def screening_radius(x, a):
    i = np.where((a[:-1] > 0.25) & (a[1:] <= 0.25))[0][0]
    return float(np.exp(brentq(CubicSpline(x, a - 0.25), x[i], x[i + 1])))


# Solve at two spacings, extrapolate in h^2 and save.
def main():
    with Pool(2) as pool:
        (x, coarse, r1), (xf, fine, r2) = pool.map(solve_profile, [0.125, 0.0625])
    a = (4 * fine[::2] - coarse) / 3
    radii = [screening_radius(x, coarse), screening_radius(xf, fine), screening_radius(x, a)]
    print("lambda r_s at h = 1/8, 1/16, 0: %.4f %.4f %.4f" % tuple(radii), " residuals %.1e %.1e" % (r1, r2))
    np.savez_compressed(os.path.join(DATA, "qed3_Lpi_continuum.npz"), x=x, a_Lpi=a, a_L0=1 - a, lam_rs=radii[2],
                        lam_rs_h=np.array(radii[:2]))


if __name__ == "__main__":
    main()

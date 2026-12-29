#!/usr/bin/env python3
"""Leading-order QED3 radial flow solver on a logarithmic radial grid x = log(lambda r).

Solves Ampere's law (eq:methods-ampere) with the one-flavor fermion functional
determinant (eq:methods-Gamma, Sigma = 0) evaluated mode-by-mode via the Riccati
transfer method of appendix D.1. Also supports the coupled (a_phi, U = r A_tau)
system with Gauss's law for static stability checks of current-free lines
(appendix C.3).

Provenance: The Riccati transfer step (`step`, `advance`), digamma normalization
(`digamma_d`), finite-part spline calibration (`calibration`), exponential
Laplacian discretization, and Richardson substep extrapolation (`QED3Fine`) are
adapted from `computations/qedgn_radial_flows_20261213/code/radial.py` and
`improved.py`. To remove the O(exp(-2*alpha*pad)) padding transient on alternate
singular modes at small holonomy alpha, this module replaces fixed-width UV/IR
padding by exact discrete-lattice semi-infinite UV/IR initialization and tracks
the low-frequency linear slope eta_pm(x) of real singular modes (theta in {0, pi})
without floating-point cancellation.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

from functools import lru_cache

import numpy as np
from numpy import pi
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh, solve
from scipy.special import digamma, polygamma


# Compute Mobius transfer coefficients across a log-radius step h at midpoint (b, t).
def step(b, t, h):
    q = np.sqrt(t * t + np.abs(b) ** 2)
    qh = h * q
    u = h * np.where(np.abs(qh) < 1e-7, 1.0, np.tanh(qh) / np.where(q == 0, 1.0, qh))
    denom = 1.0 + t * u
    return (1.0 - t * u) / denom, b * u / denom, np.conj(b) * u / denom


# Apply a Mobius transfer step (a, b, c) to a Riccati ratio z.
def advance(z, a, b, c):
    return (b + a * z) / (1.0 + c * z)


# Evaluate the H^2 x S^1 channel function (digamma(1 + q) - 1/(2q)) / pi.
def digamma_d(q):
    return (digamma(1.0 + q) - 0.5 / q) / pi


# Evaluate exact discrete-lattice linear decay and drive coefficients for the
# low-frequency slope eta(x) = (1 +/- z(x, w)) / w of a real singular mode.
def eta_step_coeff(b_eff, t):
    bt = b_eff * t
    fac = np.where(np.abs(bt) < 1e-7, 1.0 + bt ** 2 / 6.0, np.sinh(bt) / np.where(bt == 0, 1.0, bt))
    decay = np.exp((2.0 * b_eff - 1.0) * t)
    drive = 2.0 * t * np.exp((b_eff - 0.5) * t) * fac
    return decay, drive


# Calibrate the finite-part spline correction matching each constant standard
# discrete mode on the log-frequency grid to its exact H^2 x S^1 value.
@lru_cache(None)
def calibration(t, K, lo, hi):
    q = np.linspace(0.0, K + 2.0, 80 * (K + 2) + 1)[:, None]
    w = np.exp(t * np.arange(-lo, hi + 1))
    z = np.ones_like(q)
    zs = []
    for f in w:
        z = advance(z, *step(q, f * np.exp(-0.5 * t), t))
        zs.append(z.copy())
    p = np.zeros_like(q)
    val = np.zeros_like(q)
    for f, z_cur in zip(w[::-1], zs[::-1]):
        p = advance(p, *step(-q, f * np.exp(0.5 * t), t))
        val -= (t / pi) * f * (z_cur - p) / (1.0 - z_cur * p)
    adj = ((q * digamma(1.0 + q) - 0.5) / pi - val).ravel()
    adj[0] = 0.0
    return CubicSpline(q.ravel(), adj)


# Single-grid QED3 radial solver on x = log(lambda r) in [xmin, xmax] with spacing h.
class QED3Grid:
    # Initialize grid, channel weights, UV phases, and calibrated subtraction constants.
    def __init__(self, phases, alpha=0.5, xmin=-4.0, xmax=20.0, h=0.25, K=6, low=23.0, high=5.0, sub=1):
        self.x = np.arange(xmin, xmax + 0.5 * h, h)
        self.r = np.exp(self.x)
        self.n = len(self.x)
        self.h = float(h)
        self.K = int(K)
        self.alpha = float(alpha)
        self.phases = list(phases)
        self.low = float(low)
        self.high = float(high)
        self.sub = int(sub)
        t = self.h / self.sub
        lo, hi = round(self.low / t), round(self.high / t)
        self.adj = calibration(t, self.K, lo, hi)
        self.w = np.exp(t * np.arange(-lo, hi + 1))
        self.j = np.r_[np.zeros(len(self.phases)), np.arange(1, self.K + 1), -np.arange(1, self.K + 1)][:, None]
        self.weights = np.r_[[wt for _, wt in self.phases], np.ones(2 * self.K)][:, None]
        self.z0 = np.r_[
            np.exp(1j * pi * (np.array([th for th, _ in self.phases], dtype=float) - 1.0)),
            np.ones(self.K),
            -np.ones(self.K),
        ][:, None]
        self.z0.real[np.abs(self.z0.real) < 1e-14] = 0.0
        self.z0.imag[np.abs(self.z0.imag) < 1e-14] = 0.0
        k = np.arange(1, self.K + 1, dtype=float)
        self.fc = 2.0 * np.sum(digamma_d(k) + k * (polygamma(1, k) - 0.5 / k ** 2) / pi) - (0.5 + np.euler_gamma) / pi
        self.tail = polygamma(1, self.K + 1) / pi

    # Build the exact semi-infinite discrete-lattice left solution z(w) for constant b_vec (and U=0).
    def _semi_inf_z(self, b_vec):
        t = self.h / self.sub
        w = self.w
        M = len(b_vec)
        z = np.empty((M, len(w)), dtype=np.complex128)
        cur = self.z0[:, 0].astype(np.complex128).copy()
        for m in range(M):
            z0 = cur[m]
            b = float(b_vec[m])
            if abs(z0.imag) < 1e-12 and abs(abs(z0.real) - 1.0) < 1e-12:
                sgn = z0.real
                b_eff = -sgn * b
                if b_eff < 0.5 - 1e-12:
                    decay, drive = eta_step_coeff(b_eff, t)
                    cur[m] = sgn - sgn * (drive / (1.0 - decay)) * (w[0] * np.exp(-t))
        cur = advance(cur, *step(b_vec, w[0] * np.exp(-0.5 * t), t))
        z[:, 0] = cur
        for k in range(1, len(w)):
            cur = advance(cur, *step(b_vec, w[k] * np.exp(-0.5 * t), t))
            z[:, k] = cur
        return z

    # Build the exact semi-infinite discrete-lattice right solution p(w) for constant b_vec (and U_ir).
    def _semi_inf_p(self, b_vec, u_ir=0.0):
        t = self.h / self.sub
        w = self.w
        p = np.empty((len(b_vec), len(w)), dtype=np.complex128)
        cur = np.zeros(len(b_vec), dtype=np.complex128)
        u_eff = u_ir * np.tanh(0.5 * t) / (0.5 * t)
        for k in range(len(w) - 1, -1, -1):
            cur = advance(cur, *step(-b_vec, w[k] * np.exp(0.5 * t) + 1j * u_eff, t))
            p[:, k] = cur
        return p

    # Compute the angular current F[r] and charge density Q[r] for profiles (a(x), u(x)).
    def source_FQ(self, a, u=None):
        a = np.asarray(a, dtype=float)
        has_u = u is not None and np.any(u != 0.0)
        u_arr = np.zeros_like(a) if u is None else np.asarray(u, dtype=float)
        t = self.h / self.sub
        if self.sub > 1:
            xx = np.arange(len(a))
            xf = np.arange((len(a) - 1) * self.sub + 1) / self.sub
            af = CubicSpline(xx, a)(xf)
            uf = CubicSpline(xx, u_arr)(xf) if has_u else np.zeros_like(af)
        else:
            af = a
            uf = u_arr

        mid_a = 0.5 * (af[1:] + af[:-1])
        mid_u = 0.5 * (uf[1:] + uf[:-1]) * (np.tanh(0.5 * t) / (0.5 * t))
        b = self.j + 0.5 - mid_a[None, :]
        b_uv = (self.j[:, 0] + 0.5 - af[0]).astype(float)
        b_ir = (self.j[:, 0] + 0.5 - af[-1]).astype(float)

        w = self.w
        z = self._semi_inf_z(b_uv)
        # If u[0] != 0, integrate over a short left pad with decaying u(x) = u[0] * exp(x - xmin)
        # (matching radial.py line 94 for constant physical voltage A_tau inside the tube).
        if has_u and abs(u_arr[0]) > 0.0:
            n_pad = round(8.0 / t)
            u_pad = u_arr[0] * np.exp(t * np.arange(-n_pad, 0))
            mid_up = 0.5 * (u_pad + np.r_[u_pad[1:], u_arr[0]]) * (np.tanh(0.5 * t) / (0.5 * t))
            for up in mid_up:
                z[:, 1:] = z[:, :-1]
                z = advance(z, *step(b_uv[:, None], w * np.exp(-0.5 * t) + 1j * up, t))

        M = len(b_uv)
        is_real_sing = np.zeros(M, dtype=bool)
        eta = np.zeros(M, dtype=float)
        if not has_u:
            for m in range(len(self.phases)):
                z0 = self.z0[m, 0]
                if abs(z0.imag) < 1e-12 and abs(abs(z0.real) - 1.0) < 1e-12:
                    is_real_sing[m] = True
                    sgn = z0.real
                    b_eff = -sgn * b_uv[m]
                    decay, drive = eta_step_coeff(b_eff, t)
                    eta[m] = drive / (1.0 - decay)

        zs = [z.copy()]
        for i in range(len(mid_a)):
            z_new0 = self.z0[:, 0].copy()
            if not has_u:
                for m in range(len(self.phases)):
                    if is_real_sing[m]:
                        sgn = self.z0[m, 0].real
                        b_eff = -sgn * b[m, i]
                        decay, drive = eta_step_coeff(b_eff, t)
                        z_new0[m] = sgn - sgn * eta[m] * (w[0] * np.exp(-t))
                        eta[m] = decay * eta[m] + drive
            z[:, 1:] = z[:, :-1]
            if not has_u:
                for m in range(M):
                    if is_real_sing[m]:
                        z[m, 0] = z_new0[m]
            z = advance(z, *step(b[:, i, None], w * np.exp(-0.5 * t) + 1j * mid_u[i], t))
            if (i + 1) % self.sub == 0:
                zs.append(z.copy())

        p = self._semi_inf_p(b_ir, u_ir=float(uf[-1]) if has_u else 0.0)
        out_F = []
        out_Q = []

        # Combine left and right ratios at coarse node idx_coarse with calibrated counterterms.
        def eval_at(idx_coarse, z_cur, p_cur):
            fac = (w * t / pi * self.weights) / (1.0 - z_cur * p_cur)
            F_raw = ((z_cur - p_cur) * fac).real.sum()
            Q_val = 2.0 * fac.imag.sum() - (2 * self.K + 1) * u_arr[idx_coarse] / pi
            d = 0.5 - a[idx_coarse]
            k_vec = self.j[:, 0] + d
            v = np.abs(k_vec)
            corr = self.weights[:, 0] * self.adj(v) / np.maximum(v, 1e-12)
            F_val = F_raw + self.fc * d - (k_vec * corr).sum() + self.tail * d * (d ** 2 / 3.0)
            return F_val, Q_val

        f_last, q_last = eval_at(self.n - 1, zs.pop(), p)
        out_F.append(f_last)
        out_Q.append(q_last)
        for i in range(len(mid_a) - 1, -1, -1):
            p[:, :-1] = p[:, 1:]
            p[:, -1] = 0.0
            p = advance(p, *step(-b[:, i, None], w * np.exp(0.5 * t) + 1j * mid_u[i], t))
            if i % self.sub == 0:
                fv, qv = eval_at(i // self.sub, zs.pop(), p)
                out_F.append(fv)
                out_Q.append(qv)
        return np.array(out_F[::-1]), np.array(out_Q[::-1])

    # Convenience wrapper returning F(x) for a purely magnetic profile (U = 0).
    def source_F(self, a):
        return self.source_FQ(a)[0]

    # Evaluate Ampere's law residual R_a (eq:methods-ampere) for U = 0.
    def residual_a(self, a, F=None):
        if F is None:
            F = self.source_F(a)
        h = self.h
        r = self.r
        lap = (np.exp(-h) * a[2:] + np.exp(h) * a[:-2] - 2.0 * a[1:-1]) / h ** 2
        R = np.empty_like(a)
        R[1:-1] = F[1:-1] - (2.0 * pi / r[1:-1]) * (lap - a[1:-1] * 2.0 * (np.cosh(h) - 1.0) / h ** 2)
        R[0] = a[0] - self.alpha
        R[-1] = a[-1] - a[-2]
        return R

    # Evaluate coupled Ampere + Gauss residual (R_a, R_U) for (a(x), u(x)).
    def residual_au(self, a, u, src=None):
        F, Q = self.source_FQ(a, u) if src is None else src
        h = self.h
        r = self.r
        lap = lambda f: (np.exp(-h) * f[2:] + np.exp(h) * f[:-2] - 2.0 * f[1:-1]) / h ** 2
        Ra = np.empty_like(a)
        Ru = np.empty_like(u)
        Ra[1:-1] = F[1:-1] - (2.0 * pi / r[1:-1]) * (lap(a) - a[1:-1] * 2.0 * (np.cosh(h) - 1.0) / h ** 2)
        Ru[1:-1] = Q[1:-1] + (2.0 * pi / r[1:-1]) * lap(u)
        Ra[0] = a[0] - self.alpha
        Ru[0] = (u[1] * np.exp(-h) - u[0]) * 2.0 * pi / (h * r[0]) + 0.5 * h * Q[0]
        Ra[-1] = a[-1] - a[-2]
        Ru[-1] = u[-1] - u[-2]
        return Ra, Ru


# Richardson-extrapolated QED3 radial solver combining step sizes h/sub and h/(2*sub).
class QED3Fine(QED3Grid):
    # Initialize coarse and fine substep grids on the same radial mesh.
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        kw2 = dict(kw)
        kw2["sub"] = 2 * self.sub
        self.fine = QED3Grid(*args, **kw2)

    # Return O(t^2)-extrapolated (F, Q) sources.
    def source_FQ(self, a, u=None):
        f2, q2 = self.fine.source_FQ(a, u)
        f1, q1 = super().source_FQ(a, u)
        return (4.0 * f2 - f1) / 3.0, (4.0 * q2 - q1) / 3.0

    # Return O(t^2)-extrapolated angular current F(x).
    def source_F(self, a):
        return self.source_FQ(a)[0]

    # Compute a coarse preconditioner Jacobian dR_a/da for Newton-Broyden solves.
    def jac_a(self, a, eps=1e-6):
        coarse = QED3Grid(self.phases, self.alpha, self.x[0], self.x[-1], self.h, min(3, self.K), self.low, self.high)
        base = coarse.residual_a(a)
        J = np.empty((self.n, self.n))
        for i in range(self.n):
            T = a.copy()
            T[i] += eps
            J[:, i] = (coarse.residual_a(T) - base) / eps
        return J

    # Solve R_a(a) = 0 by Newton's method with Broyden updates and backtracking line search.
    def newton_a(self, a, tol=1e-8, maxit=40, lo_bound=-0.05, hi_bound=1.05):
        a = np.asarray(a, dtype=float).copy()
        R = self.residual_a(a)
        hist = [float(np.max(np.abs(R)))]
        J = self.jac_a(a)
        for _ in range(maxit):
            if hist[-1] < tol:
                break
            da = solve(J, -R)
            t = min(1.0, 0.35 / max(float(np.max(np.abs(da))), 1e-12))
            for _ in range(12):
                T = a + t * da
                if np.any(T <= lo_bound) or np.any(T >= hi_bound):
                    t *= 0.5
                    continue
                v = self.residual_a(T)
                if np.linalg.norm(v) < np.linalg.norm(R):
                    break
                t *= 0.5
            else:
                J = self.jac_a(a)
                da = solve(J, -R)
                t = min(1.0, 0.35 / max(float(np.max(np.abs(da))), 1e-12))
                ok = False
                for _ in range(12):
                    T = a + t * da
                    if np.any(T <= lo_bound) or np.any(T >= hi_bound):
                        t *= 0.5
                        continue
                    v = self.residual_a(T)
                    if np.linalg.norm(v) < np.linalg.norm(R):
                        ok = True
                        break
                    t *= 0.5
                if not ok:
                    break
            denom = t * float(np.dot(da, da))
            if denom > 0.0:
                J = J + np.outer(v - R - t * (J @ da), da) / denom
            a, R = T, v
            hist.append(float(np.max(np.abs(R))))
        return a, hist

    # Compute the lowest eigenvalues of the static holonomy Hessian in the conformal L^2(H^2)
    # measure (both fixed-U and Gauss-law Schur-complement projected, following modes.py and app. C.3).
    def stability_eigenvalues(self, a, cut=2.0, eps=1e-4, use_fine=False):
        eval_obj = self if use_fine else super()
        n = self.n
        u0 = np.zeros(n)
        Jaa = np.empty((n, n))
        Jau = np.empty((n, n))
        Jua = np.empty((n, n))
        Juu = np.empty((n, n))
        for j in range(n):
            ap = a.copy(); ap[j] += eps
            am = a.copy(); am[j] -= eps
            rap, rup = eval_obj.residual_au(ap, u0)
            ram, rum = eval_obj.residual_au(am, u0)
            Jaa[:, j] = 0.5 * (rap - ram) / eps
            Jua[:, j] = 0.5 * (rup - rum) / eps
            up = u0.copy(); up[j] += eps
            um = u0.copy(); um[j] -= eps
            rap, rup = eval_obj.residual_au(a, up)
            ram, rum = eval_obj.residual_au(a, um)
            Jau[:, j] = 0.5 * (rap - ram) / eps
            Juu[:, j] = 0.5 * (rup - rum) / eps
        kk = np.where((self.x > self.x[0] + 1e-3) & (self.x < self.x[-1] - cut))[0]
        ee = np.arange(n - 1)  # inner voltage free, outer voltage fixed
        x_act = self.x[kk]
        scale = np.exp(0.5 * (x_act[None, :] - x_act[:, None]))
        H_fixed = Jaa[np.ix_(kk, kk)] * scale
        H_schur = (Jaa[np.ix_(kk, kk)] - Jau[np.ix_(kk, ee)] @ solve(Juu[np.ix_(ee, ee)], Jua[np.ix_(ee, kk)])) * scale
        asym_fixed = float(np.max(np.abs(H_fixed - H_fixed.T)) / max(np.max(np.abs(H_fixed)), 1e-12))
        asym_schur = float(np.max(np.abs(H_schur - H_schur.T)) / max(np.max(np.abs(H_schur)), 1e-12))
        ev_fixed = eigh(0.5 * (H_fixed + H_fixed.T), eigvals_only=True)
        ev_schur = eigh(0.5 * (H_schur + H_schur.T), eigvals_only=True)
        return dict(
            lowest_fixed_U=[float(v) for v in ev_fixed[:4]],
            lowest_schur_gauss=[float(v) for v in ev_schur[:4]],
            asym_fixed=asym_fixed,
            asym_schur=asym_schur,
            x_active=[float(x_act[0]), float(x_act[-1])],
        )

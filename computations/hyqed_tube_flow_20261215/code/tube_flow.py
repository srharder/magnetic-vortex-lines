"""Radial saddle-point equations of Higgs-Yukawa-QED with the tube that defines the line included (leading order in 1/N, critical point, y^2 = 1).

The grid starts at the edge r1 of the centre.  There the flux pi is complete and the Yukawa partners obey normal boundary conditions with the
phase difference dtheta (dtheta = pi for a large mass m_3 at the centre).  For r1 < r < eps a potential well -v |Phi|^2, v = V0/eps^2, makes Phi condense.
Nothing is imposed at r = eps or beyond: s(r), and if asked the holonomy a(r) and the electric potential U(r), are solved for at every radius.
The fermion determinant is that of ../../hyqed_split_flows_20261213/code/nambu_riccati_split.py; the well and the regular start of Phi are new."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
# the solvers nambu_riccati_split.py and bdg_split.py live in hyqed_split_flows_20261213
sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "hyqed_split_flows_20261213" / "code"))
import nambu_riccati_split as nr

S0 = 0.3135855777026853


# The solver with a potential well for Phi inside the tube and d|Phi|/dr = 0 at r1
class TubeGrid(nr.NambuFine):
    def __init__(self, dtheta, log_eps, log_r1, V0, centre=None, **kw):
        th = centre if centre is not None else (0.0, dtheta)
        super().__init__([(("normal", *th), 1.0)], w=1, alpha=0.5, xmin=log_r1, **kw)
        self.V0, self.log_eps = V0, log_eps
        self.well = V0 * np.exp(2 * (self.x - log_eps)) / (1 + np.exp((self.x - log_eps) / 0.1))

    # Equations of the base class plus the well; regular Phi at the inner end
    def residual(self, Y, src=None, **kw):
        R = super().residual(Y, src=src, **kw)
        R[1, 1:-1] -= 2 * np.pi * self.well[1:-1] * Y[1, 1:-1] / self.r[1:-1]
        R[1, 0] = Y[1, 0] - Y[1, 1] * np.exp(-self.h)
        return R * self.scale

    # The gap equation is multiplied by r inside the Yukawa scale, so that all rows have similar size
    @property
    def scale(self):
        f = np.ones((3, self.n)); f[:, 1:-1] = np.minimum(1.0, self.r[1:-1])
        return f

    # Jacobian of the un-extrapolated source, same number of modes
    def fast_jac(self, Y, ids, eps=1e-6):
        idx = list(ids)
        src = lambda T: nr.NambuGrid.source(self, T)
        base = self.residual(Y, src=src(Y))[idx].ravel()
        J = np.empty((len(base), len(base)))
        for i in range(len(base)):
            T = Y.copy(); T[idx[i // self.n], i % self.n] += eps
            J[:, i] = (self.residual(T, src=src(T))[idx].ravel() - base) / eps
        return J

    # Newton iteration with a relative step limit
    def solve(self, Y, ids=(1,), tol=1e-9, maxit=60, refresh=6, verbose=False):
        idx = list(ids); Y = Y.copy()
        R = self.residual(Y)[idx].ravel(); J = self.fast_jac(Y, ids)
        for it in range(maxit):
            norm = np.max(np.abs(R))
            if norm < tol:
                break
            row = np.maximum(np.abs(J).max(1), 1e-12)
            dy = np.linalg.solve(J / row[:, None], -R / row)
            t = min(1.0, 0.5 / max(np.max(np.abs(dy) / (0.5 + np.abs(Y[idx].ravel()))), 1e-12))
            for _ in range(10):
                T = Y.copy(); T[idx] += t * dy.reshape(len(idx), -1)
                v = self.residual(T)[idx].ravel()
                if np.linalg.norm(v / row) < np.linalg.norm(R / row):
                    break
                t /= 2
            else:
                break
            J += np.outer(v - R - t * (J @ dy), dy) / (t * (dy @ dy))
            Y, R = T, v
            if verbose:
                print(f"   it {it} t={t:.3f} |R|={np.max(np.abs(R)):.2e} smax={Y[1].max():.3f} send={Y[1,-1]:.4f}", flush=True)
            if (it + 1) % refresh == 0:
                J = self.fast_jac(Y, ids)
        return Y, float(np.max(np.abs(R)))

    # |W| and |V| of the zero-energy boundary condition as a function of r
    def boundary_condition(self, Y):
        Z = self.zero_energy_Z(Y, kbar=0.0)
        return np.abs(Z[:, 0, 0]), np.abs(Z[:, 0, 1])

    # Starting profile: the gap equation with the local source G = (s - s0)(s + 1/(2 pi s0)), which is right at s -> 0, s0 and infinity
    def local_start(self, s_begin=None):
        x, r, h = self.x, self.r, self.h
        b = 1 / (2 * np.pi * S0)
        s = s_begin.copy() if s_begin is not None else S0 + 12 * np.exp(-0.5 * np.abs(x - 0.0)) * (x > self.log_eps) + 3 * np.exp(x - self.log_eps) * (x <= self.log_eps)
        for it in range(400):
            f = np.empty(self.n); J = np.zeros((self.n, self.n))
            i = np.arange(1, self.n - 1)
            lap = (np.exp(-h) * s[2:] + np.exp(h) * s[:-2] - 2 * s[1:-1]) / h**2
            f[1:-1] = r[1:-1] * (s[1:-1] - S0) * (s[1:-1] + b) + 2 * np.pi * (-lap + 2 * self.quart * s[1:-1]**3 - self.well[1:-1] * s[1:-1])
            J[i, i] = r[1:-1] * (2 * s[1:-1] + b - S0) + 2 * np.pi * (2 / h**2 + 6 * self.quart * s[1:-1]**2 - self.well[1:-1])
            J[i, i + 1] = -2 * np.pi * np.exp(-h) / h**2; J[i, i - 1] = -2 * np.pi * np.exp(h) / h**2
            f[0] = s[0] - s[1] * np.exp(-h); J[0, 0] = 1; J[0, 1] = -np.exp(-h)
            f[-1] = s[-1] - s[-2]; J[-1, -1] = 1; J[-1, -2] = -1
            row = np.abs(J).max(1)
            ds = np.linalg.solve(J / row[:, None], -f / row)
            step = min(1.0, 0.5 / np.max(np.abs(ds) / (0.2 + np.abs(s))))
            s = np.maximum(s + step * ds, 1e-12)
            if np.max(np.abs(ds)) < 1e-10:
                break
        Y = np.zeros((3, self.n)); Y[0] = 0.5; Y[1] = s
        return Y, it

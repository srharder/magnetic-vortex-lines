"""Galerkin-Newton solver for the radial cloud Sigma(rho) of a half-flux line (leading order in 1/N_f).

Profile: Sigma(rho) = background(rho) + sum_j c_j b_j(rho), with hat functions b_j on the interior nodes of the
field grid [rho_a, rho_b] (spacing H).  Outside the field grid the profile equals the background (pinned:
the lattice conformal value with its linear mass correction on the UV side, or a fixed tail on the IR side).
Total energy per N (flat units, per unit line length):
  E = E_f + pi C int e^{-rho} Sigma^2 + 2 pi int [ M Sigma^2 + (1/y^2) e^{-2rho} (Sigma'-Sigma)^2
                                                    + (lambda_4/y^4) e^{-2rho} Sigma^4 ]
The Galerkin gradient g_j = dE/dc_j; the local residual in conformal units is r_j = g_j/(2 pi delta sum_n e^{-rho_n} b_j(n)).
"""
from __future__ import annotations
import time
import numpy as np
import bdg_radial as br


class FieldGrid:
    def __init__(self, lat, rho_a, rho_b, H):
        self.nodes = np.arange(rho_a, rho_b + 1e-9, H)
        self.H = H
        x = lat.rho
        nod = self.nodes
        B = np.maximum(0.0, 1.0 - np.abs((x[:, None] - nod[None, 1:-1]) / H))
        B[(x < nod[0]) | (x > nod[-1])] = 0.0
        self.B = B                                   # (N_sites, n_unknowns)
        self.n = B.shape[1]
        self.norm = 2 * np.pi * lat.delta * (np.exp(-x)[:, None] * B).sum(axis=0)

    def profile(self, c, background):
        return background + self.B @ c


class Problem:
    def __init__(self, lat, spec, C, M=0.0, y2=None, lam4=0.0, field=None, background=None, kappa0_links=None):
        self.lat, self.spec, self.C = lat, spec, C
        self.M, self.y2, self.lam4 = M, y2, lam4
        self.field = field
        self.bg = np.zeros(lat.N) if background is None else background
        self.kappa0_links = kappa0_links
        self.calls = 0

    # tree-level energy gradient wrt site masses m_n (per N)
    def tree_site_gradient(self, m):
        lat = self.lat
        dl = lat.delta
        x = lat.rho
        g = 2 * np.pi * dl * 2 * self.M * m                      # mass
        g += 2 * np.pi * dl * self.C * np.exp(-x) * m             # counterterm (pi C int e^-rho S^2)
        if self.y2 is not None:
            xm = 0.5 * (x[1:] + x[:-1])
            wgt = np.exp(-2 * xm) / self.y2
            D = (m[1:] - m[:-1]) / dl - 0.5 * (m[1:] + m[:-1])
            # E_kin = 2 pi sum dl wgt D^2 ; dD/dm_{n+1} = 1/dl - 1/2, dD/dm_n = -1/dl - 1/2
            t = 2 * np.pi * dl * 2 * wgt * D
            g[1:] += t * (1 / dl - 0.5)
            g[:-1] += t * (-1 / dl - 0.5)
            if self.lam4:
                g += 2 * np.pi * dl * (self.lam4 / self.y2 ** 2) * np.exp(-2 * x) * 4 * m ** 3
        return g

    def site_total_gradient(self, m):
        self.calls += 1
        gf = br.site_gradient(self.lat, m, self.spec, kappa0_links=self.kappa0_links)
        return gf, gf + self.tree_site_gradient(m)

    def galerkin(self, c):
        m = self.field.profile(c, self.bg)
        gf, gt = self.site_total_gradient(m)
        return self.field.B.T @ gt, m, gf, gt

    def residual(self, c):
        g, m, gf, gt = self.galerkin(c)
        return g / self.field.norm

    def local_residual(self, m, gt):
        """pointwise gap equation in conformal units (smoothed over the staggering)."""
        return br.smooth3(br.conformal_density(self.lat, gt))

    def jacobian_fd(self, c, eps=1e-5, verbose=False):
        n = len(c)
        J = np.zeros((n, n))
        t0 = time.time()
        for j in range(n):
            cp = c.copy(); cp[j] += eps
            cm = c.copy(); cm[j] -= eps
            J[:, j] = (self.galerkin(cp)[0] - self.galerkin(cm)[0]) / (2 * eps)
            if verbose and j % 10 == 0:
                print(f"   jac col {j}/{n}  {time.time() - t0:.1f}s", flush=True)
        return J

    def newton(self, c0, J=None, tol=1e-9, maxit=30, verbose=True, refresh=False):
        c = c0.copy()
        if J is None:
            J = self.jacobian_fd(c, verbose=verbose)
        hist = []
        g, m, gf, gt = self.galerkin(c)
        r = g / self.field.norm
        for it in range(maxit):
            rn = float(np.abs(r).max())
            hist.append(rn)
            if verbose:
                print(f"  newton it {it}: max|r| = {rn:.3e}", flush=True)
            if rn < tol:
                break
            step = np.linalg.solve(J, -g)
            lam = 1.0
            for _ in range(8):
                ct = c + lam * step
                gt_, mt, gft, gtt = self.galerkin(ct)
                rt = gt_ / self.field.norm
                if np.abs(rt).max() < rn or lam < 0.02:
                    break
                lam *= 0.5
            # Broyden update of J (good Broyden)
            dc = ct - c
            dg = gt_ - g
            J = J + np.outer(dg - J @ dc, dc) / (dc @ dc)
            c, g, m, gf, gt, r = ct, gt_, mt, gft, gtt, rt
            if refresh and it in (3, 8):
                J = self.jacobian_fd(c)
        return dict(c=c, m=m, gf=gf, gt=gt, r=r, hist=hist, J=J, calls=self.calls)

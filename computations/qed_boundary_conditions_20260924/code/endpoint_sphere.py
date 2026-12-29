#!/usr/bin/env python3
"""Stage 6: the punctured-sphere Dirac problem for the endpoint of a holonomy line, in the cylinder frame.

S^2 (unit) with polar angle vartheta, rho = log tan(vartheta/2) in (-inf, inf), metric (drho^2 + dphi^2)/cosh^2(rho).
Conformal covariance: D_S2 = Omega^{-3/2} D_cyl Omega^{1/2}, Omega = 1/cosh rho, so the radial-quantization Hamiltonian
eigenproblem becomes  H_j chi = E Omega chi  with  H_j = -i s1 d/drho + s2 kappa_j(rho),  kappa_j(rho) = j - A(rho),
j in Z + 1/2 (spinors antiperiodic in the polar frame), chi = (u, v) the s3 components; zero-energy tails u ~ e^{kappa rho},
v ~ e^{-kappa rho}.  Puncture at rho -> -inf with A -> alpha and boundary spinor (cos(theta/2), i sin(theta/2)) in the
exceptional channel (kappa -> 0 at half flux); regular pole at rho -> +inf with A -> 0.

Discretization: staggered grid, u on integer sites, v on half sites, second order; interleaved ordering gives a Hermitian
tridiagonal matrix; the phase v -> i v makes it real; the weight Omega is symmetrized as W^{-1/2} H W^{-1/2}.
Wall conditions: at each wall the growing zero-energy component is eliminated (Robin/Dirichlet), or the theta relation
v = i tan(theta/2) u is imposed (kappa = 0 wall); the 'far puncture' of a straight line uses theta + pi."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh_tridiagonal


class Sphere:
    def __init__(self, L=14.0, h=0.02):
        self.L = float(L); self.h = float(h)
        self.N = int(round(2 * L / h))
        self.rho_u = -L + self.h * np.arange(self.N + 1)          # u sites 0..N
        self.rho_v = -L + self.h * (np.arange(self.N) + 0.5)      # v sites 0..N-1
        self.Om_u = 1 / np.cosh(self.rho_u); self.Om_v = 1 / np.cosh(self.rho_v)

    @staticmethod
    def walls(kappa_left, kappa_right):
        """Regular-pole wall types from the local zero-energy exponents: u ~ e^{kappa rho} grows at the right wall
        (kill u there) if kappa > 0, v grows if kappa < 0; at the left wall the roles are exchanged."""
        left = "v0" if kappa_left > 0 else "u0"
        right = "u0" if kappa_right > 0 else "v0"
        return left, right

    def spectrum(self, j, A_u, A_v, left, right, vectors=False, mu_u=None, mu_v=None):
        """Eigenvalues (and vectors) of channel j for the profile A (on u and v sites) with wall conditions
        left/right in {'u0': u -> 0 (v type), 'v0': v -> 0 (u type), ('theta', theta)}.  Returns E (ascending) and,
        if requested, the eigenvectors in the interleaved real basis."""
        h = self.h; N = self.N
        ku = j - A_u; kv = j - A_v
        # unknowns: u_0..u_N (N+1) and v_{1/2}..v_{N-1/2} (N); interleaved: x = (u0, v0, u1, v1, ..., u_{N-1}, v_{N-1}, u_N)
        # equations (times i): (v_{n+1/2} - v_{n-1/2})/h + ku_n (v_{n+1/2} + v_{n-1/2})/2 = i E Om_n u_n
        #                       (u_{n+1} - u_n)/h - kv_n (u_{n+1} + u_n)/2 = i E Om_{n+1/2} v_{n+1/2}
        # with v -> i v: real symmetric tridiagonal.  Diagonal entries arise only from wall eliminations.
        M = 2 * N + 1
        diag = np.zeros(M); off = np.zeros(M - 1); wgt = np.zeros(M)
        wgt[0::2] = self.Om_u; wgt[1::2] = self.Om_v
        if mu_u is not None:                       # temporal potential: (H - mu Omega) chi = E Omega chi
            diag[0::2] -= mu_u * self.Om_u; diag[1::2] -= mu_v * self.Om_v
        # couplings: u_n to v_{n+1/2}: coefficient of v_{n+1/2} in the u_n equation is (1/h + ku_n/2) (times i v) -> real
        # symmetric partner: coefficient of u_n in the v_{n+1/2} equation is -(1/h + kv_n/2) ... build from the two
        # first-order equations symmetrically: use the average of the two estimates for consistency of hermiticity.
        # u_n -- v_{n+1/2}:  a_n = 1/h + (ku_n + kv_n)/4 ; u_{n+1} -- v_{n+1/2}: b_n = -(1/h) + (ku_{n+1} + kv_n)/4
        a = 1 / h + (ku[:-1] + kv) / 4
        b = -1 / h + (ku[1:] + kv) / 4
        off[0::2] = a          # between x_{2n} = u_n and x_{2n+1} = v_{n+1/2}
        off[1::2] = b          # between x_{2n+1} = v_{n+1/2} and x_{2n+2} = u_{n+1}
        # walls: 'v0' = natural (ghost v = 0, no term); 'u0' = Dirichlet on the boundary u site (site removed);
        # ('theta', th) = v_ghost = i tan(th/2) u_boundary, a real diagonal term; |tan| > 50 is treated as pure v ('u0').
        lo, hi = 0, M
        def wall_term(w, side):
            nonlocal lo, hi
            if w == "v0":
                return
            if w == "u0":
                if side == "L": lo = 1
                else: hi = M - 1
                return
            t = np.tan(w[1] / 2)
            if abs(t) > 50:
                if side == "L": lo = 1
                else: hi = M - 1
            elif side == "L":
                diag[0] += -(1 / h - ku[0] / 2) * t
            else:
                diag[-1] += (1 / h + ku[-1] / 2) * t
        wall_term(left, "L"); wall_term(right, "R")
        diag = diag[lo:hi]; off = off[lo:hi - 1]; wgt = wgt[lo:hi]
        # generalized problem H x = E W x -> (W^{-1/2} H W^{-1/2}) y = E y
        s = 1 / np.sqrt(wgt)
        d = diag * s * s; o = off * s[:-1] * s[1:]
        if vectors:
            E, Y = eigh_tridiagonal(d, o, lapack_driver="stemr")
            X = np.zeros((M, len(E))); X[lo:hi] = Y * s[:, None]   # x = W^{-1/2} y, x^T W x = 1, removed sites = 0
            return E, X
        return eigh_tridiagonal(d, o, eigvals_only=True, lapack_driver="sterf")


def profile_arrays(sph, A_func):
    return A_func(sph.rho_u), A_func(sph.rho_v)


if __name__ == "__main__":
    sph = Sphere(L=12.0, h=0.02)
    # (a) free sphere: A = 0, both poles regular: spectrum +-(n+1); channel j: lowest |E| = |j| + 1/2
    A0u, A0v = profile_arrays(sph, lambda r: 0 * r)
    for j in (0.5, 1.5, -0.5):
        left = "v0" if j > 0 else "u0"; right = "u0" if j > 0 else "v0"
        E = sph.spectrum(j, A0u, A0v, left, right)
        Ep = np.sort(E[E > 1e-6])[:3]; En = np.sort(-E[E < -1e-6])[:3]
        print(f"free sphere j={j:+.1f}: lowest |E| positive {np.round(Ep, 5)}  negative {np.round(En, 5)}   (expected {abs(j)+0.5:.1f}, {abs(j)+1.5:.1f}, ...)")
    # (b) straight line through both poles at half flux: A = 1/2, puncture conditions theta (left) and theta + pi (right)
    Ahu, Ahv = profile_arrays(sph, lambda r: 0.5 + 0 * r)
    for th in (0.0, np.pi / 2, 1.0):
        E = sph.spectrum(0.5, Ahu, Ahv, ("theta", th), ("theta", th + np.pi))
        Ep = np.sort(E[E > 1e-6])[:3]; En = np.sort(-E[E < -1e-6])[:3]; nz = np.sum(abs(E) < 1e-6)
        print(f"line, exceptional channel, theta={th:.3f}: |E| {np.round(Ep, 5)} / {np.round(En, 5)}, zero modes {nz}   (expected 0.5, 1.5, 2.5)")
        E_same = sph.spectrum(0.5, Ahu, Ahv, ("theta", th), ("theta", th))
        print(f"      (same theta at both ends: lowest |E| {np.round(np.sort(abs(E_same))[:3], 5)} -- would give integers)")
    for j in (1.5, -0.5, -1.5):
        left, right = sph.walls(j - 0.5, j - 0.5)   # both ends have kappa = j - 1/2
        E = sph.spectrum(j, Ahu, Ahv, left, right)
        Ep = np.sort(E[E > 1e-6])[:3]
        print(f"line, channel j={j:+.1f} (kappa={j-0.5:+.1f}): lowest positive {np.round(Ep, 5)}   (expected {0.5+abs(j-0.5):.1f}, ...)")

    # ---- piece 1b: audit trial profile A = (1 + cos vartheta)/4 = (1 - tanh rho)/4, exceptional channel ----
    print("\n--- trial profile A = (1 - tanh rho)/4, channel j = 1/2, puncture condition theta ---")
    sph = Sphere(L=14.0, h=0.01)
    Au, Av = profile_arrays(sph, lambda r: (1 - np.tanh(r)) / 4)
    for th in (np.pi / 2, -np.pi / 2, 0.0, np.pi, np.pi / 4, 3 * np.pi / 4):
        E = sph.spectrum(0.5, Au, Av, ("theta", th), "u0")        # south pole: kappa = 1/2 > 0 -> kill u
        Ep = np.sort(E[E > 1e-7])[:3]; En = np.sort(E[E < -1e-7])[::-1][:3]
        etas = [float(np.sum(np.sign(E) * np.exp(-(E / Lam) ** 2))) for Lam in (8, 16, 32)]
        print(f"theta={th:+.4f}: E+ {np.round(Ep, 6)}  E- {np.round(En, 6)}  eta(8,16,32) = {np.round(etas, 4)}")
    print("audit (case 4): E+ 0.3807690628 1.4746103102 2.4858816209 ; E- -0.9779239239 -1.9867798272 -2.9906662719 ; eta -> 0.5")

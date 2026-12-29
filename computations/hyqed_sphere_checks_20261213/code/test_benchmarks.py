#!/usr/bin/env python3
"""Benchmark tests for phi_kernel.py:
1. Direct Nambu finite-difference check on a pierced sphere with A(theta) != 0 and mu(theta) != 0.
2. Empty sphere (A = 0, mu = 0): compare eigenvalues against exact K_vac^{S^2}(ell, 0).
3. Unit monopole (q_M = 1, A = (1 - cos theta)/2, half-filled zero modes): compute spectrum and check against exact monopole Dirac harmonics.
4. Straight pi-flux line (twice-pierced sphere, A = 1/2, mu = 0, w = 1): compare lowest H^2-norm eigenvalue against exact H^2 x S^1 thresholds +0.0701828 (q=+1) and -0.0889721 (q=-1).
"""
import signal
signal.alarm(2700)

import os, sys, json, time, math
import numpy as np
from scipy.linalg import eigh
from scipy.special import eval_legendre

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import phi_kernel as pk


def run_fd_test():
    print("=== TEST 1: Direct Nambu Finite-Difference Check ===", flush=True)
    sph = pk.Sphere(L=6.0, h=0.08)
    # Non-trivial A(theta) and mu(theta) on once-pierced sphere
    A_u = 0.5 * (1.0 + sph.x_u) / 2.0 + 0.08 * (1.0 - sph.x_u ** 2)
    A_v = 0.5 * (1.0 + sph.x_v) / 2.0 + 0.08 * (1.0 - sph.x_v ** 2)
    mu_u = -0.15 * (1.0 - sph.x_u)
    mu_v = -0.15 * (1.0 - sph.x_v)
    Lam = 6.0
    JMAX = 14
    for w, th_a, th_b, mu_F in [(1, math.pi / 2, math.pi / 2, 0.12), (0, math.pi / 2, math.pi / 2, 0.12), (1, 0.0, math.pi, 0.12)]:
        phi_v = np.cos(0.5 * sph.th_v) ** max(abs(w), 1) * (1.0 + 0.3 * sph.x_v)
        Phi = phi_v[:, None]
        res = pk.compute_K_matrix(
            sph, A_u, A_v, mu_u, mu_v, w=w, Phi_basis=Phi, Lam=Lam, JMAX=JMAX,
            alpha_L=0.5, alpha_R=0.0, theta_a=th_a, theta_b=th_b, mu_F=mu_F,
            E_keep_factor=None, check_valence_vanish=False
        )
        val_pert = float(res["Q"][0, 0])
        val_fd1 = pk.direct_nambu_fd_check(
            sph, A_u, A_v, mu_u, mu_v, w=w, phi_v=phi_v, Lam=Lam, JMAX=JMAX,
            alpha_L=0.5, alpha_R=0.0, theta_a=th_a, theta_b=th_b, mu_F=mu_F, fd_eps=5e-3
        )
        val_fd2 = pk.direct_nambu_fd_check(
            sph, A_u, A_v, mu_u, mu_v, w=w, phi_v=phi_v, Lam=Lam, JMAX=JMAX,
            alpha_L=0.5, alpha_R=0.0, theta_a=th_a, theta_b=th_b, mu_F=mu_F, fd_eps=1e-2
        )
        val_fd = (4.0 * val_fd1 - val_fd2) / 3.0
        rel = abs(val_pert - val_fd) / max(abs(val_fd), 1e-12)
        print(f"  w={w}, (th_a,th_b)=({th_a:.2f},{th_b:.2f}): pert={val_pert:+.12f}, fd1={val_fd1:+.12f}, fd={val_fd:+.12f}, rel_err={rel:.2e}", flush=True)
        assert rel < 1e-6, f"FD mismatch: {rel}"


def run_empty_sphere_test():
    print("\n=== TEST 2: Empty Sphere (A=0, mu=0) vs Exact Conformal Formula ===", flush=True)
    sph = pk.Sphere(L=8.0, h=0.04)
    Zu, Zv = np.zeros_like(sph.rho_u), np.zeros_like(sph.rho_v)
    for w in (0, 1):
        Phi = pk.make_basis(sph, w=w, kind="sphere_leg", n_leg=8, alpha_L=0.0, alpha_R=0.0)
        vals_by_Lam = {}
        for Lam in (8.0, 12.0, 16.0):
            JMAX = int(3.5 * Lam) + 4
            res = pk.compute_K_matrix(
                sph, Zu, Zv, Zu, Zv, w=w, Phi_basis=Phi, Lam=Lam, JMAX=JMAX,
                alpha_L=0.0, alpha_R=0.0, theta_a=None, theta_b=None, E_keep_factor=5.0
            )
            ev = eigh(res["Q"], res["G_S2"], eigvals_only=True)
            vals_by_Lam[Lam] = ev[:4]
        # 1/Lam Richardson extrapolation from Lam=8, 12, 16
        Lams = np.array([8.0, 12.0, 16.0])
        V = np.vstack([np.ones(3), 1.0 / Lams, 1.0 / Lams ** 2]).T
        Y = np.array([vals_by_Lam[L] for L in Lams])
        extrap = np.linalg.solve(V, Y)[0]
        exact = [pk.vacuum_sphere_kernel_exact(ell, 0.0) for ell in range(abs(w), abs(w) + 4)]
        print(f"  w={w} (ells={list(range(abs(w), abs(w)+4))}):", flush=True)
        for k, ell in enumerate(range(abs(w), abs(w) + 4)):
            err = abs(extrap[k] - exact[k])
            print(f"    ell={ell}: Lam=8:{vals_by_Lam[8.0][k]:.6f} Lam=12:{vals_by_Lam[12.0][k]:.6f} Lam=16:{vals_by_Lam[16.0][k]:.6f} | extrap={extrap[k]:.6f} vs exact={exact[k]:.6f} (err={err:.2e})", flush=True)


def run_monopole_test():
    print("\n=== TEST 3: Unit Monopole (q_M=1, A=(1+cos th)/2, half-filled zero mode) ===", flush=True)
    # A(0) = 1, A(pi) = 0 -> q_M = A(0) - A(pi) = 1.
    # Zero mode in channel j = +1/2 (kl = -1/2, kr = +1/2). Wait: check!
    # At north pole: kappa_L = j - 1; at south pole: kappa_R = j.
    # For j = +1/2: kappa_L = -1/2 < 0 (kill u at L), kappa_R = +1/2 > 0 (kill u at R).
    # Zero mode has u = 0, v = const * exp(int kappa drho) = sech(rho)^{1/2}? Wait:
    # Let's check spectrum of j=+1/2!
    sph = pk.Sphere(L=8.0, h=0.04)
    Au = 0.5 * (1.0 + sph.x_u)
    Av = 0.5 * (1.0 + sph.x_v)
    Zu, Zv = np.zeros_like(sph.rho_u), np.zeros_like(sph.rho_v)
    # Check monopole Dirac spectrum first!
    for j in (-0.5, 0.5, 1.5):
        l, r = sph.walls(j - 1.0, j)
        E = sph.spectrum(j, Au, Av, l, r)
        low = E[np.argsort(np.abs(E))[:5]]
        print(f"  monopole Dirac j={j:+.1f}: lowest E = {np.round(low, 6)}", flush=True)
    # Charge-2 scalar in q_M=1 monopole sees flux 2*q_M = 2 (monopole harmonics q_Phi = 1, ell = 1, 2, 3, ...).
    # Since A(0) = 1, A(pi) = 0: w - 2*A(0) = w - 2, w - 2*A(pi) = w.
    # So the ell = 1 triplet has m_z = w - 1 in {-1, 0, +1}, i.e. w in {0, 1, 2}!
    # By SO(3) rotational symmetry of the monopole, w = 0, 1, 2 MUST have the EXACT SAME lowest eigenvalue (ell = 1)!
    for w in (0, 1, 2):
        Phi = pk.make_basis(sph, w=w, kind="sphere_leg", n_leg=8, alpha_L=1.0, alpha_R=0.0)
        vals = {}
        for Lam in (8.0, 12.0, 16.0):
            JMAX = int(3.5 * Lam) + 4
            res = pk.compute_K_matrix(
                sph, Au, Av, Zu, Zv, w=w, Phi_basis=Phi, Lam=Lam, JMAX=JMAX,
                alpha_L=1.0, alpha_R=0.0, theta_a=None, theta_b=None,
                mu_F=0.0, f_val_a=0.5, f_val_b=0.5, val_j_a=0.5, val_j_b=0.5,
                E_keep_factor=5.0
            )
            ev = eigh(res["Q"], res["G_S2"], eigvals_only=True)
            vals[Lam] = ev[:3]
        Lams = np.array([8.0, 12.0, 16.0])
        V = np.vstack([np.ones(3), 1.0 / Lams, 1.0 / Lams ** 2]).T
        extrap = np.linalg.solve(V, np.array([vals[L] for L in Lams]))[0]
        print(f"  monopole w={w} (m_z={w-1:+d}): Lam=8:{np.round(vals[8.0],5)} Lam=16:{np.round(vals[16.0],5)} | extrap={np.round(extrap, 6)}", flush=True)


def run_straight_line_test():
    print("\n=== TEST 4: Straight pi-flux Line (twice-pierced sphere, A=1/2, mu=0, w=1) ===", flush=True)
    # Exact H^2 x S^1 thresholds: q=+1 -> +0.0701828, q=-1 -> -0.0889721
    for L, h in [(8.0, 0.04), (12.0, 0.04)]:
        sph = pk.Sphere(L=L, h=h)
        Au = 0.5 + 0.0 * sph.rho_u
        Av = 0.5 + 0.0 * sph.rho_v
        Zu, Zv = np.zeros_like(sph.rho_u), np.zeros_like(sph.rho_v)
        Phi = pk.make_basis(sph, w=1, kind="h2_fourier", n_leg=8, n_fourier=12, alpha_L=0.5, alpha_R=0.5)
        for label, tha, thb, target in [
            ("L[pi/2] (q=+1)", math.pi / 2, math.pi / 2, +0.0701828),
            ("L[0] (q=+1)", 0.0, 0.0, +0.0701828),
            ("split (0,pi) (q=-1)", 0.0, math.pi, -0.0889721),
        ]:
            vals = {}
            for Lam in (8.0, 12.0, 16.0):
                JMAX = int(3.5 * Lam) + 4
                res = pk.compute_K_matrix(
                    sph, Au, Av, Zu, Zv, w=1, Phi_basis=Phi, Lam=Lam, JMAX=JMAX,
                    alpha_L=0.5, alpha_R=0.5, theta_a=tha, theta_b=thb,
                    mu_F=0.0, E_keep_factor=5.0, far_puncture=True
                )
                ev = eigh(res["Q"], res["G_H2"], eigvals_only=True)
                vals[Lam] = ev[:3]
            Lams = np.array([8.0, 12.0, 16.0])
            V = np.vstack([np.ones(3), 1.0 / Lams, 1.0 / Lams ** 2]).T
            extrap = np.linalg.solve(V, np.array([vals[L] for L in Lams]))[0]
            print(f"  L={L:g} {label:20s}: Lam=8:{vals[8.0][0]:+.6f} Lam=16:{vals[16.0][0]:+.6f} | extrap={extrap[0]:+.6f} (exact H^2={target:+.7f}, diff={extrap[0]-target:+.5f})", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    run_fd_test()
    run_empty_sphere_test()
    run_monopole_test()
    run_straight_line_test()
    print(f"\nTotal benchmark time: {time.time() - t0:.1f} s", flush=True)

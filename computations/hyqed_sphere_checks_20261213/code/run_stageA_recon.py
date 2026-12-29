#!/usr/bin/env python3
"""Quick Stage A reconnaissance + exact straight-line S^2-norm benchmark.

1. Compares twice-pierced sphere (straight line) eigenvalues in the S^2 norm against the
   exact H^2 x S^1 operator K_line(p) evaluated on the same basis via spectral decomposition
   of -d^2/drho^2 + 1/(4 cosh^2 rho).
2. Computes the lowest eigenvalues of K_Phi on the once-pierced sphere (in S^2 norm, which
   pushes sub-cutoff modes theta < 1/Lam to +Lam/(2 pi sqrt(pi)) and preserves exact inertia
   / sign of all eigenvalues!) for all 6 stored QED3 endpoint saddles at Lam = 8, 12, 16,
   for windings w = 0, 1, 2 (and -1, 3 for L[pi/2]), plus the split U(N) mutation test.
"""
import signal
signal.alarm(2700)

import os, sys, json, time, math
import numpy as np
from scipy.linalg import eigh
from scipy.interpolate import interp1d

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
import phi_kernel as pk
from adar_piflux.hyqed_flavor_split_unpaired import scan as h2_scan


def exact_line_s2_prediction(sph, Phi_basis, q_val, L_ang=0):
    """Predict exact S^2-norm eigenvalues of K_line on the twice-pierced sphere using
    exact H^2 x S^1 kernel K_line(nu, L_ang) and diagonalization of
    D_u = -d^2/drho^2 + 1/(4 cosh^2 rho) on the rho_v grid."""
    nu_grid = np.unique(np.r_[np.linspace(0.0, 4.0, 81), np.linspace(4.0, 16.0, 49),
                              np.linspace(16.0, 40.0, 49), 60.0, 100.0])
    sc = h2_scan(smin=0.002, smax=28.0, radial_order=240, spinor_order=256,
                 tail=20.0, max_angular=max(L_ang, 1), nu=nu_grid, q=q_val)
    K_nu = sc["pairing_kernels"][L_ang]
    K_interp = interp1d(nu_grid, K_nu, kind="cubic", fill_value="extrapolate")

    # Build 2nd-order finite-difference operator D_u = -d^2/drho^2 + 1/(4 cosh^2 rho) on rho_v
    N = sph.N
    h = sph.h
    diag = 2.0 / (h * h) + 0.25 * (sph.Om_v ** 2)
    off = -1.0 / (h * h) * np.ones(N - 1)
    # Dirichlet at walls (or Neumann? Check both — on S^2 norm, eigenfunctions decay at walls!)
    from scipy.linalg import eigh_tridiagonal
    p2, V = eigh_tridiagonal(diag, off)
    p = np.sqrt(np.maximum(p2, 0.0))
    Kv = np.where(p <= nu_grid[-1], K_interp(p), p / 8.0)  # asymptotic p/8

    # Transform Phi_basis to u_basis = sqrt(h * Om_v) * Phi_basis (orthonormal in int dtheta |phi|^2)
    # Wait: Q_H2[p, q] = 2 pi * int drho u_p(rho) K(D_u) u_q(rho)
    # Since V^T V = I with discrete sum, u_vec = sqrt(h * Om_v) * Phi_basis has u_vec^T u_vec = int dtheta phi^2.
    U = np.sqrt(h * sph.Om_v)[:, None] * Phi_basis
    C = V.T @ U  # (N, P)
    Q_exact = (2.0 * math.pi) * ((C.T * Kv[None, :]) @ C)
    wS2 = 2.0 * math.pi * h * (sph.Om_v ** 2)
    G_S2 = (Phi_basis * wS2[:, None]).T @ Phi_basis
    ev_S2 = eigh(Q_exact, G_S2, eigvals_only=True)
    return ev_S2, float(K_nu[0])


def run_line_benchmark():
    print("=== EXACT STRAIGHT-LINE S^2-NORM BENCHMARK (twice-pierced sphere, w=1) ===", flush=True)
    sph = pk.Sphere(L=8.0, h=0.04)
    Au = 0.5 + 0.0 * sph.rho_u
    Av = 0.5 + 0.0 * sph.rho_v
    Zu, Zv = np.zeros_like(sph.rho_u), np.zeros_like(sph.rho_v)
    # Smooth S^2 basis: Legendre polynomials P_k(cos theta), plus sin(th)^0.5?
    # Pure Legendre P_k(cos theta) (k=0..15) is completely smooth and resolved for Lam >= 12!
    Phi = pk.make_basis(sph, w=0, kind="sphere_leg", n_leg=14, alpha_L=0.0, alpha_R=0.0)
    # Also test hybrid/fourier with gentle taper toward walls so we probe smaller p too!
    for label, tha, thb, qval in [
        ("L[pi/2] (q=+1)", math.pi / 2, math.pi / 2, +1.0),
        ("split (0,pi) (q=-1)", 0.0, math.pi, -1.0),
    ]:
        ev_pred, k0 = exact_line_s2_prediction(sph, Phi, qval, L_ang=0)
        vals = {}
        for Lam in (8.0, 12.0, 16.0):
            JMAX = int(3.5 * Lam) + 4
            res = pk.compute_K_matrix(
                sph, Au, Av, Zu, Zv, w=1, Phi_basis=Phi, Lam=Lam, JMAX=JMAX,
                alpha_L=0.5, alpha_R=0.5, theta_a=tha, theta_b=thb,
                mu_F=0.0, E_keep_factor=5.0, far_puncture=True
            )
            ev = eigh(res["Q"], res["G_S2"], eigvals_only=True)
            vals[Lam] = ev[:4]
        Lams = np.array([8.0, 12.0, 16.0])
        V = np.vstack([np.ones(3), 1.0 / Lams, 1.0 / Lams ** 2]).T
        extrap = np.linalg.solve(V, np.array([vals[L] for L in Lams]))[0]
        print(f"  {label:20s} (exact H^2 p=0: {k0:+.6f}):", flush=True)
        for k in range(3):
            print(f"    mode {k}: Lam8={vals[8.0][k]:+.6f} Lam12={vals[12.0][k]:+.6f} Lam16={vals[16.0][k]:+.6f} | extrap={extrap[k]:+.6f} vs H^2-exact={ev_pred[k]:+.6f} (diff={extrap[k]-ev_pred[k]:+.5f})", flush=True)


def run_stageA_recon():
    print("\n=== STAGE A RECONNAISSANCE: QED3 ENDPOINT SADDLES (L=10, h=0.04) ===", flush=True)
    sph = pk.Sphere(L=10.0, h=0.04)
    cl_dir = os.path.join(REPO, "computations", "qed3_dressed_endpoints_20261012", "data", "cluster")
    dt_dir = os.path.join(REPO, "computations", "qed3_dressed_endpoints_20261012", "data")

    # Map each case to its stored saddle file and exact continuum occupation of the valence level
    # Note: for O(N)xO(N), blocks=[(th0, 0.5), (th1, 0.5)] pair WITHIN each block (th0 with th0, th1 with th1).
    # For each saddle, we find the exact valence level E_* on the current grid (L=10, h=0.04) so mu_F = E_*!
    cases = [
        ("L[pi/2] (SO(2N))", os.path.join(cl_dir, "saddle_symmetric_undressed_free_Pmu4_L10_h0.01_Lam8.json"), "ONxON", 0.25),
        ("C-fam 70 (O(N)xO(N))", os.path.join(cl_dir, "saddle_Cpi70_undressed_free_Pmu4_L10_h0.01_Lam8.json"), "ONxON", 0.50),
        ("C-fam 45 (O(N)xO(N))", os.path.join(cl_dir, "saddle_Cpi45_undressed_free_Pmu4_L10_h0.01_Lam8.json"), "ONxON", 0.50),
        ("L[(0)^N,(pi)^N] O(N)xO(N)", os.path.join(dt_dir, "saddle_balanced_undressed_mu0_Pmu4_L10_h0.04_Lam12.json"), "ONxON", 0.50),
        ("T-fam 15 (O(N)xO(N))", os.path.join(cl_dir, "saddle_Tfam15_undressed_free_Pmu4_L10_h0.01_Lam8.json"), "ONxON", 7.0 / 12.0),
        ("T-fam 25 (O(N)xO(N))", os.path.join(cl_dir, "saddle_Tfam25_undressed_free_Pmu4_L10_h0.01_Lam8.json"), "ONxON", 23.0 / 36.0),
        ("MUTATION: split (0,pi) U(N)", os.path.join(dt_dir, "saddle_balanced_undressed_mu0_Pmu4_L10_h0.04_Lam12.json"), "split", 0.50),
    ]

    summary = {}
    for name, fpath, pairing, n_val_exact in cases:
        rec = json.load(open(fpath))
        Au, Av, mu_u, mu_v = pk.saddle_profiles(sph, rec)
        blocks = rec["blocks"]
        # Determine exact mu_F on this grid from the valence level of the filled block
        fill_info = rec["fills"][0]
        E_fill_stored = float(fill_info[0])
        j_fill = float(fill_info[3])
        # Find which block owns the valence level
        val_block_idx = None
        mu_F = None
        for bi, (th, wb) in enumerate(blocks):
            kl, kr = j_fill - 0.5, j_fill
            left, right = sph.walls(kl, kr)
            if abs(kl) < 0.5 - 1e-9:
                left = ("theta", th)
            E = sph.spectrum(j_fill, Au, Av, left, right, mu_u=mu_u, mu_v=mu_v)
            idx = int(np.argmin(np.abs(E - E_fill_stored)))
            if abs(E[idx] - E_fill_stored) < 0.05:
                val_block_idx = bi
                mu_F = float(E[idx])
        assert val_block_idx is not None, f"Could not locate valence level for {name}"
        print(f"\n--- {name}: mu_F={mu_F:+.6f} (stored {E_fill_stored:+.6f}), block={val_block_idx}, n_val={n_val_exact:.4f} ---", flush=True)

        case_res = {"mu_F": mu_F, "n_val_exact": n_val_exact, "windings": {}}
        windings = (-1, 0, 1, 2, 3) if "L[pi/2]" in name else (0, 1, 2)
        for w in windings:
            # Hybrid basis (smooth sphere Legendre + puncture-resolving H^2 modes)
            Phi = pk.make_basis(sph, w=w, kind="hybrid", n_leg=10, n_fourier=8, alpha_L=0.5, alpha_R=0.0)
            vals_S2 = {}
            max_ov = 0.0
            for Lam in (8.0, 12.0, 16.0):
                JMAX = int(3.5 * Lam) + 4
                if pairing == "ONxON":
                    Q_tot = np.zeros((Phi.shape[1], Phi.shape[1]))
                    G_S2 = None
                    for bi, (th, wb) in enumerate(blocks):
                        fv = n_val_exact if bi == val_block_idx else None
                        vj = j_fill if bi == val_block_idx else None
                        res = pk.compute_K_matrix(
                            sph, Au, Av, mu_u, mu_v, w=w, Phi_basis=Phi, Lam=Lam, JMAX=JMAX,
                            alpha_L=0.5, alpha_R=0.0, theta_a=th, theta_b=th,
                            mu_F=mu_F, f_val_a=fv, f_val_b=fv, val_j_a=vj, val_j_b=vj,
                            E_keep_factor=5.0
                        )
                        Q_tot += wb * res["Q"]
                        G_S2 = res["G_S2"]
                        max_ov = max(max_ov, res["max_valence_self_overlap"])
                else:
                    # split pairing: block 0 pairs with block 1
                    th0, _ = blocks[0]
                    th1, _ = blocks[1]
                    fv0 = n_val_exact if 0 == val_block_idx else None
                    fv1 = n_val_exact if 1 == val_block_idx else None
                    vj0 = j_fill if 0 == val_block_idx else None
                    vj1 = j_fill if 1 == val_block_idx else None
                    res = pk.compute_K_matrix(
                        sph, Au, Av, mu_u, mu_v, w=w, Phi_basis=Phi, Lam=Lam, JMAX=JMAX,
                        alpha_L=0.5, alpha_R=0.0, theta_a=th0, theta_b=th1,
                        mu_F=mu_F, f_val_a=fv0, f_val_b=fv1, val_j_a=vj0, val_j_b=vj1,
                        E_keep_factor=5.0
                    )
                    Q_tot = res["Q"]
                    G_S2 = res["G_S2"]
                    max_ov = max(max_ov, res["max_valence_self_overlap"])
                ev_S2 = eigh(Q_tot, G_S2, eigvals_only=True)
                vals_S2[Lam] = ev_S2[:4]
            Lams = np.array([8.0, 12.0, 16.0])
            V = np.vstack([np.ones(3), 1.0 / Lams, 1.0 / Lams ** 2]).T
            extrap = np.linalg.solve(V, np.array([vals_S2[L] for L in Lams]))[0]
            print(f"  w={w:+d} (c={w-1:+d}): Lam8={vals_S2[8.0][0]:+.6f} Lam12={vals_S2[12.0][0]:+.6f} Lam16={vals_S2[16.0][0]:+.6f} | extrap_3={np.round(extrap[:3], 6)}  (max_val_ov={max_ov:.1e})", flush=True)
            case_res["windings"][str(w)] = {
                "Lam8": vals_S2[8.0].tolist(),
                "Lam12": vals_S2[12.0].tolist(),
                "Lam16": vals_S2[16.0].tolist(),
                "extrap": extrap.tolist(),
                "max_val_ov": max_ov,
            }
        summary[name] = case_res
    out_path = os.path.join(HERE, "..", "data", "stageA_recon.json")
    json.dump(summary, open(out_path, "w"), indent=2)
    print(f"\nSaved recon summary to {out_path}", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    run_line_benchmark()
    run_stageA_recon()
    print(f"\nTotal time: {time.time() - t0:.1f} s", flush=True)

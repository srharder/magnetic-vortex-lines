#!/usr/bin/env python3
"""BF stability at ell = 0 of the half-flux lines of QED-GN+ with zero Gross-Neveu profile (writes stability_ell0.json/npz).

Leading-order fluctuation kernel at circle momentum zero, per flavor, fields (b, sigma, chi) with b = delta a_phi, sigma the
Hubbard-Stratonovich field (unit Yukawa vertex) and chi the unit-normalized coexact photon; h = 1/cosh(pi nu):
    K_bb = A - s2 h,   K_ss = Sigma - (1 - s2) h,   K_bs = -s12 h,
    K_bchi = i s1/(pi sqrt(lambda)),   K_schi = i c1/(pi sqrt(lambda)),   K_chichi = k_B,
with s1 = <sin>, c1 = <cos>, s2 = <sin^2>, s12 = <sin cos>, A = K_std (QED3 holonomy kernel of the current-carrying
conditions) and Sigma = sigma kernel of the condition theta = pi/2.  Zero GN profile requires s1 = 0 (no sigma tadpole),
current-free requires c1 = 0; then chi decouples and the (b, sigma) block is real symmetric:
    K_(b,s)(nu) = diag(A, Sigma) - h M,   M = [[s2, s12], [s12, 1 - s2]],  tr M = 1,  M >= 0.
A mode violates the BF bound at nu if the block has a negative eigenvalue there (det < 0 or trace < 0).
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from gnk import core as C  # noqa: E402

d = np.load(C.OUT / "sigma_ell0.npz")
NU = d["nu"]; SEL = NU <= 6.0 + 1e-9                      # splines on [0, 6] (all band edges lie below 1)
A_s = CubicSpline(NU[SEL], d["Kstd_photon"][SEL]); S_s = CubicSpline(NU[SEL], d["Sigma"][SEL])
Ast_s = CubicSpline(NU[SEL], d["Kstd_photon_stored"][SEL]); kB_s = CubicSpline(NU[SEL], d["k_B_stored"][SEL])
h = lambda nu: 1 / np.cosh(np.pi * nu)
FINE = np.linspace(0, 3, 30001)


def block(nu, s2, s12, A=A_s, S=S_s):
    a = A(nu) - s2 * h(nu); s = S(nu) - (1 - s2) * h(nu); m = -s12 * h(nu)
    tr = a + s; det = a * s - m * m
    lmin = 0.5 * (tr - np.sqrt(np.maximum(tr * tr - 4 * det, 0)))
    return lmin, tr, det


def band_edge(f, grid=FINE):
    """Largest nu in the grid range at which f changes sign from negative to positive (refined by brentq); None if f>0."""
    v = f(grid)
    if np.all(v > 0):
        return None
    neg = np.flatnonzero(v < 0); i = neg[-1]
    if i == len(grid) - 1:
        return float("inf")
    return float(brentq(f, grid[i], grid[i + 1], xtol=1e-12))


def line(name, s2, s12, note=""):
    lmin = lambda nu: block(nu, s2, s12)[0]
    v = lmin(FINE); i = int(np.argmin(v))
    nu0 = band_edge(lmin)
    rec = {"name": name, "s2": s2, "s12": s12, "note": note, "min_lowest_eigenvalue": float(v[i]), "nu_at_min": float(FINE[i]),
           "nu0": nu0, "complex_dimension": None if nu0 is None else f"1/2 +- {nu0:.4f} i",
           "K_bb(0)": float(A_s(0) - s2), "K_ss(0)": float(S_s(0) - (1 - s2)), "K_bs(0)": float(-s12)}
    # with the stored QED3 photon table instead of the recomputed K_std
    rec["nu0_with_stored_Kstd"] = band_edge(lambda nu: block(nu, s2, s12, A=Ast_s)[0])
    return rec


def main():
    out = {"A(0)=K_std(0)": float(A_s(0)), "Sigma(0)": float(S_s(0)), "k_B(0)": float(kB_s(0))}
    lines = [line("mass-split {pi/2, -pi/2}", 1.0, 0.0, "C_pi and CT/CR invariant; sigma decoupled (s12 = 0)"),
             line("balanced split {0, pi}", 0.0, 0.0, "sigma block Sigma - 1/cosh(pi nu)")]
    # photon-only (QED3) band edge of the mass-split line, for comparison with the note (0.5741)
    out["QED3_mass_split_nu0"] = band_edge(lambda nu: A_s(nu) - h(nu))
    out["QED3_mass_split_nu0_stored_Kstd"] = band_edge(lambda nu: Ast_s(nu) - h(nu))
    out["balanced_split_sigma_block_nu0"] = band_edge(lambda nu: S_s(nu) - h(nu))
    # T-family {theta, theta + pi}: s2 = sin^2, s12 = sin cos
    tf = []
    for deg in range(0, 91):
        th = np.radians(deg); s2, s12 = np.sin(th) ** 2, np.sin(th) * np.cos(th)
        r = line(f"T-family theta={deg}", float(s2), float(s12))
        r["theta_deg"] = deg
        r["nu0_QED3_photon_only"] = band_edge(lambda nu: A_s(nu) - s2 * h(nu))
        tf.append(r)
    out["T_family"] = tf
    out["T_family_table"] = [{k: r[k] for k in ("theta_deg", "s2", "min_lowest_eigenvalue", "nu0", "nu0_QED3_photon_only")}
                             for r in tf if r["theta_deg"] in (0, 15, 25, 30, 45, 60, 75, 90)]
    out["lines"] = lines
    # L[+-pi/2]: s1 = +-1, s2 = 1 (not a zero-profile saddle: sigma tadpole ~ N_f/(4 pi^2 r^2) per flavor sum)
    Keff = lambda nu: A_s(nu) - h(nu) + 1 / (np.pi ** 2 * (0.25 + nu ** 2) * kB_s(nu))
    vK = Keff(FINE); vS = S_s(FINE)
    out["L_pm_pi2"] = {"sigma_block": "Sigma(nu) (decoupled: s12 = c1 = 0)", "min_Sigma": float(vS.min()), "nu_at_min_Sigma": float(FINE[np.argmin(vS)]),
                       "photon_Schur_complement_min": float(vK.min()), "photon_Schur_complement_at_0": float(Keff(0)),
                       "note": "not a saddle at zero GN profile (sigma tadpole proportional to s1 = +-1)"}
    # universal statements for every zero-profile current-free line
    tr = lambda nu: A_s(nu) + S_s(nu) - h(nu)
    nstar = band_edge(tr)
    s2opt = float(A_s(nstar) / h(nstar))
    opt = line("smallest band: s12 = 0, s2 = A(nu*) cosh(pi nu*)", s2opt, 0.0)
    out["universal"] = {"trace(0)=A(0)+Sigma(0)-1": float(tr(0)), "nu_star(trace=0)": nstar,
                        "feasibility": "at fixed nu some M (PSD, tr M = 1) gives a non-negative block iff A + Sigma >= 1/cosh(pi nu); "
                                       "this is invariant under rescaling sigma (tr M = 1 is fixed in the unit-vertex normalization)",
                        "optimal_line_s2": s2opt, "optimal_line_nu0": opt["nu0"],
                        "best_lowest_eigenvalue_at_nu0 (normalization dependent)": float(tr(0) / 2),
                        "best_s2_at_nu0 (normalization dependent)": float((1 + A_s(0) - S_s(0)) / 2),
                        "statement": "every zero-profile current-free line has a negative (b, sigma) mode for all 0 <= nu < nu_star; "
                                     "nu_star is the smallest band edge over all lines"}
    # disk map over the moment disk s12^2 <= s2 (1 - s2)
    n = 121; S2 = np.linspace(0, 1, n); S12 = np.linspace(-0.5, 0.5, n)
    L0 = np.full((n, n), np.nan); NU0 = np.full((n, n), np.nan)
    for i, s2 in enumerate(S2):
        for j, s12 in enumerate(S12):
            if s12 ** 2 <= s2 * (1 - s2) + 1e-12:
                L0[j, i] = block(0.0, s2, s12)[0]
                NU0[j, i] = band_edge(lambda nu: block(nu, s2, s12)[0], grid=np.linspace(0, 1.5, 1501))
    out["disk"] = {"max_lowest_eigenvalue_at_nu0": float(np.nanmax(L0)), "min_nu0": float(np.nanmin(NU0)),
                   "max_nu0": float(np.nanmax(NU0))}
    np.savez(C.OUT / "stability_disk.npz", s2=S2, s12=S12, lowest_at_nu0=L0, nu0=NU0)
    # dense curves for figures
    nu = np.linspace(0, 3, 601)
    np.savez(C.OUT / "stability_curves.npz", nu=nu, A=A_s(nu), Sigma=S_s(nu), h=h(nu), kB=kB_s(nu),
             tf_theta=np.array([r["theta_deg"] for r in tf]), tf_nu0=np.array([np.nan if r["nu0"] is None else r["nu0"] for r in tf]),
             tf_nu0_qed3=np.array([np.nan if r["nu0_QED3_photon_only"] is None else r["nu0_QED3_photon_only"] for r in tf]),
             tf_lmin=np.array([r["min_lowest_eigenvalue"] for r in tf]))
    json.dump(out, open(C.OUT / "stability_ell0.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("T_family",)}, indent=1))


if __name__ == "__main__":
    main()

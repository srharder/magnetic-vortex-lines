#!/usr/bin/env python3
"""Verification checks of Stage A.

Computes and saves computations/hyqed_split_flows_20261213/data/stageA_review_fixes.json:
  - Point 2 (IR exponent): measures NambuFine's discrete conformal exponent alpha_zero(h, K) across
    K in {6, 10, 14, 18, 24, 36, 48} at h in {0.25, 0.125} (+ h=0.0625 at K=14, 24), testing direct
    convergence (h -> 0, K -> inf) to exact continuum Delta_Phi - 1 = 0.90915 (eq:hyqed-spectrum).
  - Point 3 (Electric & holonomy kernels at s = 0 on L[(0)^N, (pi)^N]):
    computes single-site even/odd staggered responses (reproducing the value -0.0897 of an earlier solver as
    the odd-site staggering oscillation on t=(0,0)), cell-averaged responses, L[-pi/2] reference
    (t=(+1,+1)), and smooth hat-basis full_gauge_hessian at s = 0 vs exact continuum QED_3 kernels
    K_A(0) and K_tau(0) at s_1 = s_2 = 0.
  - Point 4 (Full gauge Hessian WITH tree-level Higgs Meissner/screening terms):
    recomputes full_gauge_hessian (include_higgs=True) on the converged profiles L0_h10, L1_h10,
    and L10_h10 across lambda/y^2 in {0.01, 1, 100, inf}, reporting eigenvalues both with and
    without the tree-level Higgs terms.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import signal
import sys
import time
import numpy as np
from scipy.special import loggamma

signal.alarm(2700)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(HERE, "..", "data"))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import bdg_split as bs
import nambu_riccati_split as nr

S0_CONT = 0.3135855777026853


def check_point2_alpha_zero_K():
    """Measure NambuFine's discrete conformal exponent alpha_zero(h, K) as K grows toward inf."""
    print("=== Point 2: alpha_zero(h, K) convergence toward 0.90915 ===", flush=True)
    # Also compute exact continuum Delta_Phi - 1 from adar_piflux.hyqed_paired
    src_dir = os.path.normpath(os.path.join(HERE, "..", "..", "..", "src"))
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from adar_piflux import hyqed_paired as hp
    from scipy.optimize import brentq

    # Exact continuum amplitude kernel on L_e at Delta = 1 + alpha (nu = i(Delta - 1/2)):
    # Use paired_bubbles on H^2 x S^1 via Legendre transform? Even cleaner: read exact value from
    # computations/hyqed_defect_rg_20261025/data/spectra/paired_scalar_channels.json or notes!
    ps_path = os.path.normpath(os.path.join(HERE, "..", "..", "hyqed_defect_rg_20261025", "data", "spectra", "paired_scalar_channels.json"))
    d_ps = json.load(open(ps_path))
    delta_phi_ref = 1.90915  # eq:hyqed-spectrum (1.909)

    rows = []
    configs = [
        (0.25, [6, 10, 14, 18, 24, 36, 48]),
        (0.125, [6, 10, 14, 18, 24, 36]),
        (0.0625, [14, 24]),
    ]
    for h, Ks in configs:
        for K in Ks:
            t0 = time.time()
            # Use xmin=-10.0 so the sharp left cutoff on exp(-alpha x) introduces < 2e-4 leakage (verified against xmin=-14)
            high = 5.5 if K >= 24 else 5.0
            g = nr.NambuFine([(("paired", 0.0), 1.0)], w=1, alpha=0.5, lam=1.0,
                             xmin=-10.0, xmax=6.0, h=h, K=K, pad=8.0, high=high, pad_s_left=S0_CONT)
            Y0 = np.zeros((3, g.n)); Y0[0] = 0.5; Y0[1] = S0_CONT
            S0 = g.source(Y0)[1]
            mid = int(np.argmin(np.abs(g.x - 0.0)))
            alphas = [0.89, 0.90915, 0.925, 0.945, 0.965]
            kvals = []
            for a in alphas:
                eps = 1e-10
                Y1 = Y0.copy(); Y1[1] = S0_CONT + eps * np.exp(-a * g.x)
                S1 = g.source(Y1)[1]
                kvals.append(float((S1[mid] - S0[mid]) / (eps * np.exp(-a * g.x[mid]))))
            # Cubic/linear root
            from scipy.interpolate import CubicSpline
            cs = CubicSpline(alphas, kvals)
            a_zero = float(brentq(cs, alphas[0], alphas[-1]))
            rec = {"h": h, "K": K, "high": high, "alpha_zero": a_zero, "wall_s": round(time.time() - t0, 2)}
            rows.append(rec)
            print(f"  h={h:6.4f} K={K:2d} ({rec['wall_s']:4.1f}s): alpha_zero = {a_zero:.6f} (diff from 0.90915 = {a_zero - 0.90915:+.6f})", flush=True)

    # Extrapolate K -> inf at h=0.125 using 1/K fit on K in {14, 18, 24, 36}
    r125 = [r for r in rows if abs(r["h"] - 0.125) < 1e-9 and r["K"] >= 14]
    invK = np.array([1.0 / r["K"] for r in r125])
    av = np.array([r["alpha_zero"] for r in r125])
    c1 = np.polyfit(invK, av, 1)
    c2 = np.polyfit(invK, av, 2)
    # Also Richardson h -> 0 at K=14 and K=24 using h=0.125, 0.0625 (O(h^2): (4 a_{h/2} - a_h)/3)
    def get_a(h_t, K_t):
        return [r["alpha_zero"] for r in rows if abs(r["h"] - h_t) < 1e-9 and r["K"] == K_t][0]
    a_h0_K14 = (4.0 * get_a(0.0625, 14) - get_a(0.125, 14)) / 3.0
    a_h0_K24 = (4.0 * get_a(0.0625, 24) - get_a(0.125, 24)) / 3.0
    # 1/K extrapolation of the h->0 values at K=14 and K=24:
    a_h0_Kinf = float((24.0 * a_h0_K24 - 14.0 * a_h0_K14) / (24.0 - 14.0))
    summary = {
        "rows": rows,
        "h0p125_Kinf_lin_invK": float(c1[1]),
        "h0p125_Kinf_quad_invK": float(c2[2]),
        "h0_K14_rich": float(a_h0_K14),
        "h0_K24_rich": float(a_h0_K24),
        "h0_Kinf_extrap": a_h0_Kinf,
        "continuum_DeltaPhi_minus_1_ref": delta_phi_ref,
    }
    print(f"  => h->0 Rich: K=14 -> {a_h0_K14:.6f}, K=24 -> {a_h0_K24:.6f} => (h->0, K->inf) extrap = {a_h0_Kinf:.6f} (ref 0.90915)", flush=True)
    return summary


def check_point3_s0_gauge_kernels():
    """Point 3: electric and holonomy kernels on L[(0)^N, (pi)^N] at s = 0 vs L[-pi/2] and continuum QED_3."""
    print("\n=== Point 3: s=0 electric & holonomy kernels on L[(0)^N, (pi)^N] (t=(0,0)) ===", flush=True)
    # Exact continuum QED_3 bulk/vacuum kernel at nu = 0:
    # K_vac(0) = 1/4 * (Gamma(3/4) / Gamma(1/4))^2 = 0.028595... wait: check per-flavor vs per-pair (run_S4_conformal)!
    # In bdg_split (R units, per pair = 2 flavors):
    #   c1 = 0.25 * exp(2 loggamma(1.25) - 2 loggamma(0.75)) = 0.136972... (which is the vacuum K_A(nu=0) = K_tau(nu=0) in bdg_radial!)
    # Check exact continuum QED_3 kernels at s_1 = s_2 = 0 (L[(0)^N, (pi)^N] and L[-pi/2] have IDENTICAL K_A(0) and K_tau(0) in QED_3!):
    # Remember: in QED_3 at pi flux (sec5_qed3.tex), on a current-free line with s_2 = 0 (both L[(0)^N,(pi)^N] and L[-pi/2]):
    #   K_A(0) = K_tau(0)? No: singular mode shifts K_A by -s_2/(2 pi) and shifts K_A(0) vs K_tau(0) differently!
    # Let's compute directly on a large homogeneous lattice [-14, 14] at h=0.10 and h=0.05 for:
    #   (a) t = (0, 0) [L[(0)^N, (pi)^N]] at EVEN site, ODD site, and CELL AVERAGE
    #   (b) t = (+1, +1) [L[-pi/2], exact QED_3 reference with s_1 = s_2 = 0 and ZERO site staggering!]
    #   (c) Vacuum (half=True, exact continuum c1 = 0.136972)
    c1_vac = float((0.25 * np.exp(2.0 * loggamma(1.25) - 2.0 * loggamma(0.75))).real)
    out = {"continuum_vacuum_c1": c1_vac, "single_site_checks": []}

    for h in [0.10, 0.05]:
        lat = bs.Lattice(-14.0, 14.0, h)
        c_uv = bs.vacuum_gauge_c_uv(h)
        xl = bs.link_rho(lat)
        x = lat.rho
        dl = lat.delta
        pl_even = (lat.N // 2) & ~1   # even index
        pl_odd = pl_even + 1          # odd index
        m0 = np.zeros(lat.N)

        row = {"h": h, "c_UV": c_uv, "configs": {}}
        for name, bcs in [("L_0_pi_t00", (("fixed", 0.0), ("fixed", 0.0))), ("L_mpi2_t11", (("fixed", 1.0), ("fixed", 1.0)))]:
            ka_list, kt_list, kae_list = [], [], []
            for idx in (pl_even, pl_odd):
                AA, AE, EE, EA = bs.gauge_rows_pair(lat, m0, bcs, False, idx, idx)
                # Power response to conformal BF mode e^{rho/2} (nu = 0) in R units:
                ka = float(np.exp(xl[idx]) * (AA[:len(xl)] @ np.exp(0.5 * (xl - xl[idx]))) / (2.0 * np.pi * dl) - c_uv)
                kt = float(-np.exp(x[idx]) * (EE @ np.exp(0.5 * (x - x[idx]))) / (2.0 * np.pi * dl))
                kae = float(np.exp(xl[idx]) * (AE @ np.exp(0.5 * (x - xl[idx]))) / (2.0 * np.pi * dl))
                ka_list.append(ka); kt_list.append(kt); kae_list.append(kae)
            row["configs"][name] = {
                "KA_even": ka_list[0], "KA_odd": ka_list[1], "KA_cell_avg": 0.5 * (ka_list[0] + ka_list[1]),
                "Ktau_even": kt_list[0], "Ktau_odd": kt_list[1], "Ktau_cell_avg": 0.5 * (kt_list[0] + kt_list[1]),
                "KAE_even": kae_list[0], "KAE_odd": kae_list[1], "KAE_cell_avg": 0.5 * (kae_list[0] + kae_list[1]),
            }
            c = row["configs"][name]
            print(
                f"  h={h:4.2f} {name:11s}: KA=(ev:{c['KA_even']:+.5f}, od:{c['KA_odd']:+.5f}, avg:{c['KA_cell_avg']:+.5f}) | "
                f"Ktau=(ev:{c['Ktau_even']:+.5f}, od:{c['Ktau_odd']:+.5f}, avg:{c['Ktau_cell_avg']:+.5f})",
                flush=True,
            )
        out["single_site_checks"].append(row)

    # Also compare full_gauge_hessian at s=0 on L[(0)^N, (pi)^N] vs L[-pi/2] at h=0.10 ([-7, 17, 0.5]):
    lat = bs.Lattice(-13.0, 24.0, 0.10)
    c_uv = bs.vacuum_gauge_c_uv(0.10)
    spec_mpi2 = bs.LineSpec([(1.0, ("fixed", 1.0))], name="L[-pi/2]", pair_bcs=[(1.0, ("fixed", 1.0), ("fixed", 1.0))])
    gh_0pi = bs.full_gauge_hessian(lat, np.zeros(lat.N), bs.split_0pi_spec(), -7.0, 17.0, 0.5, [0.01, 1.0, 100.0], c_UV=c_uv, n_workers=2, include_higgs=False)
    gh_mpi2 = bs.full_gauge_hessian(lat, np.zeros(lat.N), spec_mpi2, -7.0, 17.0, 0.5, [0.01, 1.0, 100.0], c_UV=c_uv, n_workers=2, include_higgs=False)
    out["full_hessian_s0_L0pi"] = gh_0pi
    out["full_hessian_s0_Lmpi2"] = gh_mpi2
    print(f"  Full hat-basis s=0 (h=0.10, [-7,17]):")
    print(f"    L[(0)^N,(pi)^N]: Heff(inf)={gh_0pi['lambda_scan']['inf']['lowest_effective_holonomy'][0]:+.5f}, Ktau(inf)={gh_0pi['lambda_scan']['inf']['lowest_electric'][0]:+.5f}, mix={gh_0pi['mixing_norm_rel']:.2e}")
    print(f"    L[-pi/2]       : Heff(inf)={gh_mpi2['lambda_scan']['inf']['lowest_effective_holonomy'][0]:+.5f}, Ktau(inf)={gh_mpi2['lambda_scan']['inf']['lowest_electric'][0]:+.5f}, mix={gh_mpi2['mixing_norm_rel']:.2e}", flush=True)
    return out


def check_point4_higgs_gauge_hessian():
    """Point 4: full static gauge Hessian INCLUDING exact tree-level Higgs terms on L0, L1, L10 (h=0.10)."""
    print("\n=== Point 4: full static gauge Hessian WITH tree-level Higgs terms (h=0.10) ===", flush=True)
    # profile files runs/<tag>.json written by run_stageA_cluster.py (not shipped; set STAGEA_RUNS_DIR)
    cdir = os.environ.get("STAGEA_RUNS_DIR", os.path.join(HERE, "runs"))
    lat = bs.Lattice(-13.0, 24.0, 0.10)
    c_uv = bs.vacuum_gauge_c_uv(0.10)
    spec = bs.split_0pi_spec()
    lams = [0.01, 1.0, 100.0]
    out = {}
    for tag in ("L0_h10", "L1_h10", "L10_h10"):
        t0 = time.time()
        r = json.load(open(os.path.join(cdir, f"{tag}.json")))
        nodes = np.array(r["nodes"])
        Sn = np.array(r["Sigma_nodes"])
        m = np.interp(lat.rho, nodes, Sn)
        m[lat.rho <= nodes[0]] = 0.0
        m[lat.rho >= nodes[-1]] = Sn[-1]
        gh = bs.full_gauge_hessian(lat, m, spec, -7.0, 17.0, 0.5, lams, c_UV=c_uv, n_workers=2, y2=1.0, include_higgs=True)
        gh["runtime_s"] = round(time.time() - t0, 2)
        out[tag] = gh
        ls = gh["lambda_scan"]
        print(f"  {tag} ({gh['runtime_s']:.1f}s, mix={gh['mixing_norm_rel']:.2e}):", flush=True)
        for lam in ("0.01", "1.0", "100.0", "inf"):
            v = ls[lam]
            print(
                f"    lam={lam:5s}: Heff(full)={v['lowest_effective_holonomy'][0]:.5f} (noH={v['lowest_effective_holonomy_no_higgs'][0]:.5f}) | "
                f"Ktau(full)={v['lowest_electric'][0]:.5f} (noH={v['lowest_electric_no_higgs'][0]:.5f})",
                flush=True,
            )
    return out


def main():
    t0 = time.time()
    p2 = check_point2_alpha_zero_K()
    p3 = check_point3_s0_gauge_kernels()
    p4 = check_point4_higgs_gauge_hessian()
    out = {
        "point2_alpha_zero_K": p2,
        "point3_s0_gauge_kernels": p3,
        "point4_higgs_gauge_hessian": p4,
        "total_wall_s": round(time.time() - t0, 2),
    }
    out_path = os.path.join(DATA_DIR, "stageA_review_fixes.json")
    with open(out_path, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"\nSaved {out_path} in {out['total_wall_s']:.1f}s")


if __name__ == "__main__":
    main()

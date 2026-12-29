"""Stage A production driver: radial flows, singular-mode boundary evolution, and full gauge
second variation of the split line L[(0)^(N_f/2), (pi)^(N_f/2)] in large-N_f HYQED.

Runs on a cluster node (16 cores, 24 GB, 2 h) or locally (--mode quick).
Normalizations: eq:hyqed-L, eq:hyqed-radial, eq:hyqed-gap, units y^2 = 1, rho = log(y^2 r), M = 0.
Uses the phi-hat basis (hats in phi(rho) = e^{-rho} s(rho)) with clean IR background (zero UV
core artifact), plus explicit regression checks against the older s-hat logistic-bg setup,
against L[(pi)^N, (0)^N], and against the unfolded Case-7 chain.

Usage:
  python run_stageA_cluster.py [--workers 16] [--mode full|quick] [--out-dir .]
"""
from __future__ import annotations
import argparse
import json
import os
import signal
import sys
import time

# Restrict BLAS threads per process before importing numpy/scipy
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.linalg import eigh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bdg_split as bs


def extract_profile_metrics(fg, lat, sol, s_lat, prob):
    x = lat.rho
    m = sol["m"]
    nodes = fg.nodes
    Sn = np.interp(nodes, x, m)
    Rloc = prob.local_residual(m, sol["gt"])
    inside = (x > nodes[0] + 0.5) & (x < nodes[-1] - 0.5)

    rho_half = None
    if Sn.max() > 0.5 * s_lat:
        k = int(np.argmax(Sn > 0.5 * s_lat))
        if k > 0:
            # Cubic/linear interpolation on lattice sites for sub-H precision
            ks = int(np.argmax(m > 0.5 * s_lat))
            rho_half = float(np.interp(0.5 * s_lat, m[ks - 1:ks + 1], x[ks - 1:ks + 1]))

    # IR approach fits on multiple windows (only where s_lat - m > 1e-8)
    ir_fits = {}
    for wa, wb in ((8.0, 12.0), (10.0, 14.0), (10.0, 16.0), (12.0, 16.0), (14.0, 19.0)):
        if wb > nodes[-1] - 1.5:
            continue
        sel = (nodes >= wa) & (nodes <= wb)
        dev = s_lat - Sn[sel]
        if np.sum(dev > 1e-8) >= 5:
            ok = dev > 1e-8
            rn = nodes[sel][ok]
            dn = dev[ok]
            slope, intercept = np.polyfit(rn, np.log(dn), 1)
            # Two-term linear fit: s_lat - s(rho) = c_amp * e^{-0.90915 rho} + c_kin * e^{-rho}
            A2 = np.column_stack([np.exp(-0.90915 * rn), np.exp(-1.0 * rn)])
            coef2, _, _, _ = np.linalg.lstsq(A2, dn, rcond=None)
            res2 = float(np.max(np.abs(A2 @ coef2 - dn)) / np.max(dn))
            ir_fits[f"[{wa:g},{wb:g}]"] = {
                "effective_exponent": float(-slope),
                "prefactor": float(np.exp(intercept)),
                "two_term_c_amp_0p90915": float(coef2[0]),
                "two_term_c_kin_1p0": float(coef2[1]),
                "two_term_rel_residual": res2,
                "dev_endpoints": [float(dn[0]), float(dn[-1])],
            }

    # UV core fit: phi(rho) = e^{-rho} s(rho) = c0 + c1 * L + c2 * L^2, L = rho - rho_c
    sel_uv = (nodes > nodes[0]) & (nodes <= nodes[0] + 3.0)
    L_uv = nodes[sel_uv] - nodes[0]
    phi_uv = Sn[sel_uv] * np.exp(-nodes[sel_uv])
    c2, c1, c0 = np.polyfit(L_uv, phi_uv, 2)

    return {
        "nodes": nodes.tolist(),
        "Sigma_nodes": Sn.tolist(),
        "galerkin_residual_max": float(np.abs(sol["r"]).max()),
        "pointwise_residual_max_inside": float(np.abs(Rloc[inside]).max()),
        "newton_hist": [float(v) for v in sol["hist"]],
        "gradient_calls": int(sol["calls"]),
        "Sigma_max": float(Sn.max()),
        "Sigma_end": float(Sn[-1]),
        "rho_half": rho_half,
        "y2r_half": float(np.exp(rho_half)) if rho_half is not None else None,
        "ir_fits": ir_fits,
        "uv_phi_fit": {"c0": float(c0), "c1_L": float(c1), "c2_L2": float(c2)},
    }


def solve_profile(tag, spec, lam4, h, H, rc, rb, pf, pout, C, s_lat,
                  free_ir=False, basis='phi', bg_mode='clean', rho_on=3.5,
                  compute_hessian=True, n_workers=1, out_dir='.'):
    run_file = os.path.join(out_dir, "runs", f"{tag}.json")
    if os.path.exists(run_file):
        print(f"[skip existing] {tag}", flush=True)
        return json.load(open(run_file))

    t0 = time.time()
    lat = bs.Lattice(rc - pf, rb + pout, h)
    fg = bs.FieldGrid(lat, rc, rb, H, free_ir=free_ir, basis=basis)
    x = lat.rho

    if bg_mode == 'logistic':
        # Only for regression check against old run_S3.py
        lg = lambda z: 1.0 / (1.0 + np.exp(-(z - rho_on)))
        S = np.clip((lg(x) - lg(rc)) / (lg(rb) - lg(rc)), 0.0, 1.0)
        S[x <= rc] = 0.0
        S[x >= rb] = 1.0
        bg = s_lat * S
        c0 = np.zeros(fg.n)
    else:
        if free_ir:
            bg = np.zeros(lat.N)
            # Tiny positive uniform-in-IR seed (0.01 << s_0, NO IR pinning!) + positive-definite descent
            # rolls strictly downhill in energy to the nodeless ground-state cloud.
            lg = lambda z: 1.0 / (1.0 + np.exp(-(z - rho_on)))
            S = np.clip((lg(x) - lg(rc)) / (lg(rb) - lg(rc)), 0.0, 1.0)
            S[x <= rc] = 0.0
            S[x >= rb] = 1.0
            c0 = np.linalg.lstsq(fg.B, 0.01 * S, rcond=None)[0]
        else:
            bg = fg.pinned_ir_background(lat, s_lat)
            lg = lambda z: 1.0 / (1.0 + np.exp(-(z - rho_on)))
            S = np.clip((lg(x) - lg(rc)) / (lg(rb) - lg(rc)), 0.0, 1.0)
            S[x <= rc] = 0.0
            S[x >= rb] = 1.0
            c0 = np.linalg.lstsq(fg.B, s_lat * S - bg, rcond=None)[0]

    prob = bs.Problem(lat, spec, C, M=0.0, y2=1.0, lam4=lam4, field=fg, background=bg)
    if free_ir:
        # Preconditioned gradient flow from tiny seed 0.01 (no IR pinning!), then unconstrained Newton to tol=1e-10.
        c_warm = prob.gradient_flow_warmup(c0, steps=45, dt=0.8, nonnegative=True, verbose=False)
        sol = prob.newton(c_warm, J=None, tol=1e-10, maxit=35, verbose=False, refresh_every=10,
                          n_workers=n_workers, nonnegative=False, descent=False)
    else:
        sol = prob.newton(c0, tol=1e-10, maxit=45, verbose=False, refresh_every=10, n_workers=n_workers)
    # If free_ir converged to negative branch -s(r), flip sign (Z_2 symmetry s -> -s)
    if sol["m"].mean() < 0:
        sol["c"] = -sol["c"]
        sol["m"] = -sol["m"]
        g_chk, m_chk, gf_chk, gt_chk = prob.galerkin(sol["c"])
        sol["m"], sol["gf"], sol["gt"], sol["r"] = m_chk, gf_chk, gt_chk, g_chk / fg.norm

    rec = {
        "tag": tag,
        "spec": spec.name,
        "lam4_over_y2": float(lam4),
        "h": float(h),
        "H": float(H),
        "rho_c": float(rc),
        "rho_b": float(rb),
        "pad_f": float(pf),
        "pad_out": float(pout),
        "free_ir": bool(free_ir),
        "basis": basis,
        "bg_mode": bg_mode,
        "conformal": {"C": float(C), "s_lat": float(s_lat)},
        "lattice": lat.info(),
        "unknowns": int(fg.n),
    }
    rec.update(extract_profile_metrics(fg, lat, sol, s_lat, prob))

    if compute_hessian:
        mu, V, _, asym = prob.hessian_spectrum(sol["c"], eps=1e-5, n_workers=n_workers)
        node_idx = fg.nodes[1:] if free_ir else fg.nodes[1:-1]
        rec["pairing_hessian_lowest"] = [float(v) for v in mu[:5]]
        rec["pairing_hessian_lowest_peak_rho"] = float(node_idx[int(np.argmax(np.abs(V[:, 0])))])
        rec["pairing_hessian_asym"] = float(asym)

    rec["runtime_s"] = float(time.time() - t0)
    with open(run_file, "w") as fh:
        json.dump(rec, fh, indent=1)
    print(
        f"[done] {tag:18s} {rec['runtime_s']:5.1f}s res={rec['galerkin_residual_max']:.1e} "
        f"Rloc={rec['pointwise_residual_max_inside']:.2e} rho_h={rec['rho_half']:.5f} "
        f"(y2r={rec['y2r_half']:.3f}) s_end={rec['Sigma_end']:.6f} "
        f"hess0={rec.get('pairing_hessian_lowest', [None])[0]}",
        flush=True,
    )
    return rec


def run_singular_mode_analysis(runs, out_dir):
    """Stage A (b): effective singular-mode boundary condition along converged profiles."""
    out = {}
    for tag in ("L0_h10", "L0_h05", "L1_h05", "L10_h05"):
        if tag not in runs:
            continue
        r = runs[tag]
        nodes = np.array(r["nodes"])
        Sn = np.array(r["Sigma_nodes"])
        # Fine grid for exact I(rho) and 4-component Nambu ODE
        rho_fine = np.linspace(nodes[0], nodes[-1], 2001)
        s_fine = np.interp(rho_fine, nodes, Sn)
        I_fine = np.concatenate(([0.0], np.cumsum(0.5 * (s_fine[:-1] + s_fine[1:]) * np.diff(rho_fine))))
        ex = bs.reflection_matrix_exact(0.0, np.pi, I_fine)
        od = bs.integrate_nambu_ode_pair(0.0, np.pi, rho_fine, s_fine, E=0.0)
        max_ode_err_W = float(np.max(np.abs(ex["W11"] - od["W11"])))
        max_ode_err_V = float(np.max(np.abs(ex["V12"] - od["V12"])))

        # Direct lattice zero-energy flow on the run's lattice
        lat = bs.Lattice(r["rho_c"] - r["pad_f"], r["rho_b"] + r["pad_out"], r["h"])
        m = np.interp(lat.rho, nodes, Sn)
        m[lat.rho <= r["rho_c"]] = 0.0
        m[lat.rho >= r["rho_b"]] = r["Sigma_end"]
        lf = bs.lattice_zero_energy_flow(lat, m, ('fixed', 0.0), ('fixed', 0.0))
        sel_l = (lf["rho"] >= nodes[0]) & (lf["rho"] <= nodes[-1])
        I_l = np.interp(lf["rho"][sel_l], rho_fine, I_fine)
        ex_l = bs.reflection_matrix_exact(0.0, np.pi, I_l)
        lat_err_W = float(np.max(np.abs(lf["W11"][sel_l] - ex_l["W11"])))
        lat_err_V = float(np.max(np.abs(lf["V12"][sel_l] - ex_l["V12"])))

        # Radii where |W| crosses 0.5, 0.1, 0.01
        w_abs = ex["norm_W"]
        crossings = {}
        for thr in (0.5, 0.1, 0.01):
            idx = np.where(w_abs < thr)[0]
            if len(idx) > 0 and idx[0] > 0:
                k = idx[0]
                rc_thr = float(np.interp(thr, [w_abs[k], w_abs[k - 1]], [rho_fine[k], rho_fine[k - 1]]))
                crossings[str(thr)] = {"rho": rc_thr, "y2r": float(np.exp(rc_thr))}

        # Asymptotic power-law fit of |W(rho)| on rho in [10, 17]
        sel_fit = (rho_fine >= 10.0) & (rho_fine <= min(17.0, nodes[-1] - 1.0))
        slope, intercept = np.polyfit(rho_fine[sel_fit], np.log(w_abs[sel_fit]), 1)
        # Finite-energy check at E = 1e-4, 1e-3 (units y^2 = 1): |W| stays suppressed until E r ~ 1
        finite_E = {}
        for E_val in (1e-5, 1e-4):
            odE = bs.integrate_nambu_ode_pair(0.0, np.pi, rho_fine[::10], s_fine[::10], E=E_val)
            finite_E[str(E_val)] = {
                "norm_W_at_rho8": float(np.interp(8.0, rho_fine[::10], odE["norm_W"])),
                "norm_W_at_rho10": float(np.interp(10.0, rho_fine[::10], odE["norm_W"])),
                "norm_V_at_rho8": float(np.interp(8.0, rho_fine[::10], odE["norm_V"])),
            }

        # Sample curve every 1.0 in rho for compact JSON
        sample_rhos = np.arange(nodes[0], nodes[-1] + 1e-9, 1.0)
        out[tag] = {
            "lam4_over_y2": r["lam4_over_y2"],
            "h": r["h"],
            "s_lat": r["conformal"]["s_lat"],
            "expected_2s_lat": float(2.0 * r["conformal"]["s_lat"]),
            "expected_2s0_continuum": float(2.0 * bs.continuum_conformal_root(0.0)),
            "fitted_W_decay_exponent": float(-slope),
            "fitted_W_prefactor_CW": float(np.exp(intercept)),
            "crossings": crossings,
            "max_ode_vs_exact_W": max_ode_err_W,
            "max_ode_vs_exact_V": max_ode_err_V,
            "max_lattice_vs_exact_W": lat_err_W,
            "max_lattice_vs_exact_V": lat_err_V,
            "finite_E_check": finite_E,
            "samples": {
                "rho": sample_rhos.tolist(),
                "I": np.interp(sample_rhos, rho_fine, I_fine).tolist(),
                "norm_W": np.interp(sample_rhos, rho_fine, w_abs).tolist(),
                "norm_V": np.interp(sample_rhos, rho_fine, ex["norm_V"]).tolist(),
            },
        }
        print(
            f"[bc flow] {tag}: exp={-slope:.5f} (2s_lat={2*r['conformal']['s_lat']:.5f}) "
            f"CW={np.exp(intercept):.3f} ode_err={max_ode_err_W:.2e} lat_err={lat_err_W:.2e}",
            flush=True,
        )
    with open(os.path.join(out_dir, "stageA_bc_flow.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def run_gauge_hessians(runs, mode, n_workers, out_dir):
    """Stage A (c): full static gauge second variation along converged profiles."""
    spec = bs.split_0pi_spec()
    lams = [0.01, 1.0, 100.0]
    c_uv_cache = {}
    def get_cuv(h):
        if h not in c_uv_cache:
            c_uv_cache[h] = bs.vacuum_gauge_c_uv(h)
        return c_uv_cache[h]

    jobs = [
        ("G_L0_s0_h10", None, 0.1, -13.0, 24.0, -7.0, 17.0, 0.5),
        ("G_L0_h10", "L0_h10", 0.1, -13.0, 24.0, -7.0, 17.0, 0.5),
    ]
    if mode == "full":
        jobs += [
            ("G_L1_h10", "L1_h10", 0.1, -13.0, 24.0, -7.0, 17.0, 0.5),
            ("G_L10_h10", "L10_h10", 0.1, -13.0, 24.0, -7.0, 17.0, 0.5),
            ("G_L0_h10_HG25", "L0_h10", 0.1, -13.0, 24.0, -7.0, 17.0, 0.25),
            ("G_L0_h05_rb14", "L0_h05", 0.05, -13.0, 20.0, -7.0, 13.0, 0.5),
            ("G_L1_h05_rb14", "L1_h05", 0.05, -13.0, 20.0, -7.0, 13.0, 0.5),
            ("G_L10_h05_rb14", "L10_h05", 0.05, -13.0, 20.0, -7.0, 13.0, 0.5),
        ]

    out = {}
    for gtag, src_tag, h, rmin, rmax, ga, gb, HG in jobs:
        gfile = os.path.join(out_dir, "runs", f"{gtag}.json")
        if os.path.exists(gfile):
            print(f"[skip existing] {gtag}", flush=True)
            out[gtag] = json.load(open(gfile))
            continue
        t0 = time.time()
        lat = bs.Lattice(rmin, rmax, h)
        if src_tag is None:
            m = np.zeros(lat.N)
            lam4 = 0.0
        else:
            r = runs[src_tag]
            nodes = np.array(r["nodes"])
            Sn = np.array(r["Sigma_nodes"])
            m = np.interp(lat.rho, nodes, Sn)
            m[lat.rho <= nodes[0]] = 0.0
            m[lat.rho >= nodes[-1]] = Sn[-1]
            lam4 = r["lam4_over_y2"]
        res = bs.full_gauge_hessian(lat, m, spec, ga, gb, HG, lams, c_UV=get_cuv(h), n_workers=n_workers)
        res.update({
            "tag": gtag,
            "source_profile": src_tag or "zero_cloud",
            "lam4_over_y2": lam4,
            "h": h,
            "lattice": lat.info(),
            "runtime_s": float(time.time() - t0),
        })
        # Also verify flavor charge vanishes identically on these L[(0)^N, (pi)^N] profiles
        qf = bs.flavor_charge_density(lat, m, spec)
        res["flavor_charge_total"] = qf["q_total"]
        res["flavor_charge_max_cell"] = float(np.max(np.abs(qf["q_cell"])))

        with open(gfile, "w") as fh:
            json.dump(res, fh, indent=1)
        out[gtag] = res
        ls = res["lambda_scan"]
        print(
            f"[gauge] {gtag:16s} {res['runtime_s']:5.1f}s mix={res['mixing_norm_rel']:.2e} "
            f"Heff(0.01,1,100,inf)=({ls['0.01']['lowest_effective_holonomy'][0]:.4f},"
            f"{ls['1.0']['lowest_effective_holonomy'][0]:.4f},"
            f"{ls['100.0']['lowest_effective_holonomy'][0]:.4f},"
            f"{ls['inf']['lowest_effective_holonomy'][0]:.4f}) "
            f"Ktau(inf)={ls['inf']['lowest_electric'][0]:.4f}",
            flush=True,
        )
    with open(os.path.join(out_dir, "stageA_gauge_hessians.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--mode", choices=("quick", "full"), default="full")
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    if args.mode == "quick":
        signal.alarm(600)

    os.makedirs(os.path.join(args.out_dir, "runs"), exist_ok=True)
    t_start = time.time()
    print(f"=== Stage A run (mode={args.mode}, workers={args.workers}) ===", flush=True)

    # Precompute conformal lattice constants C, s_lat for needed h values
    hs = (0.1,) if args.mode == "quick" else (0.1, 0.07, 0.05)
    conf = {}
    for h in hs:
        C, s_lat = bs.conformal_lattice_data(h)
        conf[h] = (C, s_lat)
        print(f"  conformal h={h}: C={C:.6f}, s_lat={s_lat:.7f}", flush=True)

    spec0pi = bs.split_0pi_spec()
    specpi0 = bs.split_pi0_spec()
    specc7 = bs.case7_spec()

    # Zero-cloud pairing Hessian check (confirms instability of s=0 on L[(0)^N, (pi)^N])
    C10, s10 = conf[0.1]
    lat0 = bs.Lattice(-13.0, 24.0, 0.1)
    fg0 = bs.FieldGrid(lat0, -8.0, 18.0, 0.25, free_ir=False, basis='phi')
    prob0 = bs.Problem(lat0, spec0pi, C10, M=0.0, y2=1.0, lam4=0.0, field=fg0, background=np.zeros(lat0.N))
    c_zero = np.zeros(fg0.n)
    g0_vec = prob0.galerkin(c_zero)[0] / fg0.norm
    mu0, V0, _, asym0 = prob0.hessian_spectrum(c_zero, eps=1e-4, n_workers=args.workers)
    zero_cloud_check = {
        "gradient_at_s0_max": float(np.abs(g0_vec).max()),
        "hessian_lowest_at_s0": [float(v) for v in mu0[:6]],
        "lowest_mode_peak_rho": float(fg0.nodes[1:-1][int(np.argmax(np.abs(V0[:, 0])))]),
        "hessian_asym": asym0,
    }
    print(f"[s=0 check] grad_max={zero_cloud_check['gradient_at_s0_max']:.2e}, hess_lowest={zero_cloud_check['hessian_lowest_at_s0'][:3]}", flush=True)

    # Build profile task list:
    # (tag, spec, lam4, h, H, rc, rb, pf, pout, free_ir, basis, bg_mode, rho_on, compute_hess)
    if args.mode == "quick":
        tasks = [
            ("L0_h10", spec0pi, 0.0, 0.1, 0.25, -8.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 3.5, True),
            ("L0_h10_free", spec0pi, 0.0, 0.1, 0.25, -8.0, 18.0, 5.0, 6.0, True, 'phi', 'clean', 3.5, True),
        ]
    else:
        tasks = [
            # Group 1: main coupling scan (lam4 = 0, 1, 10) + h convergence + free_ir + box + H + pad_f
            ("L0_h10", spec0pi, 0.0, 0.1, 0.25, -8.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 3.5, True),
            ("L0_h07", spec0pi, 0.0, 0.07, 0.25, -8.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 3.5, True),
            ("L0_h05", spec0pi, 0.0, 0.05, 0.25, -8.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 3.5, True),
            ("L0_h10_free", spec0pi, 0.0, 0.1, 0.25, -8.0, 18.0, 5.0, 6.0, True, 'phi', 'clean', 3.5, True),
            ("L0_h10_H125", spec0pi, 0.0, 0.1, 0.125, -8.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 3.5, False),
            ("L0_h10_rb22", spec0pi, 0.0, 0.1, 0.25, -8.0, 22.0, 5.0, 6.0, False, 'phi', 'clean', 3.5, False),
            ("L0_h05_rb22", spec0pi, 0.0, 0.05, 0.25, -8.0, 22.0, 5.0, 6.0, False, 'phi', 'clean', 3.5, False),
            ("L0_h10_pf7", spec0pi, 0.0, 0.1, 0.25, -8.0, 18.0, 7.0, 6.0, False, 'phi', 'clean', 3.5, False),

            ("L1_h10", spec0pi, 1.0, 0.1, 0.25, -8.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 4.0, True),
            ("L1_h07", spec0pi, 1.0, 0.07, 0.25, -8.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 4.0, True),
            ("L1_h05", spec0pi, 1.0, 0.05, 0.25, -8.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 4.0, True),
            ("L1_h10_free", spec0pi, 1.0, 0.1, 0.25, -8.0, 18.0, 5.0, 6.0, True, 'phi', 'clean', 4.0, True),

            ("L10_h10", spec0pi, 10.0, 0.1, 0.25, -8.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 5.0, True),
            ("L10_h07", spec0pi, 10.0, 0.07, 0.25, -8.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 5.0, True),
            ("L10_h05", spec0pi, 10.0, 0.05, 0.25, -8.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 5.0, True),
            ("L10_h10_free", spec0pi, 10.0, 0.1, 0.25, -8.0, 18.0, 5.0, 6.0, True, 'phi', 'clean', 5.0, True),
            ("L10_h10_rb22", spec0pi, 10.0, 0.1, 0.25, -8.0, 22.0, 5.0, 6.0, False, 'phi', 'clean', 5.0, False),

            # Group 2: tube-radius (rho_c) scan
            ("L0_rcm4", spec0pi, 0.0, 0.1, 0.25, -4.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 3.5, True),
            ("L0_rcm6", spec0pi, 0.0, 0.1, 0.25, -6.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 3.5, True),
            ("L0_rcm10", spec0pi, 0.0, 0.1, 0.25, -10.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 3.5, True),
            ("L0_rcm12", spec0pi, 0.0, 0.1, 0.25, -12.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 3.5, True),
            ("L0_rcm10_h05", spec0pi, 0.0, 0.05, 0.25, -10.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 3.5, False),
            ("L1_rcm6", spec0pi, 1.0, 0.1, 0.25, -6.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 4.0, False),
            ("L1_rcm10", spec0pi, 1.0, 0.1, 0.25, -10.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 4.0, False),
            ("L10_rcm6", spec0pi, 10.0, 0.1, 0.25, -6.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 5.0, False),
            ("L10_rcm10", spec0pi, 10.0, 0.1, 0.25, -10.0, 18.0, 5.0, 6.0, False, 'phi', 'clean', 5.0, False),

            # Group 3: discretization cross-checks (L[pi,0], case7, and old s-hat logistic-bg)
            ("X_pi0_h10", specpi0, 0.0, 0.1, 0.25, -8.0, 14.0, 5.0, 6.0, False, 'phi', 'clean', 3.5, False),
            ("X_pi0_h05", specpi0, 0.0, 0.05, 0.25, -8.0, 14.0, 5.0, 6.0, False, 'phi', 'clean', 3.5, False),
            ("X_c7_h10", specc7, 0.0, 0.1, 0.25, -8.0, 14.0, 5.0, 6.0, False, 'phi', 'clean', 3.5, False),
            ("X_c7_h05", specc7, 0.0, 0.05, 0.25, -8.0, 14.0, 5.0, 6.0, False, 'phi', 'clean', 3.5, False),
            ("X_old_shat_h10", spec0pi, 0.0, 0.1, 0.25, -8.0, 14.0, 5.0, 6.0, False, 's', 'logistic', 2.0, False),
        ]

    runs = {}
    for t in tasks:
        tag, spec, lam4, h, H, rc, rb, pf, pout, free_ir, basis, bg_mode, rho_on, do_h = t
        C, s_lat = conf[h]
        runs[tag] = solve_profile(
            tag, spec, lam4, h, H, rc, rb, pf, pout, C, s_lat,
            free_ir=free_ir, basis=basis, bg_mode=bg_mode, rho_on=rho_on,
            compute_hessian=do_h, n_workers=args.workers, out_dir=args.out_dir,
        )

    bc_flow = run_singular_mode_analysis(runs, args.out_dir)
    gauge = run_gauge_hessians(runs, args.mode, args.workers, args.out_dir)

    summary = {
        "mode": args.mode,
        "workers": args.workers,
        "total_runtime_s": float(time.time() - t_start),
        "conformal": {str(h): {"C": c, "s_lat": s} for h, (c, s) in conf.items()},
        "continuum_s0": bs.continuum_conformal_root(0.0),
        "zero_cloud_check": zero_cloud_check,
        "profiles": runs,
        "singular_mode_flow": bc_flow,
        "gauge_hessians": gauge,
    }
    with open(os.path.join(args.out_dir, "stageA_all.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"=== Stage A COMPLETE in {summary['total_runtime_s']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Solve the large-N_f saddles of the UV-defined vortex line (Maxwell term at finite lambda) on the radial lattice.

For each case: the C-symmetric profile (a fixed at alpha = 1/2, Sigma relaxed; only for alpha = 1/2) and the screened
profiles with the outer gauge node free (Newton started from a smooth step toward a_IR = 0 or 1).  Reported: profiles on
the field nodes and the matter grid, actions (total, matter, Maxwell, quartic), reduced-Hessian spectra, gap and
current residuals.  Usage: python run_saddles.py <case-set> (see CASES below).
"""
from __future__ import annotations

import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uv_lattice import LatticeConfig, UVLattice, newton, initial_state, lattice_sigma_star, NonPositiveMode  # noqa: E402

OUT = Path(__file__).resolve().parents[3] / "computations" / "uv_vortex_line_20261022" / "data"
OUT.mkdir(parents=True, exist_ok=True)


def convert(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(str(type(o)))


@lru_cache(maxsize=None)
def sigma_star(alpha, spacing, sites, padding):
    return float(lattice_sigma_star(alpha, spacing=spacing, angular_sites=sites, padding=padding))


def newton_sigma(lat, xs0, a_state, tol=1e-9, max_iter=40):
    """Relax Sigma at fixed gauge coefficients (used for the C-symmetric profile)."""
    ns = lat.ns
    x = np.r_[xs0, a_state]
    raw = lat.raw(x, hessian=True)
    for it in range(max_iter):
        g = raw["gradient"][:ns]
        gn = float(np.linalg.norm(lat.preconditioned_force(raw["gradient"])[:ns]))
        if gn < tol:
            return x, raw, True, it
        step = -np.linalg.solve(raw["hessian"][:ns, :ns], g)
        lam = 1.0
        while lam > 1e-3:
            try:
                trial = lat.raw(x + lam * np.r_[step, np.zeros(lat.na)], hessian=True)
            except NonPositiveMode:
                lam *= 0.5
                continue
            if np.linalg.norm(lat.preconditioned_force(trial["gradient"])[:ns]) < gn or lam < 0.02:
                x = x + lam * np.r_[step, np.zeros(lat.na)]
                raw = trial
                break
            lam *= 0.5
    return x, raw, False, max_iter


def summarize(lat, x, raw, ok, it, label, extra):
    s_nodes, a_nodes = lat.node_values(x)
    ev, ss_max = lat.stability(raw["hessian"], k=8)
    force = lat.preconditioned_force(raw["gradient"])
    rec = {"label": label, "converged": bool(ok), "iterations": int(it),
           "force_norm": float(np.linalg.norm(force)), "force_max_sigma": float(np.max(abs(force[:lat.ns]))),
           "force_max_gauge": float(np.max(abs(force[lat.ns:]))),
           "action": raw["action"], "action_matter": raw["action_matter"], "action_maxwell": raw["action_maxwell"],
           "action_quartic": raw["action_quartic"], "reduced_hessian": ev, "sigma_block_max": float(ss_max),
           "n_negative": int(np.sum(ev < -1e-8)), "field_nodes": lat.field_nodes, "sigma_nodes": s_nodes,
           "a_nodes": a_nodes, "rho": lat.rho, "sigma_grid": raw["sigma"], "a_grid": raw["gauge"],
           "gap_density": raw["gap_density"], "current_density": raw["current_density"]}
    rec.update(extra)
    return rec


def solve_case(name, alpha=0.5, lam=1.0, u=None, core=-4.0, outer=14.0, padding=5.0, spacing=0.2, sites=24,
               branches=(0.0, 1.0), centers=(4.0,), width=1.0, do_symmetric=True, calibration_padding=8.0):
    t0 = time.time()
    core_sigma = 0.0 if u is not None else sigma_star(alpha, spacing, sites, padding)
    cfg = LatticeConfig(core_rho=core, outer_rho=outer, matter_padding=padding, spacing=spacing, field_spacing=spacing,
                        angular_sites=sites, core_holonomy=alpha, core_sigma=core_sigma,
                        calibration_padding=calibration_padding)
    meta = {"case": name, "alpha": alpha, "lam": lam, "u": u, "core_rho": core, "outer_rho": outer, "padding": padding,
            "spacing": spacing, "angular_sites": sites, "core_sigma": core_sigma,
            "sigma_star_lattice": sigma_star(alpha, spacing, sites, padding)}
    results = {"meta": meta, "symmetric": None, "screened": []}
    if do_symmetric and abs(alpha - 0.5) < 1e-12:
        ss_ir = sigma_star(alpha, spacing, sites, padding)
        hom = UVLattice(cfg, lam=lam, u=u, a_out=0.5, sigma_out=ss_ir)
        xs0 = initial_state(hom, 0.5, ss_ir, 0.0, 1.0)[:hom.ns]
        x, raw, ok, it = newton_sigma(hom, xs0, np.zeros(hom.na))
        rec = summarize(hom, x, raw, ok, it, "symmetric", {"a_ir": 0.5, "seconds": time.time() - t0})
        results["symmetric"] = rec
        print(f"[{name}] symmetric: conv={ok} it={it} |F_sigma|max={rec['force_max_sigma']:.1e} |F_a|max={rec['force_max_gauge']:.1e}"
              f" E={rec['action']:.8f} n_neg={rec['n_negative']} redH={np.round(rec['reduced_hessian'][:4], 4)}"
              f" ({time.time()-t0:.0f}s)", flush=True)
    for a_ir in branches:
        lat = UVLattice(cfg, lam=lam, u=u, a_out=None, sigma_out=0.0)
        best = None
        for center in centers:
            try:
                x0 = initial_state(lat, a_ir, 0.0, center, width)
                x, raw, ok, it, hist = newton(lat, x0)
            except NonPositiveMode as e:
                print(f"[{name}] a_IR={a_ir} start {center}: non-positive matter mode ({e})", flush=True)
                continue
            rec = summarize(lat, x, raw, ok, it, f"screened_to_{a_ir:g}",
                            {"a_ir_target": a_ir, "start_center": center, "seconds": time.time() - t0})
            if results["symmetric"] is not None:
                rec["action_minus_symmetric"] = rec["action"] - results["symmetric"]["action"]
            print(f"[{name}] a_IR->{a_ir:g} start {center}: conv={ok} it={it} |F|={rec['force_norm']:.1e} a_out={rec['a_nodes'][-1]:.2e}"
                  f" E={rec['action']:.8f} dE={rec.get('action_minus_symmetric', float('nan')):+.3e} n_neg={rec['n_negative']}"
                  f" redH={np.round(rec['reduced_hessian'][:3], 4)} ({time.time()-t0:.0f}s)", flush=True)
            results["screened"].append(rec)
    return results


CASES = {
    # main line: CP^{N-1} + Maxwell, lambda = 1, coarse regulator, large box
    "main": [dict(name="main_l1", alpha=0.5, lam=1.0, core=-4.0, outer=14.0)],
    # scaling check: lambda = e^2 with the box shifted by -2 (should reproduce main_l1 shifted by -2 in rho)
    "scaling": [dict(name="scale_le2", alpha=0.5, lam=float(np.exp(2.0)), core=-6.0, outer=12.0, branches=(0.0,))],
    # box checks
    "box": [dict(name="box_outer18", alpha=0.5, lam=1.0, core=-4.0, outer=18.0, branches=(0.0,)),
            dict(name="box_core-2", alpha=0.5, lam=1.0, core=-2.0, outer=14.0, branches=(0.0,)),
            dict(name="box_pad8", alpha=0.5, lam=1.0, core=-4.0, outer=14.0, padding=8.0, branches=(0.0,))],
    # angular and radial regulator checks
    "sites": [dict(name="sites36", alpha=0.5, lam=1.0, core=-4.0, outer=14.0, sites=36, branches=(0.0,)),
              dict(name="sites48", alpha=0.5, lam=1.0, core=-4.0, outer=14.0, sites=48, branches=(0.0,))],
    "spacing": [dict(name="h0.1", alpha=0.5, lam=1.0, core=-4.0, outer=14.0, spacing=0.1, branches=(0.0,))],
    # free scalars in the UV: finite quartic u
    "quartic": [dict(name="u_eq_lam", alpha=0.5, lam=1.0, u=1.0, core=-6.0, outer=14.0, branches=(0.0,)),
                dict(name="u_10lam", alpha=0.5, lam=1.0, u=10.0, core=-6.0, outer=14.0, branches=(0.0,)),
                dict(name="u_0.1lam", alpha=0.5, lam=1.0, u=0.1, core=-6.0, outer=16.0, branches=(0.0,))],
    # generic UV holonomy
    "alpha": [dict(name="alpha0.4", alpha=0.4, lam=1.0, core=-4.0, outer=14.0, branches=(0.0, 1.0), centers=(4.0, 2.0)),
              dict(name="alpha0.3", alpha=0.3, lam=1.0, core=-4.0, outer=14.0, branches=(0.0, 1.0), centers=(4.0, 2.0))],
}


def main():
    which = sys.argv[1:] or ["main"]
    for key in which:
        for case in CASES[key]:
            res = solve_case(**case)
            json.dump(res, open(OUT / f"saddle_{case['name']}.json", "w"), default=convert)
    print("done", flush=True)


if __name__ == "__main__":
    main()

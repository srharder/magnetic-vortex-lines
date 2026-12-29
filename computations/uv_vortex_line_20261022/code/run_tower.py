#!/usr/bin/env python3
"""Excited screened saddles of the half-flux line at lambda = 1 (CP^{N-1} + Maxwell, coarse regulator).

Newton is started from smooth steps a: 1/2 -> 0 centered at increasingly large rho, and from steps preceded by a bump
above 1/2.  Each converged saddle is classified by its number of negative reduced-Hessian modes, the number of sign
changes of a - 1/2, and its action relative to the C-symmetric profile in the same box.  Also re-runs the lambda = e^2
scaling check with the start shifted by -2.  Usage: python run_tower.py [tower|scaling]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uv_lattice import LatticeConfig, UVLattice, newton, initial_state, NonPositiveMode, smooth_step  # noqa: E402
from run_saddles import OUT, convert, sigma_star, summarize, newton_sigma, solve_case  # noqa: E402


def crossings(a_nodes, tol=1e-6):
    d = np.asarray(a_nodes) - 0.5
    s = np.sign(np.where(abs(d) < tol, 0, d))
    s = s[s != 0]
    return int(np.sum(s[1:] != s[:-1]))


def tower(outer=18.0, core=-4.0, lam=1.0, starts=None):
    t0 = time.time()
    sites, spacing, padding = 24, 0.2, 5.0
    ss = sigma_star(0.5, spacing, sites, padding)
    cfg = LatticeConfig(core_rho=core, outer_rho=outer, matter_padding=padding, spacing=spacing, field_spacing=spacing,
                        angular_sites=sites, core_holonomy=0.5, core_sigma=ss, calibration_padding=8.0)
    hom = UVLattice(cfg, lam=lam, u=None, a_out=0.5, sigma_out=ss)
    x, raw, ok, it = newton_sigma(hom, np.zeros(hom.ns), np.zeros(hom.na))
    sym = summarize(hom, x, raw, ok, it, "symmetric", {})
    print(f"symmetric: E={sym['action']:.9f} n_neg={sym['n_negative']} redH={np.round(sym['reduced_hessian'][:6], 4)}", flush=True)
    lat = UVLattice(cfg, lam=lam, u=None, a_out=None, sigma_out=0.0)
    nodes = lat.field_nodes[1:]
    out = {"symmetric": sym, "saddles": []}
    for kind, center, bump in starts:
        x0 = initial_state(lat, 0.0, 0.0, center, 1.0)
        if bump:
            # add a bump above 1/2 before the step: a += bump * exp(-(rho - (center - 3))^2 / 2)
            x0[lat.ns:] += bump * np.exp(-(nodes - (center - 3.0)) ** 2 / 2.0)
        try:
            x, raw, ok, it, hist = newton(lat, x0, max_iter=80)
        except NonPositiveMode as e:
            print(f"start ({kind}, {center}, {bump}): non-positive matter mode {e}", flush=True)
            continue
        rec = summarize(lat, x, raw, ok, it, f"{kind}_{center}_{bump}", {"start": [kind, center, bump]})
        rec["action_minus_symmetric"] = rec["action"] - sym["action"]
        rec["crossings"] = crossings(rec["a_nodes"])
        rec["a_max"] = float(np.max(rec["a_nodes"]))
        rec["a_min"] = float(np.min(rec["a_nodes"]))
        print(f"start ({kind}, {center}, {bump}): conv={ok} it={it} |F|={rec['force_norm']:.1e} a_out={rec['a_nodes'][-1]:.2e} "
              f"dE={rec['action_minus_symmetric']:+.4e} n_neg={rec['n_negative']} crossings={rec['crossings']} "
              f"a_max={rec['a_max']:.4f} redH={np.round(rec['reduced_hessian'][:3], 4)} ({time.time()-t0:.0f}s)", flush=True)
        out["saddles"].append(rec)
        json.dump(out, open(OUT / "tower_l1_outer18.json", "w"), default=convert)
    return out


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "tower"
    if which == "scaling":
        res = solve_case(name="scale_le2_shifted", alpha=0.5, lam=float(np.exp(2.0)), core=-6.0, outer=12.0,
                         branches=(0.0,), centers=(2.0,))
        json.dump(res, open(OUT / "saddle_scale_le2_shifted.json", "w"), default=convert)
    else:
        starts = [("step", c, 0.0) for c in (4.0, 6.0, 8.0, 10.0, 12.0)]
        starts += [("bump", c, b) for c, b in ((8.0, 0.05), (10.0, 0.05), (12.0, 0.05), (12.0, -0.05))]
        tower(starts=starts)
    print("done", flush=True)


if __name__ == "__main__":
    main()

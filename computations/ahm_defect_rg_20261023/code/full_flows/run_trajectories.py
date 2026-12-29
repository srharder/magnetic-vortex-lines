#!/usr/bin/env python3
"""Step 1: UV-defined pi-flux line (alpha = 1/2, standard falloff, free core Sigma = 0 at finite u) along the
trajectories u/lambda in {infinity, 100, 10, 1, 0.1, 0.01}.  New cases here: u/lambda = 100 and 0.01 (+ box checks).
For each case: C-symmetric profile (a = 1/2, Sigma relaxed, outer Sigma node fixed at the lattice Sigma_*) and the
profile screened toward a_IR = 0 (outer gauge node free, outer Sigma node fixed at 0).
Usage: python run_trajectories.py <case> [<case> ...]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from ff_common import (make_config, solve_symmetric, solve_screened, sigma_star, screening_numbers, virial, dump, log,
                       matter_lowest, NonPositiveMode)  # noqa: E402

CASES = {
    "u100": dict(u=100.0, core=-8.0, outer=14.0, centers=(4.0,)),
    "u0.01": dict(u=0.01, core=-6.0, outer=20.0, centers=(4.0, 7.0)),
    "u0.01_outer18": dict(u=0.01, core=-6.0, outer=18.0, centers=(5.5,), fast=True),
    "u0.01_core-8": dict(u=0.01, core=-8.0, outer=20.0, centers=(5.5,), fast=True),
    "u100_core-10": dict(u=100.0, core=-10.0, outer=14.0, centers=(4.0,), fast=True),
    # approach to u/lambda -> 0 (compare with the exact u = 0 saddle of run_tricritical.py)
    # (the matter grid (core - padding .. outer + padding) must span <= 36 e-folds: beyond, the smallest vacuum E^2
    #  falls below the bisection tolerance of radial_lattice_general.spectrum)
    "u0.001": dict(u=0.001, core=-4.0, outer=22.0, centers=(6.0,), fast=True),
    "u0.0001": dict(u=0.0001, core=-4.0, outer=22.0, centers=(6.5,), fast=True),
}


def run(name, u, core, outer, centers, lam=1.0, padding=5.0, spacing=0.2, sites=24, fast=False):
    t0 = time.time()
    ss = sigma_star(0.5, spacing, sites, padding)
    cfg = make_config(alpha=0.5, core=core, outer=outer, padding=padding, spacing=spacing, sites=sites, core_sigma=0.0)
    meta = dict(case=name, alpha=0.5, lam=lam, u=u, core_rho=core, outer_rho=outer, padding=padding, spacing=spacing,
                angular_sites=sites, core_sigma=0.0, sigma_star_lattice=ss)
    lat_s, sym = solve_symmetric(cfg, lam, u, sigma_out=ss, fast=fast, max_iter=60)
    sym["matter_lowest"] = matter_lowest(lat_s, sym)
    log(f"[{name}] symmetric conv={sym['converged']} it={sym['iterations']} E={sym['action']:.10f} "
        f"n_neg={sym['n_negative']} redH={np.round(sym['reduced_hessian'][:5], 4)} ({time.time()-t0:.0f}s)")
    res = dict(meta=meta, symmetric=sym, screened=[])
    dump(res, f"saddle_{name}.json")
    for c in centers:
        try:
            lat, rec = solve_screened(cfg, lam, u, a_ir=0.0, sigma_out=0.0, center=c, fast=fast)
        except NonPositiveMode as e:
            log(f"[{name}] start {c}: non-positive matter mode ({e})")
            continue
        rec.update(virial(rec, sym))
        rec["numbers"] = screening_numbers(rec, lam=lam, alpha=0.5, u=u)
        rec["matter_lowest"] = matter_lowest(lat, rec)
        n = rec["numbers"]
        log(f"[{name}] screened start {c}: conv={rec['converged']} it={rec['iterations']} |F|={rec['force_norm']:.1e} "
            f"a_out={n['a_out']:.2e} lam_rs={n['lam_rs']} u_rs={n.get('u_rs')} dE={rec['dE']:+.4e} "
            f"virial={rec['virial_residual']:+.1e} (rel {rec['virial_rel']:+.1e}) n_neg={rec['n_negative']} "
            f"redH={np.round(rec['reduced_hessian'][:3], 4)} ({time.time()-t0:.0f}s)")
        res["screened"].append(rec)
        dump(res, f"saddle_{name}.json")
    return res


if __name__ == "__main__":
    for key in sys.argv[1:]:
        run(key, **CASES[key])
    log("done " + " ".join(sys.argv[1:]))

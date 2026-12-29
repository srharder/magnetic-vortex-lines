#!/usr/bin/env python3
"""Negative modes of the C-symmetric half-flux profile (a = 1/2 everywhere) versus the size of the region.

Modes:
  tric : u = 0 exactly (Sigma = 0 everywhere: free scalars at the line, tricritical AHM for lambda r >> 1), lambda = 1.
  crit : u = infinity (Sigma = lattice Sigma_* everywhere: critical AHM for lambda r >> 1), lambda = 1 (calibration
         against the continuum complex dimension 1/2 +- 0.828016 i, i.e. one mode per pi/p0 = 3.794 e-folds).
  u0.01: u/lambda = 0.01, Sigma relaxed at a = 1/2 (outer Sigma node free), free core Sigma = 0.
Reported: lowest eigenvalues of the second variation in the gauge direction (generalized against the norm
int drho e^{-rho} (delta a)^2 of uv_lattice), which equals the reduced Hessian at a C-symmetric profile.
Usage: python run_symmetric_scans.py <mode>
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from ff_common import make_config, UVLattice, sigma_star, dump, log  # noqa: E402
from fast_blocks import aa_spectrum, newton_sigma_fast, check_cross_block  # noqa: E402

MODES = {
    "tric": dict(u="zero", core=-4.0, outers=[float(v) for v in range(1, 23)]),   # outer + padding <= 27: beyond, the
    # smallest E^2 of the vacuum channel falls below the bisection tolerance 1e-22 of radial_lattice_general.spectrum
    "crit": dict(u=None, core=-4.0, outers=[float(v) for v in range(1, 23)]),
    "u0.01": dict(u=0.01, core=-6.0, outers=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]),
    # regulator checks of the mode spacing (48 angular sites; radial spacing 0.1)
    "tric_s48": dict(u="zero", core=-4.0, outers=[float(v) for v in range(5, 23)], sites=48),
    "crit_s48": dict(u=None, core=-4.0, outers=[float(v) for v in range(3, 23)], sites=48),
    "tric_h0.1": dict(u="zero", core=-4.0, outers=[float(v) for v in range(5, 23)], spacing=0.1),
    "crit_h0.1": dict(u=None, core=-4.0, outers=[float(v) for v in range(3, 23)], spacing=0.1),
}


def main(mode):
    spec = MODES[mode]
    sites, spacing = spec.get("sites", 24), spec.get("spacing", 0.2)
    ss = sigma_star(0.5, spacing, sites, 5.0)
    rows = []
    t0 = time.time()
    xs_prev = None
    for outer in spec["outers"]:
        if spec["u"] == "zero":
            cfg = make_config(alpha=0.5, core=spec["core"], outer=outer, core_sigma=0.0, sites=sites, spacing=spacing)
            lat = UVLattice(cfg, lam=1.0, u=None, a_out=0.5, sigma_out=0.0)
            x = np.zeros(lat.ns + lat.na)
            ok, it = True, 0
        elif spec["u"] is None:
            cfg = make_config(alpha=0.5, core=spec["core"], outer=outer, core_sigma=ss, sites=sites, spacing=spacing)
            lat = UVLattice(cfg, lam=1.0, u=None, a_out=0.5, sigma_out=ss)
            x = np.zeros(lat.ns + lat.na)
            ok, it = True, 0
        else:
            cfg = make_config(alpha=0.5, core=spec["core"], outer=outer, core_sigma=0.0, sites=sites, spacing=spacing)
            lat = UVLattice(cfg, lam=1.0, u=spec["u"], a_out=0.5, sigma_out=None)
            xs0 = np.zeros(lat.ns)
            x, raw, ok, it = newton_sigma_fast(lat, xs0, np.zeros(lat.na))
        raw = lat.raw(x)
        force = lat.preconditioned_force(raw["gradient"])
        ev = aa_spectrum(lat, x, k=10)
        s_nodes, a_nodes = lat.node_values(x)
        row = dict(outer_rho=outer, core_rho=spec["core"], eigenvalues=ev, n_negative=int(np.sum(ev < 0)),
                   converged=bool(ok), iterations=int(it), force_max_sigma=float(np.max(abs(force[:lat.ns]))),
                   force_max_gauge=float(np.max(abs(force[lat.ns:]))), action=raw["action"],
                   field_nodes=lat.field_nodes, sigma_nodes=s_nodes, seconds=time.time() - t0)
        if outer in (6.0, 10.0) and mode in ("tric", "crit"):
            frac, ev_red, ev_aa = check_cross_block(lat, x)
            row["cross_block_check"] = dict(max_sa_over_max_aa=frac, reduced=ev_red, aa=ev_aa)
            log(f"[scan {mode}] outer {outer}: cross block {frac:.1e}, reduced {np.round(ev_red[:3], 6)}, aa {np.round(ev_aa[:3], 6)}",
                "log_symmetric_scans.txt")
        rows.append(row)
        log(f"[scan {mode}] outer {outer:g}: n_neg={row['n_negative']} ev={np.round(ev[:5], 4)} conv={ok} it={it} "
            f"|F_s|={row['force_max_sigma']:.1e} |F_a|={row['force_max_gauge']:.1e} Sigma_out={s_nodes[-1]:.4f} "
            f"({time.time()-t0:.0f}s)", "log_symmetric_scans.txt")
        dump(rows, f"symmetric_scan_{mode}.json")
    log(f"[scan {mode}] done", "log_symmetric_scans.txt")


if __name__ == "__main__":
    main(sys.argv[1])

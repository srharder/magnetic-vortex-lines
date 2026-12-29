#!/usr/bin/env python3
"""Stage 3b: other fluctuation sectors and refinements on the lattice.

(a) Gauge-projected static minima at circle momenta ell = 0, 1, 2 (full kernel with the radial gauge component) for the
    zero-holonomy alternate lines, at the coarse and a finer regulator, and for two mixed saddles.
(b) The upper branch of the half-flux both-channel family (calibration with a wide bracket).
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from radial_lattice_general import LatticeConfig, RadialLattice, CoupledKernel, homogeneous_saddle  # noqa: E402
from lattice_full_kernel import FullKernel  # noqa: E402

REPO = Path(__file__).resolve().parents[3]  # <repo>/computations/pi_flux_lines_20260923/code/<file>.py
OUT = REPO / "computations" / "pi_flux_lines_20260923" / "data"
S1 = json.load(open(OUT / "stage1_saddles.json"))
REG = {"coarse": dict(spacing=0.2, field_spacing=0.2, angular_sites=24, matter_padding=5.0, calibration_padding=8.0),
       "finer": dict(spacing=0.1, field_spacing=0.1, angular_sites=40, matter_padding=5.0, calibration_padding=8.0)}


def convert(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(str(type(o)))


def sectors(label, alpha, A, f, sigma, reg, solve_fraction, bracket=None, ells=(0, 1, 2)):
    t0 = time.time()
    cfg = LatticeConfig(core_rho=-2, outer_rho=6, core_holonomy=alpha, core_sigma=sigma, alt_channels=tuple(A), alt_fraction=f, **REG[reg])
    cal = homogeneous_saddle(cfg, solve_fraction=solve_fraction, sigma_bracket=bracket)
    lat = RadialLattice(LatticeConfig(**{**asdict(cfg), "core_sigma": cal["sigma"], "alt_fraction": cal["f"]}))
    x = np.zeros(2 * lat.count)
    K = FullKernel(lat, x)
    res = K.static_check(ells)
    rec = {"label": label, "regulator": reg, "alpha": alpha, "A": list(A), "calibration": cal, "sectors": {str(k): v for k, v in res.items()}, "seconds": time.time() - t0}
    print(f"[{label} {reg}] sigma_lat={cal['sigma']:+.6f} f_lat={cal['f']:.5f} " + " ".join(f"ell={l}: min {v['minimum']:+.5f} (ward {v['ward_relative']:.0e})" for l, v in res.items()) + f" ({rec['seconds']:.0f}s)", flush=True)
    return rec


def main():
    results = []
    fam0 = S1["family_zero_flux_A0"]
    famh = S1["family_half_flux_A01"]
    A1 = {round(r["alpha"], 3): r for r in S1["A1"]}
    jobs = []
    for target in (0.05, 0.153, 0.35, 0.455):
        r = min(fam0, key=lambda r: abs(r["f"] - target))
        jobs.append((f"zero_f{r['f']:.3f}", 0.0, (0,), r["f"], r["sigma"], "coarse", False, (max(r["sigma"] - 0.05, 1e-4), min(r["sigma"] + 0.05, 0.2499))))
    r = min(fam0, key=lambda r: abs(r["f"] - 0.35))
    jobs.append((f"zero_f{r['f']:.3f}", 0.0, (0,), r["f"], r["sigma"], "finer", False, (max(r["sigma"] - 0.05, 1e-4), min(r["sigma"] + 0.05, 0.2499))))
    jobs.append(("std_half", 0.5, (), 0.0, -0.1683737686, "coarse", True, None))
    for al in (0.46, 0.43):
        r = A1[al]; jobs.append((f"A1_a{al}", al, (1,), r["f"], r["sigma"], "coarse", True, None))
    # upper branch of the half-flux family: sigma > sigma_c = -0.1018
    for target_sigma in (-0.06, -0.03):
        r = min(famh, key=lambda r: abs(r["sigma"] - target_sigma))
        jobs.append((f"half_A01_upper_s{r['sigma']:+.3f}", 0.5, (0, 1), r["f"], r["sigma"], "coarse", False, (r["sigma"] - 0.06, min(r["sigma"] + 0.06, -1e-4))))
    for job in jobs:
        try:
            results.append(sectors(*job))
        except Exception as e:  # noqa: BLE001
            print(f"[{job[0]} {job[5]}] FAILED: {e}", flush=True)
            results.append({"label": job[0], "regulator": job[5], "error": str(e)})
        json.dump(results, open(OUT / "stage3b_sectors.json", "w"), default=convert, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Stage 3: growing modes (tachyons) of the homogeneous saddles on the continuous-time radial lattice.

For each representative saddle: calibrate the lattice background (sigma, and f for generic alpha) so that the central
gap density and current vanish, build the ell = 0 coupled (delta sigma, delta a_phi) kernel with the sigma direction
eliminated by its Schur complement, count negative static eigenvalues, locate the poles omega = i kappa, and save the
mode profiles.  First a validation of the alternate boundary condition: the lattice half-flux family f(sigma) against
the continuum one of stage 1.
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


def validate_alternate(reg="coarse"):
    """Half-flux family with both channels alternate: lattice sigma(f) vs continuum."""
    rows = []
    fam = S1["family_half_flux_A01"]
    for target in (0.005, 0.015, 0.025):
        # lower branch continuum point
        r = min([r for r in fam if r["sigma"] < -0.1018], key=lambda r: abs(r["f"] - target))
        cfg = LatticeConfig(core_rho=-2, outer_rho=6, core_holonomy=0.5, core_sigma=r["sigma"], alt_channels=(0, 1), alt_fraction=r["f"], **REG[reg])
        sol = homogeneous_saddle(cfg, solve_fraction=False, sigma_bracket=(r["sigma"] - 0.02, r["sigma"] + 0.02))
        rows.append({"f": r["f"], "sigma_continuum": r["sigma"], "sigma_lattice": sol["sigma"], "current": sol["current"]})
        print(f"  validation f={r['f']:.5f}: sigma continuum {r['sigma']:+.6f}  lattice {sol['sigma']:+.6f}  diff {sol['sigma']-r['sigma']:+.2e}", flush=True)
    return rows


def analyse(label, alpha, A, f_cont, sigma_cont, reg="coarse", solve_fraction=True, bracket=None, outer=6.0):
    t0 = time.time()
    cfg = LatticeConfig(core_rho=-2, outer_rho=outer, core_holonomy=alpha, core_sigma=sigma_cont, alt_channels=tuple(A), alt_fraction=f_cont, **REG[reg])
    cal = homogeneous_saddle(cfg, solve_fraction=solve_fraction, sigma_bracket=bracket)
    lat = RadialLattice(LatticeConfig(**{**asdict(cfg), "core_sigma": cal["sigma"], "alt_fraction": cal["f"]}))
    x = np.zeros(2 * lat.count)
    raw = lat.raw(x)
    force = lat.preconditioned_force(raw["gradient"])
    K = CoupledKernel(lat, x)
    static = K.eigen(0.0)
    poles = K.poles(3)
    rr = np.linspace(cfg.core_rho, cfg.outer_rho, 1601)
    basis = lat._all_basis_at(rr)[:, :-1]
    rec = {"label": label, "regulator": reg, "alpha": alpha, "A": list(A), "f_continuum": f_cont, "sigma_continuum": sigma_cont,
           "calibration": cal, "max_scalar_force": float(np.max(abs(force[:lat.count]))), "max_gauge_force": float(np.max(abs(force[lat.count:]))),
           "min_matter_E2": float(K.min_e2), "static_reduced_eigenvalues": static[:6].tolist(), "n_negative": int(np.sum(static < -1e-7)),
           "poles": [], "metadata": lat.metadata(), "seconds": None}
    for p in poles:
        prof_b = basis @ p["mode_b"]
        prof_s = basis @ p["mode_s"]
        ipk = int(np.argmax(abs(prof_b)))
        rec["poles"].append({"index": p["index"], "kappa": p["kappa"], "kappa_times_core_radius": p["kappa"] * np.exp(cfg.core_rho),
                             "eigenvalue": p["eigenvalue"], "full_residual": p["full_residual"],
                             "peak_rho": float(rr[ipk]), "b_sign_at_peak": float(np.sign(prof_b[ipk])),
                             "s_over_b_at_peak": float(prof_s[ipk] / prof_b[ipk]) if prof_b[ipk] != 0 else None,
                             "s_norm_over_b_norm": float(np.linalg.norm(prof_s) / np.linalg.norm(prof_b))})
        np.savez_compressed(OUT / f"stage3_{label}_{reg}_pole{p['index']}.npz", rho=rr, b=prof_b, s=prof_s, kappa=p["kappa"])
    rec["seconds"] = time.time() - t0
    print(f"[{label} {reg}] alpha={alpha} f_lat={cal['f']:.5f} sigma_lat={cal['sigma']:+.6f} (cont {sigma_cont:+.6f}) forces {rec['max_scalar_force']:.1e}/{rec['max_gauge_force']:.1e} "
          f"static {np.round(static[:4], 5)} n_neg={rec['n_negative']} poles " + "; ".join(f"k={p['kappa']:.5f} b_sign={p['b_sign_at_peak']:+.0f} s/b={p['s_over_b_at_peak']:+.3f}" for p in rec["poles"]) + f" ({rec['seconds']:.0f}s)", flush=True)
    return rec


def main():
    results = {"validation_alternate_bc": validate_alternate("coarse"), "saddles": []}
    A1 = {round(r["alpha"], 3): r for r in S1["A1"]}
    A01 = {round(r["alpha"], 3): r for r in S1["A01"]}
    fam0 = S1["family_zero_flux_A0"]
    famh = S1["family_half_flux_A01"]
    jobs = []
    jobs.append(("std_half", 0.5, (), 0.0, -0.1683737686, True, None))
    for al in (0.43, 0.46, 0.49):
        r = A1[al]; jobs.append((f"A1_a{al}", al, (1,), r["f"], r["sigma"], True, None))
    for al in (0.43, 0.47):
        r = A01[al]; jobs.append((f"A01_a{al}", al, (0, 1), r["f"], r["sigma"], True, None))
    for target in (0.15, 0.35):
        r = min(fam0, key=lambda r: abs(r["f"] - target)); jobs.append((f"zero_f{r['f']:.3f}", 0.0, (0,), r["f"], r["sigma"], False, (max(r["sigma"] - 0.03, 1e-4), min(r["sigma"] + 0.03, 0.2499))))
    for target_sigma in (-0.15, -0.08):
        r = min(famh, key=lambda r: abs(r["sigma"] - target_sigma)); jobs.append((f"half_A01_s{r['sigma']:+.3f}", 0.5, (0, 1), r["f"], r["sigma"], False, (r["sigma"] - 0.02, r["sigma"] + 0.02)))
    for label, al, A, f, s, sf, br in jobs:
        try:
            results["saddles"].append(analyse(label, al, A, f, s, "coarse", sf, br))
        except Exception as e:  # noqa: BLE001
            print(f"[{label}] FAILED: {e}", flush=True)
            results["saddles"].append({"label": label, "error": str(e)})
        json.dump(results, open(OUT / "stage3_tachyons.json", "w"), default=convert, indent=1)
    # finer regulator at two points
    for label, al, A, f, s, sf, br in (jobs[0], jobs[2]):
        try:
            results["saddles"].append(analyse(label, al, A, f, s, "finer", sf, br))
        except Exception as e:  # noqa: BLE001
            print(f"[{label} finer] FAILED: {e}", flush=True)
        json.dump(results, open(OUT / "stage3_tachyons.json", "w"), default=convert, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()

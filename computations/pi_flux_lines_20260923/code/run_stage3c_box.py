#!/usr/bin/env python3
"""Stage 3c: box dependence of the lattice static kernel and growing modes for the alternate saddles.

For each coarse stage-3 record we rebuild the lattice with the same calibrated (sigma, f) and a longer matter box
(matter_padding 5, 8, 11), and record: the lowest static reduced eigenvalues, the mass admixture of the lowest
static mode, the size of the switched-flavor contribution to the sigma-sigma block on a flat test function
(the lattice version of the unbounded P^2 piece), and the growth rates kappa of the poles.  One switched channel:
the static eigenvalue must be box independent (rank-one cancellation); two switched channels: it must grow."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from radial_lattice_general import LatticeConfig, RadialLattice, CoupledKernel  # noqa: E402

REPO = Path(__file__).resolve().parents[3]  # <repo>/computations/pi_flux_lines_20260923/code/<file>.py
OUT = REPO / "computations" / "pi_flux_lines_20260923" / "data"
LABELS = ["std_half", "A1_a0.43", "A1_a0.46", "A01_a0.47", "half_A01_s-0.149", "zero_f0.350"]
PADDINGS = (5.0, 8.0, 11.0)


def records():
    """Collect the coarse stage-3 records (label, metadata.config)."""
    found = []

    def walk(o):
        if isinstance(o, dict):
            if "label" in o and "metadata" in o:
                found.append(o)
            else:
                for v in o.values():
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(json.load(open(OUT / "stage3_tachyons.json")))
    return {r["label"]: r for r in found if r["regulator"] == "coarse"}


def analyse(cfg, with_poles):
    """Static spectrum, admixture, switched-flavor block size and (optionally) poles for one lattice."""
    t0 = time.time()
    lat = RadialLattice(cfg)
    x = np.zeros(2 * lat.count)
    K = CoupledKernel(lat, x)
    vals, vecs = K.eigen(0.0, True)
    n = lat.count
    h = K.kernel(0.0)
    ss, sb = h[:n, :n], h[:n, n:]
    b = vecs[:, 0]
    s = -np.linalg.solve(ss, sb @ b)
    rr = np.linspace(cfg.core_rho, cfg.outer_rho, 801)
    basis = lat._all_basis_at(rr)[:, :-1]
    pb, ps = basis @ b, basis @ s
    flat = np.ones(n) / np.sqrt(n)
    rec = {"matter_padding": cfg.matter_padding, "rho_max": cfg.outer_rho + cfg.matter_padding,
           "static_reduced_eigenvalues": vals[:4].tolist(),
           "static_mode_max_s_over_max_b": float(abs(ps).max() / abs(pb).max()),
           "ss_block_flat_total": float(flat @ ss @ flat), "min_matter_E2": float(K.min_e2)}
    if cfg.alt_fraction > 0:
        K0 = CoupledKernel(RadialLattice(LatticeConfig(**{**cfg.__dict__, "alt_fraction": 0.0})), x)
        rec["ss_block_flat_switched_part"] = float(flat @ (ss - K0.kernel(0.0)[:n, :n]) @ flat)
    if with_poles:
        rec["poles"] = [{"kappa": p["kappa"], "kappa_times_core_radius": p["kappa"] * np.exp(cfg.core_rho),
                         "max_s_over_max_b": float(abs(basis @ p["mode_s"]).max() / abs(basis @ p["mode_b"]).max())}
                        for p in K.poles(2)]
    rec["seconds"] = time.time() - t0
    return rec


if __name__ == "__main__":
    R = records()
    result = []
    for label in LABELS:
        if label not in R:
            print("missing", label, flush=True)
            continue
        cfg0 = LatticeConfig(**R[label]["metadata"]["config"])
        entry = {"label": label, "alpha": cfg0.core_holonomy, "A": list(cfg0.alt_channels), "f": cfg0.alt_fraction,
                 "sigma": cfg0.core_sigma, "stored_static": R[label]["static_reduced_eigenvalues"][:2], "rows": []}
        for pad in PADDINGS:
            cfg = LatticeConfig(**{**cfg0.__dict__, "matter_padding": pad})
            try:
                row = analyse(cfg, with_poles=True)
            except Exception as exc:  # keep going, record the failure
                row = {"matter_padding": pad, "error": repr(exc)}
            entry["rows"].append(row)
            print(f"[{label}] padding {pad}: " + (f"static {np.round(row['static_reduced_eigenvalues'][:2], 4)} s/b {row['static_mode_max_s_over_max_b']:.3f} "
                  f"switched ss {row.get('ss_block_flat_switched_part', 0):+.3f} poles " + "; ".join(f"k={p['kappa']:.5f} s/b={p['max_s_over_max_b']:.3f}" for p in row['poles'])
                  + f" ({row['seconds']:.0f}s)" if "error" not in row else row["error"]), flush=True)
        result.append(entry)
        json.dump(result, open(OUT / "stage3c_box.json", "w"), indent=1)
    print("done", flush=True)

#!/usr/bin/env python3
"""Excited screened saddles seeded by the negative modes of the C-symmetric half-flux profile.

lambda = 1, CP^{N-1} + Maxwell, coarse regulator, box core -4, outer 14.  For each negative mode v_k of the reduced
Hessian of the C-symmetric profile (k = 0, 1, 2), Newton is started from a = 1/2 + eps v_k (Sigma at its symmetric
profile) with the outer gauge node free; the converged saddle is classified by the number of sign changes of a - 1/2,
its negative modes and its action relative to the C-symmetric profile.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uv_lattice import LatticeConfig, UVLattice, newton, NonPositiveMode  # noqa: E402
from run_saddles import OUT, convert, sigma_star, summarize, newton_sigma  # noqa: E402
from run_tower import crossings  # noqa: E402

t0 = time.time()
core, outer, lam = -4.0, float(sys.argv[1]) if len(sys.argv) > 1 else 14.0, 1.0
ss = sigma_star(0.5, 0.2, 24, 5.0)
cfg = LatticeConfig(core_rho=core, outer_rho=outer, matter_padding=5.0, spacing=0.2, field_spacing=0.2, angular_sites=24,
                    core_holonomy=0.5, core_sigma=ss, calibration_padding=8.0)
hom = UVLattice(cfg, lam=lam, a_out=0.5, sigma_out=ss)
xh, rawh, ok, it = newton_sigma(hom, np.zeros(hom.ns), np.zeros(hom.na))
sym = summarize(hom, xh, rawh, ok, it, "symmetric", {})
red, _ = hom.reduced_hessian(rawh["hessian"])
evals, evecs = eigh(red, hom.mass_a)
neg = [k for k in range(len(evals)) if evals[k] < 0]
print(f"symmetric: n_neg={len(neg)} eigenvalues {np.round(evals[:5], 4)} ({time.time()-t0:.0f}s)", flush=True)
lat = UVLattice(cfg, lam=lam, a_out=None, sigma_out=0.0)
out = {"symmetric": sym, "symmetric_negative_modes": [evecs[:, k] for k in neg], "saddles": []}
for k in neg:
    v = evecs[:, k] / np.max(abs(evecs[:, k]))
    for eps in ((0.3, 0.45) if k > 0 else ()):
        xs = xh[:hom.ns].copy()                                  # Sigma coefficients of the symmetric profile
        xs_free = np.r_[xs, ss - ss] if lat.ns == hom.ns + 1 else xs
        xa = np.r_[eps * v, eps * v[-1]] if lat.na == hom.na + 1 else eps * v
        x0 = np.r_[xs_free, xa]
        try:
            x, raw, okk, itt, hist = newton(lat, x0, max_iter=40)
        except NonPositiveMode as e:
            print(f"mode {k} eps {eps}: non-positive matter mode ({e})", flush=True)
            continue
        rec = summarize(lat, x, raw, okk, itt, f"mode{k}_eps{eps}", {"seed_mode": k, "eps": eps})
        rec["action_minus_symmetric"] = rec["action"] - sym["action"]
        rec["crossings"] = crossings(rec["a_nodes"])
        rec["a_max"], rec["a_min"] = float(np.max(rec["a_nodes"])), float(np.min(rec["a_nodes"]))
        print(f"mode {k} eps {eps:+.2f}: conv={okk} it={itt} |F|={rec['force_norm']:.1e} a_out={rec['a_nodes'][-1]:.3e} "
              f"dE={rec['action_minus_symmetric']:+.4e} n_neg={rec['n_negative']} crossings={rec['crossings']} "
              f"a in [{rec['a_min']:.4f}, {rec['a_max']:.4f}] ({time.time()-t0:.0f}s)", flush=True)
        out["saddles"].append(rec)
        json.dump(out, open(OUT / f"tower_seeded_outer{outer:g}.json", "w"), default=convert)
print("done", flush=True)

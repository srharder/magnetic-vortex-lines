#!/usr/bin/env python3
"""Step 1, the limit u/lambda -> 0 taken exactly: u = 0, i.e. Sigma = 0 everywhere (sigma frozen; free scalars at the
line and the tricritical AHM for lambda r >> 1).  Newton in the gauge coefficients only, with the (a, a) block of the
second variation.  C-symmetric reference: a = 1/2 everywhere.  Stability: eigenvalues of the (a, a) block (sigma is
not a fluctuating field at u = 0).  Scaling identity at u = 0: dE_scalars + 2 E_Maxwell = 0.
Usage: python run_tricritical.py <outer> [<center> ...]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from scipy.linalg import eigh  # noqa: E402
from ff_common import make_config, UVLattice, initial_state, summarize, screening_numbers, virial, dump, log, NonPositiveMode  # noqa: E402
from fast_blocks import block_hessian  # noqa: E402


def newton_gauge(lat, x0, tol=1e-9, max_iter=60):
    ns = lat.ns
    x = x0.copy()
    raw = lat.raw(x)
    hist = []
    for it in range(max_iter):
        g = raw["gradient"][ns:]
        gn = float(np.linalg.norm(lat.preconditioned_force(raw["gradient"])[ns:]))
        hist.append(gn)
        if gn < tol:
            return x, raw, True, it, hist
        Haa = block_hessian(lat, x, "aa")
        step = np.r_[np.zeros(ns), -np.linalg.solve(Haa, g)]
        lam, accepted = 1.0, False
        while lam > 1e-3:
            try:
                trial = lat.raw(x + lam * step)
            except NonPositiveMode:
                lam *= 0.5
                continue
            if np.linalg.norm(lat.preconditioned_force(trial["gradient"])[ns:]) < gn * (1 - 0.05 * lam) or lam < 0.02:
                x, raw, accepted = x + lam * step, trial, True
                break
            lam *= 0.5
        if not accepted:
            return x, raw, False, it, hist
    return x, raw, False, max_iter, hist


def record(lat, x, raw, ok, it, label, extra):
    s_nodes, a_nodes = lat.node_values(x)
    Haa = block_hessian(lat, x, "aa")
    ev = eigh(Haa, lat.mass_a, eigvals_only=True)[:8]
    force = lat.preconditioned_force(raw["gradient"])
    rec = {"label": label, "converged": bool(ok), "iterations": int(it), "force_norm_gauge": float(np.linalg.norm(force[lat.ns:])),
           "force_max_gauge": float(np.max(abs(force[lat.ns:]))), "action": raw["action"], "action_matter": raw["action_matter"],
           "action_maxwell": raw["action_maxwell"], "action_quartic": 0.0, "reduced_hessian": ev, "n_negative": int(np.sum(ev < -1e-8)),
           "field_nodes": lat.field_nodes, "sigma_nodes": s_nodes, "a_nodes": a_nodes, "rho": lat.rho,
           "current_density": raw["current_density"], "state": x}
    rec.update(extra)
    return rec


def main(outer, centers):
    t0 = time.time()
    cfg = make_config(alpha=0.5, core=-4.0, outer=outer, core_sigma=0.0)
    hom = UVLattice(cfg, lam=1.0, u=None, a_out=0.5, sigma_out=0.0)
    xh = np.zeros(hom.ns + hom.na)
    rawh = hom.raw(xh)
    sym = record(hom, xh, rawh, True, 0, "symmetric_u0", {})
    log(f"[tric u=0 outer {outer:g}] symmetric E={sym['action']:.10f} n_neg={sym['n_negative']} ev={np.round(sym['reduced_hessian'][:4], 4)}")
    res = {"meta": dict(alpha=0.5, lam=1.0, u=0.0, core_rho=-4.0, outer_rho=outer, padding=5.0, spacing=0.2, angular_sites=24,
                        core_sigma=0.0, note="u = 0 exactly: Sigma = 0 everywhere, gauge field only"),
           "symmetric": sym, "screened": []}
    name = f"saddle_u0_outer{outer:g}.json"
    dump(res, name)
    lat = UVLattice(cfg, lam=1.0, u=None, a_out=None, sigma_out=0.0)
    for c in centers:
        x0 = initial_state(lat, 0.0, 0.0, c, 1.0)
        x0[:lat.ns] = 0.0
        try:
            x, raw, ok, it, hist = newton_gauge(lat, x0)
        except NonPositiveMode as e:
            log(f"[tric u=0 outer {outer:g}] start {c}: non-positive matter mode ({e})")
            continue
        rec = record(lat, x, raw, ok, it, f"screened_to_0_start{c:g}", {"start_center": c, "newton_history": hist,
                                                                         "seconds": time.time() - t0})
        rec.update(virial(rec, sym))
        rec["numbers"] = screening_numbers(rec, lam=1.0, alpha=0.5)
        n = rec["numbers"]
        log(f"[tric u=0 outer {outer:g}] screened start {c}: conv={ok} it={it} |F_a|={rec['force_norm_gauge']:.1e} a_out={n['a_out']:.2e} "
            f"lam_rs={n['lam_rs']} dE={rec['dE']:+.5e} virial={rec['virial_residual']:+.1e} (rel {rec['virial_rel']:+.1e}) "
            f"n_neg={rec['n_negative']} ev={np.round(rec['reduced_hessian'][:3], 4)} crossings={n['crossings_of_half']} ({time.time()-t0:.0f}s)")
        res["screened"].append(rec)
        dump(res, name)


if __name__ == "__main__":
    outer = float(sys.argv[1])
    centers = [float(v) for v in sys.argv[2:]] or [7.0]
    main(outer, centers)

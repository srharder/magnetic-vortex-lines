#!/usr/bin/env python3
"""Shared tools of the track 'full flows' (2026-10-23): large-N_f saddles of UV-defined vortex lines of the Abelian
Higgs model at finite lambda and u, on the radial lattice of computations/uv_vortex_line_20261022/code/uv_lattice.py.

Imports the lattice code of 2026-10-22 and 2026-09-23 without modifying it.  Every saddle is saved as JSON in
data/full_flows/.  Conventions: lambda = 1 unless stated, rho = log r, x = log(lambda r),
a = a_theta, Sigma = r^2 sigma; energies per unit line length and per flavor in units of lambda.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

ROOT = Path(__file__).resolve().parents[4]                     # repository root
UVDIR = ROOT / "computations" / "uv_vortex_line_20261022" / "code"
OLDDIR = ROOT / "computations" / "pi_flux_lines_20260923" / "code"
OUT = ROOT / "computations" / "ahm_defect_rg_20261023" / "data" / "full_flows"
OLDOUT = ROOT / "computations" / "uv_vortex_line_20261022" / "data"
OUT.mkdir(parents=True, exist_ok=True)
for p in (str(UVDIR), str(OLDDIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from uv_lattice import LatticeConfig, UVLattice, newton, initial_state, lattice_sigma_star, NonPositiveMode  # noqa: E402
from run_saddles import newton_sigma, summarize, sigma_star, convert  # noqa: E402  (pure functions; nothing is written)


_STARTED = set()


def dump(obj, name):
    """Write OUT/name.  A file left by an earlier run is first moved to OUT/archive/ (never overwritten); within one
    run the file is rewritten as results accumulate."""
    path = OUT / name
    if name not in _STARTED:
        if path.exists():
            arch = OUT / "archive"
            arch.mkdir(exist_ok=True)
            path.rename(arch / f"{path.stem}_{time.strftime('%Y%m%d-%H%M%S')}{path.suffix}")
        _STARTED.add(name)
    json.dump(obj, open(path, "w"), default=convert)
    return path


def log(msg, logname="log_full_flows.txt"):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(OUT / logname, "a") as fh:
        fh.write(line + "\n")


# ---------------------------------------------------------------------------------------------- profile analysis
def crossing(x, y, level):
    """First x at which y crosses level (linear interpolation), None if it does not."""
    x, y = np.asarray(x), np.asarray(y)
    s = np.sign(y - level)
    i = np.where(s[:-1] * s[1:] <= 0)[0]
    if i.size == 0:
        return None
    i = i[0]
    if y[i + 1] == y[i]:
        return float(x[i])
    return float(x[i] + (level - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))


def virial(rec, sym):
    """Scaling identity dE_scalars + 2 (E_Maxwell + dE_quartic) = 0 relative to the C-symmetric saddle."""
    dEm = rec["action_matter"] - sym["action_matter"]
    EM = rec["action_maxwell"] - sym["action_maxwell"]
    Eq = rec["action_quartic"] - sym["action_quartic"]
    res = dEm + 2 * (EM + Eq)
    return dict(dE=rec["action"] - sym["action"], dE_scalars=dEm, E_maxwell=EM, dE_quartic=Eq,
                virial_residual=res, virial_rel=res / abs(dEm) if dEm != 0 else float("nan"))


def screening_numbers(rec, lam=1.0, alpha=0.5, u=None):
    """Screening radius at a = alpha/2 (screening to 0) or (1 + alpha)/2 (to 1); profile summary."""
    rho = np.array(rec["field_nodes"]); a = np.array(rec["a_nodes"]); S = np.array(rec["sigma_nodes"])
    x = rho + np.log(lam)
    a_out = float(a[-1])
    target = alpha / 2 if a_out < alpha else (1 + alpha) / 2
    xs = crossing(x, a, target)
    out = dict(a_out=a_out, Sigma_out=float(S[-1]), x_s=xs, lam_rs=float(np.exp(xs)) if xs is not None else None,
               n_negative=int(rec["n_negative"]), lowest=[float(v) for v in rec["reduced_hessian"][:3]],
               Sigma_min=float(S.min()), Sigma_max=float(S.max()), a_max=float(a.max()), a_min=float(a.min()),
               crossings_of_half=int(np.sum(np.diff(np.sign(a[1:] - 0.5)) != 0)))
    if u is not None and xs is not None:
        out["u_rs"] = float(u / lam * np.exp(xs))
    return out


def profile_table(rec, lam=1.0):
    """(x = log(lambda r), a, Sigma) on the field nodes."""
    rho = np.array(rec["field_nodes"])
    return {"x": (rho + np.log(lam)).tolist(), "a": list(rec["a_nodes"]), "Sigma": list(rec["sigma_nodes"])}


# ---------------------------------------------------------------------------------------------- solvers
def make_config(alpha=0.5, core=-4.0, outer=14.0, padding=5.0, spacing=0.2, sites=24, core_sigma=0.0,
                alt_channels=(), alt_fraction=0.0, calibration_padding=8.0):
    return LatticeConfig(core_rho=core, outer_rho=outer, matter_padding=padding, spacing=spacing, field_spacing=spacing,
                         angular_sites=sites, core_holonomy=alpha, core_sigma=core_sigma, alt_channels=tuple(alt_channels),
                         alt_fraction=alt_fraction, calibration_padding=calibration_padding)


def solve_symmetric(cfg, lam, u, sigma_out, label="symmetric", lattice_cls=UVLattice, lattice_kwargs=None,
                    xs0=None, tol=1e-9, fast=False, max_iter=40):
    """C-symmetric half-flux profile: a = 1/2 fixed everywhere, Sigma relaxed (outer Sigma node fixed or free).
    fast=True: Sigma-block Newton with Hessian-free line-search trials (fast_blocks.newton_sigma_full)."""
    t0 = time.time()
    lat = lattice_cls(cfg, lam=lam, u=u, a_out=0.5, sigma_out=sigma_out, **(lattice_kwargs or {}))
    if xs0 is None:
        xs0 = np.zeros(lat.ns)
    if fast:
        from fast_blocks import newton_sigma_full
        x, raw, ok, it = newton_sigma_full(lat, xs0, np.zeros(lat.na), tol=tol, max_iter=max_iter)
    else:
        x, raw, ok, it = newton_sigma(lat, xs0, np.zeros(lat.na), tol=tol)
    rec = summarize(lat, x, raw, ok, it, label, {"a_ir": 0.5, "seconds": time.time() - t0,
                                                 "sigma_out_fixed": sigma_out is not None})
    rec["state"] = x
    return lat, rec


def solve_screened(cfg, lam, u, a_ir, sigma_out=0.0, center=4.0, width=1.0, label=None, lattice_cls=UVLattice,
                   lattice_kwargs=None, x0=None, sigma_ir=None, sigma_center=None, max_iter=60, tol=1e-9, fast=False):
    """Profile with the outer gauge node free, Newton from a smooth step toward a_ir (or from x0).
    fast=True: fast_blocks.newton_fast (same iteration, Hessian-free line-search trials)."""
    t0 = time.time()
    lat = lattice_cls(cfg, lam=lam, u=u, a_out=None, sigma_out=sigma_out, **(lattice_kwargs or {}))
    if x0 is None:
        s_ir = (0.0 if sigma_out is None else sigma_out) if sigma_ir is None else sigma_ir
        x0 = initial_state(lat, a_ir, s_ir, center, width, sigma_center=sigma_center)
    if fast:
        from fast_blocks import newton_fast
        x, raw, ok, it, hist = newton_fast(lat, x0, tol=tol, max_iter=max_iter)
    else:
        x, raw, ok, it, hist = newton(lat, x0, tol=tol, max_iter=max_iter)
    rec = summarize(lat, x, raw, ok, it, label or f"screened_to_{a_ir:g}",
                    {"a_ir_target": a_ir, "start_center": center, "seconds": time.time() - t0,
                     "newton_history": hist})
    rec["state"] = x
    return lat, rec


def matter_lowest(lat, rec, channels=(0, 1)):
    """Lowest line-momentum eigenvalue E^2 per channel (and flavor class) at the saddle."""
    sig, gau = lat.fields(rec["state"])
    out = {}
    for m, alt, w in lat.terms:
        if m in channels:
            e, _ = lat.spectrum(m, sig, gau, alt)
            out[f"m{m}_{'alt' if alt else 'std'}"] = float(e[0] ** 2)
    return out


def strip(rec, keep_grid=True):
    """Drop bulky fields not needed downstream."""
    r = dict(rec)
    r.pop("state", None)
    if not keep_grid:
        for k in ("rho", "sigma_grid", "a_grid", "gap_density", "current_density"):
            r.pop(k, None)
    return r

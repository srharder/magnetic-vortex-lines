#!/usr/bin/env python3
"""Step 2: UV cores with the alternate falloff in channel m = 0 for a fraction f of the flavors.

Core: holonomy alpha, fraction f alternate in m = 0 (LatticeConfig alt_channels=(0,), alt_fraction=f).  Finite u: free
core Sigma = 0.  u = infinity: core Sigma = lattice root of the O(2N_f) gap equation at holonomy alpha with the same
alternate assignment and regulator (homogeneous_saddle, solve_fraction=False).
Endpoints tried (outer gauge node free, Newton from smooth steps toward a_IR = 0):
  'alt'     : outer Sigma node free, starting IR value = lattice Sigma of the zero-holonomy alternate line at fraction f;
  'trivial' : outer Sigma node fixed at 0 (trivial line);
  'one'     : toward a_IR = 1, outer Sigma node free.
Every failure (non-positive matter mode, no convergence) is recorded.  Along each converged profile: the channel-0
exponent mu_0(rho) = sqrt(a^2 + Sigma) (continuum form) and its lattice form, and the lowest E^2 of the alternate
channel.  Usage: python run_alternate.py <case> [<case> ...]   case = a<alpha>_f<f>_<u1|u10|uinf>  or  half_<A>_f<f>
"""
from __future__ import annotations

import sys
import time
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from ff_common import (make_config, solve_screened, solve_symmetric, screening_numbers, dump, log, matter_lowest,  # noqa: E402
                       NonPositiveMode, LatticeConfig, sigma_star)
from radial_lattice_general import homogeneous_saddle  # noqa: E402

LOGF = "log_alternate.txt"
import os  # noqa: E402
MAXIT = int(os.environ.get("FF_MAXITER", "80"))            # Newton iteration cap (25 used for the last six cores)
THIRD_PLAN = os.environ.get("FF_THIRD_PLAN", "1") == "1"   # start from the alternate-line value as a third attempt


@lru_cache(maxsize=None)
def lattice_roots(alpha, f, channels=(0,), spacing=0.2, sites=24, padding=5.0, n_grid=40):
    """All lattice gap roots at holonomy alpha with fraction f alternate in `channels` (same regulator as the saddles).
    With an alternate channel the gap function is positive at both ends of the admissible interval, so roots come in
    pairs: scan a grid for sign changes and refine each by bisection.  Returns (roots, grid, values, bracket)."""
    from scipy.optimize import brentq
    dp = 2 * np.pi / sites
    nu2 = {m: (2 * np.sin(dp * (m - alpha) / 2) / dp) ** 2 for m in range(-3, 5)}
    lo = -min(nu2.values()) + 1e-7
    hi = min(0.25 - nu2[m] for m in channels) - 1e-7          # every switched channel with mu < 1/2
    cfg = LatticeConfig(core_rho=-2, outer_rho=6, matter_padding=padding, spacing=spacing, field_spacing=spacing,
                        angular_sites=sites, core_holonomy=alpha, core_sigma=0.5 * (lo + hi), alt_channels=channels,
                        alt_fraction=f, calibration_padding=8.0)
    from radial_lattice_general import RadialLattice
    lat = RadialLattice(cfg)
    gap = lambda s_: lat.center_densities(s_, alpha)[0]
    grid = lo + (hi - lo) * (1 - np.cos(np.linspace(0, np.pi, n_grid))) / 2     # denser near both ends
    vals = []
    for s_ in grid:
        try:
            vals.append(gap(s_))
        except Exception:                                         # non-positive matter mode at this Sigma
            vals.append(np.nan)
    vals = np.array(vals)
    roots = []
    for k in range(n_grid - 1):
        if np.isfinite(vals[k]) and np.isfinite(vals[k + 1]) and vals[k] * vals[k + 1] < 0:
            roots.append(float(brentq(gap, grid[k], grid[k + 1], xtol=1e-13)))
    return tuple(roots), tuple(grid), tuple(vals), (lo, hi)


def lattice_root(alpha, f, channels=(0,)):
    """Physical lattice root: the lowest one (dG/dSigma < 0 there, the sign of the sigma response of the standard
    defect).  Returns (root or None, current at the root, bracket, all roots, minimum of the gap function)."""
    roots, grid, vals, br = lattice_roots(alpha, f, tuple(channels))
    vmin = float(np.nanmin(vals))
    if not roots:
        return None, None, br, roots, vmin
    cfg = LatticeConfig(core_rho=-2, outer_rho=6, matter_padding=5.0, spacing=0.2, field_spacing=0.2, angular_sites=24,
                        core_holonomy=alpha, core_sigma=roots[0], alt_channels=tuple(channels), alt_fraction=f,
                        calibration_padding=8.0)
    from radial_lattice_general import RadialLattice
    cur = RadialLattice(cfg).center_densities(roots[0], alpha)[1]
    return roots[0], float(cur), br, roots, vmin


def continuum_root(alpha, f, channels=(0,)):
    from mpmath import mpf, findroot, sqrt
    import homogeneous_saddles as H
    lo = -mpf(alpha) ** 2
    hi = min(mpf(1) / 4 - (mpf(m) - mpf(alpha)) ** 2 for m in channels)
    grid = [lo + (hi - lo) * mpf(k) / 40 for k in range(1, 40)]
    vals = [H.gap_total(alpha, s, f, channels) for s in grid]
    for k in range(len(grid) - 1):
        if vals[k] * vals[k + 1] < 0:
            s = findroot(lambda s: H.gap_total(alpha, s, f, channels), (grid[k], grid[k + 1]), solver="anderson")
            return float(s), float(H.force_total(alpha, s, f, channels))
    return None, None


def mu0_profile(lat, rec):
    sig, gau = lat.fields(rec["state"])
    cont = np.sqrt(np.maximum(gau ** 2 + sig, 0.0))
    latt = np.sqrt(np.maximum((2 * np.sin(lat.dp * (0 - gau) / 2) / lat.dp) ** 2 + sig, 0.0))
    inside = (lat.rho >= lat.config.core_rho) & (lat.rho <= lat.config.outer_rho)
    return {"mu0_max": float(cont[inside].max()), "mu0_min": float(cont[inside].min()),
            "mu0_lattice_max": float(latt[inside].max()), "mu0_lattice_min": float(latt[inside].min()),
            "mu0_at_core": float(cont[np.argmin(abs(lat.rho - lat.config.core_rho))]),
            "mu0_at_outer": float(cont[np.argmin(abs(lat.rho - lat.config.outer_rho))]),
            "admissible_everywhere": bool(np.all(cont[inside] < 0.5))}


def run(name, core=-6.0, outer=14.0):
    t0 = time.time()
    parts = name.split("_")
    if parts[0] == "half":                                   # optional half-flux alternate cores, u = infinity
        alpha, A, f, u = 0.5, tuple(int(c) for c in parts[1]), float(parts[2][1:]), None
    else:
        alpha, f = float(parts[0][1:]), float(parts[1][1:])
        A = (0,)
        u = {"u1": 1.0, "u10": 10.0, "uinf": None}[parts[2]]
    lam = 1.0
    core_roots, core_gmin = None, None
    if u is None:
        core_sigma, core_current, br, core_roots, core_gmin = lattice_root(alpha, f, A)
        cont_core = continuum_root(alpha, f, A)
    else:
        core_sigma, core_current, br, cont_core = 0.0, None, None, (0.0, None)
    ir_sigma, _, br_ir, ir_roots, ir_gmin = lattice_root(0.0, f, (0,))
    cont_ir = continuum_root(0.0, f, (0,))
    meta = dict(case=name, alpha=alpha, f=f, alt_channels=A, lam=lam, u=u, core_rho=core, outer_rho=outer, padding=5.0,
                spacing=0.2, angular_sites=24, core_sigma=core_sigma, core_current_lattice=core_current,
                core_sigma_continuum=cont_core[0], core_force_continuum=cont_core[1],
                ir_alt_sigma_lattice=ir_sigma, ir_alt_sigma_continuum=cont_ir[0], core_lattice_roots=core_roots,
                core_gap_minimum=core_gmin, ir_lattice_roots=ir_roots, ir_gap_minimum=ir_gmin)
    log(f"[{name}] core Sigma = {core_sigma} (continuum {cont_core[0]}), zero-holonomy alternate line Sigma = {ir_sigma} "
        f"(continuum {cont_ir[0]})", LOGF)
    meta["newton_max_iter"] = MAXIT
    res = dict(meta=meta, attempts=[], saddles=[])
    if core_sigma is None:
        log(f"[{name}] no admissible lattice core root in {br}", LOGF)
        dump(res, f"alternate_{name}.json")
        return res
    cfg = make_config(alpha=alpha, core=core, outer=outer, core_sigma=core_sigma, alt_channels=A, alt_fraction=f)
    s_alt = ir_sigma if ir_sigma is not None else (cont_ir[0] if cont_ir[0] is not None else 0.1)
    dp = 2 * np.pi / 24
    nu_core = float(np.sqrt((2 * np.sin(dp * alpha / 2) / dp) ** 2 + core_sigma))     # lattice channel-0 exponent
    res["meta"]["nu0_core_lattice"] = nu_core
    res["meta"]["nu0_ir_alt_lattice"] = float(np.sqrt(s_alt)) if s_alt > 0 else None
    # a positive starting operator needs the channel-0 exponent not to fall below its core value (alternate condition
    # at the core); start the IR Sigma at the larger of the alternate-line value and nu_core^2 + 0.02
    s_start = max(s_alt, nu_core ** 2 + 0.02)
    plans = []
    if alpha < 0.5:
        # staggered start: Sigma rises (center 2) before the holonomy step (center 4), so that the channel-0 exponent
        # a^2 + Sigma never falls below its core value in the starting profile
        plans += [("alt", 0.0, None, s_start, 4.0, 2.0), ("trivial", 0.0, 0.0, 0.0, 4.0, None)]
        if s_start != s_alt and THIRD_PLAN:
            plans += [("alt_from_alt_value", 0.0, None, s_alt, 4.0, 2.0)]
    else:
        plans += [("alt", 0.0, None, s_start, 4.0, 1.0), ("one", 1.0, None, s_start, 4.0, 1.0),
                  ("trivial", 0.0, 0.0, 0.0, 4.0, None), ("trivial1", 1.0, 0.0, 0.0, 4.0, None)]
    for tag, a_ir, s_out, s_ir, center, s_center in plans:
        label = f"{tag}_c{center:g}_sc{s_center}"
        try:
            lat, rec = solve_screened(cfg, lam, u, a_ir=a_ir, sigma_out=s_out, center=center, sigma_ir=s_ir,
                                      sigma_center=s_center, label=label, max_iter=MAXIT, fast=True)
        except NonPositiveMode as e:
            log(f"[{name}] {label}: non-positive matter mode at the start ({e})", LOGF)
            res["attempts"].append({"label": label, "error": f"NonPositiveMode at start: {e}"})
            dump(res, f"alternate_{name}.json")
            continue
        except np.linalg.LinAlgError as e:
            log(f"[{name}] {label}: linear algebra failure ({e})", LOGF)
            res["attempts"].append({"label": label, "error": f"LinAlgError: {e}"})
            continue
        rec["numbers"] = screening_numbers(rec, lam=lam, alpha=alpha, u=u)
        rec["mu0"] = mu0_profile(lat, rec)
        try:
            rec["matter_lowest"] = matter_lowest(lat, rec)
        except NonPositiveMode as e:
            rec["matter_lowest"] = {"error": str(e)}
        rec["endpoint_tag"] = tag
        n = rec["numbers"]
        log(f"[{name}] {label}: conv={rec['converged']} it={rec['iterations']} |F|={rec['force_norm']:.1e} "
            f"a_out={n['a_out']:.3e} Sigma_out={n['Sigma_out']:.4f} lam_r(a=alpha/2)={n['lam_rs']} E={rec['action']:.8f} "
            f"n_neg={rec['n_negative']} redH={np.round(rec['reduced_hessian'][:3], 4)} mu0 in "
            f"[{rec['mu0']['mu0_min']:.3f}, {rec['mu0']['mu0_max']:.3f}] E2_low={rec['matter_lowest']} ({time.time()-t0:.0f}s)", LOGF)
        res["attempts"].append({"label": label, "converged": rec["converged"], "force_norm": rec["force_norm"]})
        res["saddles"].append(rec)
        dump(res, f"alternate_{name}.json")
    return res


if __name__ == "__main__":
    for key in sys.argv[1:]:
        run(key)
    log("done " + " ".join(sys.argv[1:]), LOGF)

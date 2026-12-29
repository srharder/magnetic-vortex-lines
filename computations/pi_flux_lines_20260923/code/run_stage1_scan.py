#!/usr/bin/env python3
"""Stage 1 scan: conformal saddles of the holonomy line for the three alternate assignments.

For each assignment A (switched channels) and holonomy alpha, the gap equation fixes f in terms of sigma and the
force equation then determines sigma; solutions are the points (alpha, f*(alpha), sigma*(alpha)).  The two
C-symmetric lines alpha = 1/2 (A = {0,1}) and alpha = 0 (A = {0}) are one-parameter families f(sigma).
Also tabulates the standard line sigma_std*(alpha), the force on it, and the on-shell holonomy curvature.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from mpmath import mp, mpf, tan, pi, sqrt, diff  # noqa: E402
import homogeneous_saddles as H  # noqa: E402

mp.dps = 15
OUT = H.OUT
t0 = time.time()
res = {"conventions": "f = p/N_f; A = switched channels; h_minus = 1/2 - mu of switched channel"}


def onshell_curvature(alpha, sigma, f, A):
    """d^2 V_on / d alpha^2 along the gap-constrained path: F_alpha - F_sigma^2 / G_sigma (all with alternate shifts).
    F_sigma = G_alpha by symmetry of second derivatives; negative value = homogeneous holonomy direction is a maximum."""
    alpha, sigma = mpf(alpha), mpf(sigma)
    Fa = diff(lambda a: H.force_total(a, sigma, f, A), alpha)
    Fs = diff(lambda s: H.force_total(alpha, s, f, A), sigma)
    Gs = diff(lambda s: H.gap_total(alpha, s, f, A), sigma)
    return {"F_alpha": float(Fa), "F_sigma": float(Fs), "G_sigma": float(Gs), "curvature": float(Fa - Fs * Fs / Gs)}


# ---- standard line
std = []
for i in range(1, 51):
    al = mpf(i) / 100
    s = H.sigma_std_root(al)
    F = H.force_std(al, s)
    std.append({"alpha": float(al), "sigma_std": float(s), "F": float(F),
                "mu0": float(sqrt(al * al + s)), "h_plus_0": float(mpf(1) / 2 + sqrt(al * al + s))})
res["standard_line"] = std
print(f"standard line done ({time.time()-t0:.0f}s)")

# ---- generic-alpha saddles for A = {1} and A = {0,1}; A = {0} scanned to confirm absence
alphas = [mpf("0.376"), mpf("0.38"), mpf("0.385"), mpf("0.39"), mpf("0.40"), mpf("0.41"), mpf("0.42"), mpf("0.43"),
          mpf("0.44"), mpf("0.45"), mpf("0.46"), mpf("0.47"), mpf("0.48"), mpf("0.49"), mpf("0.495"), mpf("0.499")]
for name, A in (("A1", [1]), ("A01", [0, 1])):
    rows = []
    for al in alphas:
        sols = H.saddle_at_alpha(al, A, n_grid=40)
        for s in sols:
            s["curvature"] = onshell_curvature(al, s["sigma"], s["f"], A)
            rows.append(s)
        print(f"  {name} alpha={float(al):.3f}: {len(sols)} solution(s) " + "; ".join(f"f={s['f']:.5f} sigma={s['sigma']:+.5f} h-={min(s['h_minus_switched'].values()):.4f} adm={s['admissible']}" for s in sols), flush=True)
    res[name] = rows
    print(f"{name} done ({time.time()-t0:.0f}s)")

rows = []
for al in (mpf("0.1"), mpf("0.25"), mpf("0.4"), mpf("0.45"), mpf("0.49")):
    sols = H.saddle_at_alpha(al, [0], n_grid=40)
    rows.append({"alpha": float(al), "n_solutions": len(sols), "solutions": sols})
    print(f"  A0 alpha={float(al):.3f}: {len(sols)} solution(s)")
res["A0"] = rows

# ---- C-symmetric families
s_half = H.sigma_std_root(mpf(1) / 2)
fam_half = H.symmetric_family(mpf(1) / 2, [0, 1], [s_half + (0 - s_half) * mpf(i) / 60 for i in range(1, 60)])
for r in fam_half:
    r["curvature"] = onshell_curvature(mpf(1) / 2, r["sigma"], r["f"], [0, 1])
res["family_half_flux_A01"] = fam_half
print(f"half-flux family done ({time.time()-t0:.0f}s)")

fam_zero = H.symmetric_family(mpf(0), [0], [mpf(1) / 4 * mpf(i) / 60 for i in range(1, 60)])
for r in fam_zero:
    r["curvature"] = onshell_curvature(mpf(0), r["sigma"], r["f"], [0])
best = max(fam_zero, key=lambda r: r["f"])
res["family_zero_flux_A0"] = fam_zero
res["family_zero_flux_A0_max"] = best
print(f"zero-flux family: f_c ~ {best['f']:.6f} at sigma ~ {best['sigma']:.5f} (mu={best['mu']:.4f}, h- = {best['h_minus']:.4f})  ({time.time()-t0:.0f}s)")

# one-sided assignment at half flux is not stationary: record the residual force
s = mpf(s_half)
res["half_flux_one_sided_force"] = [{"f": ff, "force": float(H.force_total(mpf(1) / 2, s, ff, [0]))} for ff in (0.01, 0.1, 0.5)]

res["seconds"] = time.time() - t0
json.dump(res, open(OUT / "stage1_saddles.json", "w"), indent=2)
print(f"wrote {OUT/'stage1_saddles.json'} ({res['seconds']:.0f}s)")

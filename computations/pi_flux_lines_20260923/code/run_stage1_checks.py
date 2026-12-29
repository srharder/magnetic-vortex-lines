#!/usr/bin/env python3
"""Stage 1 cross-checks of the homogeneous-saddle functions against stored numbers and independent evaluations."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from mpmath import mp, mpf, tan, pi, sqrt, findroot  # noqa: E402
import homogeneous_saddles as H  # noqa: E402

OUT = H.OUT
rep = {}
t0 = time.time()

# 1. standard root at half flux vs stored sigma* = -0.1683737685857 (Sep 20) / -0.1683737686 (independent value)
s_half = H.sigma_std_root(mpf(1) / 2)
rep["sigma_star_half_flux"] = float(s_half)
rep["sigma_star_stored"] = -0.1683737685857
print(f"sigma*(1/2) = {s_half}   stored -0.1683737685857   diff {float(s_half) + 0.1683737685857:.2e}")
print(f"mu* = {sqrt(mpf(1)/4 + s_half)}  (stored 0.2857030476111)   h+ = {mpf(1)/2 + sqrt(mpf(1)/4 + s_half)}")

# 2. closed form vs the digamma series (normalized as 2 G) at several sigma
print("\nclosed form 2G(1/2,sigma) vs digamma series:")
for s in ("-0.20", "-0.1683737685857", "-0.10", "-0.02"):
    a = H.gap_adar_series(mpf(s))
    b = 2 * H.gap_std(mpf(1) / 2, mpf(s))
    print(f"  sigma={s:>18s}: series {a}  closed {b}  diff {float(a-b):.1e}")
    rep.setdefault("adar_series_vs_closed", []).append({"sigma": float(mpf(s)), "series": float(a), "closed": float(b)})

# 3. vacuum and symmetry properties
print("\nG(0,0) =", H.gap_std(0, 0), "  F(1/2, -0.1) =", H.force_std(mpf(1) / 2, mpf("-0.1")), "  F(0,0.1) =", H.force_std(0, mpf("0.1")))
rep["G00"] = float(H.gap_std(0, 0))

# 4. closed forms vs direct proper-time integration at generic alpha (independent of the Poisson resummation)
print("\nclosed vs direct (proper time) at generic alpha:")
for (al, s) in (("0.3", "-0.05"), ("0.45", "-0.15"), ("0.2", "0.02"), ("0.5", "-0.1683737685857")):
    g1, g2 = H.gap_std(mpf(al), mpf(s)), H.gap_direct(mpf(al), mpf(s))
    f1, f2 = H.force_std(mpf(al), mpf(s)), H.force_direct(mpf(al), mpf(s))
    print(f"  alpha={al} sigma={s}: G closed {float(g1):.10f} direct {float(g2):.10f} | F closed {float(f1):.10f} direct {float(f2):.10f}")
    rep.setdefault("closed_vs_direct", []).append({"alpha": float(mpf(al)), "sigma": float(mpf(s)), "G_closed": float(g1), "G_direct": float(g2), "F_closed": float(f1), "F_direct": float(f2)})

# 5. sign of the force on the standard line and its slope at half flux
print("\nforce on the standard core at its own gap root:")
for al in ("0.05", "0.1", "0.2", "0.3", "0.4", "0.45", "0.49"):
    s = H.sigma_std_root(mpf(al))
    F = H.force_std(mpf(al), s)
    print(f"  alpha={al}: sigma_std* = {float(s):+.10f}  F = {float(F):+.8f}")
    rep.setdefault("standard_line", []).append({"alpha": float(mpf(al)), "sigma_std": float(s), "F": float(F)})
slope = H.dforce_dalpha_std(mpf(1) / 2, s_half)
print(f"  dF/dalpha at (1/2, sigma*) = {float(slope):+.10f}  (V has a maximum in alpha at half flux if negative)")
rep["dF_dalpha_half_flux"] = float(slope)

# 6. bound for the flavor-uniform alternate core at half flux: 2 G_std + k tan(pi mu) >= (4 log 2 - 1)/pi
print("\nflavor-uniform alternate core at half flux (bound (4 log2 - 1)/pi = 0.5642325144 for k=1):")
mn = None
for i in range(1, 60):
    s = -mpf(1) / 4 + mpf(1) / 4 * mpf(i) / 60
    mu = sqrt(mpf(1) / 4 + s)
    g1 = 2 * H.gap_std(mpf(1) / 2, s) + tan(pi * mu)
    mn = g1 if mn is None or g1 < mn else mn
print(f"  min over sigma of G_1 (normalized as 2 G) = {float(mn):.10f}")
rep["adar_G1_min"] = float(mn)

# 7. Sep 20 both-channel family at half flux: f_c = 0.02956635, mu_c = 0.38496136, sigma_c = -0.10180475
fam = H.symmetric_family(mpf(1) / 2, [0, 1], [s_half + (0 - s_half) * mpf(i) / 400 for i in range(1, 400)])
best = max(fam, key=lambda r: r["f"])
print(f"\nhalf-flux both-channel family: f_c ~ {best['f']:.8f} at mu ~ {best['mu']:.6f}, sigma ~ {best['sigma']:.6f}  (stored 0.02956635, 0.38496136, -0.10180475)")
# refine the maximum
fm = lambda s: -2 * H.gap_std(mpf(1) / 2, s) / (2 * tan(pi * sqrt(mpf(1) / 4 + s)))
dfm = lambda s: (fm(s + mpf("1e-6")) - fm(s - mpf("1e-6"))) / mpf("2e-6")
s_c = findroot(dfm, mpf(best["sigma"]), tol=mpf(10) ** -14)
rep["half_flux_family"] = {"f_c": float(fm(s_c)), "sigma_c": float(s_c), "mu_c": float(sqrt(mpf(1) / 4 + s_c))}
print(f"  refined: f_c = {rep['half_flux_family']['f_c']:.8f}, sigma_c = {float(s_c):.8f}, mu_c = {rep['half_flux_family']['mu_c']:.8f}")

rep["seconds"] = time.time() - t0
json.dump(rep, open(OUT / "stage1_checks.json", "w"), indent=2)
print(f"\nwrote {OUT/'stage1_checks.json'}  ({rep['seconds']:.0f} s)")

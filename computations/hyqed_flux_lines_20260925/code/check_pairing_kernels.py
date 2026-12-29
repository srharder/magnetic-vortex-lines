#!/usr/bin/env python3
"""Re-run the Sep 20 pairing kernel of the Sigma = 0 balanced splits at nu = 0 for the Takagi-real (q = +1) and the
original-pair (q = -1) assignments, and check the identity 2 pi int sinh(s) b0^2 P_nu = sech(pi nu)/4 numerically."""
import sys, json, numpy as np, mpmath as mp
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]   # <repo>/computations/<folder>/code/<file>.py
sys.path.insert(0, str(REPO / "src"))
from adar_piflux.hyqed_flavor_split_unpaired import scan
out = {}
for q in (1.0, -1.0, 0.11806):
    r = scan(nu=(0.0, 0.5, 1.0), q=q, max_angular=2, radial_order=200, spinor_order=384)
    k = r["pairing_kernels"]
    print(f"q = {q:+.5f}: K_Sigma(nu=0, L=0) = {k[0][0]:+.7f}   K(nu=0.5) = {k[0][1]:+.7f}   K(nu=1) = {k[0][2]:+.7f}   L=1: {k[1][0]:+.7f}", flush=True)
    out[str(q)] = k.tolist()
mp.mp.dps = 20
for nu in (0.0, 0.5, 1.0, 2.0):
    f = lambda s: mp.sinh(s) * (1 / (4 * mp.pi * mp.cosh(s / 2))) ** 2 * mp.re(mp.legenp(-mp.mpf(1) / 2 + 1j * nu, 0, mp.cosh(s)))
    val = 2 * mp.pi * mp.quad(f, [0, 2, 10, 60])
    print(f"nu = {nu}: 2 pi int sinh b0^2 P = {float(val):.10f}   sech(pi nu)/4 = {float(1/(4*mp.cosh(mp.pi*nu))):.10f}")
json.dump(out, open(REPO / "computations" / "hyqed_flux_lines_20260925" / "data" / "pairing_kernels_sigma0.json", "w"), indent=1)

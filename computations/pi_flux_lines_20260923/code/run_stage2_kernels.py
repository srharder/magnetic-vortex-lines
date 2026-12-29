#!/usr/bin/env python3
"""Stage 2 production: reduced holonomy kernel K_red(p) for every class of homogeneous saddle.

For each saddle (alpha, sigma, f, A) the 2x2 kernel (K_ss, K_sb, K_bb) is evaluated on a grid of principal-series
momenta p; the physical gauge kernel is K_red = K_bb - K_sb^2/K_ss.  Zeros of K_red at real p0 bound a negative band
and give the complex dimension 1/2 +- i p0; the null vector (s, b) ~ (-K_sb, K_ss) at the zero identifies the operator.
Alternate channels with h^- < 1/4 are entered through the analytically continued transform (flagged).

Usage: python run_stage2_kernels.py [label ...]   (default: all)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from mpmath import mp, mpf, findroot  # noqa: E402
import collective_kernel as CK  # noqa: E402
import homogeneous_saddles as H  # noqa: E402

OUT = H.OUT
mp.dps = 15
P_GRID = [0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5]


def eval_point(args):
    alpha, sigma, f, A, p, m_max = args
    K = CK.Kernel(alpha, sigma, f, A, m_max=m_max)
    Kss, Ksb, Kbb, flag = K.K(mpf(p))
    kred = Kbb - Ksb * Ksb / Kss
    return {"p": p, "Kss": float(Kss), "Ksb": float(Ksb), "Kbb": float(Kbb), "Kred": float(kred), "continued": flag}


def find_roots(alpha, sigma, f, A, rows, m_max):
    K = CK.Kernel(alpha, sigma, f, A, m_max=m_max)
    roots = []
    for r1, r2 in zip(rows, rows[1:]):
        if r1["Kred"] * r2["Kred"] < 0:
            try:
                p0 = findroot(lambda p: K.K_red(p)[0], (mpf(r1["p"]), mpf(r2["p"])), solver="anderson", tol=1e-9)
                Kss, Ksb, Kbb, flag = K.K(p0)
                # null vector of the 2x2 kernel at the zero of det K = K_ss K_red: (s, b) proportional to (-K_sb, K_ss)
                norm = (Ksb ** 2 + Kss ** 2) ** 0.5
                roots.append({"p0": float(p0), "s_over_b": float(-Ksb / Kss), "null_vector": [float(-Ksb / norm), float(Kss / norm)],
                              "Kss": float(Kss), "Ksb": float(Ksb), "Kbb": float(Kbb), "continued": flag})
            except Exception as e:  # noqa: BLE001
                roots.append({"bracket": [r1["p"], r2["p"]], "error": str(e)})
    return roots


def run_saddle(label, alpha, sigma, f, A, m_max=40):
    t0 = time.time()
    K = CK.Kernel(alpha, sigma, f, A, m_max=m_max)
    rows = []
    for p in P_GRID:
        Kss, Ksb, Kbb, flag = K.K(mpf(p))
        kred = Kbb - Ksb * Ksb / Kss
        rows.append({"p": p, "Kss": float(Kss), "Ksb": float(Ksb), "Kbb": float(Kbb), "Kred": float(kred), "continued": flag})
    roots = []
    for r1, r2 in zip(rows, rows[1:]):
        if r1["Kred"] * r2["Kred"] < 0:
            try:
                p0 = findroot(lambda p: K.K_red(p)[0], (mpf(r1["p"]), mpf(r2["p"])), solver="anderson", tol=1e-9)
                Kss, Ksb, Kbb, flag = K.K(p0)
                norm = (Ksb ** 2 + Kss ** 2) ** 0.5
                roots.append({"p0": float(p0), "s_over_b": float(-Ksb / Kss), "null_vector": [float(-Ksb / norm), float(Kss / norm)],
                              "Kss": float(Kss), "Ksb": float(Ksb), "Kbb": float(Kbb), "continued": flag})
            except Exception as e:  # noqa: BLE001
                roots.append({"bracket": [r1["p"], r2["p"]], "error": str(e)})
    rec = {"label": label, "alpha": float(alpha), "sigma": float(sigma), "f": float(f), "A": list(A), "m_max": m_max,
           "F_alpha_const": float(K.F_alpha0), "G_alpha_const": float(K.G_alpha0), "G_sigma_const": float(K.G_sigma0),
           "rows": rows, "roots": roots, "seconds": time.time() - t0}
    print(f"[{label}] alpha={float(alpha):.4f} f={float(f):.5f} A={list(A)}: " +
          " ".join(f"{r['p']}:{r['Kred']:+.4f}" for r in rows) + f" | roots {[round(r.get('p0', -1), 4) for r in roots]} ({rec['seconds']:.0f}s)", flush=True)
    return rec


def job_list():
    S = json.load(open(OUT / "stage1_saddles.json"))
    jobs = []
    s_half = float(H.sigma_std_root(mpf(1) / 2))
    jobs.append(("std_half", 0.5, s_half, 0.0, ()))
    fam0 = S["family_zero_flux_A0"]
    for target in (0.05, 0.15, 0.25, 0.35, 0.45):
        r = min(fam0, key=lambda r: abs(r["f"] - target))
        jobs.append((f"zero_f{r['f']:.3f}", 0.0, r["sigma"], r["f"], (0,)))
    for r in S["A1"]:
        if round(r["alpha"], 3) in (0.41, 0.43, 0.45, 0.46, 0.47, 0.49, 0.499):
            jobs.append((f"A1_a{r['alpha']:.3f}", r["alpha"], r["sigma"], r["f"], (1,)))
    famh = S["family_half_flux_A01"]
    for target_sigma in (-0.16, -0.15, -0.1384, -0.12, -0.1018, -0.08, -0.04):
        r = min(famh, key=lambda r: abs(r["sigma"] - target_sigma))
        jobs.append((f"half_A01_s{r['sigma']:+.4f}", 0.5, r["sigma"], r["f"], (0, 1)))
    for r in S["A01"]:
        if round(r["alpha"], 3) in (0.41, 0.43, 0.45, 0.47, 0.49):
            jobs.append((f"A01_a{r['alpha']:.3f}", r["alpha"], r["sigma"], r["f"], (0, 1)))
    return jobs


def main(argv):
    jobs = job_list()
    if argv and argv[0] == "--list":
        for j in jobs:
            print(j[0])
        return
    if argv:
        jobs = [j for j in jobs if j[0] in argv]
    for label, alpha, sigma, f, A in jobs:
        out = OUT / f"stage2_kernels_{label}.json"
        if out.exists():
            continue
        rec = run_saddle(label, alpha, sigma, f, A)
        json.dump(rec, open(out, "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

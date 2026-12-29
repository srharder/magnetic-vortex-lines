#!/usr/bin/env python3
"""Scans of the holonomy kernel K_bb (and K_ss where defined) on the principal series p and at real Delta = 1/2 + y,
with root finding.  Cases:
  tri_half   alpha = 1/2, Sigma = 0       (tricritical point, standard pi-flux line; K_bb is the full fluctuation kernel)
  vac        alpha = 0,   Sigma = 0       (trivial line; check: K_bb(Delta = 2) = 0, the line restriction of *f)
  crit_half  alpha = 1/2, Sigma = Sigma*  (critical point, standard pi-flux line; check p0 = 0.828016)
  tri_half_m40  as tri_half with m_max = 40 near the root (truncation check)
Usage: python run_kernel_scan.py CASE
Output: data/gauge_stages/kernel_scan_CASE.json
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from mpmath import mp, mpf, findroot, pi  # noqa: E402
import gauge_kernels as GK  # noqa: E402
import homogeneous_saddles as H  # noqa: E402

OUT = Path(__file__).resolve().parents[4] / "computations" / "ahm_defect_rg_20261023" / "data" / "gauge_stages"
P_GRID = [0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0]
Y_GRID = [0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.45]


def scan(label, alpha, sigma, m_max, pgrid, ygrid, want_ss=True):
    t0 = time.time()
    K = GK.LineKernel(alpha, sigma, m_max=m_max)
    rec = {"label": label, "alpha": float(alpha), "sigma": float(sigma), "m_max": m_max,
           "F_alpha_const": float(K.F_alpha0), "G_sigma_const": None if K.G_sigma0 is None else float(K.G_sigma0),
           "principal": [], "real": [], "roots_p": [], "roots_y": []}
    for kind, grid, key in (("p", pgrid, "principal"), ("y", ygrid, "real")):
        for v in grid:
            Kss, Ksb, Kbb = K.K((kind, mpf(v)), need_ss=want_ss)
            row = {kind: v, "Kbb": float(Kbb), "Kss": None if Kss is None else float(Kss), "Ksb": float(Ksb)}
            if kind == "y":
                row["Delta"] = 0.5 + v
            rec[key].append(row)
            print(f"[{label}] {kind}={v}: Kbb={float(Kbb):+.10f}" + ("" if Kss is None else f" Kss={float(Kss):+.8f}"), flush=True)
        rows = rec[key]
        for r1, r2 in zip(rows, rows[1:]):
            if r1["Kbb"] * r2["Kbb"] < 0:
                fn = lambda v: K.K((kind, v), need_ss=False)[2]
                try:
                    root = findroot(fn, (mpf(r1[kind]), mpf(r2[kind])), solver="anderson", tol=mpf(10) ** -12)
                    rec["roots_" + kind].append({"value": float(root), "bracket": [r1[kind], r2[kind]]})
                    print(f"[{label}] root in {kind}: {float(root):.10f}", flush=True)
                except Exception as e:  # noqa: BLE001
                    rec["roots_" + kind].append({"bracket": [r1[kind], r2[kind]], "error": str(e)})
    rec["seconds"] = time.time() - t0
    json.dump(rec, open(OUT / f"kernel_scan_{label}.json", "w"), indent=1)
    print(f"[{label}] done ({rec['seconds']:.0f}s)", flush=True)
    return rec


if __name__ == "__main__":
    case = sys.argv[1]
    if case == "tri_half":
        scan("tri_half", mpf(1) / 2, 0, 30, P_GRID, Y_GRID)
    elif case == "vac":
        scan("vac", 0, 0, 30, [0.1, 0.5, 1.0, 2.0], [0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.4, 1.45, 1.5, 1.55, 1.6, 1.8, 2.0, 2.2],
             want_ss=False)
    elif case == "crit_half":
        s_half = H.sigma_std_root(mpf(1) / 2)
        scan("crit_half", mpf(1) / 2, s_half, 30, [0.02, 0.3, 0.6, 0.8, 0.85, 1.0, 1.5], [0.02, 0.2, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0])
    elif case == "tri_half_above":   # above the two-particle threshold Delta = 2 (y = 3/2): lowest real C-odd operator
        scan("tri_half_above", mpf(1) / 2, 0, 30, [], [1.52, 1.55, 1.6, 1.7, 1.8, 2.0, 2.2, 2.4, 2.6], want_ss=False)
    elif case == "crit_half_above":  # above 2 h^+ = 1.5714 (y = 1.0714)
        s_half = H.sigma_std_root(mpf(1) / 2)
        scan("crit_half_above", mpf(1) / 2, s_half, 30, [], [1.09, 1.12, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0], want_ss=False)
    elif case == "tri_half_m40":
        scan("tri_half_m40", mpf(1) / 2, 0, 40, [0.02, 0.3, 0.5, 0.6, 0.7], [0.3], want_ss=True)
    else:
        raise SystemExit("unknown case")

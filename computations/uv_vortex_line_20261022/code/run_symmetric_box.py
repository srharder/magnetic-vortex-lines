#!/usr/bin/env python3
"""Negative modes of the C-symmetric half-flux profile (a = 1/2, Sigma relaxed) at lambda = 1 versus the IR box size."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_saddles import solve_case, OUT, convert
rows = []
for outer in (6.0, 10.0, 14.0, 18.0, 22.0, 26.0):
    res = solve_case(name=f"sym_outer{outer:g}", alpha=0.5, lam=1.0, core=-4.0, outer=outer, branches=())
    s = res["symmetric"]
    rows.append({"outer_rho": outer, "reduced_hessian": s["reduced_hessian"], "n_negative": s["n_negative"],
                 "converged": s["converged"]})
    json.dump(rows, open(OUT / "symmetric_box_scan.json", "w"), default=convert)
print("done")

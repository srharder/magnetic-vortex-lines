#!/usr/bin/env python3
"""Radial-grid convergence of the ell = 0 sigma kernels (trivial line and half flux) on a subset of nu.

Grids: g48 (baseline, 12 segments x 48 Gauss nodes = the grid of the QED3 kernels), g64 (64 nodes per segment) and g48s (every
segment split in two, 24 x 48 nodes).  KMAX = 48 on all grids, even-power tail.  Output: grid_convergence.json.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from gnk import core as C, closed_forms as CF  # noqa: E402
from run_ell0 import tail_sum  # noqa: E402

NUS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0]
KMAX = 48


def split(segs):
    out = [segs[0]]
    for lo, hi in zip(segs[:-1], segs[1:]):
        out += [0.5 * (lo + hi), hi]
    return out


def run(grid):
    t0 = time.time()
    Pm1 = grid.Pm1(NUS)
    store = C.ChannelStore(grid)
    ks_half = [float(n) for n in range(1, KMAX + 1)]; ks_zero = [n + 0.5 for n in range(KMAX)]
    for k in ks_half + ks_zero:
        store.get(k)
    store.save()
    kernW = (grid.W * grid.sh)[:, None] * np.array([Pm1[n] for n in NUS]).T
    R = lambda ks: 2 * np.pi * np.array([-2 * (store.get(k)[0] ** 2 + store.get(k)[1] ** 2) for k in ks]) @ kernW
    Re_grid = np.array([grid.Tsub(C.Pi_sigma_exc_pi2(grid), Pm1[n]) for n in NUS])
    K0 = 2 * tail_sum(ks_zero, R(ks_zero), KMAX - 0.5)[0]
    Sig = 1 / np.pi + 2 * tail_sum(ks_half, R(ks_half), KMAX)[0] + CF.R_exc_pi2(NUS)
    Sig_gridexc = 1 / np.pi + 2 * tail_sum(ks_half, R(ks_half), KMAX)[0] + Re_grid
    return dict(K0=K0, Sigma=Sig, Sigma_grid_exceptional=Sig_gridexc, npts=len(grid.U), seconds=time.time() - t0)


def main():
    grids = {"g48": C.Grid(48, C.SEGMENTS, "g48"), "g64": C.Grid(64, C.SEGMENTS, "g64"),
             "g48s": C.Grid(48, split(C.SEGMENTS), "g48s")}
    res = {k: run(g) for k, g in grids.items()}
    K0c = CF.trivial_sigma_kernel(NUS)
    out = {"nu": NUS, "KMAX": KMAX, "K0_closed": K0c.tolist()}
    for k, r in res.items():
        out[k] = {"npts": r["npts"], "seconds": r["seconds"], "Sigma": r["Sigma"].tolist(), "K0": r["K0"].tolist(),
                  "K0_minus_closed": (r["K0"] - K0c).tolist(),
                  "Sigma_with_grid_exceptional_minus_closed_exceptional": (r["Sigma_grid_exceptional"] - r["Sigma"]).tolist()}
    for k in ("g64", "g48s"):
        out[f"max_abs_Sigma_{k}_minus_g48_nu_le_2"] = float(np.max(np.abs(res[k]["Sigma"] - res["g48"]["Sigma"])[np.array(NUS) <= 2]))
        out[f"max_abs_Sigma_{k}_minus_g48_all"] = float(np.max(np.abs(res[k]["Sigma"] - res["g48"]["Sigma"])))
    json.dump(out, open(C.OUT / "grid_convergence.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k.startswith("max")}, indent=1))
    for k, r in res.items():
        print(k, r["npts"], f"{r['seconds']:.0f}s", "max|K0-closed| =", float(np.max(np.abs(r["K0"] - K0c))))


if __name__ == "__main__":
    main()

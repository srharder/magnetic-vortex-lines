#!/usr/bin/env python3
"""Stage 2b: constrained reduced kernel K_bb + 4x K_sb + 4x^2 K_ss for the single-switched-channel saddles (m = 1 curve),
and its zero; also the standard half-flux line as a check (x irrelevant, f = 0)."""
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
P_GRID = [0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.25, 2.5, 3.0]


def run(label, alpha, sigma, f, A):
    t0 = time.time()
    K = CK.Kernel(alpha, sigma, f, A, m_max=40)
    rows = []
    for p in P_GRID:
        if A:
            kl, (Kss, Ksb, Kbb) = K.K_constrained(mpf(p))
        else:
            Kss, Ksb, Kbb, _ = K.K(mpf(p)); kl = Kbb - Ksb * Ksb / Kss
        rows.append({"p": p, "K_constrained": float(kl), "Kss_t": float(Kss), "Ksb_t": float(Ksb), "Kbb_t": float(Kbb)})
    roots = []
    for r1, r2 in zip(rows, rows[1:]):
        if r1["K_constrained"] * r2["K_constrained"] < 0:
            fn = (lambda p: K.K_constrained(p)[0]) if A else (lambda p: K.K_red(p)[0])
            try:
                p0 = findroot(fn, (mpf(r1["p"]), mpf(r2["p"])), solver="anderson", tol=1e-8)
                roots.append(float(p0))
            except Exception as e:  # noqa: BLE001
                roots.append(None)
    rec = {"label": label, "alpha": alpha, "sigma": sigma, "f": f, "A": list(A), "rows": rows, "roots": roots, "seconds": time.time() - t0}
    print(f"[{label}] " + " ".join(f"{r['p']}:{r['K_constrained']:+.3f}" for r in rows) + f" | roots {roots} ({rec['seconds']:.0f}s)", flush=True)
    json.dump(rec, open(OUT / f"stage2b_constrained_{label}.json", "w"), indent=1)


if __name__ == "__main__":
    S = json.load(open(OUT / "stage1_saddles.json"))
    jobs = {"std_half": (0.5, float(H.sigma_std_root(mpf(1) / 2)), 0.0, ())}
    for r in S["A1"]:
        if round(r["alpha"], 3) in (0.41, 0.43, 0.45, 0.46, 0.47, 0.49, 0.499):
            jobs[f"A1_a{r['alpha']:.3f}"] = (r["alpha"], r["sigma"], r["f"], (1,))
    for r in S["A01"]:
        if round(r["alpha"], 3) in (0.41, 0.43):  # only channel 1 divergent there (h^-_0 > 1/4)
            jobs[f"A01_a{r['alpha']:.3f}"] = (r["alpha"], r["sigma"], r["f"], (0, 1))
    which = sys.argv[1:] or list(jobs)
    for lab in which:
        if not (OUT / f"stage2b_constrained_{lab}.json").exists():
            run(lab, *jobs[lab])
    print("done", flush=True)

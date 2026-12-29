#!/usr/bin/env python3
"""Piece 3a: validate the erfc-regulated reference scheme on the smooth unit-flux monopole, A = (1 - tanh rho)/2,
both poles regular: Delta = E_1 - E_0 must extrapolate to Pufu's f(1) = 0.2650955491 per flavor (one zero mode in j=1/2)."""
import numpy as np, sys, time, json
from scipy.special import erfc
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]        # <repo>/computations/<folder>/code/<file>.py
OUT = REPO / "computations" / "qed_boundary_conditions_20260924" / "data"
sys.path.insert(0, str(REPO / "computations" / "qed_boundary_conditions_20260924" / "code"))
from endpoint_sphere import Sphere, profile_arrays

def channel_sums(sph, A_u, A_v, kl_of_j, kr_of_j, JMAX, lambdas):
    tot = np.zeros(len(lambdas))
    for j in np.arange(-JMAX + 0.5, JMAX + 0.5):
        left, right = sph.walls(kl_of_j(j), kr_of_j(j))
        E = sph.spectrum(j, A_u, A_v, left, right); a = np.abs(E)
        tot += np.array([-0.5 * (a * erfc(a / L)).sum() for L in lambdas])
    return tot

if __name__ == "__main__":
    lambdas = [4.0, 6.0, 8.0, 12.0, 16.0, 24.0]
    res = {}
    for (L, h) in [(12, 0.02), (12, 0.01), (14, 0.01)]:
        t0 = time.time(); sph = Sphere(L=L, h=h)
        JMAX = int(3 * max(lambdas)) + 6
        Au, Av = profile_arrays(sph, lambda r: (1 - np.tanh(r)) / 2)      # flux 1 through the sphere
        E1 = channel_sums(sph, Au, Av, lambda j: j - 1.0, lambda j: j, JMAX, lambdas)
        A0u, A0v = profile_arrays(sph, lambda r: 0 * r)
        E0 = channel_sums(sph, A0u, A0v, lambda j: j, lambda j: j, JMAX, lambdas)
        D = E1 - E0
        # extrapolation in Lambda: fit a + b/Lambda + c/Lambda^2 on the last four points
        X = np.array(lambdas[-4:]); M = np.vstack([np.ones(4), 1 / X, 1 / X**2]).T
        coef = np.linalg.lstsq(M, D[-4:], rcond=None)[0]
        print(f"L={L} h={h} JMAX={JMAX}: Delta(Lambda) = {np.round(D, 6)}  -> extrapolated {coef[0]:.6f}  (Pufu 0.265096)  [{time.time()-t0:.0f} s]")
        res[f"L{L}_h{h}"] = {"lambdas": lambdas, "Delta": D.tolist(), "extrapolated": float(coef[0])}
    json.dump(res, open(OUT / "endpoint_validate_monopole.json", "w"), indent=1)

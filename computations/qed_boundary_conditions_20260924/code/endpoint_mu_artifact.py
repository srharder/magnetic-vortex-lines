#!/usr/bin/env python3
"""Measure the spurious dependence of the erfc-regulated sea energy on the electric potential.
A constant potential is a gauge transformation on the cylinder and cannot change the energy of a neutral state; the
cutoff on the eigenvalues of H - mu Omega does change it, by kappa(Lambda) * int sqrt(g) mu^2 at leading order.
We measure delta E(mu) - delta E(0) for the empty sphere and the through-going line, with mu constant and with
mu = c (1 - x)/2, and fit kappa(Lambda)."""
import numpy as np, json, sys, time
from scipy.special import erfc
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]        # <repo>/computations/<folder>/code/<file>.py
OUT = REPO / "computations" / "qed_boundary_conditions_20260924" / "data"
sys.path.insert(0, str(REPO / "computations" / "qed_boundary_conditions_20260924" / "code"))
from endpoint_sphere import Sphere

def sea(E, lam):
    a = np.abs(E); return -0.5 * (a * erfc(a / lam)).sum()

def energies(sph, config, mu_u, mu_v, JMAX, lambdas, theta=np.pi / 2, alpha=0.5):
    tot = np.zeros(len(lambdas))
    for j in np.arange(-JMAX + 0.5, JMAX + 0.5):
        if config == "vacuum":
            Au = 0 * sph.rho_u; Av = 0 * sph.rho_v; left, right = sph.walls(j, j)
            E = sph.spectrum(j, Au, Av, left, right, mu_u=mu_u, mu_v=mu_v)
        else:
            Au = alpha + 0 * sph.rho_u; Av = alpha + 0 * sph.rho_v; k = j - alpha
            if abs(k) < 0.5 - 1e-9:
                E = sph.spectrum(j, Au, Av, ("theta", theta), ("theta", theta + np.pi), mu_u=mu_u, mu_v=mu_v)
            else:
                left, right = sph.walls(k, k); E = sph.spectrum(j, Au, Av, left, right, mu_u=mu_u, mu_v=mu_v)
        tot += np.array([sea(E, lam) for lam in lambdas])
    return tot

if __name__ == "__main__":
    L, h = 12.0, 0.01; lambdas = [6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0]; JMAX = int(3 * max(lambdas)) + 6
    sph = Sphere(L=L, h=h); x_u = -np.tanh(sph.rho_u); x_v = -np.tanh(sph.rho_v)
    area_weight_u = h * sph.Om_u ** 2 * 2 * np.pi; area_weight_v = h * sph.Om_v ** 2 * 2 * np.pi     # sqrt(g) d rho d phi
    shapes = {"const": (np.ones_like(sph.rho_u), np.ones_like(sph.rho_v)), "1-x": ((1 - x_u) / 2, (1 - x_v) / 2)}
    out = {}; t0 = time.time()
    for config in ("vacuum", "line"):
        E0 = energies(sph, config, None, None, JMAX, lambdas)
        for name, (fu, fv) in shapes.items():
            for c in (0.05, 0.1):
                E = energies(sph, config, c * fu, c * fv, JMAX, lambdas)
                I2 = float((area_weight_u * (c * fu) ** 2).sum())                       # int sqrt(g) mu^2 (u sites suffice)
                kappa = (E - E0) / I2
                out[f"{config}_{name}_{c}"] = {"dE": (E - E0).tolist(), "I2": I2, "kappa": kappa.tolist()}
                print(f"{config:6s} mu = {c} x {name:5s}: dE = {np.round(E - E0, 6)}  kappa = dE/int(mu^2) = {np.round(kappa, 5)}   [{time.time()-t0:.0f} s]", flush=True)
    json.dump({"lambdas": lambdas, "results": out}, open(OUT / "endpoint_mu_artifact.json", "w"), indent=1)

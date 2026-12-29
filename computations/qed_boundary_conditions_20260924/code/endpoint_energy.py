#!/usr/bin/env python3
"""Stage 6, piece 2: regularized endpoint energy  Delta = E_1[A, mu] - (E_2 + E_0)/2  on one lattice (the reference
scheme: same regulator and core domain in all three terms).  Per flavor block b with puncture condition theta_b and weight
w_b (fraction of flavors): sea energy -1/2 sum_n |E_n| c(E_n) over all lattice modes of every channel j in Z+1/2, |j| <= JMAX,
plus the energies of filled particles.  c = 1 (raw lattice) or erfc(|E|/Lambda)."""
from __future__ import annotations
import numpy as np, json, sys, time
from scipy.special import erfc
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]        # <repo>/computations/<folder>/code/<file>.py
OUT = REPO / "computations" / "qed_boundary_conditions_20260924" / "data"
sys.path.insert(0, str(REPO / "computations" / "qed_boundary_conditions_20260924" / "code"))
from endpoint_sphere import Sphere, profile_arrays

LAMBDAS = (8.0, 16.0, 32.0)

def sea_energy(E):
    """Raw and erfc-regulated sea energies -1/2 sum |E| c(E) of one channel (zero modes contribute nothing)."""
    a = np.abs(E)
    return np.array([-0.5 * a.sum()] + [-0.5 * (a * erfc(a / L)).sum() for L in LAMBDAS])

class Endpoint:
    def __init__(self, sph, blocks, JMAX=20, alpha=0.5):
        self.sph = sph; self.blocks = blocks; self.JMAX = JMAX; self.alpha = alpha
        self.js = np.arange(-JMAX + 0.5, JMAX + 0.5)          # half-integers in [-JMAX+1/2, JMAX-1/2]

    def channel(self, j, A_u, A_v, left, right, mu_u=None, mu_v=None):
        return self.sph.spectrum(j, A_u, A_v, left, right, mu_u=mu_u, mu_v=mu_v)

    def energy_endpoint(self, A_u, A_v, mu_u=None, mu_v=None, per_channel=False):
        """E_1 per flavor: puncture at the left wall (A -> 1/2 there), regular south pole (A -> 0)."""
        tot = np.zeros(1 + len(LAMBDAS)); rows = {}
        for j in self.js:
            kl, kr = j - self.alpha, j                           # exponents at the puncture and at the south pole
            left, right = self.sph.walls(kl, kr)
            if abs(kl) < 0.5 - 1e-9:                                  # exceptional channel: block-dependent puncture condition
                e = np.zeros_like(tot)
                for th, w in self.blocks:
                    e += w * sea_energy(self.channel(j, A_u, A_v, ("theta", th), right, mu_u, mu_v))
            else:
                e = sea_energy(self.channel(j, A_u, A_v, left, right, mu_u, mu_v))
            tot += e; rows[float(j)] = e
        return (tot, rows) if per_channel else tot

    def energy_line(self, per_channel=False):
        """E_2 per flavor: A = 1/2 throughout, puncture conditions theta_b and theta_b + pi at the two walls."""
        Au, Av = profile_arrays(self.sph, lambda r: self.alpha + 0 * r)
        tot = np.zeros(1 + len(LAMBDAS)); rows = {}
        for j in self.js:
            k = j - self.alpha
            if abs(k) < 0.5 - 1e-9:
                e = np.zeros_like(tot)
                for th, w in self.blocks:
                    e += w * sea_energy(self.channel(j, Au, Av, ("theta", th), ("theta", th + np.pi)))
            else:
                left, right = self.sph.walls(k, k)
                e = sea_energy(self.channel(j, Au, Av, left, right))
            tot += e; rows[float(j)] = e
        return (tot, rows) if per_channel else tot

    def energy_vacuum(self, per_channel=False):
        """E_0 per flavor: A = 0, two regular poles."""
        Au, Av = profile_arrays(self.sph, lambda r: 0 * r)
        tot = np.zeros(1 + len(LAMBDAS)); rows = {}
        for j in self.js:
            left, right = self.sph.walls(j, j)
            e = sea_energy(self.channel(j, Au, Av, left, right)); tot += e; rows[float(j)] = e
        return (tot, rows) if per_channel else tot

if __name__ == "__main__":
    # balanced split {0, pi}, trial profile A = (1 - tanh rho)/4; convergence in h, L and JMAX
    blocks = [(0.0, 0.5), (np.pi, 0.5)]
    out = {}
    for (L, h, JMAX) in [(12, 0.02, 20), (12, 0.01, 20), (14, 0.02, 20), (10, 0.02, 20), (12, 0.02, 40)]:
        t0 = time.time(); sph = Sphere(L=L, h=h); ep = Endpoint(sph, blocks, JMAX=JMAX)
        Au, Av = profile_arrays(sph, lambda r: (1 - np.tanh(r)) / 4)
        E1, r1 = ep.energy_endpoint(Au, Av, per_channel=True)
        E2, r2 = ep.energy_line(per_channel=True); E0, r0 = ep.energy_vacuum(per_channel=True)
        D = E1 - 0.5 * (E2 + E0)
        tails = {str(j): float(r1[j][0] - 0.5 * (r2[j][0] + r0[j][0])) for j in ep.js}
        print(f"L={L} h={h} JMAX={JMAX}: Delta(raw, erfc 8/16/32) = {np.round(D, 6)}   [{time.time()-t0:.0f} s]")
        print("   per-channel raw differences j=-2.5..2.5:", [round(tails[str(float(j))], 5) for j in np.arange(-2.5, 3.0)])
        print("   large-j raw differences (j, d): ", [(float(j), round(tails[str(float(j))], 6)) for j in ep.js[-4:]])
        out[f"L{L}_h{h}_J{JMAX}"] = {"Delta": D.tolist(), "per_channel_raw": tails}
    json.dump(out, open(OUT / "endpoint_trial_convergence.json", "w"), indent=1)

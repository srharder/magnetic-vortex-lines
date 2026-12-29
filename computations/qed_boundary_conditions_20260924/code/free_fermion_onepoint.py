#!/usr/bin/env python3
"""Stage 2, step 1: the induced azimuthal current of N_f free Dirac fermions around a holonomy line, from the
Poisson-resummed spinor heat kernel on H^2 x S^1, compared with the free-fermion literature formula
(Barkeshli, Fechisin, Komargodski, Zhong):

    C_J^std(alpha) = (1 - 4 alpha^2) tan(pi alpha) / 8,   <J_phi> = C_J / (2 pi r^2) per flavor, 0 < alpha < 1/2.

Derivation (per flavor, per unit H^2 area): channel j in Z+1/2 is a Dirac fermion on H^2 of mass kappa_j = j - alpha;
spinor Plancherel density |lambda| coth(pi |lambda|) / (2 pi); Poisson resummation of sum_j exp(-t kappa_j^2) gives
alternating winding terms (-1)^k; the alpha-derivative of the effective potential (the holonomy force = minus the
azimuthal current) is

    F_F(alpha) = dV/dalpha = sin(2 pi alpha) * Int_0^inf dlambda  lambda coth(pi lambda) / (cosh(2 pi lambda) + cos(2 pi alpha)).

This uses the standard (regular) quantization in every channel.  The script checks F_F against C_J^std, the jump
at alpha = 1/2 (±1/(2 pi)), the odd symmetry F_F(1-alpha) = -F_F(alpha), and the identity
C_J^alt(alpha) = -C_J^std(1 - alpha) = (1 - 4(1-alpha)^2) tan(pi alpha)/8 for the alternate exceptional channel."""
from __future__ import annotations

import json
from pathlib import Path

import mpmath as mp

mp.mp.dps = 30
REPO = Path(__file__).resolve().parents[3]        # <repo>/computations/<folder>/code/<file>.py
OUT = REPO / "computations" / "qed_boundary_conditions_20260924" / "data"


def force_std(alpha):
    """Holonomy force F_F(alpha) = dV/dalpha for all channels standard (heat-kernel closed form)."""
    a = mp.mpf(alpha)
    c = mp.cos(2 * mp.pi * a)
    def integrand(lam):
        if lam == 0:
            return mp.mpf(1) / mp.pi / (1 + c)  # lambda coth(pi lambda) -> 1/pi
        return lam * mp.coth(mp.pi * lam) / (mp.cosh(2 * mp.pi * lam) + c)
    # the integrand is peaked near lambda = 0 when alpha -> 1/2: split the range
    return mp.sin(2 * mp.pi * a) * mp.quad(integrand, [0, mp.mpf(1) / 4, 1, 4, mp.inf])


def bfkz_std(alpha):
    a = mp.mpf(alpha)
    return (1 - 4 * a * a) * mp.tan(mp.pi * a) / 8


def bfkz_alt(alpha):
    a = mp.mpf(alpha)
    return bfkz_std(a) + (a - mp.mpf(1) / 2) * mp.tan(mp.pi * a)


if __name__ == "__main__":
    rows = []
    for alpha in ["0.05", "0.1", "0.2", "0.25", "0.3", "0.4", "0.45", "0.49", "0.499", "0.4999"]:
        F = force_std(alpha)
        B = bfkz_std(alpha)
        rows.append({"alpha": alpha, "F_heat_kernel": mp.nstr(F, 20), "C_J_std_BFKZ": mp.nstr(B, 20), "ratio": mp.nstr(F / B, 20)})
        print(f"alpha={alpha:>7}  F_F={mp.nstr(F, 15):>22}  BFKZ={mp.nstr(B, 15):>22}  ratio={mp.nstr(F / B, 15)}")
    # odd symmetry and the alternate identity
    a = mp.mpf("0.3")
    print("F_F(1-a) + F_F(a) =", mp.nstr(force_std(1 - a) + force_std(a), 10))
    print("C_J^alt(a) vs -C_J^std(1-a):", mp.nstr(bfkz_alt(a), 15), mp.nstr(-bfkz_std(1 - a), 15))
    print("limits at 1/2: 1/(2 pi) =", mp.nstr(1 / (2 * mp.pi), 15), " F_F(0.49999) =", mp.nstr(force_std("0.49999"), 12), " F_F(0.50001) =", mp.nstr(force_std("0.50001"), 12))
    json.dump({"rows": rows, "one_over_2pi": mp.nstr(1 / (2 * mp.pi), 20)}, open(OUT / "free_fermion_current_check.json", "w"), indent=1)

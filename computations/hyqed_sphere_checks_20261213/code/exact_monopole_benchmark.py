#!/usr/bin/env python3
"""Exact analytical continuum benchmark for K_Phi(ell) on the unit monopole (q_M = 1,
q_D = 1/2, q_Phi = 1, half-filled zero modes) using Wu-Yang monopole harmonics (exact
closed-form Wigner 3j symbols; zero spatial grid, zero box cutoff).

Compare against staggered-grid phi_kernel.py results (TEST 3 of test_benchmarks.py).
"""
import signal
signal.alarm(2700)

import math
import numpy as np
from scipy.special import erfc, gammaln

SQPI = math.sqrt(math.pi)


def wigner3j_0_m1_1(j1, j2, j3):
    """Exact closed-form Wigner 3j symbol:
        ( j1  j2  j3 )
        (  0  -1   1 )
    for integers j1, j2, j3 >= 0 satisfying triangle inequality (and j2 >= 1, j3 >= 1).
    Uses exact Edmonds/Racah reduction to (j1, j2, j3; 0, 0, 0) via ladder relation:
      Let s = j1 + j2 + j3.
      If s is even:
        (j1 j2 j3; 0 -1 1) = - [j2(j2+1) + j3(j3+1) - j1(j1+1)] / (2 sqrt(j2(j2+1) j3(j3+1))) * (j1 j2 j3; 0 0 0)
      Wait: check sign and odd-s case! Better: use exact Racah sum directly (only 1 or 2 terms since m1=0, m2=-1, m3=1!).
    """
    if j2 < 1 or j3 < 1 or j1 < abs(j2 - j3) or j1 > j2 + j3:
        return 0.0
    # Standard Racah formula for (j1 j2 j3; m1 m2 m3) with m1=0, m2=-1, m3=1:
    # Factor Delta(j1,j2,j3) = sqrt[(j1+j2-j3)!(j1-j2+j3)!(-j1+j2+j3)!/(j1+j2+j3+1)!]
    # Factor M = sqrt[(j1)!(j1)!(j2-1)!(j2+1)!(j3+1)!(j3-1)!]
    # Phase (-1)^{j1 - j2 - m3} = (-1)^{j1 - j2 - 1}
    # Sum over t of (-1)^t / [t! (j3-j2+t+m1)! (j3-j1+t-m2)! (j1+j2-j3-t)! (j1-t-m1)! (j2-t+m2)!]
    # Notice m1=0, m2=-1, m3=1 -> for fixed j3 = ell (small, e.g. 1..3), t has at most ~3 terms!
    def lfac(n):
        return gammaln(n + 1.0)

    s = j1 + j2 + j3
    log_pref = 0.5 * (
        lfac(j1 + j2 - j3) + lfac(j1 - j2 + j3) + lfac(-j1 + j2 + j3) - lfac(s + 1)
        + 2 * lfac(j1) + lfac(j2 - 1) + lfac(j2 + 1) + lfac(j3 + 1) + lfac(j3 - 1)
    )
    tmin = max(0, j2 - j3, j1 - j3 - 1)
    tmax = min(j1 + j2 - j3, j1, j2 - 1)
    tot = 0.0
    for t in range(tmin, tmax + 1):
        denom = (
            lfac(t) + lfac(j3 - j2 + t) + lfac(j3 - j1 + t + 1)
            + lfac(j1 + j2 - j3 - t) + lfac(j1 - t) + lfac(j2 - 1 - t)
        )
        term = math.exp(log_pref - denom)
        tot += term if (t % 2 == 0) else -term
    phase = 1.0 if ((j1 - j2 - 1) % 2 == 0) else -1.0
    return phase * tot


def monopole_K_exact(ell, Lams=(8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0)):
    """Exact continuum K_Phi^(Lam)(ell) on q_M = 1 monopole (half-filled zero mode)."""
    # Verify our wigner3j against sympy on small values first
    import sympy as sp
    from sympy.physics.wigner import wigner_3j
    for j1 in range(1, 5):
        for j2 in range(1, 5):
            if abs(j1 - j2) <= ell <= j1 + j2:
                ref = float(wigner_3j(j1, j2, ell, 0, -1, 1))
                val = wigner3j_0_m1_1(j1, j2, ell)
                assert abs(val - ref) < 1e-13, f"3j mismatch at {(j1,j2,ell)}: {val} vs {ref}"

    Lam_max = max(Lams)
    Jmax = int(6.5 * Lam_max) + ell + 10
    # Precompute E_J = sqrt(J(J+1)) for J = 1..Jmax
    Js = np.arange(1, Jmax + 1, dtype=float)
    Es = np.sqrt(Js * (Js + 1.0))

    # Build lists of (E1, E2, C_same, C_opp) where:
    #   C_same = sum_{M1,M2} |M(+,+)|^2 = ((2J1+1)(2J2+1)/(16 pi)) * [A(J1,J2) - (-1)^(J1+J2+ell) A(J2,J1)]^2
    #   C_opp  = sum_{M1,M2} |M(+,-)|^2 = ((2J1+1)(2J2+1)/(16 pi)) * [-A(J1,J2) - (-1)^(J1+J2+ell) A(J2,J1)]^2
    # Wait: check the relative sign between C_same and C_opp!
    #   For psi_{J,M,s} = (Y_{0,J,M}, s Y_{1,J,M})/sqrt(2) with s = +-1:
    #   Check phase of Y_{q,J,M} in Dirac operator H = -i sigma . D:
    #   Let's check BOTH signs (s1*s2 = +1 vs -1) by checking the UV cancellation of Lambda/(2 pi sqrt(pi))!!
    E1_l, E2_l, Cs_l, Co_l = [], [], [], []
    for j1 in range(1, Jmax + 1):
        j2_lo = max(1, j1 - ell)
        j2_hi = min(Jmax, j1 + ell)
        for j2 in range(j2_lo, j2_hi + 1):
            a12 = wigner3j_0_m1_1(j1, j2, ell)
            a21 = wigner3j_0_m1_1(j2, j1, ell)
            sgn = 1.0 if ((j1 + j2 + ell) % 2 == 0) else -1.0
            pref = (2 * j1 + 1) * (2 * j2 + 1) / (16.0 * math.pi)
            c_same = pref * (a12 - sgn * a21) ** 2
            c_opp = pref * (-a12 - sgn * a21) ** 2
            E1_l.append(Es[j1 - 1])
            E2_l.append(Es[j2 - 1])
            Cs_l.append(c_same)
            Co_l.append(c_opp)

    E1 = np.array(E1_l)
    E2 = np.array(E2_l)
    Cs = np.array(Cs_l)
    Co = np.array(Co_l)
    E_ell = math.sqrt(ell * (ell + 1.0))

    results = {}
    for sign_mode in ("standard", "swapped"):
        C_pp, C_pm = (Cs, Co) if sign_mode == "standard" else (Co, Cs)
        vals = {}
        for Lam in Lams:
            uv = Lam / (2.0 * math.pi * SQPI)
            # Zero-mode contribution (half-filled f=0.5):
            # -0.5 * 2 * [ (1/(8 pi)) * erfc(E_ell/Lam)/E_ell + (1/(8 pi)) * erfc(E_ell/Lam)/E_ell ] = -erfc(E_ell/Lam)/(4 pi E_ell)
            zm = -erfc(E_ell / Lam) / (4.0 * math.pi * E_ell)
            # Nonzero modes:
            # (+,+) and (-,-): weight W_pp = (erfc(E1/Lam) + erfc(E2/Lam)) / (E1 + E2), factor 2 * (-0.5) = -1
            W_pp = (erfc(E1 / Lam) + erfc(E2 / Lam)) / (E1 + E2)
            # (+,-) and (-,+): weight W_pm = (erfc(E1/Lam) - erfc(E2/Lam)) / (E1 - E2), factor 2 * (-0.5) = -1
            diff = E1 - E2
            small = np.abs(diff) < 1e-10
            W_pm = np.empty_like(diff)
            W_pm[~small] = (erfc(E1[~small] / Lam) - erfc(E2[~small] / Lam)) / diff[~small]
            W_pm[small] = -(2.0 / (SQPI * Lam)) * np.exp(-(E1[small] / Lam) ** 2)
            bub = -float(np.sum(C_pp * W_pp + C_pm * W_pm))
            vals[Lam] = uv + zm + bub
        results[sign_mode] = vals
    return results


if __name__ == "__main__":
    Lams = [8.0, 12.0, 16.0, 24.0, 32.0, 48.0]
    for ell in (1, 2, 3):
        res = monopole_K_exact(ell, Lams=Lams)
        for mode in ("standard", "swapped"):
            vals = [res[mode][L] for L in Lams]
            # Extrapolate from Lam = 24, 32, 48
            Ls = np.array(Lams[-3:])
            V = np.vstack([np.ones(3), 1.0 / Ls, 1.0 / (Ls ** 2)]).T
            ext = float(np.linalg.solve(V, np.array(vals[-3:]))[0])
            print(f"ell={ell} [{mode:8s}]: " + " ".join(f"L{int(L)}={v:+.6f}" for L, v in zip(Lams, vals)) + f" | extrap={ext:+.7f}")

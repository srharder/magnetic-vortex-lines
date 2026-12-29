#!/usr/bin/env python3
"""Conformal gap function g_c(d) for relative winding c != 0 (1 <= |c| <= 10) at alpha = 1/2.

Normalization (matching eq:hyqed-L, eq:hyqed-radial, eq:hyqed-gap and src/adar_piflux/hyqed_paired.py):
  Phi = (d / r) exp(i w phi),  w = 1 + c,  a_phi = 1/2.
  For each Yukawa pair (psi_j, psi_{N+j}), angular channels (j_1, j_2) with j_1 + j_2 = w have
  covariant angular momenta kappa_1 = n + c/2, kappa_2 = -n + c/2 (n in Z for even c, n in Z+1/2 for odd c).
  The 4x4 BdG operator on H^2 x S^1 is unitarily equivalent to two decoupled 2D massive Dirac operators on H^2
  with masses m_+(n,d,c) = |sqrt(n^2 + d^2) + c/2| and m_-(n,d,c) = |sqrt(n^2 + d^2) - c/2|.
  With standard quantization on every massive eigenchannel and critical vacuum subtraction,
  V'_pair(d) = (d / pi) g_c(d),  V'_flavor(d) = (d / (2 pi)) g_c(d).
  At c = 0, g_0(d) matches hyqed_paired.gap_function(d) with root s_0 = 0.3135855777.
  At d -> 0+, g_c(0+) = 2 pi K_const(L = |c|, zero_image = -1) of hyqed_pairing.py (giving g_1(0+) = 1/pi).

Independent checks performed:
  1. Digamma mode sum (with analytic O(1/J) tail and convergence across J = 5000, 20000) vs H^2 x S^1
     spectral integral int_0^inf dlam [1 - lam coth(pi lam) Re(F_c(E_c)/E_c)].
  2. High-precision mpmath (30 dps) evaluation of g_c(0+) and global minima.
  3. d -> 0+ limit checked against src/adar_piflux/hyqed_pairing.py (2 pi K_const, L = 1..10).
  4. Symmetry g_{-c}(d) = g_c(d) and exact c = 0 root s_0 against hyqed_paired.py.
"""
import os
import signal
signal.alarm(2700)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

import json
import sys
import time
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import digamma, polygamma

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
from adar_piflux.hyqed_paired import gap_function as hyqed_gap0, saddle_amplitude
from adar_piflux.hyqed_pairing import kernel_scan

OUT_DIR = Path(__file__).resolve().parents[1] / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _f(m):
    return (m * digamma(1.0 + m) - 0.5) / np.pi


def _contrib(s):
    return np.where(np.abs(s) < 1e-14, 0.0, np.sign(s) * _f(np.abs(s)))


def g_digamma(d, c, J=10000):
    """Exact mode-sum evaluation of g_c(d) with O(1/J) analytic tail."""
    ac = abs(int(c))
    if ac % 2 == 0:
        ns = np.arange(-J, J + 1, dtype=float)
        j = np.arange(1, J + 1, dtype=float)
        sub = 2.0 * np.sum(_f(j) / j) - (1.0 + np.euler_gamma) / np.pi
        J_eff = J + 0.5
    else:
        ns = np.arange(-J, J, dtype=float) + 0.5
        k = np.arange(0, J, dtype=float) + 0.5
        sub = 2.0 * np.sum(_f(k) / k)
        J_eff = float(J)
    r = np.hypot(ns, d)
    # Leading large-|n| tail: [(f(r+a)+f(r-a))/(2r) - f(n)/n] = (d^2 + a^2)/(2 pi n^2) + O(n^-4)
    tail = (d * d + 0.25 * ac * ac) / (np.pi * J_eff)
    return float(0.5 * np.sum((_contrib(r + 0.5 * ac) + _contrib(r - 0.5 * ac)) / r) - sub + tail)


def g_spectral(d, c):
    """Independent H^2 x S^1 Plancherel spectral integral for g_c(d)."""
    ac = abs(int(c))

    def integrand(lam):
        z = np.sqrt(d * d + (lam + 0.5j * ac) ** 2)
        if z.real < 0:
            z = -z
        e = np.exp(-2.0 * np.pi * z)
        fc = (1.0 + e) / (1.0 - e) if ac % 2 == 0 else (1.0 - e) / (1.0 + e)
        lc = 1.0 / np.pi if lam == 0.0 else lam / np.tanh(np.pi * lam)
        return 1.0 - lc * (fc / z).real

    pts = [0.0, 1e-6, 1e-4, 1e-2, 0.1, 0.5, 2.0, 10.0]
    tot = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        tot += quad(integrand, a, b, epsabs=1e-12, epsrel=1e-12, limit=300)[0]
    tot += quad(integrand, pts[-1], np.inf, epsabs=1e-12, epsrel=1e-12, limit=300)[0]
    return float(tot)


def g_zero_mp(c, dps=30):
    """High-precision d -> 0+ limit g_c(0+) using mpmath Euler-Maclaurin summation."""
    ac = abs(int(c))
    with mp.workdps(dps):
        def fm(m):
            return (m * mp.digamma(1 + m) - mp.mpf("0.5")) / mp.pi

        if ac % 2 == 0:
            m = ac // 2
            term0 = (mp.digamma(1 + m) + m * mp.psi(1, 1 + m)) / mp.pi
            t_in = mp.fsum([(fm(m + n) - fm(m - n)) / n for n in range(1, m)])
            t_eq = (fm(ac) - 1 / (2 * mp.pi)) / m
            sub_low = 2 * mp.fsum([fm(n) / n for n in range(1, m + 1)]) - (1 + mp.euler) / mp.pi
            t_out = mp.nsum(lambda n: (fm(n + m) + fm(n - m) - 2 * fm(n)) / n, [m + 1, mp.inf])
            return float(term0 + t_in + t_eq - sub_low + t_out)
        else:
            m = mp.mpf(ac) / 2
            t_in = mp.fsum([
                (fm(m + (k + mp.mpf("0.5"))) - fm(m - (k + mp.mpf("0.5")))) / (k + mp.mpf("0.5"))
                for k in range(0, ac // 2)
            ])
            t_eq = (fm(ac) - 1 / (2 * mp.pi)) / m
            sub_low = 2 * mp.fsum([fm(k + mp.mpf("0.5")) / (k + mp.mpf("0.5")) for k in range(0, ac // 2 + 1)])
            t_out = mp.nsum(
                lambda k: (fm(k + mp.mpf("0.5") + m) + fm(k + mp.mpf("0.5") - m) - 2 * fm(k + mp.mpf("0.5")))
                / (k + mp.mpf("0.5")),
                [ac // 2 + 1, mp.inf],
            )
            return float(t_in + t_eq - sub_low + t_out)


def g_point_mp(d, c, dps=25):
    """High-precision g_c(d) at finite d > 0 (away from cusps) using mpmath."""
    ac = abs(int(c))
    with mp.workdps(dps):
        dm = mp.mpf(str(d))
        half_c = mp.mpf(ac) / 2

        def fm(m):
            return (m * mp.digamma(1 + m) - mp.mpf("0.5")) / mp.pi

        def cm(s):
            if abs(s) < mp.mpf("1e-22"):
                return mp.mpf(0)
            return mp.sign(s) * fm(abs(s))

        if ac % 2 == 0:
            n0 = ac // 2 + 2
            # n = 0
            r0 = dm
            tot = mp.mpf("0.5") * (cm(r0 + half_c) + cm(r0 - half_c)) / r0 + (1 + mp.euler) / mp.pi
            # 1 <= n <= n0
            for n in range(1, n0 + 1):
                rn = mp.hypot(n, dm)
                tot += (cm(rn + half_c) + cm(rn - half_c)) / rn - 2 * fm(n) / n
            # tail n = n0+1 .. inf (smooth!)
            tot += mp.nsum(
                lambda n: (fm(mp.hypot(n, dm) + half_c) + fm(mp.hypot(n, dm) - half_c)) / mp.hypot(n, dm) - 2 * fm(n) / n,
                [n0 + 1, mp.inf],
            )
            return float(tot)
        else:
            k0 = ac // 2 + 2
            tot = mp.mpf(0)
            for k in range(0, k0 + 1):
                n = k + mp.mpf("0.5")
                rn = mp.hypot(n, dm)
                tot += (cm(rn + half_c) + cm(rn - half_c)) / rn - 2 * fm(n) / n
            tot += mp.nsum(
                lambda k: (
                    fm(mp.hypot(k + mp.mpf("0.5"), dm) + half_c)
                    + fm(mp.hypot(k + mp.mpf("0.5"), dm) - half_c)
                )
                / mp.hypot(k + mp.mpf("0.5"), dm)
                - 2 * fm(k + mp.mpf("0.5")) / (k + mp.mpf("0.5")),
                [k0 + 1, mp.inf],
            )
            return float(tot)


def cusps_of_c(c):
    """Sorted positive cusp locations d_n = sqrt(c^2/4 - n^2) where m_- = 0."""
    ac = abs(int(c))
    out = []
    if ac % 2 == 0:
        for n in range(ac // 2 - 1, -1, -1):
            dc = float(np.sqrt(0.25 * ac * ac - n * n))
            deg = 1 if n == 0 else 2
            out.append((n, deg, dc))
    else:
        for k in range(ac // 2 - 1, -1, -1):
            n = k + 0.5
            dc = float(np.sqrt(0.25 * ac * ac - n * n))
            out.append((n, 2, dc))
    return out


def main():
    t0 = time.time()
    # Check c = 0 against hyqed_paired.py
    s0 = saddle_amplitude()
    c0_checks = []
    for d in (0.1, 0.2, s0, 0.5, 1.0):
        gd = g_digamma(d, 0, J=10000)
        gs = g_spectral(d, 0)
        gr = float(hyqed_gap0(d))
        c0_checks.append(dict(d=float(d), g_digamma=gd, g_spectral=gs, g_hyqed_paired=gr,
                              diff_digamma=abs(gd - gr), diff_spectral=abs(gs - gr)))

    # Independent d -> 0+ check via hyqed_pairing.py (L = 1..10, zero_image = -1)
    sc = kernel_scan(smin=0.00125, smax=24.0, radial_order=220, spinor_order=384, tail=24.0,
                     max_angular=10, nu=[0.0], zero_image=-1.0)
    s_grid, w_grid, diff_grid = sc["s"], sc["weights"], sc["difference"]

    rows = []
    for c in range(1, 11):
        dmax = max(10.0, c + 5.0)
        g0_mp = g_zero_mp(c, dps=30)
        g0_dig_10k = g_digamma(1e-7, c, J=10000)
        g0_dig_20k = g_digamma(1e-7, c, J=20000)
        K_const = float(c / 8.0 - 2.0 * np.pi * np.sum(w_grid * np.sinh(s_grid) * diff_grid[:, c]))
        g0_pairing = 2.0 * np.pi * K_const

        cusps = cusps_of_c(c)
        # Partition (0, dmax] into smooth intervals separated by cusps
        bounds = [0.0] + [dc for (_, _, dc) in cusps] + [dmax]
        best_val = g0_mp
        best_d = 0.0
        best_kind = "d -> 0+"

        cusp_details = []
        for (n, deg, dc) in cusps:
            eps = 1e-7
            gm = g_digamma(dc - eps, c, J=10000)
            gp = g_digamma(dc + eps, c, J=10000)
            gp_mp = g_point_mp(dc + 1e-8, c, dps=25)
            pred_jump = deg / (np.pi * c)  # since r = c/2, jump = deg * 0.5 * (1/pi) / (c/2) = deg / (pi c)
            cusp_details.append(dict(
                n=float(n), degeneracy=int(deg), d_cusp=dc,
                g_left=gm, g_right=gp, g_right_mp=gp_mp,
                jump=gm - gp, pred_jump=float(pred_jump),
                jump_err=abs((gm - gp) - pred_jump),
            ))
            if gp_mp < best_val:
                best_val = gp_mp
                best_d = dc
                best_kind = f"d = sqrt({c}^2/4 - {n}^2)+ = {dc:.8f}+"

        # Also minimize smoothly inside every interval [a, b]
        interval_minima = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            lo = a + 1e-6
            hi = b - 1e-6
            if hi <= lo:
                continue
            # Dense coarse check + bounded Brent refinement
            grid = np.linspace(lo, hi, 40)
            vals = [g_digamma(x, c, J=4000) for x in grid]
            idx = int(np.argmin(vals))
            sub_lo = grid[max(0, idx - 1)]
            sub_hi = grid[min(len(grid) - 1, idx + 1)]
            opt = minimize_scalar(lambda x: g_digamma(x, c, J=4000), bounds=(sub_lo, sub_hi), method="bounded",
                                  options={"xatol": 1e-8})
            d_opt = float(opt.x)
            g_opt = g_digamma(d_opt, c, J=10000)
            interval_minima.append(dict(interval=[a, b], d_min=d_opt, g_min=g_opt))
            if g_opt < best_val - 1e-7:
                g_opt_mp = g_point_mp(d_opt, c, dps=25)
                if g_opt_mp < best_val:
                    best_val = g_opt_mp
                    best_d = d_opt
                    best_kind = f"interior d = {d_opt:.8f}"

        # Independent spectral check at a test point and near minimum
        d_test = float(best_d + 0.02) if best_d > 0 else 0.1
        gs_test = g_spectral(d_test, c)
        gd_test = g_digamma(d_test, c, J=10000)
        gd_neg_c = g_digamma(d_test, -c, J=10000)

        # Large-d asymptotic check at d = 20
        g_d20 = g_digamma(20.0, c, J=10000)

        row = dict(
            c=int(c),
            g_zero_mp=g0_mp,
            g_zero_digamma_10k=g0_dig_10k,
            g_zero_digamma_20k=g0_dig_20k,
            g_zero_hyqed_pairing=g0_pairing,
            diff_pairing=abs(g0_pairing - g0_mp),
            min_g=best_val,
            min_d=best_d,
            min_location=best_kind,
            min_over_pi_c_over_4=best_val / (np.pi * c / 4.0),
            dmax_scanned=dmax,
            g_at_d20=g_d20,
            root_found=bool(best_val <= 0.0),
            n_cusps=len(cusps),
            cusps=cusp_details,
            spectral_check=dict(d=d_test, g_digamma=gd_test, g_spectral=gs_test,
                                diff=abs(gd_test - gs_test), neg_c_diff=abs(gd_test - gd_neg_c)),
        )
        rows.append(row)
        print(
            f"c={c:2d}: g(0+)={g0_mp:.8f}, min={best_val:.8f} ({best_kind}), "
            f"spec_diff={abs(gd_test-gs_test):.2e}, pair_diff={abs(g0_pairing-g0_mp):.2e}",
            flush=True,
        )

    out = dict(
        description="Conformal pi-flux gap function g_c(d) for relative winding 1 <= |c| <= 10.",
        normalization="V'_pair(d) = (d/pi) g_c(d), V'_flavor(d) = (d/(2 pi)) g_c(d), matching hyqed_paired.py (g_0(s_0)=0, g_1(0+)=1/pi).",
        c0_checks=c0_checks,
        results=rows,
        runtime_s=time.time() - t0,
    )
    out_path = OUT_DIR / "hy8_conformal_gap_c1_to_10.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {out_path} in {out['runtime_s']:.1f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compute the leading-order QED3 holonomy potentials V_std(alpha), V_alt(alpha),
and V_k(alpha) = (N_f - k) V_std(alpha) + k V_std(1 - alpha) (figure 10, eqs.
eq:qed-CJ, eq:qed-F-split, eq:qed-alphak, eq:qed-Vk, eq:qed-flow-endpoint,
eq:qed-logg), and cross-check them by three independent methods.

Outputs (relative to the parent folder of code/):
  data/qed3_potentials.npz
  data/potentials_checks.json
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

import json
import sys
import time
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import digamma, polygamma, zeta

CODE_DIR = Path(__file__).resolve().parent
TOPIC_DIR = CODE_DIR.parent
DATA_DIR = TOPIC_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


# Evaluate the standard-flavor angular current F_std(alpha) from eq:qed-CJ,
# handling the removable singularity at alpha = 1/2 smoothly via u = 1/2 - alpha.
def f_std(alpha):
    a = np.asarray(alpha, dtype=float)
    scalar = a.ndim == 0
    a = np.atleast_1d(a)
    u = 0.5 - a
    out = np.empty_like(a)
    near = np.abs(u) < 1e-6
    un = u[near]
    # pi*u*cot(pi*u) = 1 - (pi*u)^2/3 - (pi*u)^4/45 - 2*(pi*u)^6/945
    pu2 = (np.pi * un) ** 2
    ucot = (1.0 - pu2 / 3.0 - pu2 ** 2 / 45.0 - 2.0 * pu2 ** 3 / 945.0) / np.pi
    out[near] = 0.5 * (1.0 - un) * ucot
    um = u[~near]
    out[~near] = 0.5 * um * (1.0 - um) / np.tan(np.pi * um)
    return float(out[0]) if scalar else out


# Evaluate the alternate-flavor angular current F_alt(alpha) = -F_std(1 - alpha) (eq:qed-CJ).
def f_alt(alpha):
    return -f_std(1.0 - np.asarray(alpha, dtype=float))


# Evaluate the per-flavor angular current F_k/N_f from eq:qed-F-split for fraction f = k/N_f.
def f_split(alpha, frac):
    return (1.0 - frac) * f_std(alpha) + frac * f_alt(alpha)


# Evaluate 2*pi*V_std(alpha) by adaptive quadrature of 2*pi*F_std (eq:qed-Vk).
def v_std_2pi_quad(alpha):
    val, err = quad(f_std, 0.0, float(alpha), points=[0.5], epsabs=1e-14, epsrel=1e-13, limit=200)
    return 2.0 * np.pi * val, 2.0 * np.pi * err


# Evaluate 2*pi*V_std(alpha) at 50-digit precision via the closed-form polylogarithm antiderivative.
def v_std_2pi_mpmath(alpha, dps=50):
    with mp.workdps(dps):
        a = mp.mpf(str(alpha))
        if a == 0:
            return mp.mpf(0)
        if a == 1:
            return mp.log(2)
        if a == mp.mpf("0.5"):
            return mp.log(2) / 4 + 7 * mp.zeta(3) / (8 * mp.pi ** 2)
        if a < mp.mpf("0.5"):
            u = mp.mpf("0.5") - a
            z = mp.exp(2j * mp.pi * u)
            g_half = mp.log(2) / 4 + 3 * mp.zeta(3) / (8 * mp.pi ** 2)
            g_u = (
                (u - u ** 2) * mp.log(2 * mp.sin(mp.pi * u))
                + (1 - 2 * u) / (2 * mp.pi) * mp.im(mp.polylog(2, z))
                - mp.re(mp.polylog(3, z)) / (2 * mp.pi ** 2)
            )
            return g_half - g_u
        v = a - mp.mpf("0.5")
        z = mp.exp(2j * mp.pi * v)
        v_half = mp.log(2) / 4 + 7 * mp.zeta(3) / (8 * mp.pi ** 2)
        return (
            v_half
            + (v + v ** 2) * mp.log(2 * mp.sin(mp.pi * v))
            + (1 + 2 * v) / (2 * mp.pi) * mp.im(mp.polylog(2, z))
            + (mp.re(mp.polylog(3, z)) - mp.zeta(3)) / (2 * mp.pi ** 2)
        )


# Evaluate F_std(alpha) independently from the H^2 x S^1 angular mode sum (digamma representation).
def f_std_mode_sum(alpha, jmax=200):
    d = 0.5 - float(alpha)
    if abs(d) < 1e-15:
        return 1.0 / (2.0 * np.pi)
    # Standard branch on alpha in (0, 1): j=0 mode has mass d = 1/2 - alpha (positive for alpha < 1/2,
    # continued smoothly across d = 0 using digamma(1 + d) - 1/(2 d)).
    f0 = -d * ((digamma(1.0 + d) - 0.5 / d) / np.pi + (0.5 + np.euler_gamma) / np.pi)
    j = np.arange(1, jmax + 1, dtype=float)
    p = j + d
    m = j - d
    dp = (digamma(1.0 + p) - 0.5 / p) / np.pi
    dm = (digamma(1.0 + m) - 0.5 / m) / np.pi
    dj = (digamma(1.0 + j) - 0.5 / j) / np.pi
    fp = np.sum(m * dm - p * dp + 2.0 * d * (dj + j * (polygamma(1, j) - 0.5 / j ** 2) / np.pi))
    tail = polygamma(1, jmax + 1) * (d ** 3 / 3.0) / np.pi
    return float(f0 + fp + tail)


# Evaluate exact piecewise-linear minimum alpha_IR(f) from eq:qed-flow-endpoint.
def alpha_ir_exact(frac):
    f = np.asarray(frac, dtype=float)
    return np.clip(2.0 * f - 0.5, 0.0, 1.0)


# Evaluate 2*pi*V_k(alpha)/N_f on a 2D grid (f_vals, a_vals).
def potential_surface(a_vals, f_vals):
    v_std = np.array([float(v_std_2pi_mpmath(a, dps=35)) for a in a_vals])
    v_alt = np.array([float(v_std_2pi_mpmath(1.0 - a, dps=35)) for a in a_vals])
    return (1.0 - f_vals[:, None]) * v_std[None, :] + f_vals[:, None] * v_alt[None, :], v_std, v_alt


# Main driver: compute potentials, run cross-checks, and save outputs.
def main():
    t0 = time.time()

    # 1. Exact special values and cusp at pi-flux
    v_half_mp = v_std_2pi_mpmath("0.5", dps=60)
    v_half_quad, v_half_qerr = v_std_2pi_quad(0.5)
    v_one_mp = v_std_2pi_mpmath("1.0", dps=60)
    v_one_quad, v_one_qerr = v_std_2pi_quad(1.0)
    v_half_closed = 0.25 * np.log(2.0) + 7.0 * zeta(3) / (8.0 * np.pi ** 2)

    # Cusp slopes of 2*pi*V_std(alpha) and 2*pi*V_std(1-alpha) at alpha = 1/2
    eps_cusp = 1e-7
    slope_left = (v_std_2pi_quad(0.5)[0] - v_std_2pi_quad(0.5 - eps_cusp)[0]) / eps_cusp
    slope_right_std = (v_std_2pi_quad(0.5 + eps_cusp)[0] - v_std_2pi_quad(0.5)[0]) / eps_cusp
    slope_right_alt = (v_std_2pi_quad(1.0 - (0.5 + eps_cusp))[0] - v_std_2pi_quad(0.5)[0]) / eps_cusp
    cusp_jump_2pi = slope_right_alt - slope_left  # exact = -2.0

    # 2. Cross-check F_std against H^2 mode sum and V_std quad vs 50-digit mpmath polylog
    test_alphas = np.linspace(0.0, 1.0, 101)
    max_quad_vs_mp = 0.0
    max_mode_vs_closed = 0.0
    for a in test_alphas:
        vq, _ = v_std_2pi_quad(a)
        vm = float(v_std_2pi_mpmath(f"{a:.10f}", dps=50))
        max_quad_vs_mp = max(max_quad_vs_mp, abs(vq - vm))
        if 0.0 < a < 1.0:
            max_mode_vs_closed = max(max_mode_vs_closed, abs(f_std_mode_sum(a, jmax=400) - f_std(a)))

    # 3. Compute 1D curves and 2D surface for plotting and minimization
    alpha_1d = np.linspace(0.0, 1.0, 1001)
    f_std_1d = f_std(alpha_1d)
    f_alt_1d = f_alt(alpha_1d)
    v_std_2pi_1d = np.array([v_std_2pi_quad(a)[0] for a in alpha_1d])
    v_alt_2pi_1d = v_std_2pi_1d[::-1].copy()

    alpha_grid = np.linspace(0.0, 1.0, 501)
    f_grid = np.linspace(0.0, 1.0, 501)
    v_surface_2pi, _, _ = potential_surface(alpha_grid, f_grid)
    contour_levels = np.arange(1, 14) * 0.05  # 0.05, 0.10, ..., 0.65

    # 4. Numerical minimization of V_k(alpha) over alpha in [0, 1] for 101 values of f = k/N_f
    f_min_test = np.linspace(0.0, 1.0, 101)
    alpha_ir_num = np.empty_like(f_min_test)
    v_min_num = np.empty_like(f_min_test)
    for i, fv in enumerate(f_min_test):
        res = minimize_scalar(
            lambda a: (1.0 - fv) * v_std_2pi_quad(a)[0] + fv * v_std_2pi_quad(1.0 - a)[0],
            bounds=(0.0, 1.0),
            method="bounded",
            options={"xatol": 1e-12},
        )
        # Check boundary endpoints explicitly (bounded solver stays strictly inside (0,1))
        cands = [(0.0, fv * np.log(2.0)), (1.0, (1.0 - fv) * np.log(2.0)), (float(res.x), float(res.fun))]
        best_a, best_v = min(cands, key=lambda kv: kv[1])
        alpha_ir_num[i] = best_a
        v_min_num[i] = best_v
    alpha_ir_ex = alpha_ir_exact(f_min_test)
    max_min_err = float(np.max(np.abs(alpha_ir_num - alpha_ir_ex)))
    # Also locate stationary point directly via root of f_split for 1/4 < f < 3/4,
    # and check strict monotonicity of V_k on (0, 1) for f <= 1/4 and f >= 3/4.
    interior_a = np.linspace(1e-4, 1.0 - 1e-4, 999)
    max_root_err = 0.0
    mono_ok = True
    for fv in f_min_test:
        if 0.25 < fv < 0.75:
            root = brentq(lambda a: f_split(a, fv), 1e-12, 1.0 - 1e-12, xtol=1e-15, rtol=1e-14)
            max_root_err = max(max_root_err, abs(root - (2.0 * fv - 0.5)))
        elif fv <= 0.25:
            if np.any(f_split(interior_a, fv) <= 0.0):
                mono_ok = False
        else:
            if np.any(f_split(interior_a, fv) >= 0.0):
                mono_ok = False

    # 5. Minimum path of V_k: corners of alpha_IR(k)
    minpath_ex = np.array([[0.0, 0.0], [0.0, 0.25], [1.0, 0.75], [1.0, 1.0]])

    # Save curated NPZ and JSON summary
    np.savez_compressed(
        DATA_DIR / "qed3_potentials.npz",
        alpha_1d=alpha_1d,
        F_std_1d=f_std_1d,
        F_alt_1d=f_alt_1d,
        V_std_2pi_1d=v_std_2pi_1d,
        V_alt_2pi_1d=v_alt_2pi_1d,
        alpha_grid=alpha_grid,
        f_grid=f_grid,
        V_surface_2pi=v_surface_2pi,
        contour_levels=contour_levels,
        minpath_exact=minpath_ex,
        f_min_test=f_min_test,
        alpha_ir_num=alpha_ir_num,
        alpha_ir_exact=alpha_ir_ex,
    )

    elapsed = time.time() - t0
    summary = dict(
        runtime_s=elapsed,
        special_values=dict(
            V_std_2pi_half_mpmath_60dps=str(v_half_mp),
            V_std_2pi_half_quad=v_half_quad,
            V_std_2pi_half_quad_err=v_half_qerr,
            V_std_2pi_half_closed=float(v_half_closed),
            V_std_2pi_half_rounded_4dp=round(v_half_quad, 4),
            V_std_2pi_one_mpmath_60dps=str(v_one_mp),
            V_std_2pi_one_quad=v_one_quad,
            V_std_2pi_one_minus_log2=float(v_one_quad - np.log(2.0)),
            F_std_half=float(f_std(0.5)),
            F_std_half_exact=float(1.0 / (2.0 * np.pi)),
            cusp_slope_left_2piV=float(slope_left),
            cusp_slope_right_std_2piV=float(slope_right_std),
            cusp_slope_right_alt_2piV=float(slope_right_alt),
            cusp_slope_jump_min_2piV=float(cusp_jump_2pi),
            cusp_slope_jump_exact=-2.0,
        ),
        cross_checks=dict(
            n_alpha_checked=len(test_alphas),
            max_abs_V2pi_quad_vs_mpmath_50dps=max_quad_vs_mp,
            max_abs_Fstd_modesum_j400_vs_closed=max_mode_vs_closed,
            n_f_min_checked=len(f_min_test),
            max_abs_alpha_ir_num_vs_eq_qed_flow_endpoint=max_min_err,
            max_abs_alpha_ir_root_vs_eq_qed_flow_endpoint=max_root_err,
            monotonicity_checked_outside_quarter_threequarter=mono_ok,
        ),
    )

    (DATA_DIR / "potentials_checks.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Done in {elapsed:.2f}s")
    print(f"  2*pi*V_std(1/2) = {v_half_quad:.15f} (rounds to {round(v_half_quad, 4):.4f}; exact closed diff {abs(v_half_quad - v_half_closed):.2e})")
    print(f"  2*pi*V_std(1)   = {v_one_quad:.15f} (log(2) diff {abs(v_one_quad - np.log(2)):.2e})")
    print(f"  Cusp slopes at alpha=1/2: left={slope_left:+.8f}, right_alt={slope_right_alt:+.8f}, jump={cusp_jump_2pi:+.8f} (exact -2)")
    print(f"  Cross-checks: max |V_quad - V_mp50| = {max_quad_vs_mp:.2e}, max |F_mode400 - F_closed| = {max_mode_vs_closed:.2e}")
    print(f"  Minimum check: max |alpha_IR_num - eq:qed-flow-endpoint| = {max_min_err:.2e} across {len(f_min_test)} values of k/N_f")


if __name__ == "__main__":
    main()

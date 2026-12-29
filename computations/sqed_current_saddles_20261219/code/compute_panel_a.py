#!/usr/bin/env python3
"""Compute panel (a) of Figure 7 (scalar QED3 homogeneous holonomy current F = dV/dalpha).

Implements the Coleman-Weinberg potential derivatives G(alpha, Sigma) = dV/dSigma and
F(alpha, Sigma) = dV/dalpha per complex scalar flavor and per unit area of H^2 from
eqs. (eq:methods-V), (eq:methods-nu), (eq:sqed-gap) and (eq:harm-mu) of the paper.

Primary deciding numbers (Sigma_*, dF/dalpha at alpha=1/2, extrema of both curves,
and independent cross-checks via direct proper-time integration, digamma series,
Maxwell symmetry, and path independence of log g_*/N_f) are computed in high-precision
mpmath (30 digits, checked against 40 digits). The 401-point curves use cancellation-free
float64 quadrature, verified against 30-digit mpmath on 21 points of (0, 1).

Outputs (in ../data/):
  panel_a_curves.npz   401-point tables on 0 <= alpha <= 1 for critical and tricritical curves
  panel_a_summary.json deciding numbers, error bounds, and cross-checks
"""
import json
import os
import time
from pathlib import Path

import numpy as np
from mpmath import (
    cos,
    cosh,
    exp,
    findroot,
    inf,
    mp,
    mpf,
    pi,
    psi,
    quad as mp_quad,
    sin,
    sinh,
    sqrt,
    tanh,
)
from scipy.integrate import quad as sp_quad
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data"

# --- High-precision mpmath routines -------------------------------------------

# Evaluate cancellation-free trigonometric factors for w^2 = p^2 + Sigma, given delta = a_eff^2 + Sigma.
def trig_factors_mp(p, sigma, alpha, delta=None):
    w2 = p * p + sigma
    if w2 > 0:
        w = sqrt(w2)
        num = sinh(2 * pi * w) / w
        den = 2 * sinh(pi * w) ** 2 + 2 * sin(pi * alpha) ** 2
        return num, den
    if w2 < 0:
        eta = sqrt(-w2)
        num = sin(2 * pi * eta) / eta
        a_eff = min(alpha, 1 - alpha)
        diff = (delta + p * p) / (a_eff + eta) if delta is not None else (a_eff - eta)
        den = 2 * sin(pi * diff) * sin(pi * (a_eff + eta))
        return num, den
    return 2 * pi, 2 * sin(pi * alpha) ** 2


# Build quadrature split points resolving p = sqrt(-Sigma) and the peak near p ~ alpha.
def split_points_mp(alpha, sigma, lam_p):
    a_eff = min(alpha, 1 - alpha)
    pts = [mpf(0), lam_p]
    if sigma < 0:
        pts.append(sqrt(-sigma))
    if a_eff > 0:
        for mult in (mpf("0.5"), mpf("1"), mpf("2")):
            pt = mult * a_eff
            if pt < lam_p:
                pts.append(pt)
    for fixed in (mpf("0.5"), mpf("1"), mpf("4")):
        if fixed < lam_p:
            pts.append(fixed)
    return sorted(set(pts))


# Compute gap function G(alpha, Sigma) = dV/dSigma in mpmath with analytic algebraic tail.
def gap_G_mp(alpha, sigma, lam_p=mpf(28), delta=None):
    alpha, sigma, lam_p = mpf(alpha), mpf(sigma), mpf(lam_p)

    def integrand(p):
        if p == 0:
            return mpf(0) if (sigma == 0 and (alpha == 0 or alpha == 1)) else -mpf(1)
        num, den = trig_factors_mp(p, sigma, alpha, delta=delta)
        return p * tanh(pi * p) * num / den - 1

    pts = split_points_mp(alpha, sigma, lam_p)
    body = mp_quad(integrand, pts)
    tail = lam_p - sqrt(lam_p * lam_p + sigma)
    return (body + tail) / 2


# Compute holonomy current F(alpha, Sigma) = dV/dalpha in mpmath.
def current_F_mp(alpha, sigma, lam_p=mpf(28), delta=None):
    alpha, sigma, lam_p = mpf(alpha), mpf(sigma), mpf(lam_p)
    s2a = sin(2 * pi * alpha)
    if s2a == 0:
        return mpf(0)

    def integrand(p):
        _, den = trig_factors_mp(p, sigma, alpha, delta=delta)
        return p * tanh(pi * p) * s2a / den

    pts = split_points_mp(alpha, sigma, lam_p)
    return mp_quad(integrand, pts)


# Compute partial derivative dF/dalpha at fixed Sigma in mpmath.
def dF_dalpha_fixed_sigma_mp(alpha, sigma, lam_p=mpf(28), delta=None):
    alpha, sigma, lam_p = mpf(alpha), mpf(sigma), mpf(lam_p)
    s2a = sin(2 * pi * alpha)
    c2a = cos(2 * pi * alpha)

    def integrand(p):
        _, den = trig_factors_mp(p, sigma, alpha, delta=delta)
        return p * tanh(pi * p) * (2 * pi * c2a / den - 2 * pi * s2a * s2a / (den * den))

    pts = split_points_mp(alpha, sigma, lam_p)
    return mp_quad(integrand, pts)


# Compute partial derivative dF/dSigma = dG/dalpha = d^2V/(dalpha dSigma) in mpmath.
def dF_dsigma_mp(alpha, sigma, lam_p=mpf(28), delta=None):
    alpha, sigma, lam_p = mpf(alpha), mpf(sigma), mpf(lam_p)
    s2a = sin(2 * pi * alpha)
    if s2a == 0:
        return mpf(0)

    def integrand(p):
        num, den = trig_factors_mp(p, sigma, alpha, delta=delta)
        return -pi * p * tanh(pi * p) * s2a * num / (den * den)

    pts = split_points_mp(alpha, sigma, lam_p)
    return mp_quad(integrand, pts)


# Compute partial derivative dG/dSigma = d^2V/dSigma^2 in mpmath.
def dG_dsigma_mp(alpha, sigma, lam_p=mpf(28), delta=None):
    alpha, sigma, lam_p = mpf(alpha), mpf(sigma), mpf(lam_p)

    def integrand(p):
        w2 = p * p + sigma
        num, den = trig_factors_mp(p, sigma, alpha, delta=delta)
        if w2 > 0:
            w = sqrt(w2)
            ch = cosh(2 * pi * w)
            dnum = (2 * pi * ch - num) / (2 * w2)
        elif w2 < 0:
            eta = sqrt(-w2)
            ch = cos(2 * pi * eta)
            dnum = (2 * pi * ch - num) / (2 * w2)
        else:
            dnum = (2 * pi) ** 3 / 12
        dden = pi * num
        return p * tanh(pi * p) * (dnum / den - num * dden / (den * den))

    pts = split_points_mp(alpha, sigma, lam_p)
    body = mp_quad(integrand, pts)
    tail = -mpf(1) / (2 * sqrt(lam_p * lam_p + sigma))
    return (body + tail) / 2


# Solve G(alpha, Sigma) = 0 for Sigma in (-a_eff^2, 0] via delta = a_eff^2 + Sigma > 0.
def solve_sigma_mp(alpha, lam_p=mpf(28), tol=mpf("1e-22")):
    alpha = mpf(alpha)
    a_eff = min(alpha, 1 - alpha)
    if a_eff <= 0:
        return mpf(0), mpf(0)
    a2 = a_eff * a_eff
    d_lo = a2 * mpf("1e-4")
    while gap_G_mp(a_eff, d_lo - a2, lam_p=lam_p, delta=d_lo) <= 0:
        d_lo *= mpf("1e-4")
        if d_lo < mpf("1e-80"):
            raise RuntimeError(f"Failed to bracket root at alpha={alpha}")
    delta_root = findroot(
        lambda d: gap_G_mp(a_eff, d - a2, lam_p=lam_p, delta=d),
        (d_lo, a2),
        solver="anderson",
        tol=tol,
    )
    return delta_root - a2, delta_root


# Compute total derivative dF_crit/dalpha along G(alpha, Sigma(alpha)) = 0 in mpmath.
def dF_crit_dalpha_mp(alpha, sigma, delta, lam_p=mpf(28)):
    f_a = dF_dalpha_fixed_sigma_mp(alpha, sigma, lam_p=lam_p, delta=delta)
    f_s = dF_dsigma_mp(alpha, sigma, lam_p=lam_p, delta=delta)
    if f_s == 0:
        return f_a
    g_s = dG_dsigma_mp(alpha, sigma, lam_p=lam_p, delta=delta)
    return f_a - (f_s * f_s) / g_s


# --- Fast float64 routines for dense tables (verified against 30-digit mpmath) -

# Evaluate cancellation-free trigonometric factors in float64 given delta = a_eff^2 + Sigma.
def trig_factors_f64(p, sigma, alpha, delta=None):
    w2 = p * p + sigma
    if w2 > 0.0:
        w = np.sqrt(w2)
        if w > 30.0:
            return 0.0, 0.0
        sh_pi = np.sinh(np.pi * w)
        sa = np.sin(np.pi * alpha)
        num = np.sinh(2.0 * np.pi * w) / w
        den = 2.0 * sh_pi * sh_pi + 2.0 * sa * sa
        return num, den
    if w2 < 0.0:
        eta = np.sqrt(-w2)
        a_eff = min(alpha, 1.0 - alpha)
        diff = (delta + p * p) / (a_eff + eta) if delta is not None else (a_eff - eta)
        num = np.sin(2.0 * np.pi * eta) / eta
        den = 2.0 * np.sin(np.pi * diff) * np.sin(np.pi * (a_eff + eta))
        return num, den
    sa = np.sin(np.pi * alpha)
    return 2.0 * np.pi, 2.0 * sa * sa


# Compute gap function G(alpha, Sigma) in float64 with analytic tail above L=24.
def gap_G_f64(alpha, sigma, delta=None, lam_p=24.0):
    a_eff = min(alpha, 1.0 - alpha)

    def integrand(p):
        if p == 0.0:
            return 0.0 if (sigma == 0.0 and a_eff == 0.0) else -1.0
        num, den = trig_factors_f64(p, sigma, alpha, delta=delta)
        return p * np.tanh(np.pi * p) * num / den - 1.0

    pts = [x for x in (0.5 * a_eff, a_eff, 2.0 * a_eff, 0.5, 1.0, 4.0) if 0.0 < x < lam_p]
    if sigma < 0.0:
        pts.append(np.sqrt(-sigma))
    pts = sorted(set(pts))
    body, _ = sp_quad(integrand, 0.0, lam_p, points=pts, epsabs=1e-14, epsrel=1e-13, limit=200)
    tail = lam_p - np.sqrt(lam_p * lam_p + sigma)
    return 0.5 * (body + tail)


# Compute holonomy current F(alpha, Sigma) in float64.
def current_F_f64(alpha, sigma, delta=None, lam_p=24.0):
    a_eff = min(alpha, 1.0 - alpha)
    if a_eff <= 0.0 or abs(alpha - 0.5) < 1e-15:
        return 0.0
    s2a = np.sin(2.0 * np.pi * alpha)

    def integrand(p):
        _, den = trig_factors_f64(p, sigma, alpha, delta=delta)
        return p * np.tanh(np.pi * p) * s2a / den

    pts = [x for x in (0.5 * a_eff, a_eff, 2.0 * a_eff, 0.5, 1.0, 4.0) if 0.0 < x < lam_p]
    if sigma < 0.0:
        pts.append(np.sqrt(-sigma))
    pts = sorted(set(pts))
    val, _ = sp_quad(integrand, 0.0, lam_p, points=pts, epsabs=1e-14, epsrel=1e-13, limit=200)
    return val


# Solve G(alpha, Sigma) = 0 in float64 via delta = a_eff^2 + Sigma.
def solve_sigma_f64(alpha):
    a_eff = min(alpha, 1.0 - alpha)
    if a_eff <= 0.0:
        return 0.0, 0.0
    a2 = a_eff * a_eff
    d_lo = a2 * 1e-4
    while gap_G_f64(a_eff, d_lo - a2, delta=d_lo) <= 0.0:
        d_lo *= 1e-4
        if d_lo < 1e-300:
            raise RuntimeError(f"Failed to bracket float64 root at alpha={alpha}")
    d_root = brentq(lambda d: gap_G_f64(a_eff, d - a2, delta=d), d_lo, a2, xtol=1e-15, rtol=1e-14)
    return d_root - a2, d_root


# --- Independent proper-time and digamma cross-checks -------------------------

# Independent proper-time heat kernel on H^2 (two cancellation-free branches at s=1).
def heat_kernel_h2(s):
    s = mpf(s)
    if s < mpf(1):
        # Split tanh(pi p) = 1 - 2/(e^{2 pi p}+1): exact 1/(4 pi s) pole plus e^{-2 pi p} tail.
        rem = mp_quad(lambda p: p * exp(-s * p * p) / (exp(2 * pi * p) + 1), [0, 2, 12])
        return 1 / (4 * pi * s) - rem / pi
    # For s >= 1, direct Gaussian-damped integral has zero cancellation.
    pmax = 10 / sqrt(s)
    return mp_quad(lambda p: p * tanh(pi * p) * exp(-s * p * p), [0, pmax / 4, pmax]) / (2 * pi)


# Independent Jacobi theta sum over angular modes m in Z.
def theta_sum(s, alpha, weighted=False):
    s, alpha = mpf(s), mpf(alpha)
    if s > mpf("0.5"):
        total = mpf(0)
        mmax = int(12 / sqrt(s)) + 4
        for m in range(-mmax, mmax + 1):
            x = m - alpha
            total += (x if weighted else 1) * exp(-s * x * x)
        return total
    pref = sqrt(pi / s)
    if not weighted:
        total = mpf(1)
        k = 1
        while True:
            ex = exp(-pi * pi * k * k / s)
            total += 2 * ex * cos(2 * pi * k * alpha)
            if ex < mpf(10) ** (-mp.dps - 2):
                break
            k += 1
        return pref * total
    total = mpf(0)
    k = 1
    while True:
        ex = exp(-pi * pi * k * k / s)
        total += -4 * pi * k * ex * sin(2 * pi * k * alpha)
        if ex < mpf(10) ** (-mp.dps - 2):
            break
        k += 1
    return pref * total / (2 * s)


# Independent direct proper-time evaluation of G(alpha, Sigma), using s = 1/u^2 on [10, inf).
def gap_direct_proper_time(alpha, sigma, dps=14):
    with mp.workdps(dps):
        alpha, sigma = mpf(alpha), mpf(sigma)
        f = lambda s: heat_kernel_h2(s) * (exp(-s * sigma) * theta_sum(s, alpha) - theta_sum(s, 0))
        body = mp_quad(f, [0, mpf("0.05"), mpf("0.5"), 2, 10])
        # Change variable s = 1/u^2, ds = -2 du/u^3 to integrate the s^{-3/2} tail smoothly to u = 0.
        def f_tail(u):
            if u == 0:
                return mpf(0)
            s = 1 / (u * u)
            return (2 / (u * u * u)) * f(s)

        tail = mp_quad(f_tail, [0, 1 / sqrt(mpf(10))])
        return body + tail


# Independent direct proper-time evaluation of F(alpha, Sigma), using s = 1/u^2 on [10, inf).
def force_direct_proper_time(alpha, sigma, dps=14):
    with mp.workdps(dps):
        alpha, sigma = mpf(alpha), mpf(sigma)
        f = lambda s: -2 * heat_kernel_h2(s) * exp(-s * sigma) * theta_sum(s, alpha, weighted=True)
        body = mp_quad(f, [0, mpf("0.05"), mpf("0.5"), 2, 10])

        def f_tail(u):
            if u == 0:
                return mpf(0)
            s = 1 / (u * u)
            return (2 / (u * u * u)) * f(s)

        tail = mp_quad(f_tail, [0, 1 / sqrt(mpf(10))])
        return body + tail


# Independent digamma series for G(1/2, Sigma) from eq:sqed-gap with gauge-invariant cutoff.
def gap_half_digamma_series(sigma, nmax=8000):
    mu2 = mpf(1) / 4 + mpf(sigma)
    total = mpf(0)
    for n in range(nmax):
        total += psi(0, n + 1) - psi(0, mpf(1) / 2 + sqrt(n * (n + 1) + mu2))
    c = (mpf(1) / 4 - mu2) / 2
    tail = c / mpf(nmax)
    return -1 / (2 * pi) + (total + tail) / pi


# Main driver computing the tables, deciding numbers, and independent checks.
def main():
    t0 = time.time()
    mp.dps = 30
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Precision & cutoff convergence at alpha = 1/2
    sigma_star, delta_star = solve_sigma_mp(mpf("0.5"), lam_p=mpf(28), tol=mpf("1e-25"))
    dF_crit_half = dF_dalpha_fixed_sigma_mp(mpf("0.5"), sigma_star, lam_p=mpf(28), delta=delta_star)
    dF_tricrit_half = dF_dalpha_fixed_sigma_mp(mpf("0.5"), mpf(0), lam_p=mpf(28))
    dF_tricrit_exact = -1 / (2 * pi)

    with mp.workdps(40):
        sigma_star_40, delta_star_40 = solve_sigma_mp(mpf("0.5"), lam_p=mpf(36), tol=mpf("1e-32"))
        dF_crit_half_40 = dF_dalpha_fixed_sigma_mp(mpf("0.5"), sigma_star_40, lam_p=mpf(36), delta=delta_star_40)
    with mp.workdps(20):
        sigma_star_20, delta_star_20 = solve_sigma_mp(mpf("0.5"), lam_p=mpf(20), tol=mpf("1e-16"))
        dF_crit_half_20 = dF_dalpha_fixed_sigma_mp(mpf("0.5"), sigma_star_20, lam_p=mpf(20), delta=delta_star_20)

    # Central finite-difference check of dF_crit/dalpha including Sigma(alpha) variation
    fd_checks = {}
    for h_str in ("1e-4", "1e-5", "1e-6"):
        h = mpf(h_str)
        sp, dp = solve_sigma_mp(mpf("0.5") + h, lam_p=mpf(28), tol=mpf("1e-24"))
        sm, dm = solve_sigma_mp(mpf("0.5") - h, lam_p=mpf(28), tol=mpf("1e-24"))
        fp = current_F_mp(mpf("0.5") + h, sp, lam_p=mpf(28), delta=dp)
        fm = current_F_mp(mpf("0.5") - h, sm, lam_p=mpf(28), delta=dm)
        dF_fd = (fp - fm) / (2 * h)
        fd_checks[h_str] = {
            "dF_fd": float(dF_fd),
            "diff_from_analytic": float(dF_fd - dF_crit_half),
            "sigma_diff_sym": float(sp - sm),
        }

    # 2. Independent cross-checks (proper time, digamma series, Maxwell symmetry, log g_*)
    pt_checks = []
    for a_val in (0.1, 0.25, 0.4, 0.5):
        a = mpf(str(a_val))
        s, dl = solve_sigma_mp(a)
        g_int = gap_G_mp(a, s, delta=dl)
        f_int = current_F_mp(a, s, delta=dl)
        g_pt = gap_direct_proper_time(a, s, dps=14)
        f_pt = force_direct_proper_time(a, s, dps=14)
        f_tri_int = current_F_mp(a, 0)
        f_tri_pt = force_direct_proper_time(a, 0, dps=14)
        pt_checks.append(
            {
                "alpha": a_val,
                "sigma": float(s),
                "G_poisson": float(g_int),
                "G_proper_time": float(g_pt),
                "G_diff": float(g_int - g_pt),
                "F_crit_poisson": float(f_int),
                "F_crit_proper_time": float(f_pt),
                "F_crit_diff": float(f_int - f_pt),
                "F_tricrit_poisson": float(f_tri_int),
                "F_tricrit_proper_time": float(f_tri_pt),
                "F_tricrit_diff": float(f_tri_int - f_tri_pt),
            }
        )

    g_digamma_4k = gap_half_digamma_series(sigma_star, nmax=4000)
    g_digamma_8k = gap_half_digamma_series(sigma_star, nmax=8000)
    # Leading remainder after the O(1/N) tail is O(1/N^3), so 8*g(2N) - g(N) cancels it.
    g_digamma_richardson = (8 * g_digamma_8k - g_digamma_4k) / 7

    a_mx = mpf("0.25")
    s_mx, d_mx = solve_sigma_mp(a_mx)
    h_mx = mpf("1e-7")
    dG_da_fd = (
        gap_G_mp(a_mx + h_mx, s_mx, delta=(a_mx + h_mx) ** 2 + s_mx)
        - gap_G_mp(a_mx - h_mx, s_mx, delta=(a_mx - h_mx) ** 2 + s_mx)
    ) / (2 * h_mx)
    dF_ds_an = dF_dsigma_mp(a_mx, s_mx, delta=d_mx)

    # Path independence of log g_*/N_f = 2 pi [V(1/2, Sigma_*) - V(0, 0)]
    V_gap_path, err_gap_path = sp_quad(lambda a: current_F_f64(a, *solve_sigma_f64(a)), 0.0, 0.5, epsabs=1e-13, epsrel=1e-12)
    V_leg1, _ = sp_quad(lambda a: current_F_f64(a, 0.0), 0.0, 0.5, epsabs=1e-13, epsrel=1e-12)
    V_leg2, _ = sp_quad(lambda s: -gap_G_f64(0.5, s, delta=0.25 + s), float(sigma_star), 0.0, epsabs=1e-13, epsrel=1e-12)
    logg_gap = 2.0 * np.pi * V_gap_path
    logg_two_leg = 2.0 * np.pi * (V_leg1 + V_leg2)

    # 3. Extrema of both curves in 30-digit mpmath (checked against 36-digit)
    def dF_crit_at(a):
        s, dl = solve_sigma_mp(a)
        return dF_crit_dalpha_mp(a, s, dl)

    alpha_max_crit = findroot(dF_crit_at, (mpf("0.28"), mpf("0.32")), solver="anderson", tol=mpf("1e-22"))
    sigma_at_max_crit, delta_at_max_crit = solve_sigma_mp(alpha_max_crit)
    F_max_crit = current_F_mp(alpha_max_crit, sigma_at_max_crit, delta=delta_at_max_crit)

    alpha_max_tricrit = findroot(
        lambda a: dF_dalpha_fixed_sigma_mp(a, mpf(0)),
        (mpf("0.18"), mpf("0.22")),
        solver="anderson",
        tol=mpf("1e-22"),
    )
    F_max_tricrit = current_F_mp(alpha_max_tricrit, mpf(0))

    with mp.workdps(36):
        def dF_crit_at_36(a):
            s, dl = solve_sigma_mp(a, lam_p=mpf(34), tol=mpf("1e-28"))
            return dF_crit_dalpha_mp(a, s, dl, lam_p=mpf(34))

        a_mc_36 = findroot(
            dF_crit_at_36,
            (alpha_max_crit - mpf("1e-10"), alpha_max_crit + mpf("1e-10")),
            solver="anderson",
            tol=mpf("1e-28"),
        )
        s_mc_36, d_mc_36 = solve_sigma_mp(a_mc_36, lam_p=mpf(34), tol=mpf("1e-28"))
        F_mc_36 = current_F_mp(a_mc_36, s_mc_36, lam_p=mpf(34), delta=d_mc_36)

        a_mt_36 = findroot(
            lambda a: dF_dalpha_fixed_sigma_mp(a, mpf(0), lam_p=mpf(34)),
            (alpha_max_tricrit - mpf("1e-10"), alpha_max_tricrit + mpf("1e-10")),
            solver="anderson",
            tol=mpf("1e-28"),
        )
        F_mt_36 = current_F_mp(a_mt_36, mpf(0), lam_p=mpf(34))

    # 4. Dense 401-point table on 0 <= alpha <= 1 in float64, checked against 30-digit mpmath on 21 points
    n_grid = 401
    alphas_grid = np.linspace(0.0, 1.0, n_grid)
    sigma_crit_grid = np.zeros(n_grid)
    F_crit_grid = np.zeros(n_grid)
    F_tricrit_grid = np.zeros(n_grid)
    for i, a in enumerate(alphas_grid):
        if i == 0 or i == n_grid - 1:
            continue
        if i == (n_grid - 1) // 2:
            sigma_crit_grid[i] = float(sigma_star)
            continue
        sm, dm = solve_sigma_f64(float(a))
        sigma_crit_grid[i] = sm
        F_crit_grid[i] = current_F_f64(float(a), sm, delta=dm)
        F_tricrit_grid[i] = current_F_f64(float(a), 0.0)

    # Cross-check float64 table against 30-digit mpmath on 21 interior points (including near endpoints)
    check_indices = [1, 4, 10, 20, 40, 60, 80, 100, 120, 140, 160, 180, 196, 204, 240, 280, 320, 360, 380, 396, 399]
    f64_vs_mp_crit = 0.0
    f64_vs_mp_tricrit = 0.0
    f64_vs_mp_sigma = 0.0
    for idx in check_indices:
        am = mpf(repr(float(alphas_grid[idx])))
        sm, dm = solve_sigma_mp(am)
        fc = current_F_mp(am, sm, delta=dm)
        ft = current_F_mp(am, mpf(0))
        f64_vs_mp_sigma = max(f64_vs_mp_sigma, abs(sigma_crit_grid[idx] - float(sm)))
        f64_vs_mp_crit = max(f64_vs_mp_crit, abs(F_crit_grid[idx] - float(fc)))
        f64_vs_mp_tricrit = max(f64_vs_mp_tricrit, abs(F_tricrit_grid[idx] - float(ft)))

    c_pi_crit_err = float(np.max(np.abs(F_crit_grid + F_crit_grid[::-1])))
    c_pi_tricrit_err = float(np.max(np.abs(F_tricrit_grid + F_tricrit_grid[::-1])))
    c_pi_sigma_err = float(np.max(np.abs(sigma_crit_grid - sigma_crit_grid[::-1])))

    # 5. Slope at small alpha, F'(0+) = pi/8
    slope_zero_exact = float(np.pi / 8.0)
    slope_zero_crit_num = float(F_crit_grid[1] / alphas_grid[1])
    slope_zero_tricrit_num = float(F_tricrit_grid[1] / alphas_grid[1])

    # Closed-form check for tricritical curve: F(alpha, 0) = (1 - 2 alpha)^2 / 8 * tan(pi alpha)
    F_tricrit_closed = np.where(
        np.abs(alphas_grid - 0.5) < 1e-15,
        0.0,
        (1.0 - 2.0 * alphas_grid) ** 2 / 8.0 * np.tan(np.pi * alphas_grid),
    )
    tricrit_closed_max_err = float(np.max(np.abs(F_tricrit_grid - F_tricrit_closed)))

    # Save curated data
    np.savez(
        DATA_DIR / "panel_a_curves.npz",
        alpha=alphas_grid,
        sigma_crit=sigma_crit_grid,
        F_crit=F_crit_grid,
        F_tricrit=F_tricrit_grid,
        sigma_star=float(sigma_star),
        dF_crit_half=float(dF_crit_half),
        dF_tricrit_half=float(dF_tricrit_half),
        alpha_max_crit=float(alpha_max_crit),
        F_max_crit=float(F_max_crit),
        alpha_max_tricrit=float(alpha_max_tricrit),
        F_max_tricrit=float(F_max_tricrit),
    )

    summary = {
        "runtime_seconds": round(time.time() - t0, 2),
        "normalization": {
            "V": "Coleman-Weinberg effective action per complex scalar flavor per unit area of H^2 (eq:methods-V)",
            "F": "F = dV/dalpha, without factor of 2*pi; log g / N_f = 2*pi*(V - V_0) from vol(H^2) = -2*pi",
            "G": "G = dV/dSigma, bulk counterterm subtracted so G(0, 0) = 0",
        },
        "half_flux": {
            "sigma_star": str(mp.nstr(sigma_star, 20)),
            "sigma_star_float": float(sigma_star),
            "sigma_star_dps_diff_30_40": float(abs(sigma_star - sigma_star_40)),
            "sigma_star_dps_diff_20_30": float(abs(sigma_star - sigma_star_20)),
            "dF_dalpha_crit": str(mp.nstr(dF_crit_half, 20)),
            "dF_dalpha_crit_float": float(dF_crit_half),
            "dF_dalpha_crit_dps_diff_30_40": float(abs(dF_crit_half - dF_crit_half_40)),
            "dF_dalpha_crit_dps_diff_20_30": float(abs(dF_crit_half - dF_crit_half_20)),
            "dF_dalpha_tricrit": str(mp.nstr(dF_tricrit_half, 20)),
            "dF_dalpha_tricrit_float": float(dF_tricrit_half),
            "dF_dalpha_tricrit_exact_minus_1_over_2pi": float(dF_tricrit_exact),
            "dF_dalpha_tricrit_diff_exact": float(abs(dF_tricrit_half - dF_tricrit_exact)),
            "finite_difference_checks": fd_checks,
        },
        "extrema": {
            "critical_max_alpha": str(mp.nstr(alpha_max_crit, 18)),
            "critical_max_alpha_float": float(alpha_max_crit),
            "critical_max_sigma": float(sigma_at_max_crit),
            "critical_max_F": str(mp.nstr(F_max_crit, 18)),
            "critical_max_F_float": float(F_max_crit),
            "critical_min_alpha_float": float(1 - alpha_max_crit),
            "critical_min_F_float": float(-F_max_crit),
            "critical_extrema_dps_diff_alpha": float(abs(alpha_max_crit - a_mc_36)),
            "critical_extrema_dps_diff_F": float(abs(F_max_crit - F_mc_36)),
            "tricritical_max_alpha": str(mp.nstr(alpha_max_tricrit, 18)),
            "tricritical_max_alpha_float": float(alpha_max_tricrit),
            "tricritical_max_F": str(mp.nstr(F_max_tricrit, 18)),
            "tricritical_max_F_float": float(F_max_tricrit),
            "tricritical_min_alpha_float": float(1 - alpha_max_tricrit),
            "tricritical_min_F_float": float(-F_max_tricrit),
            "tricritical_extrema_dps_diff_alpha": float(abs(alpha_max_tricrit - a_mt_36)),
            "tricritical_extrema_dps_diff_F": float(abs(F_max_tricrit - F_mt_36)),
        },
        "cross_checks": {
            "G_0_0": float(gap_G_mp(0, 0)),
            "slope_at_zero_exact_pi_over_8": slope_zero_exact,
            "slope_at_zero_crit_alpha_0.0025": slope_zero_crit_num,
            "slope_at_zero_tricrit_alpha_0.0025": slope_zero_tricrit_num,
            "tricritical_closed_form_max_err_401pts": tricrit_closed_max_err,
            "float64_vs_mpmath30_21pts": {
                "max_abs_sigma": f64_vs_mp_sigma,
                "max_abs_F_crit": f64_vs_mp_crit,
                "max_abs_F_tricrit": f64_vs_mp_tricrit,
            },
            "proper_time_checks": pt_checks,
            "digamma_series_at_sigma_star": {
                "nmax_4000": float(g_digamma_4k),
                "nmax_8000": float(g_digamma_8k),
                "richardson": float(g_digamma_richardson),
            },
            "maxwell_symmetry_alpha_0.25": {
                "dF_dSigma_analytic": float(dF_ds_an),
                "dG_dalpha_fd": float(dG_da_fd),
                "diff": float(abs(dF_ds_an - dG_da_fd)),
            },
            "log_g_star_per_Nf": {
                "gap_path": logg_gap,
                "gap_path_quad_err": float(2.0 * np.pi * err_gap_path),
                "two_leg_path": logg_two_leg,
                "path_diff": float(abs(logg_gap - logg_two_leg)),
                "leg1_free_scalar": float(2.0 * np.pi * V_leg1),
                "leg2_sigma": float(2.0 * np.pi * V_leg2),
                "paper_eq_sqed_saddle": 0.1617,
            },
            "C_pi_symmetry_grid_401": {
                "max_abs_F_crit_sum": c_pi_crit_err,
                "max_abs_F_tricrit_sum": c_pi_tricrit_err,
                "max_abs_sigma_diff": c_pi_sigma_err,
            },
        },
    }

    with open(DATA_DIR / "panel_a_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

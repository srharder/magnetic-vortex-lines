#!/usr/bin/env python3
"""Diagonal blocks of the second variation on the UV lattice (same formulas as UVLattice.raw, restricted to the
requested block), and a Newton iteration for Sigma alone at fixed gauge profile.  At a C-symmetric half-flux profile
the (Sigma, a) cross block vanishes channel pair by channel pair (m <-> 1 - m), so the reduced Hessian equals the
(a, a) block; check_cross_block() verifies this on a given lattice."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

from ff_common import NonPositiveMode


def block_hessian(lat, state, block="aa"):
    ns, na = lat.ns, lat.na
    sig, gau = lat.fields(state)
    d2 = lat.d ** 2
    if block == "aa":
        n, B, supp = na, lat.Ba, lat.supp_a
    elif block == "ss":
        n, B, supp = ns, lat.Bs, lat.supp_s
    else:
        raise ValueError(block)
    H = np.zeros((n, n))
    for m, alt, w in lat.terms:
        e, U = lat.spectrum(m, sig, gau, alt)
        first = -2 / lat.dp * np.sin(lat.dp * (m - gau))
        vfield = d2 * first if block == "aa" else d2
        ne = e.size
        V = np.empty((n, ne, ne))
        for k in range(n):
            idx = supp[k]
            v = vfield[idx] * B[idx, k]
            V[k] = (U[idx] * v[:, None]).T @ U[idx]
        Wt = -1 / (2 * e[:, None] * e[None, :] * (e[:, None] + e[None, :]))
        flat = V.reshape(n, -1)
        H += w * (flat * Wt.ravel()) @ flat.T
        if block == "aa":
            local = (U * U) @ (1 / (2 * e))
            H += w * B.T @ ((2 * np.cos(lat.dp * (m - gau)) * d2 * local)[:, None] * B)
    if block == "aa" and lat.lam is not None:
        H += lat.HM
    if block == "ss" and lat.u is not None:
        H += lat.HQ
    return (H + H.T) / 2


def aa_spectrum(lat, state, k=10):
    Haa = block_hessian(lat, state, "aa")
    return eigh(Haa, lat.mass_a, eigvals_only=True)[:k]


def newton_sigma_fast(lat, xs0, a_state, tol=1e-9, max_iter=40):
    """Relax Sigma at fixed gauge coefficients with the (Sigma, Sigma) block only."""
    ns = lat.ns
    x = np.r_[xs0, a_state]
    raw = lat.raw(x)
    for it in range(max_iter):
        g = raw["gradient"][:ns]
        gn = float(np.linalg.norm(lat.preconditioned_force(raw["gradient"])[:ns]))
        if gn < tol:
            return x, raw, True, it
        Hss = block_hessian(lat, x, "ss")
        step = -np.linalg.solve(Hss, g)
        lam = 1.0
        while lam > 1e-3:
            try:
                trial = lat.raw(x + lam * np.r_[step, np.zeros(lat.na)])
            except NonPositiveMode:
                lam *= 0.5
                continue
            if np.linalg.norm(lat.preconditioned_force(trial["gradient"])[:ns]) < gn or lam < 0.02:
                x = x + lam * np.r_[step, np.zeros(lat.na)]
                raw = trial
                break
            lam *= 0.5
    return x, raw, False, max_iter


def check_cross_block(lat, state):
    """max |H_sa| / max |H_aa| from the full Hessian, and the reduced-Hessian vs (a,a)-block eigenvalues."""
    raw = lat.raw(state, hessian=True)
    H = raw["hessian"]
    ns = lat.ns
    red, ss = lat.reduced_hessian(H)
    ev_red = eigh(red, lat.mass_a, eigvals_only=True)[:6]
    ev_aa = eigh(H[ns:, ns:], lat.mass_a, eigvals_only=True)[:6]
    return float(np.max(abs(H[:ns, ns:])) / np.max(abs(H[ns:, ns:]))), ev_red, ev_aa


def newton_fast(lat, x0, tol=1e-9, max_iter=60, verbose=False):
    """Same iteration and acceptance rule as uv_lattice.newton, but line-search trials are evaluated without the
    Hessian (the Hessian is rebuilt only at accepted points)."""
    x = x0.copy()
    raw = lat.raw(x, hessian=True)
    history = []
    for it in range(max_iter):
        g = raw["gradient"]
        gn = float(np.linalg.norm(lat.preconditioned_force(g)))
        history.append(gn)
        if verbose:
            print(f"  it {it:2d} |F| = {gn:.3e} E = {raw['action']:.10f}", flush=True)
        if gn < tol:
            return x, raw, True, it, history
        try:
            step = -np.linalg.solve(raw["hessian"], g)
        except np.linalg.LinAlgError:
            step = -lat.preconditioned_force(g)
        lam, accepted = 1.0, False
        while lam > 1e-3:
            try:
                trial = lat.raw(x + lam * step)
            except NonPositiveMode:
                lam *= 0.5
                continue
            if np.linalg.norm(lat.preconditioned_force(trial["gradient"])) < gn * (1 - 0.05 * lam) or lam < 0.02:
                x = x + lam * step
                raw = lat.raw(x, hessian=True)
                accepted = True
                break
            lam *= 0.5
        if not accepted:
            return x, raw, False, it, history
    return x, raw, False, max_iter, history


def newton_sigma_full(lat, xs0, a_state, tol=1e-9, max_iter=60):
    """Relax Sigma at fixed gauge coefficients (ss block), returning raw with the full Hessian for the stability
    analysis (same acceptance rule as run_saddles.newton_sigma)."""
    x, raw, ok, it = newton_sigma_fast(lat, xs0, a_state, tol=tol, max_iter=max_iter)
    raw = lat.raw(x, hessian=True)
    return x, raw, ok, it

#!/usr/bin/env python3
"""4-component Nambu-Dirac matrix Riccati / Redheffer-scattering radial solver for large-N_f HYQED.

Generalizes computations/qedgn_radial_flows_20261213/code/radial.py from a 2-component neutral-mass Dirac
fermion to a 4-component Yukawa pair (psi_1, C bar{psi}_2^T) coupled to:
  - dynamical holonomy a(x) = a_varphi(r)
  - charge-2 pairing field Phi(r, varphi) = (s(x) / r) exp(i w varphi), integer winding w in Z (c = w - 1 at pi flux)
  - real electrostatic potential U(x) = r A_0(r) (Euclidean a_tau = -i A_0)
in logarithmic radial coordinate x = log(y^2 r), units y^2 = 1, leading order in 1/N_f.

Equations per Dirac flavor (N_f = 2N, matching eq:hyqed-L, eq:hyqed-radial, eq:hyqed-gap and qedgn radial.py eq.(1)):
  0 = F - (2 pi / (lam r)) (D^2 - 2 D) a
  0 = G + 2 pi M r s + (2 pi / r) [ -(D - 1)^2 s + (w - 2 a)^2 s + 2 quart s^3 ]
  0 = Q + (2 pi / (lam r)) (D - 1)^2 U
where D = d/dx, lam = lambda/y^2, quart = lambda_4/y^2, M = (m_Phi^2 - m_c^2)/y^2 (critical M = 0).
Here F = dV_flavor/da, G = dV_flavor/ds (= s g_c(s) at constant s, a=1/2), Q = 2 pi r^2 * (electric charge density per flavor).
(Note: G_here = +dV_pair/(2 ds) * 2 pi? Specifically, at a=1/2, w=1, constant s: G = s g_0(s), so G(s_0) = 0 with
s_0 = 0.3135855777, and for the paired core at s=0+, G = -1/(2 pi), matching qedgn radial.py with S_GN = -s_HYQED.)

All channel loops are compiled with Numba (C-speed, overflow-free Redheffer scattering-matrix composition).
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

from functools import lru_cache
import numpy as np
from numpy import pi
from numba import njit
from scipy.interpolate import CubicSpline
from scipy.linalg import solve
from scipy.special import digamma, polygamma


# ---------------------------------------------------------------------------- analytic H^2 helpers & calibration
def _D(q):
    """(psi(1 + q) - 1/(2 q)) / pi for q > 0."""
    return (digamma(1.0 + q) - 0.5 / q) / pi


def _f(q):
    """(q psi(1 + q) - 1/2) / pi = q * _D(q) for q > 0."""
    return (q * digamma(1.0 + q) - 0.5) / pi


@njit(cache=True)
def _scalar_calib_pass(qs, w, h):
    """Scalar Riccati pass on a constant positive mass grid qs (matches radial.py calibration)."""
    nq = len(qs)
    nw = len(w)
    out = np.empty(nq, dtype=np.float64)
    eh_m = np.exp(-0.5 * h)
    eh_p = np.exp(0.5 * h)
    zs = np.empty(nw, dtype=np.float64)
    for iq in range(nq):
        q = qs[iq]
        z = 1.0
        for iw in range(nw):
            t = w[iw] * eh_m
            r = np.sqrt(t * t + q * q)
            u = h if r * h < 1e-7 else np.tanh(h * r) / r
            den = 1.0 + t * u
            a = (1.0 - t * u) / den
            b = q * u / den
            z = (b + a * z) / (1.0 + b * z)
            zs[iw] = z
        p = 0.0
        val = 0.0
        for iw in range(nw - 1, -1, -1):
            t = w[iw] * eh_p
            r = np.sqrt(t * t + q * q)
            u = h if r * h < 1e-7 else np.tanh(h * r) / r
            den = 1.0 + t * u
            a = (1.0 - t * u) / den
            b = -q * u / den
            p = (b + a * p) / (1.0 + b * p)
            z = zs[iw]
            val -= (h / pi) * w[iw] * (z - p) / (1.0 - z * p)
        out[iq] = val
    return out


@lru_cache(None)
def calibration(h, qmax, low_steps, high_steps):
    """CubicSpline for adj(q) = (q psi(1+q) - 1/2)/pi - val_num(q), matching every constant standard mode to H^2."""
    npts = int(80 * qmax) + 1
    qs = np.linspace(0.0, float(qmax), npts)
    w = np.exp(h * np.arange(-low_steps, high_steps + 1, dtype=np.float64))
    val = _scalar_calib_pass(qs, w, h)
    adj = np.empty(npts, dtype=np.float64)
    adj[0] = 0.0
    adj[1:] = (qs[1:] * digamma(1.0 + qs[1:]) - 0.5) / pi - val[1:]
    return CubicSpline(qs, adj)


# ---------------------------------------------------------------------------- 2x2 complex matrix helpers (Numba)
@njit(cache=True)
def _inv2(a00, a01, a10, a11):
    det = a00 * a11 - a01 * a10
    inv = 1.0 / det
    return a11 * inv, -a01 * inv, -a10 * inv, a00 * inv


@njit(cache=True)
def _mul2(a00, a01, a10, a11, b00, b01, b10, b11):
    return (
        a00 * b00 + a01 * b10,
        a00 * b01 + a01 * b11,
        a10 * b00 + a11 * b10,
        a10 * b01 + a11 * b11,
    )


@njit(cache=True)
def _step_scattering_u0(k1, k2, s, w, h):
    """Exact closed-form scattering matrix for U = 0: M = [[-w I, B], [B^T, w I]], B = [[k1, s], [-s, -k2]].
    Uses closed-form 2x2 symmetric eigendecomposition of B B^T and B^T B; zero overflow for any h*w."""
    # B B^T = [[k1^2 + s^2, -s(k1+k2)], [-s(k1+k2), k2^2 + s^2]]
    # B^T B = [[k1^2 + s^2,  s(k1+k2)], [ s(k1+k2), k2^2 + s^2]]
    a11 = k1 * k1 + s * s
    a22 = k2 * k2 + s * s
    a12 = -s * (k1 + k2)
    tr = 0.5 * (a11 + a22)
    df = 0.5 * (a11 - a22)
    rad = np.sqrt(df * df + a12 * a12)
    lam1 = tr + rad
    lam2 = max(tr - rad, 0.0)
    q1 = np.sqrt(w * w + lam1)
    q2 = np.sqrt(w * w + lam2)
    # Closed-form eigenvectors of [[a11, a12], [a12, a22]]:
    if rad < 1e-15:
        c = 1.0
        sn = 0.0
    else:
        if df >= 0.0:
            vx = df + rad
            vy = a12
        else:
            vx = a12
            vy = -df + rad
        nrm = np.sqrt(vx * vx + vy * vy)
        c = vx / nrm
        sn = vy / nrm
    # In eigenbasis of B B^T: e_1 = (c, sn), e_2 = (-sn, c).
    # For B^T B, off-diagonal has opposite sign (+s(k1+k2) = -a12), so eigenvectors are (c, -sn) and (sn, c)!
    # Exact scattering matrix of 1D scalar system M_q = [[-w, sig], [sig, w]]:
    #   E = [[cosh(hq) - w/q sinh(hq), sig/q sinh(hq)], [sig/q sinh(hq), cosh(hq) + w/q sinh(hq)]]
    # Divide by E22 = cosh(hq) (1 + w * u), where u = tanh(hq)/q:
    #   sech(hq) = 1 / cosh(hq)
    #   S22 = sech(hq) / (1 + w u)  = 1 / (cosh(hq) + w/q sinh(hq)) -> overflow-free via exp(-hq)!
    # Compute overflow-free scalar coefficients f_s = 1/(cosh(hq) + w/q sinh(hq)) and g_u = u / (1 + w u):
    # Note: 1 / (cosh(x) + (w/q) sinh(x)) = 2 e^{-x} / ((1 + w/q) + (1 - w/q) e^{-2x})
    #       u / (1 + w u) = (1 - e^{-2x}) / ((q + w) + (q - w) e^{-2x})
    x1 = h * q1
    if x1 < 1e-7 and w == 0.0:
        t1 = 1.0 / np.cosh(x1)
        g1 = h if x1 < 1e-12 else np.tanh(x1) / q1
    else:
        e1 = np.exp(-2.0 * x1)
        d1 = (q1 + w) + (q1 - w) * e1
        t1 = 2.0 * q1 * np.exp(-x1) / d1     # = S11 = S22 scalar transmission
        g1 = (1.0 - e1) / d1                 # = u1 / (1 + w u1)

    x2 = h * q2
    if x2 < 1e-7 and w == 0.0:
        t2 = 1.0 / np.cosh(x2)
        g2 = h if x2 < 1e-12 else np.tanh(x2) / q2
    else:
        e2 = np.exp(-2.0 * x2)
        d2 = (q2 + w) + (q2 - w) * e2
        t2 = 2.0 * q2 * np.exp(-x2) / d2
        g2 = (1.0 - e2) / d2

    cc = c * c
    ss = sn * sn
    cs = c * sn
    # S11 = U_1 diag(t1, t2) U_1^T  (from B B^T)
    S11_00 = t1 * cc + t2 * ss
    S11_01 = (t1 - t2) * cs
    S11_10 = S11_01
    S11_11 = t1 * ss + t2 * cc
    # S22 = U_2 diag(t1, t2) U_2^T  (from B^T B, sn -> -sn)
    S22_00 = S11_00
    S22_01 = -S11_01
    S22_10 = -S11_01
    S22_11 = S11_11
    # G1 = U_1 diag(g1, g2) U_1^T;  S12 = G1 @ B;  S21 = -B^T @ G1
    G1_00 = g1 * cc + g2 * ss
    G1_01 = (g1 - g2) * cs
    G1_11 = g1 * ss + g2 * cc
    # B = [[k1, s], [-s, -k2]]
    S12_00 = G1_00 * k1 - G1_01 * s
    S12_01 = G1_00 * s - G1_01 * k2
    S12_10 = G1_01 * k1 - G1_11 * s
    S12_11 = G1_01 * s - G1_11 * k2
    # S21 = -B^T @ G1 = -S12^T! (Wait: check! G1 is symmetric, so (G1 B)^T = B^T G1 => S21 = -S12^T!)
    S21_00 = -S12_00
    S21_01 = -S12_10
    S21_10 = -S12_01
    S21_11 = -S12_11
    return (
        complex(S11_00), complex(S11_01), complex(S11_10), complex(S11_11),
        complex(S12_00), complex(S12_01), complex(S12_10), complex(S12_11),
        complex(S21_00), complex(S21_01), complex(S21_10), complex(S21_11),
        complex(S22_00), complex(S22_01), complex(S22_10), complex(S22_11),
    )


@njit(cache=True)
def _step_scattering_s0(k1, k2, w, U, h):
    """Exact overflow-free scattering matrix when s == 0 (two decoupled 2x2 blocks with complex frequency w +- i U)."""
    # Block 1: (k1, t0 = w + i U)
    t0 = complex(w, U)
    q1 = np.sqrt(t0 * t0 + k1 * k1)
    x1 = q1 * h
    if abs(x1) < 1e-4:
        x2 = x1 * x1
        ch = 1.0 + x2 * (0.5 + x2 / 24.0)
        sh_q = h * (1.0 + x2 * (1.0 / 6.0 + x2 / 120.0))
        e22 = ch + t0 * sh_q
        s11_0 = 1.0 / e22
        s12_0 = (k1 * sh_q) * s11_0
    else:
        em = np.exp(-x1)
        em2 = em * em
        den = q1 * (1.0 + em2) + t0 * (1.0 - em2)
        s11_0 = (2.0 * q1 * em) / den
        s12_0 = (k1 * (1.0 - em2)) / den

    # Block 2: (-k2, t1 = w - i U)
    t1 = complex(w, -U)
    q2 = np.sqrt(t1 * t1 + k2 * k2)
    x2_v = q2 * h
    if abs(x2_v) < 1e-4:
        xx = x2_v * x2_v
        ch = 1.0 + xx * (0.5 + xx / 24.0)
        sh_q = h * (1.0 + xx * (1.0 / 6.0 + xx / 120.0))
        e22 = ch + t1 * sh_q
        s11_1 = 1.0 / e22
        s12_1 = (-k2 * sh_q) * s11_1
    else:
        em = np.exp(-x2_v)
        em2 = em * em
        den = q2 * (1.0 + em2) + t1 * (1.0 - em2)
        s11_1 = (2.0 * q2 * em) / den
        s12_1 = (-k2 * (1.0 - em2)) / den

    z0 = 0.0j
    return (
        s11_0, z0, z0, s11_1,
        s12_0, z0, z0, s12_1,
        -s12_0, z0, z0, -s12_1,
        s11_0, z0, z0, s11_1,
    )


@njit(cache=True)
def _matmul4_inplace(A, B, C):
    for i in range(4):
        for j in range(4):
            C[i, j] = (
                A[i, 0] * B[0, j]
                + A[i, 1] * B[1, j]
                + A[i, 2] * B[2, j]
                + A[i, 3] * B[3, j]
            )


@njit(cache=True)
def _solve4_inplace(D, N, X):
    """Solve D @ X = N for 4x4 complex matrices (modifies D, N in place) with partial pivoting."""
    for col in range(4):
        piv = col
        best = abs(D[col, col])
        for row in range(col + 1, 4):
            v = abs(D[row, col])
            if v > best:
                best = v
                piv = row
        if piv != col:
            for j in range(col, 4):
                tmp = D[col, j]
                D[col, j] = D[piv, j]
                D[piv, j] = tmp
            for j in range(4):
                tmp = N[col, j]
                N[col, j] = N[piv, j]
                N[piv, j] = tmp
        inv_p = 1.0 / D[col, col]
        for row in range(col + 1, 4):
            f = D[row, col] * inv_p
            D[row, col] = 0.0j
            for j in range(col + 1, 4):
                D[row, j] -= f * D[col, j]
            for j in range(4):
                N[row, j] -= f * N[col, j]
    for row in range(3, -1, -1):
        inv_d = 1.0 / D[row, row]
        for j in range(4):
            acc = N[row, j]
            for k in range(row + 1, 4):
                acc -= D[row, k] * X[k, j]
            X[row, j] = acc * inv_d


@njit(cache=True)
def _expm4_pade_buf(M, M2, M3, M4, N, D, out):
    """Allocation-free Padé(4,4) approximation to exp(M) for 4x4 complex M with ||M||_inf <= 0.5 (error < 1e-13)."""
    _matmul4_inplace(M, M, M2)
    _matmul4_inplace(M2, M, M3)
    _matmul4_inplace(M2, M2, M4)
    c1 = 0.5
    c2 = 3.0 / 28.0
    c3 = 1.0 / 84.0
    c4 = 1.0 / 1680.0
    for i in range(4):
        for j in range(4):
            diag = 1.0 if i == j else 0.0
            even = diag + c2 * M2[i, j] + c4 * M4[i, j]
            odd = c1 * M[i, j] + c3 * M3[i, j]
            N[i, j] = even + odd
            D[i, j] = even - odd
    _solve4_inplace(D, N, out)


@njit(cache=True)
def _step_scattering_general_buf(k1, k2, s, w, U, h, M, M2, M3, M4, N, D, E):
    """Exact overflow-free scattering matrix for arbitrary (s, U) via Padé(4,4) + Redheffer squaring."""
    if abs(U) < 1e-15:
        return _step_scattering_u0(k1, k2, s, w, h)
    if abs(s) < 1e-15:
        return _step_scattering_s0(k1, k2, w, U, h)
    # M = [[-T, B], [B^T, T]], T = diag(w + iU, w - iU), B = [[k1, s], [-s, -k2]]
    t0 = complex(w, U)
    t1 = complex(w, -U)
    nrm = h * (max(abs(t0), abs(t1)) + max(abs(k1), abs(k2)) + abs(s))
    m = 0
    if nrm > 0.45:
        m = int(np.ceil(np.log2(nrm / 0.45)))
    dt = h / (1 << m)
    for i in range(4):
        for j in range(4):
            M[i, j] = 0.0j
    M[0, 0] = -dt * t0
    M[1, 1] = -dt * t1
    M[2, 2] = dt * t0
    M[3, 3] = dt * t1
    M[0, 2] = dt * k1
    M[0, 3] = dt * s
    M[1, 2] = -dt * s
    M[1, 3] = -dt * k2
    M[2, 0] = dt * k1
    M[2, 1] = -dt * s
    M[3, 0] = dt * s
    M[3, 1] = -dt * k2
    _expm4_pade_buf(M, M2, M3, M4, N, D, E)
    i00, i01, i10, i11 = _inv2(E[2, 2], E[2, 3], E[3, 2], E[3, 3])
    S12_00, S12_01, S12_10, S12_11 = _mul2(E[0, 2], E[0, 3], E[1, 2], E[1, 3], i00, i01, i10, i11)
    S21_00, S21_01, S21_10, S21_11 = _mul2(-i00, -i01, -i10, -i11, E[2, 0], E[2, 1], E[3, 0], E[3, 1])
    p00, p01, p10, p11 = _mul2(S12_00, S12_01, S12_10, S12_11, E[2, 0], E[2, 1], E[3, 0], E[3, 1])
    S11_00 = E[0, 0] - p00
    S11_01 = E[0, 1] - p01
    S11_10 = E[1, 0] - p10
    S11_11 = E[1, 1] - p11
    S22_00, S22_01, S22_10, S22_11 = i00, i01, i10, i11

    for _ in range(m):
        # Exact Redheffer star-product S * S:
        # D1 = inv(I - S12 S21), D2 = inv(I - S21 S12)
        # S'_11 = S11 D1 S11,  S'_12 = S12 + S11 D1 S12 S22
        # S'_22 = S22 D2 S22,  S'_21 = S21 + S22 D2 S21 S11
        q00, q01, q10, q11 = _mul2(S12_00, S12_01, S12_10, S12_11, S21_00, S21_01, S21_10, S21_11)
        d1_00, d1_01, d1_10, d1_11 = _inv2(1.0 - q00, -q01, -q10, 1.0 - q11)
        r00, r01, r10, r11 = _mul2(S21_00, S21_01, S21_10, S21_11, S12_00, S12_01, S12_10, S12_11)
        d2_00, d2_01, d2_10, d2_11 = _inv2(1.0 - r00, -r01, -r10, 1.0 - r11)

        a00, a01, a10, a11 = _mul2(S11_00, S11_01, S11_10, S11_11, d1_00, d1_01, d1_10, d1_11)
        nS11_00, nS11_01, nS11_10, nS11_11 = _mul2(a00, a01, a10, a11, S11_00, S11_01, S11_10, S11_11)
        b00, b01, b10, b11 = _mul2(a00, a01, a10, a11, S12_00, S12_01, S12_10, S12_11)
        c00, c01, c10, c11 = _mul2(b00, b01, b10, b11, S22_00, S22_01, S22_10, S22_11)
        nS12_00, nS12_01, nS12_10, nS12_11 = S12_00 + c00, S12_01 + c01, S12_10 + c10, S12_11 + c11

        e00, e01, e10, e11 = _mul2(S22_00, S22_01, S22_10, S22_11, d2_00, d2_01, d2_10, d2_11)
        nS22_00, nS22_01, nS22_10, nS22_11 = _mul2(e00, e01, e10, e11, S22_00, S22_01, S22_10, S22_11)
        f00, f01, f10, f11 = _mul2(e00, e01, e10, e11, S21_00, S21_01, S21_10, S21_11)
        g00, g01, g10, g11 = _mul2(f00, f01, f10, f11, S11_00, S11_01, S11_10, S11_11)
        nS21_00, nS21_01, nS21_10, nS21_11 = S21_00 + g00, S21_01 + g01, S21_10 + g10, S21_11 + g11

        S11_00, S11_01, S11_10, S11_11 = nS11_00, nS11_01, nS11_10, nS11_11
        S12_00, S12_01, S12_10, S12_11 = nS12_00, nS12_01, nS12_10, nS12_11
        S21_00, S21_01, S21_10, S21_11 = nS21_00, nS21_01, nS21_10, nS21_11
        S22_00, S22_01, S22_10, S22_11 = nS22_00, nS22_01, nS22_10, nS22_11
    return (
        S11_00, S11_01, S11_10, S11_11,
        S12_00, S12_01, S12_10, S12_11,
        S21_00, S21_01, S21_10, S21_11,
        S22_00, S22_01, S22_10, S22_11,
    )


@njit(cache=True)
def _step_scattering_general(k1, k2, s, w, U, h):
    """Standalone wrapper for _step_scattering_general_buf."""
    if abs(U) < 1e-15:
        return _step_scattering_u0(k1, k2, s, w, h)
    if abs(s) < 1e-15:
        return _step_scattering_s0(k1, k2, w, U, h)
    M = np.empty((4, 4), dtype=np.complex128)
    M2 = np.empty((4, 4), dtype=np.complex128)
    M3 = np.empty((4, 4), dtype=np.complex128)
    M4 = np.empty((4, 4), dtype=np.complex128)
    N = np.empty((4, 4), dtype=np.complex128)
    D = np.empty((4, 4), dtype=np.complex128)
    E = np.empty((4, 4), dtype=np.complex128)
    return _step_scattering_general_buf(k1, k2, s, w, U, h, M, M2, M3, M4, N, D, E)


@njit(cache=True)
def _advance_Z(z00, z01, z10, z11,
               S11_00, S11_01, S11_10, S11_11,
               S12_00, S12_01, S12_10, S12_11,
               S21_00, S21_01, S21_10, S21_11,
               S22_00, S22_01, S22_10, S22_11):
    """Z_R = S12 + S11 @ Z @ inv(I - S21 @ Z) @ S22."""
    p00, p01, p10, p11 = _mul2(S21_00, S21_01, S21_10, S21_11, z00, z01, z10, z11)
    i00, i01, i10, i11 = _inv2(1.0 - p00, -p01, -p10, 1.0 - p11)
    a00, a01, a10, a11 = _mul2(S11_00, S11_01, S11_10, S11_11, z00, z01, z10, z11)
    b00, b01, b10, b11 = _mul2(a00, a01, a10, a11, i00, i01, i10, i11)
    c00, c01, c10, c11 = _mul2(b00, b01, b10, b11, S22_00, S22_01, S22_10, S22_11)
    return S12_00 + c00, S12_01 + c01, S12_10 + c10, S12_11 + c11


@njit(cache=True)
def _advance_P(p00, p01, p10, p11,
               S11_00, S11_01, S11_10, S11_11,
               S12_00, S12_01, S12_10, S12_11,
               S21_00, S21_01, S21_10, S21_11,
               S22_00, S22_01, S22_10, S22_11):
    """P_L = S21 + S22 @ P @ inv(I - S12 @ P) @ S11."""
    q00, q01, q10, q11 = _mul2(S12_00, S12_01, S12_10, S12_11, p00, p01, p10, p11)
    i00, i01, i10, i11 = _inv2(1.0 - q00, -q01, -q10, 1.0 - q11)
    a00, a01, a10, a11 = _mul2(S22_00, S22_01, S22_10, S22_11, p00, p01, p10, p11)
    b00, b01, b10, b11 = _mul2(a00, a01, a10, a11, i00, i01, i10, i11)
    c00, c01, c10, c11 = _mul2(b00, b01, b10, b11, S11_00, S11_01, S11_10, S11_11)
    return S21_00 + c00, S21_01 + c01, S21_10 + c10, S21_11 + c11


@njit(cache=True)
def _coincident_traces(z00, z01, z10, z11, p00, p01, p10, p11):
    """Compute Re Tr[G_avg dH/da], Re Tr[G_avg dH/ds], Re Tr[G_avg dH/dU], Re Tr[G_avg dH/dU_f]
    in closed form from Z and P (no 4x4 linear solve!).

    Recall W [A; B] = J4 = diag(i I, -i I), where W = [[I, -Z], [P, -I]].
    Exact block inverse of W:
      Let M1 = inv(I - Z P), M2 = inv(I - P Z).
      Notice:
        A_1 = i M1,      A_2 = i Z M2  (since A - Z B = i I, P A - B = 0 => B = P A => (I-ZP) A = i I)
        Wait: solve [[I, -Z], [P, -I]] [[A1, A2], [B1, B2]] = [[iI, 0], [0, -iI]]:
        Col 1: A1 - Z B1 = i I, P A1 - B1 = 0 => B1 = P A1 => A1 = i M1, B1 = i P M1.
        Col 2: A2 - Z B2 = 0, P A2 - B2 = -i I => A2 = Z B2 => (P Z - I) B2 = -i I => B2 = i M2, A2 = i Z M2.
      Now G_+ = [[I], [P]] [A1, A2] = i [[M1, Z M2], [P M1, P Z M2]]
          G_- = [[Z], [I]] [B1, B2] = i [[Z P M1, Z M2], [P M1, M2]]
      Average G_avg = (G_+ + G_-)/2:
        G_11 = (i/2) (I + Z P) M1 = (i/2) (2 M1 - I)
        G_12 = i Z M2
        G_21 = i P M1
        G_22 = (i/2) (I + P Z) M2 = (i/2) (2 M2 - I)
      Now contract with the exact vertices in u-basis:
        dH/da = [[0, -i t3], [i t3, 0]]  => Tr[G dH/da] = Tr[G_12 (i t3) + G_21 (-i t3)] = Tr[(-Z M2 + P M1) t3]
        dH/ds = [[0, -t2], [-t2, 0]]     => Tr[G dH/ds] = Tr[(-i Z M2 - i P M1) t2]
           where t2 = [[0, -i], [i, 0]], so -i t2 = [[0, -1], [1, 0]] = -i * (-i) = -1 on (0,1), +1 on (1,0)!
           Let's verify: (-i) * [[0, -i], [i, 0]] = [[0, -1], [1, 0]].
           So Tr[X (-i t2)] = X_01 * 1 + X_10 * (-1) = X_01 - X_10!
           Check: Tr[[[x00, x01], [x10, x11]] [[0, -1], [1, 0]]] = x01*(1) + x10*(-1) = x01 - x10!
           So Tr[G dH/ds] = (Z M2 + P M1)_01 - (Z M2 + P M1)_10!
        dH/dU = [[t3, 0], [0, t3]]       => Tr[G dH/dU] = i Tr[(M1 + M2 - I) t3] = i Tr[(M1 + M2) t3]
           (since Tr[t3] = 0!)
        dH/dU_f = [[I, 0], [0, I]] (flavor charge q_j = +1 on psi_1, -1 on psi_2 -> +1 on psi_2^c!)
           => Tr[G dH/dU_f] = i Tr[M1 + M2 - I]!
    """
    zp00, zp01, zp10, zp11 = _mul2(z00, z01, z10, z11, p00, p01, p10, p11)
    m1_00, m1_01, m1_10, m1_11 = _inv2(1.0 - zp00, -zp01, -zp10, 1.0 - zp11)
    pz00, pz01, pz10, pz11 = _mul2(p00, p01, p10, p11, z00, z01, z10, z11)
    m2_00, m2_01, m2_10, m2_11 = _inv2(1.0 - pz00, -pz01, -pz10, 1.0 - pz11)

    zm00, zm01, zm10, zm11 = _mul2(z00, z01, z10, z11, m2_00, m2_01, m2_10, m2_11)
    pm00, pm01, pm10, pm11 = _mul2(p00, p01, p10, p11, m1_00, m1_01, m1_10, m1_11)

    # Re Tr[(-Z M2 + P M1) t3] = Re[ (-zm00 + pm00) - (-zm11 + pm11) ]
    tr_a = (-zm00 + pm00 + zm11 - pm11).real
    # Re Tr[(Z M2 + P M1) (-i t2)] = Re[ (zm01 + pm01) - (zm10 + pm10) ]
    tr_s = ((zm01 + pm01) - (zm10 + pm10)).real
    # Re[ i Tr[(M1 + M2) t3] ] = -Im[ (m1_00 + m2_00) - (m1_11 + m2_11) ]
    tr_U = -((m1_00 + m2_00) - (m1_11 + m2_11)).imag
    # Re[ i Tr[M1 + M2 - I] ] = -Im[ m1_00 + m1_11 + m2_00 + m2_11 ]
    tr_Uf = -(m1_00 + m1_11 + m2_00 + m2_11).imag
    return tr_a, tr_s, tr_U, tr_Uf


@njit(cache=True)
def _channel_sweep_raw(kbars, weights, z0_arr, w_wing, a_mid, s_mid, u_mid, w_grid, t_step, n_pad, sub, n_out):
    """Run forward Z and backward P sweeps for all channels and accumulate unrenormalized (F, G, Q, Qf) per flavor."""
    nch = len(kbars)
    nw = len(w_grid)
    nsteps = len(a_mid)
    F_out = np.zeros(n_out, dtype=np.float64)
    G_out = np.zeros(n_out, dtype=np.float64)
    Q_out = np.zeros(n_out, dtype=np.float64)
    Qf_out = np.zeros(n_out, dtype=np.float64)

    eh_m = np.exp(-0.5 * t_step)
    eh_p = np.exp(0.5 * t_step)
    half_w = 0.5 * w_wing

    # Storage for Z at output grid points only! (Huge memory saving & cache friendly)
    Z_store = np.empty((n_out, nw, 4), dtype=np.complex128)
    Z_cur = np.empty((nw, 4), dtype=np.complex128)
    Z_next = np.empty((nw, 4), dtype=np.complex128)
    P_cur = np.empty((nw, 4), dtype=np.complex128)
    P_next = np.empty((nw, 4), dtype=np.complex128)
    # Pre-allocated 4x4 work buffers for allocation-free Padé(4,4) when both s != 0 and U != 0
    buf_M = np.empty((4, 4), dtype=np.complex128)
    buf_M2 = np.empty((4, 4), dtype=np.complex128)
    buf_M3 = np.empty((4, 4), dtype=np.complex128)
    buf_M4 = np.empty((4, 4), dtype=np.complex128)
    buf_N = np.empty((4, 4), dtype=np.complex128)
    buf_D = np.empty((4, 4), dtype=np.complex128)
    buf_E = np.empty((4, 4), dtype=np.complex128)

    for ich in range(nch):
        kb = kbars[ich]
        wt = weights[ich]
        z00_0 = z0_arr[ich, 0]
        z01_0 = z0_arr[ich, 1]
        z10_0 = z0_arr[ich, 2]
        z11_0 = z0_arr[ich, 3]
        for iw in range(nw):
            Z_cur[iw, 0] = z00_0
            Z_cur[iw, 1] = z01_0
            Z_cur[iw, 2] = z10_0
            Z_cur[iw, 3] = z11_0

        # Forward sweep
        out_idx = 0
        for i in range(nsteps):
            k1 = kb + half_w - a_mid[i]
            k2 = -kb + half_w - a_mid[i]
            sv = s_mid[i]
            uv = u_mid[i]
            # Shift frequency index right by 1 (since w_r = w * e^rho increases by e^t per step)
            for iw in range(nw):
                if iw == 0:
                    if i < n_pad:
                        z00, z01, z10, z11 = z00_0, z01_0, z10_0, z11_0
                    else:
                        z00, z01, z10, z11 = Z_cur[0, 0], Z_cur[0, 1], Z_cur[0, 2], Z_cur[0, 3]
                else:
                    z00, z01, z10, z11 = Z_cur[iw - 1, 0], Z_cur[iw - 1, 1], Z_cur[iw - 1, 2], Z_cur[iw - 1, 3]
                S = _step_scattering_general_buf(
                    k1, k2, sv, w_grid[iw] * eh_m, uv, t_step,
                    buf_M, buf_M2, buf_M3, buf_M4, buf_N, buf_D, buf_E,
                )
                nz00, nz01, nz10, nz11 = _advance_Z(
                    z00, z01, z10, z11,
                    S[0], S[1], S[2], S[3], S[4], S[5], S[6], S[7],
                    S[8], S[9], S[10], S[11], S[12], S[13], S[14], S[15],
                )
                Z_next[iw, 0] = nz00
                Z_next[iw, 1] = nz01
                Z_next[iw, 2] = nz10
                Z_next[iw, 3] = nz11
            for iw in range(nw):
                Z_cur[iw, 0] = Z_next[iw, 0]
                Z_cur[iw, 1] = Z_next[iw, 1]
                Z_cur[iw, 2] = Z_next[iw, 2]
                Z_cur[iw, 3] = Z_next[iw, 3]
            if i + 1 >= n_pad and i + 1 < nsteps + 1 - n_pad and (i + 1 - n_pad) % sub == 0:
                for iw in range(nw):
                    Z_store[out_idx, iw, 0] = Z_cur[iw, 0]
                    Z_store[out_idx, iw, 1] = Z_cur[iw, 1]
                    Z_store[out_idx, iw, 2] = Z_cur[iw, 2]
                    Z_store[out_idx, iw, 3] = Z_cur[iw, 3]
                out_idx += 1

        # Backward sweep
        for iw in range(nw):
            P_cur[iw, 0] = 0.0
            P_cur[iw, 1] = 0.0
            P_cur[iw, 2] = 0.0
            P_cur[iw, 3] = 0.0
        out_idx = n_out - 1
        for i in range(nsteps - 1, -1, -1):
            k1 = kb + half_w - a_mid[i]
            k2 = -kb + half_w - a_mid[i]
            sv = s_mid[i]
            uv = u_mid[i]
            for iw in range(nw):
                if iw == nw - 1:
                    p00 = p01 = p10 = p11 = 0.0j
                else:
                    p00, p01, p10, p11 = P_cur[iw + 1, 0], P_cur[iw + 1, 1], P_cur[iw + 1, 2], P_cur[iw + 1, 3]
                S = _step_scattering_general_buf(
                    k1, k2, sv, w_grid[iw] * eh_p, uv, t_step,
                    buf_M, buf_M2, buf_M3, buf_M4, buf_N, buf_D, buf_E,
                )
                np00, np01, np10, np11 = _advance_P(
                    p00, p01, p10, p11,
                    S[0], S[1], S[2], S[3], S[4], S[5], S[6], S[7],
                    S[8], S[9], S[10], S[11], S[12], S[13], S[14], S[15],
                )
                P_next[iw, 0] = np00
                P_next[iw, 1] = np01
                P_next[iw, 2] = np10
                P_next[iw, 3] = np11
            for iw in range(nw):
                P_cur[iw, 0] = P_next[iw, 0]
                P_cur[iw, 1] = P_next[iw, 1]
                P_cur[iw, 2] = P_next[iw, 2]
                P_cur[iw, 3] = P_next[iw, 3]
            if i >= n_pad and i < nsteps + 1 - n_pad and (i - n_pad) % sub == 0:
                f_acc = 0.0
                g_acc = 0.0
                q_acc = 0.0
                qf_acc = 0.0
                for iw in range(nw):
                    tr_a, tr_s, tr_U, tr_Uf = _coincident_traces(
                        Z_store[out_idx, iw, 0], Z_store[out_idx, iw, 1],
                        Z_store[out_idx, iw, 2], Z_store[out_idx, iw, 3],
                        P_cur[iw, 0], P_cur[iw, 1], P_cur[iw, 2], P_cur[iw, 3],
                    )
                    fac = -0.5 * (t_step * w_grid[iw] / pi) * wt
                    f_acc += fac * tr_a
                    g_acc += fac * tr_s
                    q_acc += fac * tr_U
                    qf_acc += fac * tr_Uf
                F_out[out_idx] += f_acc
                G_out[out_idx] += g_acc
                Q_out[out_idx] += q_acc
                Qf_out[out_idx] += qf_acc
                out_idx -= 1

    return F_out, G_out, Q_out, Qf_out


# ---------------------------------------------------------------------------- Grid & Fine classes
def normal_pair_z0(theta1_rad, theta2_rad):
    """2x2 matrix Z_0 for a normal Yukawa pair with phases (theta_1, theta_2) at j1 = j2 = 1/2."""
    return np.array([-np.exp(1j * theta1_rad), 0.0j, 0.0j, np.exp(-1j * theta2_rad)], dtype=np.complex128)


def paired_z0(vartheta=0.0):
    """2x2 matrix Z_0 for the paired (Andreev) boundary condition at w=1, j1=j2=1/2."""
    ep = np.exp(1j * vartheta)
    return np.array([0.0j, ep, -np.conj(ep), 0.0j], dtype=np.complex128)


class NambuGrid:
    """Log-radius 4-component Nambu-Dirac radial solver.

    pair_bcs: list of (spec, weight) where weights sum to 1.
      Each spec is one of:
        - ('normal', theta1_rad, theta2_rad): normal BCs for (psi_1, psi_2) at j=1/2 (works for ANY winding w!)
        - ('paired', vartheta_rad): paired Andreev BC at j1=j2=1/2 (requires w=1)
        - ('matrix', Z0_2x2): explicit 2x2 unitary Z_0 at kbar=0 (requires w=1)
    """

    def __init__(
        self,
        pair_bcs,
        w=1,
        alpha=0.5,
        lam=1.0,
        quart=0.0,
        M=0.0,
        xmin=-8.0,
        xmax=20.0,
        h=0.25,
        K=6,
        pad=8.0,
        low=23.0,
        high=5.0,
        sub=1,
        pad_s_left=0.0,
    ):
        self.x = np.arange(xmin, xmax + 0.5 * h, h)
        self.r = np.exp(self.x)
        self.n = len(self.x)
        self.h = float(h)
        self.K = int(K)
        self.w = int(w)
        self.alpha = float(alpha)
        self.lam = float(lam)
        self.quart = float(quart)
        self.M = float(M)
        self.pair_bcs = list(pair_bcs)
        self.pad = int(round(pad / h))
        self.sub = int(sub)
        self.pad_s_left = float(pad_s_left)

        if self.K <= abs(self.w) // 2 + 1:
            raise ValueError(f"K={self.K} must exceed |w|/2 + 1 for w={self.w}")

        t = self.h / self.sub
        lo = int(round(low / t))
        hi = int(round(high / t))
        self.t = t
        self.w_grid = np.exp(t * np.arange(-lo, hi + 1, dtype=np.float64))
        qmax = self.K + abs(self.w) / 2.0 + 4.0
        self.adj = calibration(t, int(np.ceil(qmax)), lo, hi)

        # Build channel list (kbar, weight, z0_flat[4])
        # For odd w: kbar in {-K, ..., +K} (integers)
        # For even w: kbar in {-K+0.5, ..., K-0.5} (half-integers)
        if self.w % 2 != 0:
            base_kbars = np.arange(-self.K, self.K + 1, dtype=np.float64)
        else:
            base_kbars = np.arange(-self.K, self.K, dtype=np.float64) + 0.5

        kbar_list = []
        wt_list = []
        z0_list = []

        # Singular channels: j1 = 1/2 => kbar = (1 - w)/2; j2 = 1/2 => kbar = (w - 1)/2
        kb_s1 = 0.5 * (1 - self.w)
        kb_s2 = 0.5 * (self.w - 1)

        for kb in base_kbars:
            is_s1 = abs(kb - kb_s1) < 1e-12
            is_s2 = abs(kb - kb_s2) < 1e-12
            if is_s1 or is_s2:
                for spec, wt in self.pair_bcs:
                    kind = spec[0]
                    if kind == "normal":
                        th1, th2 = float(spec[1]), float(spec[2])
                        k1_uv = kb + 0.5 * self.w - self.alpha
                        k2_uv = -kb + 0.5 * self.w - self.alpha
                        z1 = -np.exp(1j * th1) if is_s1 else (1.0 + 0j if k1_uv > 0 else -1.0 + 0j)
                        z2 = np.exp(-1j * th2) if is_s2 else (1.0 + 0j if -k2_uv > 0 else -1.0 + 0j)
                        z0 = np.array([z1, 0.0j, 0.0j, z2], dtype=np.complex128)
                    elif kind == "paired":
                        if self.w != 1:
                            raise ValueError("paired BC at kbar=0 only applies to w=1")
                        z0 = paired_z0(float(spec[1]))
                    elif kind == "matrix":
                        if self.w != 1:
                            raise ValueError("matrix BC at kbar=0 only applies to w=1")
                        z0 = np.asarray(spec[1], dtype=np.complex128).ravel()
                    else:
                        raise ValueError(f"Unknown BC spec: {spec}")
                    kbar_list.append(kb)
                    wt_list.append(float(wt))
                    z0_list.append(z0)
            else:
                # Non-singular channel: standard falloff at r -> 0 (using alpha)
                k1_uv = kb + 0.5 * self.w - self.alpha
                k2_uv = -kb + 0.5 * self.w - self.alpha
                z1 = 1.0 + 0j if k1_uv > 0 else -1.0 + 0j
                z2 = 1.0 + 0j if -k2_uv > 0 else -1.0 + 0j
                kbar_list.append(kb)
                wt_list.append(1.0)
                z0_list.append(np.array([z1, 0.0j, 0.0j, z2], dtype=np.complex128))

        self.kbars = np.array(kbar_list, dtype=np.float64)
        self.weights = np.array(wt_list, dtype=np.float64)
        self.z0_arr = np.array(z0_list, dtype=np.complex128)
        self.n_chan_eff = float(len(base_kbars))

        # Critical subtraction & analytic tail constants (per flavor)
        # Recall: vacuum has kappa in Z + 1/2.
        # For odd w (kbar in Z, |kbar| <= K):
        #   F_sub: linear-in-delta coefficient where delta = w/2 - a (= 1/2 - a for w=1).
        #   Compare radial.py: F = -delta*(D(delta) + (1/2+gamma)/pi) + sum_{k=1}^K ...
        #   So F_lin = (2 sum_{k=1}^K [D(k) + k(psi_1(k) - 1/(2k^2))/pi] - (1/2+gamma)/pi) * delta
        #   And G_lin = (-2 sum_{k=1}^K D(k) + (1+gamma)/pi) * s
        #   Tail factor: T_K = psi_1(K + 1) / pi
        # For even w (kbar in Z + 1/2, |kbar| <= K - 1/2):
        #   The kbar sum ALREADY has half-integer kbar = k + 1/2 (k = 0..K-1), same as vacuum!
        #   At delta = 0, s = 0, linear derivative wrt delta of sum_{|kb|<=K-1/2} f'(kb) = 2 sum_{k=0}^{K-1} f'(k+1/2)
        #   and wrt s is 2 sum_{k=0}^{K-1} D(k+1/2).
        #   Wait: check the exact constant in F_lin for even w!
        #   In vacuum (a = 0, w = 0 => delta = 0), F(a=0) = 0, and dF/da|_{a=0} = F'_std(0) = pi/8?
        #   NO: F_std(a) = (1 - 4a^2) tan(pi a) / 8 => F'_std(0) = pi / 8!
        #   Let's compute F_lin for even w EXACTLY by matching F'_std(0) = pi/8 (i.e. dF/d(delta)|_{delta=0} = -pi/8)!
        #   At small delta, exact sum_{k=0}^{inf} [f(k+1/2 - delta) - f(k+1/2 + delta)] = -2 delta sum_{k=0}^inf f'(k+1/2)
        #   Wait: f'(m) = (psi(1+m) + m psi_1(1+m))/pi = D(m) + m (psi_1(m) - 1/(2 m^2))/pi!
        #   Check: for odd w (k=1..K), the regularized sum 2 sum_{k=1}^inf f'(k) + (1/2+gamma)/pi?
        #   We can derive BOTH odd and even w cleanly from the exact uniform formula:
        #     F_std(a) = (1 - 4 a^2) tan(pi a) / 8 = (1/2 - d) ...
        #   Even better: evaluate the exact residual of 2 sum_{k=0}^{K-1} f'(k+1/2) vs F_std'(0) = pi/8!
        if self.w % 2 != 0:
            k = np.arange(1, self.K + 1, dtype=np.float64)
            self.fc = float(2.0 * np.sum(_D(k) + k * (polygamma(1, k) - 0.5 / k ** 2) / pi) - (0.5 + np.euler_gamma) / pi)
            self.gc = float(-2.0 * np.sum(_D(k)) + (1.0 + np.euler_gamma) / pi)
            self.tail = float(polygamma(1, self.K + 1) / pi)
        else:
            k = np.arange(0, self.K, dtype=np.float64) + 0.5
            # Check exact dF/d(delta) at delta=0 (a=w/2):
            # If w is even, a = w/2 is an INTEGER (equivalent to a = 0 mod 1!), where F_std(a) ~ (pi/8) a = -(pi/8) delta!
            # Wait: F_raw = -0.5 sum [f(|kb + delta|) - f(|kb - delta|)] = -sum_{k=0}^{K-1} [f(k+1/2+delta) - f(k+1/2-delta)]
            # At small delta, F_raw ~ -2 delta sum_{k=0}^{K-1} f'(k+1/2).
            # We want total F ~ -(pi/8) delta (Wait: check sign! At w=0, delta = -a, F_std(a) = +pi/8 * a = -pi/8 * delta!)
            # Wait: at a = 0, sum_{k=0}^inf [f(k+1/2+delta) - f(k+1/2-delta)] with UV subtraction = (pi/8) delta!
            # Check numerically in test_nambu_riccati.py: F = F_raw + fc * delta => fc = 2 sum f'(k+1/2) - pi/8!
            self.fc = float(2.0 * np.sum(_D(k) + k * (polygamma(1, k) - 0.5 / k ** 2) / pi) - pi / 8.0)
            self.gc = float(-2.0 * np.sum(_D(k)))
            self.tail = float(polygamma(1, self.K + 0.5) / pi)

    def source(self, Y, return_qf=False):
        """Given Y of shape (3, n) with rows (a, s, U), return (F, G, Q) (and optionally Qf) per flavor."""
        n = self.pad
        X = np.pad(Y, ((0, 0), (n, n)), mode="edge")
        X[1, :n] = self.pad_s_left
        X[2, :n] = Y[2, 0] * np.exp(self.h * np.arange(-n, 0, dtype=np.float64))
        if self.sub > 1:
            xx = np.arange(X.shape[1], dtype=np.float64)
            X = CubicSpline(xx, X, axis=1)(np.arange((len(xx) - 1) * self.sub + 1) / self.sub)
        n_sub = n * self.sub
        mid = 0.5 * (X[:, 1:] + X[:, :-1])
        mid[2] *= np.tanh(0.5 * self.t) / (0.5 * self.t)

        F, G, Q, Qf = _channel_sweep_raw(
            self.kbars, self.weights, self.z0_arr, self.w,
            mid[0], mid[1], mid[2], self.w_grid, self.t, n_sub, self.sub, self.n,
        )

        # Contact subtraction for Q (per flavor: 1 mode per kbar -> -(n_chan_eff) * U / pi)
        # Note: each kbar has 2 flavors (psi_1, psi_2^c), divided by 2 per flavor => 1 * U / pi per kbar!
        Q -= self.n_chan_eff * Y[2] / pi

        # Local H^2 calibration + critical subtraction + analytic tail (vectorized over grid sites)
        a_arr, s_arr = Y[0], Y[1]
        delta = 0.5 * self.w - a_arr  # shape (n,)
        # Evaluate for each channel (kbar, weight)
        kb = self.kbars[:, None]      # (nch, 1)
        wt = self.weights[:, None]    # (nch, 1)
        r = np.hypot(kb, s_arr[None, :])
        mp_val = r + delta[None, :]
        mm_val = r - delta[None, :]
        sp_sgn = np.where(np.abs(mp_val) < 1e-14, 0.0, np.sign(mp_val))
        sm_sgn = np.where(np.abs(mm_val) < 1e-14, 0.0, np.sign(mm_val))
        adj_p = self.adj(np.abs(mp_val))
        adj_m = self.adj(np.abs(mm_val))

        # Check sign of calibration!
        # Remember: F_raw = -0.5 * (dE_raw / da) ... wait:
        # At s=0, k1 = kb + delta, k2 = -kb + delta.
        # Exact F_channel = -0.5 * [ sgn(mp) f(|mp|) - sgn(mm) f(|mm|) ] (since d(mp)/da = -1, d(mm)/da = +1)!
        # Exact G_channel = +0.5 * (s/r) * [ sgn(mp) f(|mp|) + sgn(mm) f(|mm|) ]!
        # Since adj(q) = f(q) - val_num(q), we ADD:
        #   dF_cal = -0.5 * (sp_sgn * adj_p - sm_sgn * adj_m)
        #   dG_cal = +0.5 * (s / r) * (sp_sgn * adj_p + sm_sgn * adj_m)
        F += np.sum(wt * (-0.5 * (sp_sgn * adj_p - sm_sgn * adj_m)), axis=0)
        inv_r = np.where(r > 1e-14, s_arr[None, :] / np.maximum(r, 1e-14), 0.0)
        G += np.sum(wt * (0.5 * inv_r * (sp_sgn * adj_p + sm_sgn * adj_m)), axis=0)

        # Critical counterterms & large-K analytic tails
        # Note: E_tail = (tail/4) * (s^4 + 2 delta^2 s^2 - delta^4/3) with delta = w/2 - a (d(delta)/da = -1),
        # so dE_tail/da = tail * delta * (delta^2/3 - s^2) and dE_tail/ds = tail * s * (s^2 + delta^2).
        F += self.fc * delta + self.tail * delta * (delta * delta / 3.0 - s_arr * s_arr)
        G += self.gc * s_arr + self.tail * s_arr * (s_arr * s_arr + delta * delta)

        if return_qf:
            return np.array([F, G, Q]), Qf
        return np.array([F, G, Q])

    def zero_energy_Z(self, Y, kbar=None, z0=None):
        """Transport the 2x2 zero-energy (w=0) reflection matrix Z(x) outward along the profile Y."""
        if kbar is None:
            kbar = 0.0 if self.w % 2 != 0 else 0.5 * (1 - self.w)
        if z0 is None:
            # Find matching channel in self.kbars
            idx = int(np.argmin(np.abs(self.kbars - kbar)))
            z0 = self.z0_arr[idx].reshape(2, 2)
        Z = np.asarray(z0, dtype=np.complex128).copy()
        out = [Z.copy()]
        mid = 0.5 * (Y[:, 1:] + Y[:, :-1])
        half_w = 0.5 * self.w
        for i in range(self.n - 1):
            k1 = kbar + half_w - mid[0, i]
            k2 = -kbar + half_w - mid[0, i]
            S = _step_scattering_general(k1, k2, mid[1, i], 0.0, mid[2, i], self.h)
            nz = _advance_Z(
                Z[0, 0], Z[0, 1], Z[1, 0], Z[1, 1],
                S[0], S[1], S[2], S[3], S[4], S[5], S[6], S[7],
                S[8], S[9], S[10], S[11], S[12], S[13], S[14], S[15],
            )
            Z = np.array([[nz[0], nz[1]], [nz[2], nz[3]]], dtype=np.complex128)
            out.append(Z.copy())
        return np.array(out)

    def residual(self, Y, src=None, s_left=0.0, s_right_pin=None, a_right_pin=None):
        """Classical + fermion equations on the radial grid (matches qedgn radial.py eq. (1))."""
        a, s, u = Y
        r, h = self.r, self.h
        F, G, Q = self.source(Y) if src is None else src
        lap = lambda f: (np.exp(-h) * f[2:] + np.exp(h) * f[:-2] - 2.0 * f[1:-1]) / (h * h)
        R = np.empty_like(Y)
        c_loc = self.w - 2.0 * a[1:-1]
        s_int = s[1:-1]
        u_int = u[1:-1]
        # Full tree-level |D_mu Phi|^2 = (1/(y^2 r))[(s'-s)^2 + (w-2a)^2 s^2 - 4 U^2 s^2] couplings:
        #   d/da -> -(4 pi / r) (w - 2a) s^2
        #   d/ds -> +(2 pi / r) [-(D-1)^2 s + (w - 2a)^2 s - 4 U^2 s + 2 quart s^3]
        #   d/dU -> -(8 pi / r) U s^2
        R[0, 1:-1] = (
            F[1:-1]
            - 2.0 * pi / (self.lam * r[1:-1]) * (lap(a) - a[1:-1] * 2.0 * (np.cosh(h) - 1.0) / (h * h))
            - (4.0 * pi / r[1:-1]) * c_loc * (s_int ** 2)
        )
        R[1, 1:-1] = G[1:-1] + 2.0 * pi * (
            (-lap(s) + (c_loc * c_loc - 4.0 * u_int * u_int) * s_int + 2.0 * self.quart * s_int ** 3) / r[1:-1]
            + self.M * r[1:-1] * s_int
        )
        R[2, 1:-1] = Q[1:-1] + 2.0 * pi * lap(u) / (self.lam * r[1:-1]) - (8.0 * pi / r[1:-1]) * u_int * (s_int ** 2)
        R[0, 0] = a[0] - self.alpha
        R[1, 0] = s[0] - s_left
        R[2, 0] = (u[1] * np.exp(-h) - u[0]) * 2.0 * pi / (h * self.lam * r[0]) + 0.5 * h * (
            Q[0] - (8.0 * pi / r[0]) * u[0] * (s[0] ** 2)
        )
        R[:, -1] = Y[:, -1] - Y[:, -2]
        if s_right_pin is not None:
            R[1, -1] = s[-1] - s_right_pin
        if a_right_pin is not None:
            R[0, -1] = a[-1] - a_right_pin
        return R

    def jac(self, Y, ids=(0, 1, 2), eps=1e-6, **res_kw):
        idx = np.array(ids)
        base = self.residual(Y, **res_kw)[idx].ravel()
        J = np.empty((len(base), len(base)))
        for i in range(len(base)):
            T = Y.copy()
            T[ids[i // self.n], i % self.n] += eps
            J[:, i] = (self.residual(T, **res_kw)[idx].ravel() - base) / eps
        return J

    def newton(self, Y, ids=(0, 1, 2), J=None, tol=1e-7, maxit=30, verbose=False, **res_kw):
        idx = np.array(ids)
        Y = Y.copy()
        R = self.residual(Y, **res_kw)[idx].ravel()
        hist = [float(np.max(np.abs(R)))]
        if J is None:
            J = self.jac(Y, ids, **res_kw)
        for it in range(maxit):
            if hist[-1] < tol:
                break
            dy = solve(J, -R)
            t = min(1.0, 0.4 / max(float(np.max(np.abs(dy))), 1e-12))
            for _ in range(9):
                T = Y.copy()
                T[idx] += t * dy.reshape(len(ids), -1)
                v = self.residual(T, **res_kw)[idx].ravel()
                if np.linalg.norm(v) < np.linalg.norm(R):
                    break
                t *= 0.5
            else:
                break
            J = J + np.outer(v - R - t * (J @ dy), dy) / (t * (dy @ dy))
            Y, R = T, v
            hist.append(float(np.max(np.abs(R))))
            if verbose:
                print(f"  it {it:2d}: step={t:.3f} max|R|={hist[-1]:.3e} end={Y[:, -1]}", flush=True)
        return Y, hist, J


class NambuFine(NambuGrid):
    """Richardson substep extrapolation (4 R_{h/(2s)} - R_{h/s}) / 3 on a common field grid (matches improved.py)."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        kw2 = dict(kw)
        kw2["sub"] = 2 * self.sub
        self.fine = NambuGrid(*args, **kw2)

    def source(self, Y, return_qf=False):
        if return_qf:
            s2, q2 = self.fine.source(Y, return_qf=True)
            s1, q1 = super().source(Y, return_qf=True)
            return (4.0 * s2 - s1) / 3.0, (4.0 * q2 - q1) / 3.0
        return (4.0 * self.fine.source(Y) - super().source(Y)) / 3.0

    def jac_coarse(self, Y, ids=(0, 1, 2), eps=1e-6, K_coarse=None, **res_kw):
        kc = min(max(3, abs(self.w) // 2 + 2), self.K) if K_coarse is None else K_coarse
        coarse = NambuGrid(
            self.pair_bcs, w=self.w, alpha=self.alpha, lam=self.lam, quart=self.quart, M=self.M,
            xmin=self.x[0], xmax=self.x[-1], h=self.h, K=kc, pad=self.pad * self.h,
            pad_s_left=self.pad_s_left,
        )
        return coarse.jac(Y, ids=ids, eps=eps, **res_kw)

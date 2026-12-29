#!/usr/bin/env python3
"""Charge-two Higgs (Phi) fluctuation kernel K_Phi on the (pierced) sphere S^2 x R.

Conventions (matching sections 3, 5 and 7 of the paper):
- Metric on R x S^2: dt^2 + dtheta^2 + sin^2(theta) dphi^2, with rho = log tan(theta/2)
  and Omega(rho) = sin(theta) = 1 / cosh(rho), so dtheta = Omega drho.
- Axisymmetric QED3 background: a = A(theta) dphi, Euclidean chemical potential mu(theta),
  single-particle Dirac Hamiltonian in channel j in Z + 1/2:
      H_j = i sigma_2 d_theta + ((j - A)/sin theta) sigma_1 - mu(theta)
  discretized on the staggered rho-grid of computations/qed_boundary_conditions_20260924/code/endpoint_sphere.py
  (after unitary rotation to real symmetric tridiagonal form; exact same eigenpairs).
- Charge-two fluctuation: delta Phi(tau, theta, phi) = e^{i omega tau + i w phi} phi(theta),
  with w in Z (relative winding at pi-flux puncture: c = w - 1; w = 1 is c = 0).
  Couples channel j of flavor a to channel j' = w - j of flavor b.
- Normalization (matching eq:methods-S2 and src/adar_piflux/hyqed_pairing.py):
      S_eff^(2) = (N_f / 2) int dtau <phi | K_Phi | phi>,
  so K_vac(q) = |q| / 8 in flat 3d space, K_vac^{S^2}(ell, 0) = (1/4) [Gamma((ell+2)/2)/Gamma((ell+1)/2)]^2,
  and on the straight pi-flux line (H^2 x S^1, w = 1) in the H^2 norm int_0^pi dtheta |phi|^2:
      min K_line(q=+1) = +0.0701828,   min K_line(q=-1) = -0.0889721.
- Proper-time regulator w_Lambda(E) = (Lambda / (4 sqrt(pi))) e^{-E^2/Lambda^2} - (|E|/4) erfc(|E|/Lambda),
  with exact critical mass counterterm +(Lambda / (2 pi sqrt(pi))) int_{S^2} dOmega |delta Phi|^2
  = +(Lambda / sqrt(pi)) int_0^pi sin(theta) dtheta |phi(theta)|^2 (for e^{i w phi} mode).
"""
from __future__ import annotations
import math
import numpy as np
from scipy.linalg import eigh_tridiagonal, eigh
from scipy.special import erfc, erfcx, eval_legendre, loggamma

SQPI = math.sqrt(math.pi)


class Sphere:
    """Staggered-grid sphere Dirac solver (identical to endpoint_sphere.Sphere)."""

    def __init__(self, L=10.0, h=0.04):
        self.L = float(L)
        self.h = float(h)
        self.N = int(round(2 * L / h))
        self.rho_u = -self.L + self.h * np.arange(self.N + 1)
        self.rho_v = -self.L + self.h * (np.arange(self.N) + 0.5)
        self.Om_u = 1.0 / np.cosh(self.rho_u)
        self.Om_v = 1.0 / np.cosh(self.rho_v)
        self.x_u = -np.tanh(self.rho_u)          # cos(theta)
        self.x_v = -np.tanh(self.rho_v)
        self.th_u = np.arccos(np.clip(self.x_u, -1.0, 1.0))
        self.th_v = np.arccos(np.clip(self.x_v, -1.0, 1.0))

    @staticmethod
    def walls(kappa_left, kappa_right):
        left = "v0" if kappa_left > 0 else "u0"
        right = "u0" if kappa_right > 0 else "v0"
        return left, right

    def tridiag_arrays(self, j, A_u, A_v, left, right, mu_u=None, mu_v=None):
        """Return symmetrized tridiagonal (d, o, s, lo, hi, M) for H_j chi = E Omega chi."""
        h = self.h
        N = self.N
        ku = j - A_u
        kv = j - A_v
        M = 2 * N + 1
        diag = np.zeros(M)
        off = np.zeros(M - 1)
        wgt = np.zeros(M)
        wgt[0::2] = self.Om_u
        wgt[1::2] = self.Om_v
        if mu_u is not None:
            diag[0::2] -= mu_u * self.Om_u
            diag[1::2] -= mu_v * self.Om_v
        a = 1.0 / h + (ku[:-1] + kv) / 4.0
        b = -1.0 / h + (ku[1:] + kv) / 4.0
        off[0::2] = a
        off[1::2] = b
        lo, hi = 0, M

        def wall_term(w, side):
            nonlocal lo, hi
            if w == "v0":
                return
            if w == "u0":
                if side == "L":
                    lo = 1
                else:
                    hi = M - 1
                return
            t = math.tan(w[1] / 2.0)
            if abs(t) > 50.0:
                if side == "L":
                    lo = 1
                else:
                    hi = M - 1
            elif side == "L":
                diag[0] += -(1.0 / h - ku[0] / 2.0) * t
            else:
                diag[-1] += (1.0 / h + ku[-1] / 2.0) * t

        wall_term(left, "L")
        wall_term(right, "R")
        diag = diag[lo:hi]
        off = off[lo:hi - 1]
        wgt = wgt[lo:hi]
        s = 1.0 / np.sqrt(wgt)
        d = diag * s * s
        o = off * s[:-1] * s[1:]
        return d, o, s, lo, hi, M

    def spectrum(self, j, A_u, A_v, left, right, vectors=False, mu_u=None, mu_v=None):
        d, o, s, lo, hi, M = self.tridiag_arrays(j, A_u, A_v, left, right, mu_u=mu_u, mu_v=mu_v)
        if vectors:
            try:
                E, Y = eigh_tridiagonal(d, o, lapack_driver="stemr")
            except np.linalg.LinAlgError:
                E, Y = eigh_tridiagonal(d, o, lapack_driver="stevd")
            X = np.zeros((M, len(E)))
            X[lo:hi] = Y * s[:, None]
            return E, X
        try:
            return eigh_tridiagonal(d, o, eigvals_only=True, lapack_driver="sterf")
        except np.linalg.LinAlgError:
            return eigh_tridiagonal(d, o, eigvals_only=True, lapack_driver="stevd")


def w_lambda(E, Lam):
    """Proper-time weight w_Lambda(E) = (Lam/(4 sqrt pi)) e^{-E^2/Lam^2} - (|E|/4) erfc(|E|/Lam)."""
    x = np.abs(np.asarray(E, dtype=float)) / Lam
    return 0.25 * Lam * np.exp(-x * x) * (1.0 / SQPI - x * erfcx(x))


def vacuum_sphere_kernel_exact(ell, omega=0.0):
    """Exact eigenvalue of K_Phi^vac on S^2 x R for spherical harmonic ell at Euclidean frequency omega."""
    z = 1j * float(omega)
    return 0.25 * float(np.exp(2.0 * np.real(loggamma((ell + 2.0 + z) / 2.0) - loggamma((ell + 1.0 + z) / 2.0))))


def saddle_profiles(sph, rec):
    """Reconstruct (A_u, A_v, mu_u, mu_v) from a stored QED3 saddle JSON record."""
    x = np.asarray(rec["x"], dtype=float)
    alpha = float(rec["alpha"])
    basis = rec["basis"]
    P = int(basis["P"])
    punct = basis.get("punct", [])
    mu_punct = basis.get("mu_punct", [])
    mu_P = int(basis.get("mu_P", 0))

    def build(rho):
        xv = -np.tanh(rho)
        t = (1.0 - xv) / 2.0
        colsA = [(1.0 - xv * xv) * eval_legendre(k, xv) for k in range(P)] + [t ** pk - t for pk in punct]
        if mu_P > 0 or mu_punct:
            jrange = range(0, mu_P) if not mu_punct else range(1, mu_P + 1)
            colsM = [t ** qk for qk in mu_punct] + [(1.0 - xv) * eval_legendre(k, xv) for k in jrange]
        else:
            colsM = []
        BA = np.array(colsA).T if colsA else np.zeros((len(rho), 0))
        BM = np.array(colsM).T if colsM else np.zeros((len(rho), 0))
        return BA, BM, t

    BA_u, BM_u, t_u = build(sph.rho_u)
    BA_v, BM_v, t_v = build(sph.rho_v)
    nA = BA_u.shape[1]
    a = x[:nA]
    d = x[nA:nA + BM_u.shape[1]]
    A_u = alpha * ((1.0 - t_u) + BA_u @ a)
    A_v = alpha * ((1.0 - t_v) + BA_v @ a)
    mu_u = BM_u @ d if BM_u.shape[1] else np.zeros_like(sph.rho_u)
    mu_v = BM_v @ d if BM_v.shape[1] else np.zeros_like(sph.rho_v)
    return A_u, A_v, mu_u, mu_v


def make_basis(sph, w, kind="hybrid", n_leg=12, n_fourier=12, alpha_L=0.5, alpha_R=0.0):
    """Build real test-function basis phi_p(rho_v) for fluctuations delta Phi = e^{i w phi} phi(theta).

    Regularity:
    - Near a smooth pole (alpha_pole in Z), phi ~ (dist)^{|w - 2 alpha_pole|}.
    - Near a pi-flux puncture (alpha_pole = 1/2), normalizable H^2 modes behave as
      phi(theta) ~ sin(theta)^{-1/2} * (oscillatory in rho) for c = w - 1 = 0,
      or theta^{|c| - 1/2} more generally.

    Kinds:
    - 'sphere_leg': smooth S^2 basis (sin theta)^{|w|} P_k(cos theta), good for smooth sphere / monopole.
    - 'h2_fourier': H^2 principal-series basis Omega^{-1/2} * {sin/cos in rho} on [-L, L],
      exact for twice-pierced sphere (straight line).
    - 'hybrid': combined basis for once-pierced sphere:
        * sphere-body Legendre modes: sin(theta/2)^{max(|c|-0.5, -0.5)}? No, keep smooth and well-conditioned:
          cos(theta/2)^{|w|} * P_k(cos theta) (k = 0..n_leg-1)  [smooth at south pole, finite at north]
        * puncture-localized H^2 modes: Omega^{-1/2} * cos(theta/2)^{|w|+1} * sin(k pi (rho+L)/(2L))
          and cos((k+0.5) pi (rho+L)/(2L)) for k = 1..n_fourier [resolves theta^{-1/2 + i p} near north pole!].
      Orthonormalized via QR in the H^2 norm int_0^pi dtheta |phi|^2 = h sum Om_v phi^2.
    """
    th = sph.th_v
    x = sph.x_v
    rho = sph.rho_v
    Om = sph.Om_v
    L = sph.L
    cN = abs(w - 2.0 * alpha_L)
    cS = abs(w - 2.0 * alpha_R)

    cols = []
    if kind == "sphere_leg":
        # Exact smooth basis on S^2 for monopole charge q_Phi = alpha_L - alpha_R (or smooth sphere)
        env = (np.sin(0.5 * th) ** cN) * (np.cos(0.5 * th) ** cS)
        for k in range(n_leg):
            cols.append(env * eval_legendre(k, x))
    elif kind == "h2_fourier":
        # Exact H^2 plane-wave basis on [-L, L] in the H^2 norm int drho Om |phi|^2 = int drho |u|^2
        # u(rho) = sqrt(Om) phi(rho) -> phi(rho) = u(rho) / sqrt(Om)
        xi = (rho + L) / (2.0 * L)  # in (0, 1)
        inv_sq = 1.0 / np.sqrt(Om)
        # include both Dirichlet (sin) and Neumann-like (cos) modes to avoid artificial wall bias
        for k in range(1, n_fourier + 1):
            cols.append(inv_sq * np.sin(k * math.pi * xi))
        for k in range(0, n_leg):
            cols.append(inv_sq * np.cos(k * math.pi * xi))
    elif kind == "hybrid":
        # Smooth south pole (cos(th/2)^{cS}), and full H^2 coverage toward north puncture (rho -> -L).
        envS = np.cos(0.5 * th) ** cS
        # (1) Smooth Legendre modes on the sphere body
        for k in range(n_leg):
            cols.append(envS * eval_legendre(k, x))
        # (2) Puncture-resolving H^2 modes in rho, tapered cleanly to match south-pole regularity
        #     u(rho) = sqrt(Om) phi(rho): for rho -> -L, Om ~ 2 e^rho, so Om^{-1/2} ~ e^{-rho/2} ~ theta^{-1/2}.
        #     Multiply by (1 - t)^{cS/2 + 1/2} = cos(th/2)^{cS + 1} which is -> 1 at north pole (th->0)
        #     and kills the growth of Om^{-1/2} ~ (pi-th)^{-1/2} at south pole while preserving (pi-th)^{cS}!
        xi = (rho + L) / (2.0 * L)
        taper = (np.cos(0.5 * th) ** (cS + 1.0)) / np.sqrt(Om)
        for k in range(1, n_fourier + 1):
            cols.append(taper * np.sin(k * math.pi * xi))
            cols.append(taper * np.cos((k - 0.5) * math.pi * xi))
    else:
        raise ValueError(f"unknown basis kind: {kind}")

    Phi_raw = np.column_stack(cols)
    # Orthonormalize in H^2 norm: h sum Om_v phi_p phi_q = delta_pq
    w_h2 = np.sqrt(sph.h * Om)
    Q, R = np.linalg.qr(Phi_raw * w_h2[:, None], mode="reduced")
    # Drop nearly linearly dependent columns if any
    diagR = np.abs(np.diag(R))
    keep = diagR > 1e-10 * (diagR.max() if len(diagR) else 1.0)
    Phi = Q[:, keep] / w_h2[:, None]
    # Also compute S^2 Gram matrix: G_S2[p, q] = 2 pi int_0^pi sin(th) dth phi_p phi_q = 2 pi h sum Om_v^2 phi_p phi_q
    #Wait: use unit-normalized 1D measures:
    #   H^2 metric norm:   ||phi||_{H^2}^2 = int_0^pi dtheta |phi|^2 = h sum Om_v |phi|^2
    #   S^2 metric norm:   ||phi||_{S^2}^2 = int_0^pi sin(theta) dtheta |phi|^2 = h sum Om_v^2 |phi|^2
    # Note: in S_eff^(2), int_{S^2} dOmega |e^{i w phi} phi(theta)|^2 = 2 pi ||phi||_{S^2}^2.
    # For the UV counterterm and K_Phi conventions, let's be completely explicit below!
    return Phi


def _weight_matrix(Ea, Eb, Lam, sa_occ, sb_occ, eps=0.0):
    """Compute exact proper-time regulated kernel weight:
        W[n, m] = (s_Lam(Ea_n + eps/2, n_a) + s_Lam(Eb_m + eps/2, n_b)) / (Ea_n + Eb_m + eps)
    where s_Lam(E, occ) = (1 - 2*occ) * erfc(|E|/Lam).
    Handles exact L'Hopital limit when Ea_n + Eb_m + eps -> 0 (opposite occupations).
    """
    ea = Ea + 0.5 * eps
    eb = Eb + 0.5 * eps
    sa = (1.0 - 2.0 * sa_occ) * erfc(np.abs(ea) / Lam)
    sb = (1.0 - 2.0 * sb_occ) * erfc(np.abs(eb) / Lam)
    num = sa[:, None] + sb[None, :]
    den = ea[:, None] + eb[None, :]
    W = np.empty_like(den)
    small = np.abs(den) < 1e-7
    W[~small] = num[~small] / den[~small]
    if np.any(small):
        # For opposite occupations (1 - 2*na) = -(1 - 2*nb), num -> 0 linearly with den,
        # derivative of s_Lam(e, occ) = -(1-2*occ) * sgn(e) * (2/(sqrt(pi) Lam)) exp(-e^2/Lam^2).
        # Specifically for ea > 0 (occ=0) and eb = -ea < 0 (occ=1):
        #   s_a'(ea) = -2/(sqrt(pi) Lam) e^{-ea^2/Lam^2}, so lim num/den = -2/(sqrt(pi) Lam) e^{-ea^2/Lam^2}.
        # Check same-occupation zero-energy pair (ea=eb=0): caller sets M_nm = 0 (and we check |M| < 1e-12).
        ia, ib = np.where(small)
        for i, k in zip(ia, ib):
            if abs(ea[i]) < 1e-9 and abs(eb[k]) < 1e-9:
                W[i, k] = 0.0
            else:
                # L'Hopital: d/d(eb) s_Lam(eb, occ_b) at eb = -ea
                # s_Lam(x, occ) = (1-2*occ)*erfc(|x|/Lam) -> derivative = -(1-2*occ)*sgn(x)*2/(SQPI*Lam)*exp(-x^2/Lam^2)
                sgn_b = 1.0 if eb[k] > 0 else -1.0
                W[i, k] = -(1.0 - 2.0 * sb_occ[k]) * sgn_b * (2.0 / (SQPI * Lam)) * math.exp(-(eb[k] / Lam) ** 2)
    return W


def _occupations(E, mu_F, valence_tol=1e-4, f_val=None):
    """Assign Fermi occupations occ in [0, 1] relative to Fermi level mu_F.
    Levels with E < mu_F - tol have occ = 1; E > mu_F + tol have occ = 0;
    levels within tol of mu_F get occ = f_val (if given) or 0.5.
    """
    Et = E - mu_F
    occ = np.where(Et < -valence_tol, 1.0, 0.0)
    if f_val is not None:
        near = np.abs(Et) <= valence_tol
        if np.any(near):
            occ[near] = f_val
    return Et, occ


def compute_K_matrix(
    sph,
    A_u,
    A_v,
    mu_u,
    mu_v,
    w,
    Phi_basis,
    Lam,
    JMAX,
    alpha_L=0.5,
    alpha_R=0.0,
    theta_a=None,
    theta_b=None,
    mu_F=0.0,
    f_val_a=None,
    f_val_b=None,
    val_j_a=None,
    val_j_b=None,
    eps=0.0,
    E_keep_factor=5.5,
    far_puncture=False,
    check_valence_vanish=True,
):
    """Compute the quadratic-form matrix Q_pq = <phi_p | K_Phi^(Lam)(i*eps) | phi_q>
    for one Yukawa pair of flavors (a, b) with boundary phases (theta_a, theta_b)
    (for a self-paired Takagi flavor, set theta_a == theta_b, f_val_a == f_val_b).

    Normalization:
      For delta Phi(theta, phi) = e^{i w phi} phi(theta),
      Q[p, q] = (Lam / sqrt(pi)) int_0^pi sin(th) dth phi_p phi_q
                - (1/2) sum_{j, n, m} M_{nm}[phi_p] M_{nm}[phi_q] W_{nm},
      which satisfies:
      - In S^2 norm G_S2[p, q] = 2 pi int_0^pi sin(th) dth phi_p phi_q,
        generalized eigenvalues of (Q, G_S2) equal K_vac^{S^2}(ell, 0) = (1/4)[Gamma((ell+2)/2)/Gamma((ell+1)/2)]^2
        on the empty sphere!
      - In H^2 norm G_H2[p, q] = 2 pi int_0^pi dth phi_p phi_q,
        generalized eigenvalues of (Q, G_H2) equal K_line^{H^2}(p=0, L=|w-1|) on the twice-pierced sphere!
      WAIT: check the 2 pi factor in G_H2 vs G_S2!
        int_{S^2} dOmega |e^{i w phi} phi|^2 = 2 pi int_0^pi sin(th) dth |phi|^2.
        int_{H^2 x S^1} dV_{H^2 x S^1} |sin(th) e^{i w phi} phi|^2 = 2 pi int_0^pi dth |phi|^2.
      YES! Both carry the exact same 2 pi from int_0^{2 pi} dphi!

    Returns dict with Q, G_S2, G_H2, and diagnostics.
    """
    N = sph.N
    P = Phi_basis.shape[1]
    Om_v = sph.Om_v
    h = sph.h

    # Exact Gram matrices (including the 2 pi from int_0^{2pi} dphi!)
    wS2 = 2.0 * math.pi * h * (Om_v ** 2)
    wH2 = 2.0 * math.pi * h * Om_v
    G_S2 = (Phi_basis * wS2[:, None]).T @ Phi_basis
    G_H2 = (Phi_basis * wH2[:, None]).T @ Phi_basis

    # UV counterterm: (Lam / (2 pi sqrt(pi))) * G_S2 = (Lam / sqrt(pi)) * h sum Om_v^2 phi_p phi_q
    Q_uv = (Lam / (2.0 * math.pi * SQPI)) * G_S2

    # Precompute weighted basis vectors w_p = Om_v * phi_p (shape (N, P))
    W_phi = Om_v[:, None] * Phi_basis

    # Channel list: j in {-JMAX + 1/2, ..., JMAX - 1/2}
    # Pair (j, j' = w - j). Notice j and j' swap roles under (a, j) <-> (b, j')!
    same_flavor = (theta_a == theta_b) and (f_val_a == f_val_b) and (val_j_a == val_j_b)
    js = np.arange(-JMAX + 0.5, JMAX + 0.5)

    # Cache spectra per (flavor_tag, j) so each channel is diagonalized once
    spec_cache = {}

    def get_channel(flav, j):
        key = (flav, float(j))
        if key in spec_cache:
            return spec_cache[key]
        th = theta_a if flav == "a" else theta_b
        kl = j - alpha_L
        kr = j - alpha_R
        left, right = sph.walls(kl, kr)
        if abs(kl) < 0.5 - 1e-9 and th is not None:
            left = ("theta", th)
        if far_puncture and abs(kr) < 0.5 - 1e-9 and th is not None:
            right = ("theta", th + math.pi)
        E, X = sph.spectrum(j, A_u, A_v, left, right, vectors=True, mu_u=mu_u, mu_v=mu_v)
        # Keep modes: wait, if E_keep_factor is None, keep ALL modes; otherwise keep |E - mu_F| < E_keep_factor * Lam
        # Note: even for large |Eb|, if |Ea| < 5*Lam then s_Lam(Ea) != 0, so keeping all modes (when M <= 2500)
        # or testing sensitivity to E_keep_factor is important. Let's support both!
        fv = f_val_a if (flav == "a" and (val_j_a is None or abs(j - val_j_a) < 1e-9)) else (
             f_val_b if (flav == "b" and (val_j_b is None or abs(j - val_j_b) < 1e-9)) else None)
        Et, occ = _occupations(E, mu_F, valence_tol=2e-4, f_val=fv)
        Xu = X[0::2, :]
        Xv = X[1::2, :]
        Au_avg = 0.5 * (Xu[:-1, :] + Xu[1:, :])  # shape (N, M)
        res = (Et, occ, Au_avg, Xv)
        spec_cache[key] = res
        return res

    Q_bub = np.zeros((P, P), dtype=float)
    max_val_overlap = 0.0
    n_pairs_used = 0
    E_cut = E_keep_factor * Lam if E_keep_factor is not None else np.inf

    # Sum over all j such that both j and j' = w - j are within our window
    # Wait: to be strictly symmetric in (j, j'), iterate over all j where |j| <= JMAX and |w - j| <= JMAX
    # If same_flavor, (j, j') and (j', j) give IDENTICAL contributions (M_{nm}(j, j') = -M_{mn}(j', j))!
    seen_pairs = set()
    for j in js:
        jp = w - j
        if abs(jp) > JMAX:
            continue
        if same_flavor:
            pair_key = (min(float(j), float(jp)), max(float(j), float(jp)))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            mult = 1.0 if abs(j - jp) < 1e-9 else 2.0
        else:
            mult = 1.0

        Ea, oa, Au_a, Av_a = get_channel("a", j)
        Eb, ob, Au_b, Av_b = get_channel("a" if same_flavor else "b", jp)

        # Filter to modes where at least one of |Ea|, |Eb| < E_cut
        # Even faster: find active indices for a and b
        act_a = np.abs(Ea) < E_cut
        act_b = np.abs(Eb) < E_cut
        if not np.any(act_a) and not np.any(act_b):
            continue

        # Sub-block strategy:
        #   Block 1: (act_a, act_b)
        #   Block 2: (act_a, ~act_b)  [only if ~act_b non-empty and E_cut < inf]
        #   Block 3: (~act_a, act_b)  [only if ~act_a non-empty and E_cut < inf]
        # Notice (~act_a, ~act_b) has erfc(|E|/Lam) < 1e-14 so W = 0!
        n_pairs_used += 1

        def accum_block(ia_mask, ib_mask):
            nonlocal max_val_overlap
            if not np.any(ia_mask) or not np.any(ib_mask):
                return
            ea = Ea[ia_mask]; oa_ = oa[ia_mask]
            eb = Eb[ib_mask]; ob_ = ob[ib_mask]
            W = _weight_matrix(ea, eb, Lam, oa_, ob_, eps=eps)
            if np.max(np.abs(W)) < 1e-15:
                return
            Aua = Au_a[:, ia_mask]; Ava = Av_a[:, ia_mask]
            Aub = Au_b[:, ib_mask]; Avb = Av_b[:, ib_mask]
            ma, mb = Aua.shape[1], Aub.shape[1]
            # Compute M_p (ma x mb) for all p = 0..P-1, flatten to (ma*mb, P)
            M_flat = np.empty((ma * mb, P), dtype=float)
            for p in range(P):
                wp = W_phi[:, p]
                # M_p = Aua^T diag(wp) Avb - Ava^T diag(wp) Aub
                Mp = (Aua.T * wp[None, :]) @ Avb - (Ava.T * wp[None, :]) @ Aub
                M_flat[:, p] = Mp.ravel()
            if check_valence_vanish and same_flavor and abs(j - jp) < 1e-9 and (ia_mask is ib_mask):
                # Check if any pair has both ea == 0 and eb == 0 (same state iz == iz)
                za = np.where(np.abs(ea) < 1e-5)[0]
                if len(za):
                    for iz in za:
                        ov = float(np.max(np.abs(M_flat[iz * mb + iz, :])))
                        if ov > max_val_overlap:
                            max_val_overlap = ov
            w_flat = W.ravel()
            # Q_bub += mult * (-0.5) * M_flat^T @ diag(w_flat) @ M_flat
            Q_bub[:] += (-0.5 * mult) * ((M_flat.T * w_flat[None, :]) @ M_flat)

        accum_block(act_a, act_b)
        if np.any(~act_b) and np.any(act_a):
            accum_block(act_a, ~act_b)
        if np.any(~act_a) and np.any(act_b):
            accum_block(~act_a, act_b)

    Q = Q_uv + Q_bub
    Q = 0.5 * (Q + Q.T)
    return dict(
        Q=Q,
        Q_uv=Q_uv,
        Q_bub=Q_bub,
        G_S2=G_S2,
        G_H2=G_H2,
        n_pairs_used=n_pairs_used,
        max_valence_self_overlap=max_val_overlap,
    )


def direct_nambu_fd_check(
    sph,
    A_u,
    A_v,
    mu_u,
    mu_v,
    w,
    phi_v,
    Lam,
    JMAX,
    alpha_L=0.5,
    alpha_R=0.0,
    theta_a=None,
    theta_b=None,
    mu_F=0.0,
    fd_eps=1e-3,
    far_puncture=False,
):
    """Independent direct verification by building the explicit Nambu-doubled matrix H_BdG[eps * phi]
    in each coupled channel pair (j, w - j) and taking the central second finite difference of
    2 * [Tr w_Lambda(H_BdG) + (Lambda / (4 pi sqrt(pi))) * eps^2 * int dOmega |phi|^2].

    Note: assumes no degenerate zero-energy crossing at mu_F (e.g. non-valence mu_F or empty/filled shift),
    so Tr w_Lambda(H_BdG) is smooth in eps. Matches <phi | K_Phi^(Lam) | phi> to O(fd_eps^2).
    """
    N = sph.N
    Om_v = sph.Om_v
    h = sph.h
    js = np.arange(-JMAX + 0.5, JMAX + 0.5)
    same_flavor = (theta_a == theta_b)

    def build_H_dense(j, th):
        kl = j - alpha_L
        kr = j - alpha_R
        left, right = sph.walls(kl, kr)
        if abs(kl) < 0.5 - 1e-9 and th is not None:
            left = ("theta", th)
        if far_puncture and abs(kr) < 0.5 - 1e-9 and th is not None:
            right = ("theta", th + math.pi)
        d, o, s, lo, hi, M = sph.tridiag_arrays(
            j, A_u, A_v, left, right, mu_u=mu_u + mu_F, mu_v=mu_v + mu_F
        )
        H = np.diag(d) + np.diag(o, 1) + np.diag(o, -1)
        return H, s, lo, hi, M

    def pair_energy(j, jp, amp):
        Ha, sa, loa, hia, Ma = build_H_dense(j, theta_a)
        Hb, sb, lob, hib, Mb = build_H_dense(jp, theta_b)
        na = hia - loa
        nb = hib - lob
        # Coupling matrix V_full of shape (Ma, Mb) in raw X coordinates:
        # <Xa | V_full | Xb> = sum_k Om_v[k] phi_v[k] * [ 0.5*(Xu_a[k]+Xu_a[k+1])*Xv_b[k] - Xv_a[k]*0.5*(Xu_b[k]+Xu_b[k+1]) ]
        # Wait: in Y = W^{1/2} X coordinates, X = diag(s) Y, so V_Y = diag(sa) V_full[loa:hia, lob:hib] diag(sb).
        V_full = np.zeros((Ma, Mb), dtype=float)
        wp = amp * Om_v * phi_v
        idx_u0 = 2 * np.arange(N)
        idx_u1 = 2 * np.arange(N) + 2
        idx_v = 2 * np.arange(N) + 1
        V_full[idx_u0, idx_v] += 0.5 * wp
        V_full[idx_u1, idx_v] += 0.5 * wp
        V_full[idx_v, idx_u0] -= 0.5 * wp
        V_full[idx_v, idx_u1] -= 0.5 * wp
        V_Y = (sa[:, None] * V_full[loa:hia, lob:hib]) * sb[None, :]
        # Nambu matrix: [[Ha, V_Y], [V_Y^T, -Hb]]
        # (Note: i * V_Y is anti-Hermitian -> Hermitian off-diagonal i*V_Y?
        #  Wait: M_nm = -i (u v' - v u'), so |M_nm|^2 is identical whether V_Y or i*V_Y!
        #  Use real symmetric [[Ha, V_Y], [V_Y^T, -Hb]] since eigenvalues of [[Ha, iV], [-iV^T, -Hb]]
        #  are IDENTICAL to [[Ha, V], [V^T, -Hb]] by unitary diag(I, i I)!)
        H_bdg = np.zeros((na + nb, na + nb), dtype=float)
        H_bdg[:na, :na] = Ha
        H_bdg[na:, na:] = -Hb
        H_bdg[:na, na:] = V_Y
        H_bdg[na:, :na] = V_Y.T
        evals = np.linalg.eigvalsh(H_bdg)
        return float(np.sum(w_lambda(evals, Lam)))

    # Notice: in a single pair (j, j'), H_bdg includes BOTH (j -> j') and (j' -> j),
    # which is 1 copy of the Nambu operator for the pair!
    # Wait: for a single self-paired flavor (same_flavor), summing over ALL (j, w-j) counts
    # each unordered pair {j, w-j} (with j != w-j) TWICE, matching Tr w_Lambda(H_BdG) for the full 1-flavor Nambu operator
    # (which has 1 copy of each j in upper block and 1 copy of each j' in lower block).
    # So each ordered (j, w-j) gives 1/2 of pair_energy(j, w-j) (because pair_energy puts j in upper AND j' in lower,
    # while (j', j) puts j' in upper AND j in lower -> same spectrum!).
    # Wait: for j == w-j, pair_energy(j, j) puts j in upper AND j in lower, which is 1 full block!
    # Let's check: sum over ALL ordered j of 0.5 * pair_energy(j, w-j) = sum_{j < j'} pair_energy(j, j') + 0.5 * pair_energy(j=w/2, j=w/2)!
    #Wait: when j = w/2, upper block is j and lower block is j -> that IS 1 full block, NOT 0.5!
    # Wait: CHECK THIS!
    # In the full 1-flavor Nambu operator: upper block has ALL j (once each), lower block has ALL j' (once each).
    # For a fixed w: upper j couples ONLY to lower j' = w - j!
    # So the full Nambu operator decomposes into DIRECT SUM of independent blocks B(j) = [[H_j, V_{j, w-j}], [V^T, -H_{w-j}]]
    # indexed by ALL j in Z + 1/2 (NO 0.5 factor!)!!
    # CHECK: upper block contains H_j ONCE for every j; lower block contains -H_{w-j} ONCE for every j (which hits every j' ONCE)!
    # YES!! Every j in Z + 1/2 gives ONE independent block B(j) = [[H_j, V_{j, w-j}], [V^T, -H_{w-j}]]!
    # And for same_flavor, B(j) and B(w-j) are unitarily equivalent (up to sign flip of eigenvalues, which w_Lambda is even under!).
    # So summing B(j) over ALL j gives Gamma_Lambda = sum_j Tr w_Lambda(B(j)),
    # and K_Phi = 2 * d^2 Gamma_Lambda / d(eps^2) (since Gamma_Lambda = Gamma_0 + (1/2) eps^2 * (1/2) <phi|K|phi> -> Wait:
    # Gamma_Lambda = (1/2) <Phi|K|Phi>, so d^2 Gamma_Lambda / d(eps^2) = <phi|K|phi>!!).
    # Let's double check! Gamma_Lambda(eps) = Gamma(0) + (1/2) eps^2 <phi|K|phi> + O(eps^4)
    # => [Gamma(eps) + Gamma(-eps) - 2 Gamma(0)] / eps^2 = <phi|K|phi>!!
    E0 = 0.0
    Ep = 0.0
    seen = set()
    for j in js:
        jp = w - j
        if abs(jp) > JMAX:
            continue
        if same_flavor:
            pk = (min(float(j), float(jp)), max(float(j), float(jp)))
            if pk in seen:
                continue
            seen.add(pk)
            mult = 1.0 if abs(j - jp) < 1e-9 else 2.0
        else:
            mult = 1.0
        E0 += mult * pair_energy(j, jp, 0.0)
        Ep += mult * pair_energy(j, jp, fd_eps)
    # Since pair_energy is strictly even in amp (unitary diag(I, -I) flips V -> -V),
    # [Gamma(eps) + Gamma(-eps) - 2 Gamma(0)] / eps^2 = 2 * (Ep - E0) / eps^2.
    # Add UV counterterm: Gamma_UV(eps) = +(Lam / (4 pi sqrt(pi))) * eps^2 * 2 pi h sum Om_v^2 phi_v^2
    # => 2 * (Gamma_UV(eps) - 0) / eps^2 = (Lam / sqrt(pi)) * h sum Om_v^2 phi_v^2 = (Lam / (2 pi sqrt(pi))) * G_S2!
    uv_term = (Lam / SQPI) * float(h * np.sum((Om_v ** 2) * (phi_v ** 2)))
    return 2.0 * (Ep - E0) / (fd_eps ** 2) + uv_term


class DiracCache:
    """Cache Dirac spectra (E, Au_avg, Xv) for a fixed axisymmetric background (A, mu)
    on Sphere(L, h), reusing regular channels across all windings w, cutoffs Lam,
    frequency shifts eps, and flavor blocks."""

    def __init__(self, sph, A_u, A_v, mu_u, mu_v, alpha_L=0.5, alpha_R=0.0, far_puncture=False, max_reg_cache=12):
        self.sph = sph
        self.A_u = np.asarray(A_u, dtype=float)
        self.A_v = np.asarray(A_v, dtype=float)
        self.mu_u = np.asarray(mu_u, dtype=float)
        self.mu_v = np.asarray(mu_v, dtype=float)
        self.alpha_L = float(alpha_L)
        self.alpha_R = float(alpha_R)
        self.far_puncture = bool(far_puncture)
        self.max_reg_cache = int(max_reg_cache)
        self._sing_cache = {}
        self._reg_cache = {}
        self._reg_order = []

    def is_singular(self, j):
        kl = j - self.alpha_L
        kr = j - self.alpha_R
        return (abs(kl) < 0.5 - 1e-9) or (self.far_puncture and abs(kr) < 0.5 - 1e-9)

    def get(self, j, theta=None):
        jf = float(j)
        sing = self.is_singular(jf)
        key = (jf, None if (not sing or theta is None) else round(float(theta), 12))
        if sing:
            if key in self._sing_cache:
                return self._sing_cache[key]
        else:
            if key in self._reg_cache:
                return self._reg_cache[key]
        kl = jf - self.alpha_L
        kr = jf - self.alpha_R
        left, right = self.sph.walls(kl, kr)
        if abs(kl) < 0.5 - 1e-9 and theta is not None:
            left = ("theta", float(theta))
        if self.far_puncture and abs(kr) < 0.5 - 1e-9 and theta is not None:
            right = ("theta", float(theta) + math.pi)
        E, X = self.sph.spectrum(jf, self.A_u, self.A_v, left, right, vectors=True,
                                 mu_u=self.mu_u, mu_v=self.mu_v)
        Xu = X[0::2, :]
        Xv = X[1::2, :]
        Au_avg = 0.5 * (Xu[:-1, :] + Xu[1:, :])
        res = (E, Au_avg, Xv)
        if sing:
            self._sing_cache[key] = res
        elif self.max_reg_cache > 0:
            while len(self._reg_order) >= self.max_reg_cache:
                old = self._reg_order.pop(0)
                self._reg_cache.pop(old, None)
            self._reg_cache[key] = res
            self._reg_order.append(key)
        return res


def compute_K_multi(
    dcache,
    w,
    Phi_basis,
    Lams_and_eps,
    JMAX,
    pairings,
    mu_F=0.0,
    E_keep_factor=5.5,
    valence_tol=2e-4,
):
    """Fast simultaneous evaluation of Q(Lam, eps) across multiple (Lam, eps) pairs AND
    multiple flavor pairings on the same background (reusing all regular-regular overlaps).

    Parameters
    ----------
    dcache : DiracCache
    w : int (azimuthal winding of delta Phi = e^{i w phi} phi(theta))
    Phi_basis : ndarray (N, P)
    Lams_and_eps : list of (Lam, eps) tuples
    JMAX : int
    pairings : dict[name -> list of (weight, theta_a, theta_b, f_val_a, f_val_b, val_j_a, val_j_b)]
      e.g. for O(N)xO(N) with 2 blocks:
        [(0.5, th0, th0, fv0, fv0, vj0, vj0), (0.5, th1, th1, fv1, fv1, vj1, vj1)]
      or for split U(N):
        [(1.0, th0, th1, fv0, fv1, vj0, vj1)]
    mu_F : float (Fermi level on this grid)

    Returns
    -------
    dict with G_S2, G_H2, and results[name][(Lam, eps)] = Q matrix (P x P), plus diagnostics.
    """
    sph = dcache.sph
    P = Phi_basis.shape[1]
    Om_v = sph.Om_v
    h = sph.h
    wS2 = 2.0 * math.pi * h * (Om_v ** 2)
    wH2 = 2.0 * math.pi * h * Om_v
    G_S2 = (Phi_basis * wS2[:, None]).T @ Phi_basis
    G_H2 = (Phi_basis * wH2[:, None]).T @ Phi_basis
    W_phi = Om_v[:, None] * Phi_basis

    Lam_max = max(float(L) for L, _ in Lams_and_eps)
    eps_max = max(abs(float(e)) for _, e in Lams_and_eps)
    E_cut = E_keep_factor * Lam_max + 0.5 * eps_max if E_keep_factor is not None else np.inf

    # Identify all channels that are "special" (either singular at a wall or holding a valence level)
    special_js = set()
    js = np.arange(-JMAX + 0.5, JMAX + 0.5)
    for j in js:
        if dcache.is_singular(float(j)):
            special_js.add(float(j))
    for plist in pairings.values():
        for (_, _, _, fva, fvb, vja, vjb) in plist:
            if fva is not None and vja is not None:
                special_js.add(float(vja))
            if fvb is not None and vjb is not None:
                special_js.add(float(vjb))

    def accum_pair(Q_dict, mult, Ea_raw, Au_a, Av_a, Eb_raw, Au_b, Av_b, fva, fvb, same_state_pair):
        Ea, oa = _occupations(Ea_raw, mu_F, valence_tol=valence_tol, f_val=fva)
        Eb, ob = _occupations(Eb_raw, mu_F, valence_tol=valence_tol, f_val=fvb)
        act_a = np.abs(Ea) < E_cut
        act_b = np.abs(Eb) < E_cut
        max_ov = 0.0

        def do_block(ia_mask, ib_mask, check_diag):
            nonlocal max_ov
            if not np.any(ia_mask) or not np.any(ib_mask):
                return
            ea = Ea[ia_mask]; oa_ = oa[ia_mask]
            eb = Eb[ib_mask]; ob_ = ob[ib_mask]
            Aua = Au_a[:, ia_mask]; Ava = Av_a[:, ia_mask]
            Aub = Au_b[:, ib_mask]; Avb = Av_b[:, ib_mask]
            ma, mb = Aua.shape[1], Aub.shape[1]
            M_flat = np.empty((ma * mb, P), dtype=float)
            for p in range(P):
                wp = W_phi[:, p]
                Mp = (Aua.T * wp[None, :]) @ Avb - (Ava.T * wp[None, :]) @ Aub
                M_flat[:, p] = Mp.ravel()
            if check_diag:
                za = np.where(np.abs(ea) < 1e-4)[0]
                for iz in za:
                    ov = float(np.max(np.abs(M_flat[iz * mb + iz, :])))
                    if ov > max_ov:
                        max_ov = ov
            for key_le in Lams_and_eps:
                Lam_k, eps_k = key_le
                W = _weight_matrix(ea, eb, float(Lam_k), oa_, ob_, eps=float(eps_k))
                if np.max(np.abs(W)) < 1e-15:
                    continue
                Q_dict[key_le][:] += (-0.5 * mult) * ((M_flat.T * W.ravel()[None, :]) @ M_flat)

        do_block(act_a, act_b, check_diag=same_state_pair)
        if np.any(~act_b) and np.any(act_a):
            do_block(act_a, ~act_b, check_diag=False)
        if np.any(~act_a) and np.any(act_b):
            do_block(~act_a, act_b, check_diag=False)
        return max_ov

    # 1. Regular-regular pairs (shared by ALL pairings!)
    Q_reg = {key_le: np.zeros((P, P), dtype=float) for key_le in Lams_and_eps}
    seen_reg = set()
    n_reg = 0
    for j in js:
        jf = float(j)
        jp = float(w - jf)
        if abs(jp) > JMAX:
            continue
        if (jf in special_js) or (jp in special_js):
            continue
        pk = (min(jf, jp), max(jf, jp))
        if pk in seen_reg:
            continue
        seen_reg.add(pk)
        mult = 1.0 if abs(jf - jp) < 1e-9 else 2.0
        Ea, Aua, Ava = dcache.get(jf, None)
        Eb, Aub, Avb = dcache.get(jp, None)
        accum_pair(Q_reg, mult, Ea, Aua, Ava, Eb, Aub, Avb, None, None, abs(jf - jp) < 1e-9)
        n_reg += 1

    # 2. Special pairs (at least one of j, w - j is in special_js), cached by (j, jp, tha, thb, fva, fvb)
    spec_pair_cache = {}
    results = {}
    max_val_ov = {}

    for pname, plist in pairings.items():
        Q_tot = {key_le: (float(key_le[0]) / (2.0 * math.pi * SQPI)) * G_S2 + Q_reg[key_le].copy()
                 for key_le in Lams_and_eps}
        mov = 0.0
        for (wb, tha, thb, fva, fvb, vja, vjb) in plist:
            same_flav = (tha == thb) and (fva == fvb) and (vja == vjb)
            seen_sp = set()
            for j in js:
                jf = float(j)
                jp = float(w - jf)
                if abs(jp) > JMAX:
                    continue
                if (jf not in special_js) and (jp not in special_js):
                    continue
                if same_flav:
                    pk = (min(jf, jp), max(jf, jp))
                    if pk in seen_sp:
                        continue
                    seen_sp.add(pk)
                    mult = 1.0 if abs(jf - jp) < 1e-9 else 2.0
                else:
                    mult = 1.0
                fa_use = fva if (fva is not None and vja is not None and abs(jf - vja) < 1e-9) else None
                fb_use = fvb if (fvb is not None and vjb is not None and abs(jp - vjb) < 1e-9) else None
                tha_use = tha if dcache.is_singular(jf) else None
                thb_use = thb if dcache.is_singular(jp) else None
                ckey = (jf, jp, tha_use, thb_use, fa_use, fb_use)
                if ckey not in spec_pair_cache:
                    Q_sp = {key_le: np.zeros((P, P), dtype=float) for key_le in Lams_and_eps}
                    Ea, Aua, Ava = dcache.get(jf, tha_use)
                    Eb, Aub, Avb = dcache.get(jp, thb_use)
                    same_state = same_flav and (abs(jf - jp) < 1e-9)
                    ov = accum_pair(Q_sp, 1.0, Ea, Aua, Ava, Eb, Aub, Avb, fa_use, fb_use, same_state)
                    spec_pair_cache[ckey] = (Q_sp, ov)
                Q_sp, ov = spec_pair_cache[ckey]
                if ov > mov:
                    mov = ov
                for key_le in Lams_and_eps:
                    Q_tot[key_le][:] += (wb * mult) * Q_sp[key_le]
        for key_le in Lams_and_eps:
            Q_tot[key_le] = 0.5 * (Q_tot[key_le] + Q_tot[key_le].T)
        results[pname] = Q_tot
        max_val_ov[pname] = mov

    return dict(G_S2=G_S2, G_H2=G_H2, Q=results, max_val_ov=max_val_ov, n_reg_pairs=n_reg)

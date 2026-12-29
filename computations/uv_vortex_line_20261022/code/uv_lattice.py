#!/usr/bin/env python3
"""Large-N_f saddles of the vortex line of the Abelian Higgs model, defined in the ultraviolet.

Model (Euclidean, N_f complex scalars, lambda = e^2 N_f, u = quartic coupling times N_f):
    S = int d^3x [ (N_f/(4 lambda)) f_{mu nu} f_{mu nu} + |D phi_i|^2 + sigma |phi_i|^2
                   - (N_f/g_c) sigma - (N_f/(4 u)) sigma^2 ].
u = None is the limit u -> infinity (quartic at its fixed point, sigma a Lagrange multiplier).
The line is the U(1) symmetry surface of the matter cut open along L.  After gauging, the Gauss law turns it into
exp(-(2 pi alpha N_f/lambda) int_L star f): the Maxwell term becomes (N_f/(2 lambda)) (f - 2 pi alpha delta_L)^2, and
finite action requires a(r -> 0) = alpha, where A = a(r) d theta (holonomy exp(2 pi i a) at radius r).

Static, rotationally symmetric saddle: a(rho), Sigma(rho) = r^2 sigma(r), rho = log r.  Action per unit line length and
flavor (physical units, r = e^rho):
    E = sum_m Tr sqrt(H_m) - E_vac - c sum_i e^{-rho_i} Sigma_i
        + (pi/lambda) int d rho e^{-2 rho} (d a/d rho)^2 - (pi/(2u)) int d rho e^{-2 rho} Sigma^2.
The matter part is the continuous-time radial lattice of computations/pi_flux_lines_20260923/code/radial_lattice_general.py
(Weyl frame H^2 x S^1, angular lattice of N_phi sites, radial spacing h in rho, bulk counterterm c calibrated in the
vacuum).  Field profiles are piecewise linear on field nodes in [core_rho, outer_rho].  Below core_rho the fields keep
their ultraviolet values (a = alpha, Sigma = core_sigma); above outer_rho they keep their values at the outer node.  The
outer gauge node is a free variable unless a_out is given; the outer Sigma node is fixed (sigma_out) unless None.
"""
from __future__ import annotations

import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

OLD = Path(__file__).resolve().parents[3] / "computations/pi_flux_lines_20260923/code"
sys.path.insert(0, str(OLD))
from radial_lattice_general import LatticeConfig, RadialLattice, NonPositiveMode, homogeneous_saddle  # noqa: E402,F401


class UVLattice(RadialLattice):
    def __init__(self, config: LatticeConfig, lam=None, u=None, a_out=None, sigma_out=0.0):
        if config.ir_holonomy is not None or config.ir_sigma is not None:
            raise ValueError("pass the infrared values through a_out / sigma_out")
        super().__init__(config)
        self.lam, self.u = lam, u
        c = config
        B = self._all_basis_at(self.rho)          # columns = field nodes 1..nf; the last one stays 1 above outer_rho
        self.a_out_fixed = a_out is not None
        self.s_out_fixed = sigma_out is not None
        self.Bs = B[:, :-1] if self.s_out_fixed else B
        self.Ba = B[:, :-1] if self.a_out_fixed else B
        lift = B[:, -1]
        self.sigma_bg = c.core_sigma + ((sigma_out - c.core_sigma) * lift if self.s_out_fixed else 0.0 * lift)
        self.a_bg = c.core_holonomy + ((a_out - c.core_holonomy) * lift if self.a_out_fixed else 0.0 * lift)
        self.ns, self.na = self.Bs.shape[1], self.Ba.shape[1]
        self.supp_s = [np.flatnonzero(self.Bs[:, k]) for k in range(self.ns)]
        self.supp_a = [np.flatnonzero(self.Ba[:, k]) for k in range(self.na)]
        # Maxwell term on the field nodes (exact for piecewise-linear a)
        nodes = self.field_nodes
        nf = len(nodes) - 1
        self.D = nodes[1] - nodes[0]
        self.Wm = (np.exp(-2 * nodes[:-1]) - np.exp(-2 * nodes[1:])) / 2.0
        self.Dm = np.zeros((nf, nf + 1))
        self.Dm[np.arange(nf), np.arange(nf)] = -1.0
        self.Dm[np.arange(nf), np.arange(1, nf + 1)] = 1.0
        self.P = np.zeros((nf + 1, self.na))
        self.P[1:1 + self.na, :] = np.eye(self.na)
        self.a_nodes_bg = np.full(nf + 1, c.core_holonomy)
        if self.a_out_fixed:
            self.a_nodes_bg[-1] = a_out
        if lam is not None:
            self.HM = (2 * np.pi / lam) / self.D ** 2 * self.P.T @ self.Dm.T @ (self.Wm[:, None] * self.Dm) @ self.P
        self.wq = self.h * np.exp(-2 * self.rho)
        if u is not None:
            self.HQ = -(np.pi / u) * self.Bs.T @ (self.wq[:, None] * self.Bs)
        self.mass_s = self.Bs.T @ ((self.h * self.d)[:, None] * self.Bs)
        self.mass_a = self.Ba.T @ ((self.h * self.d)[:, None] * self.Ba)

    # ------------------------------------------------------------------ profiles
    def fields(self, state):
        return self.sigma_bg + self.Bs @ state[:self.ns], self.a_bg + self.Ba @ state[self.ns:]

    def node_values(self, state):
        """(Sigma, a) at the field nodes."""
        Bn = self._all_basis_at(self.field_nodes)
        Bs = Bn[:, :-1] if self.s_out_fixed else Bn
        Ba = Bn[:, :-1] if self.a_out_fixed else Bn
        c = self.config
        s_bg = c.core_sigma + ((self.sigma_bg[-1] - c.core_sigma) * Bn[:, -1] if self.s_out_fixed else 0.0)
        a_bg = c.core_holonomy + ((self.a_nodes_bg[-1] - c.core_holonomy) * Bn[:, -1] if self.a_out_fixed else 0.0)
        return s_bg + Bs @ state[:self.ns], a_bg + Ba @ state[self.ns:]

    # ------------------------------------------------------------------ action, gradient, Hessian
    def raw(self, state, hessian=False):
        ns, na = self.ns, self.na
        sig, gau = self.fields(state)
        nr = self.rho.size
        scalar = np.zeros(nr)
        current = np.zeros(nr)
        energy = 0.0
        H = np.zeros((ns + na, ns + na)) if hessian else None
        d2 = self.d ** 2
        for m, alt, w in self.terms:
            e, U = self.spectrum(m, sig, gau, alt)
            local = (U * U) @ (1 / (2 * e))
            scalar += w * d2 * local
            first = -2 / self.dp * np.sin(self.dp * (m - gau))
            current += w * d2 * first * local
            energy += w * float(e.sum())
            if hessian:
                ne = e.size
                V = np.empty((ns + na, ne, ne))
                for k in range(ns):
                    idx = self.supp_s[k]
                    v = d2[idx] * self.Bs[idx, k]
                    V[k] = (U[idx] * v[:, None]).T @ U[idx]
                va = d2 * first
                for k in range(na):
                    idx = self.supp_a[k]
                    v = va[idx] * self.Ba[idx, k]
                    V[ns + k] = (U[idx] * v[:, None]).T @ U[idx]
                Wt = -1 / (2 * e[:, None] * e[None, :] * (e[:, None] + e[None, :]))
                flat = V.reshape(ns + na, -1)
                H += w * (flat * Wt.ravel()) @ flat.T
                H[ns:, ns:] += w * self.Ba.T @ ((2 * np.cos(self.dp * (m - gau)) * d2 * local)[:, None] * self.Ba)
        scalar -= self.ct_node
        action_matter = energy - self.vacuum_energy - float(self.ct_node @ sig)
        g_s = self.Bs.T @ scalar
        g_a = self.Ba.T @ current
        action_maxwell = 0.0
        if self.lam is not None:
            A = self.a_nodes_bg + self.P @ state[ns:]
            dA = self.Dm @ A
            action_maxwell = (np.pi / self.lam) * float(dA @ (self.Wm * dA)) / self.D ** 2
            g_a = g_a + (2 * np.pi / self.lam) / self.D ** 2 * self.P.T @ (self.Dm.T @ (self.Wm * dA))
            if hessian:
                H[ns:, ns:] += self.HM
        action_quartic = 0.0
        if self.u is not None:
            action_quartic = -(np.pi / (2 * self.u)) * float(self.wq @ sig ** 2)
            g_s = g_s - (np.pi / self.u) * self.Bs.T @ (self.wq * sig)
            if hessian:
                H[:ns, :ns] += self.HQ
        if hessian:
            H = (H + H.T) / 2
        return {"action": action_matter + action_maxwell + action_quartic, "action_matter": action_matter,
                "action_maxwell": action_maxwell, "action_quartic": action_quartic,
                "gradient": np.r_[g_s, g_a], "gap_density": scalar / self.d, "current_density": current / self.d,
                "hessian": H, "sigma": sig, "gauge": gau}

    def preconditioned_force(self, g):
        ws = self.Bs.T @ (self.h * self.d)
        wa = self.Ba.T @ (self.h * self.d)
        return g / np.r_[ws, wa]

    # ------------------------------------------------------------------ stability of a saddle
    def reduced_hessian(self, H):
        ns = self.ns
        ss, sa, aa = H[:ns, :ns], H[:ns, ns:], H[ns:, ns:]
        red = aa - sa.T @ np.linalg.solve(ss, sa)
        return (red + red.T) / 2, ss

    def stability(self, H, k=6):
        red, ss = self.reduced_hessian(H)
        ev_red = eigh(red, self.mass_a, eigvals_only=True)
        ev_ss = eigh(ss, self.mass_s, eigvals_only=True)
        return ev_red[:k], ev_ss[-1]


def newton(lat: UVLattice, x0, tol=1e-9, max_iter=60, verbose=False):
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
        lam = 1.0
        accepted = False
        while lam > 1e-3:
            try:
                trial = lat.raw(x + lam * step, hessian=True)
            except NonPositiveMode:
                lam *= 0.5
                continue
            if np.linalg.norm(lat.preconditioned_force(trial["gradient"])) < gn * (1 - 0.05 * lam) or lam < 0.02:
                x = x + lam * step
                raw = trial
                accepted = True
                break
            lam *= 0.5
        if not accepted:
            return x, raw, False, it, history
    return x, raw, False, max_iter, history


def smooth_step(rho, center, width):
    return 0.5 * (1 + np.tanh((rho - center) / width))


def initial_state(lat: UVLattice, a_ir, sigma_ir, center, width, sigma_center=None):
    """Smooth screened initial shape on the field nodes (coefficients are deviations from the core values)."""
    c = lat.config
    nodes = lat.field_nodes[1:]
    sa = smooth_step(nodes, center, width)
    ss = smooth_step(nodes, center if sigma_center is None else sigma_center, width)
    xs = (sigma_ir - c.core_sigma) * ss
    xa = (a_ir - c.core_holonomy) * sa
    if lat.s_out_fixed:
        lift = lat._all_basis_at(nodes)[:, -1]
        xs = xs[:-1] - ((lat.sigma_bg[-1] - c.core_sigma) * lift)[:-1]
    if lat.a_out_fixed:
        lift = lat._all_basis_at(nodes)[:, -1]
        xa = xa[:-1] - ((lat.a_nodes_bg[-1] - c.core_holonomy) * lift)[:-1]
    return np.r_[xs, xa]


def lattice_sigma_star(alpha, spacing=0.2, angular_sites=24, padding=5.0, calibration_padding=8.0):
    """Homogeneous lattice gap solution at holonomy alpha (standard falloff), same regulator."""
    cfg = LatticeConfig(core_rho=-2, outer_rho=6, matter_padding=padding, spacing=spacing, field_spacing=spacing,
                        angular_sites=angular_sites, core_holonomy=alpha, core_sigma=-0.1,
                        calibration_padding=calibration_padding)
    lo = -min((2 * np.sin(np.pi / angular_sites * (m - alpha)) / (2 * np.pi / angular_sites)) ** 2
              for m in range(angular_sites)) + 1e-6
    return homogeneous_saddle(cfg, solve_fraction=False, sigma_bracket=(lo, 0.24))["sigma"]

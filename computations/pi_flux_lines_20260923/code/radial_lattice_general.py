#!/usr/bin/env python3
"""Continuous-time radial lattice for a holonomy line with arbitrary alpha and flavor-split boundary conditions.

Generalization of src/adar_piflux/radial_causal_lattice.py (September 8) to
  * a core holonomy alpha (instead of 1/2) with an optional screened interior toward ir_holonomy,
  * a fraction f of the flavors with the alternate falloff in the channels A (implemented as the growing
    zero-frequency tail at the inner matter wall),
  * the ell = 0 coupled (delta sigma, delta a_phi) fluctuation kernel at Euclidean/retarded frequency.

Geometry: Weyl frame H^2 x S^1, rho = log r.  For a mode of circle label m and line momentum E the matter
pencil is  -d_rho^2 + (2/dphi sin(dphi (m - a(rho))/2))^2 + Sigma(rho) = E^2 e^{2 rho}  on the angular lattice of
N_phi sites; the static action per unit line length and flavor is  sum_m w_m Tr sqrt(H_m) - c int e^{-rho} Sigma,
with the bulk counterterm c calibrated in the vacuum.  The line direction z is continued to Lorentzian time for the
retarded kernel; poles at omega = i kappa are growing modes.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from functools import lru_cache
import math

import numpy as np
from scipy.linalg import eigh_tridiagonal, eigh
from scipy.optimize import brentq


class NonPositiveMode(ValueError):
    pass


@dataclass(frozen=True)
class LatticeConfig:
    core_rho: float = -2.0
    outer_rho: float = 6.0
    matter_padding: float = 5.0
    spacing: float = 0.2
    field_spacing: float = 0.2
    angular_sites: int = 24
    core_holonomy: float = 0.5
    core_sigma: float = -0.1683737686
    ir_holonomy: float | None = None      # None: homogeneous background at core_holonomy
    ir_sigma: float | None = None         # None: homogeneous
    alt_channels: tuple = ()               # physical channel labels m in {0, 1} with the alternate falloff
    alt_fraction: float = 0.0
    calibration_padding: float = 8.0


class RadialLattice:
    def __init__(self, config: LatticeConfig):
        c = self.config = config
        if c.angular_sites < 4 or c.angular_sites % 2:
            raise ValueError("even angular_sites >= 4 required")
        n = math.ceil((c.outer_rho - c.core_rho + 2 * c.matter_padding) / c.spacing)
        self.h = (c.outer_rho - c.core_rho + 2 * c.matter_padding) / n
        self.rho = np.linspace(c.core_rho - c.matter_padding, c.outer_rho + c.matter_padding, n + 1)[1:-1]
        nf = math.ceil((c.outer_rho - c.core_rho) / c.field_spacing)
        self.field_nodes = np.linspace(c.core_rho, c.outer_rho, nf + 1)
        self.count = nf - 1                       # interior hat functions (fields vanish at core and outer edge)
        self.dp = 2 * np.pi / c.angular_sites
        self.channels = np.arange(c.angular_sites)
        self.d = np.exp(-self.rho)
        self.off = -self.d[:-1] * self.d[1:] / self.h ** 2
        all_basis = self._all_basis_at(self.rho)
        self.basis = all_basis[:, :-1]
        lift = all_basis[:, -1]
        ir_s = c.core_sigma if c.ir_sigma is None else c.ir_sigma
        ir_a = c.core_holonomy if c.ir_holonomy is None else c.ir_holonomy
        self.sigma_background = c.core_sigma + (ir_s - c.core_sigma) * lift
        self.gauge_background = c.core_holonomy + (ir_a - c.core_holonomy) * lift
        # flavor weights: (channel label, alternate flag, weight)
        self.terms = []
        for m in self.channels:
            if m in c.alt_channels and c.alt_fraction > 0:
                self.terms.append((int(m), False, 1.0 - c.alt_fraction))
                self.terms.append((int(m), True, c.alt_fraction))
            else:
                self.terms.append((int(m), False, 1.0))
        # vacuum energy (all standard, a = 0, sigma = 0) and bulk counterterm
        self.vacuum_energy = 0.0
        for m in self.channels:
            e, _ = self.spectrum(m, np.zeros_like(self.rho), np.zeros_like(self.rho), False)
            self.vacuum_energy += float(e.sum())
        self.bulk_counterterm_coefficient = bulk_counterterm(self.h, c.angular_sites, c.calibration_padding)
        self.ct_node = self.bulk_counterterm_coefficient * self.d
        self.mass = self.basis.T @ ((self.h * self.d)[:, None] * self.basis)

    # ------------------------------------------------------------------ geometry helpers
    def _all_basis_at(self, rho):
        nodes = self.field_nodes
        x = np.asarray(rho, dtype=float)
        b = np.maximum(1 - np.abs((x[:, None] - nodes[None, 1:]) / (nodes[1] - nodes[0])), 0.0)
        b[x < nodes[0]] = 0
        b[x >= nodes[-1]] = 0
        b[x >= nodes[-1], -1] = 1
        return b

    def profiles(self, state):
        n = self.count
        return self.sigma_background + self.basis @ state[:n], self.gauge_background + self.basis @ state[n:]

    # ------------------------------------------------------------------ matter spectrum
    def spectrum(self, m, sigma, gauge, alternate):
        """Line-momentum spectrum of channel m: L f = E^2 W f with the zero-frequency tail integrated out at the
        inner wall (decaying for the standard, growing for the alternate falloff)."""
        potential = (2 * np.sin(self.dp * (m - gauge) / 2) / self.dp) ** 2 + sigma
        diag = self.d ** 2 * (2 / self.h ** 2 + potential)
        if potential[0] < 0:
            raise NonPositiveMode("negative matter radicand at the inner wall")
        exponent = 2 * np.arcsinh(self.h * np.sqrt(potential[0]) / 2)
        diag[0] -= self.d[0] ** 2 * np.exp(exponent if alternate else -exponent) / self.h ** 2
        vals, vec = eigh_tridiagonal(diag, self.off, lapack_driver="stebz", tol=1e-22, check_finite=False)
        if vals[0] <= 0:
            raise NonPositiveMode(f"m={m} alternate={alternate}: E^2={vals[0]}")
        return np.sqrt(vals), vec

    # ------------------------------------------------------------------ static action and its derivatives
    def raw(self, state, hessian=False):
        sigma, gauge = self.profiles(state)
        n = self.count
        scalar = np.zeros(self.rho.size)
        current = np.zeros(self.rho.size)
        energy = 0.0
        hmat = np.zeros((2 * n, 2 * n))
        for m, alt, w in self.terms:
            e, u = self.spectrum(m, sigma, gauge, alt)
            local = (u * u) @ (1 / (2 * e))
            scalar += w * self.d ** 2 * local
            first = -2 / self.dp * np.sin(self.dp * (m - gauge))
            current += w * self.d ** 2 * first * local
            energy += w * float(e.sum())
            if hessian:
                bs = self.d[:, None] ** 2 * self.basis
                bg = first[:, None] * bs
                vertices = np.array([(u * v[:, None]).T @ u for v in np.r_[bs.T, bg.T]])
                weight = -1 / (2 * e[:, None] * e[None, :] * (e[:, None] + e[None, :]))
                flat = vertices.reshape(2 * n, -1)
                hmat += w * (flat * weight.ravel()) @ flat.T
                hmat[n:, n:] += w * self.basis.T @ ((2 * np.cos(self.dp * (m - gauge)) * self.d ** 2 * local)[:, None] * self.basis)
        scalar -= self.ct_node
        gradient = np.r_[self.basis.T @ scalar, self.basis.T @ current]
        action = energy - self.vacuum_energy - float(self.ct_node @ sigma)
        return {"action": action, "gradient": gradient, "gap_density": scalar / self.d, "current_density": current / self.d,
                "hessian": hmat if hessian else None}

    def preconditioned_force(self, g):
        weights = self.basis.T @ (self.h * self.d)
        return g / np.r_[weights, weights]

    # ------------------------------------------------------------------ homogeneous densities at the center
    def center_densities(self, sigma_value, holonomy):
        """Gap density and current density at the central site for a homogeneous background."""
        i = int(np.argmin(abs(self.rho)))
        sig = np.full_like(self.rho, sigma_value)
        gau = np.full_like(self.rho, holonomy)
        gap = 0.0
        cur = 0.0
        for m, alt, w in self.terms:
            e, u = self.spectrum(m, sig, gau, alt)
            local = float(np.sum(u[i] ** 2 / (2 * e)))
            gap += w * self.d[i] * local
            cur += w * self.d[i] * (-2 / self.dp * np.sin(self.dp * (m - holonomy))) * local
        return gap - self.bulk_counterterm_coefficient, cur

    def metadata(self):
        return {"config": asdict(self.config), "spacing": self.h, "bulk_counterterm_coefficient": self.bulk_counterterm_coefficient,
                "terms": [(m, alt, w) for m, alt, w in self.terms if alt or w != 1.0], "continuum_certified": False}


@lru_cache(maxsize=32)
def bulk_counterterm(spacing, angular_sites, padding):
    """Vacuum gap density at the center of a large box, same regulator (all standard, a = 0, sigma = 0)."""
    cfg = LatticeConfig(core_rho=-2, outer_rho=2, matter_padding=padding, spacing=spacing, angular_sites=angular_sites,
                        core_holonomy=0.0, core_sigma=0.0, calibration_padding=padding)
    # build without recursion: replicate the geometry directly
    n = math.ceil((cfg.outer_rho - cfg.core_rho + 2 * cfg.matter_padding) / cfg.spacing)
    h = (cfg.outer_rho - cfg.core_rho + 2 * cfg.matter_padding) / n
    if abs(h - spacing) > 1e-10:
        raise ValueError("calibration box must be commensurate with the spacing")
    rho = np.linspace(cfg.core_rho - padding, cfg.outer_rho + padding, n + 1)[1:-1]
    d = np.exp(-rho)
    off = -d[:-1] * d[1:] / h ** 2
    dp = 2 * np.pi / angular_sites
    i = int(np.argmin(abs(rho)))
    total = 0.0
    for m in range(angular_sites):
        pot = (2 * np.sin(dp * m / 2) / dp) ** 2 * np.ones_like(rho)
        diag = d ** 2 * (2 / h ** 2 + pot)
        expo = 2 * np.arcsinh(h * np.sqrt(pot[0]) / 2)
        diag[0] -= d[0] ** 2 * np.exp(-expo) / h ** 2
        vals, vec = eigh_tridiagonal(diag, off, lapack_driver="stebz", tol=1e-22, check_finite=False)
        total += d[i] * float(np.sum(vec[i] ** 2 / (2 * np.sqrt(vals))))
    return total


# ---------------------------------------------------------------------- homogeneous lattice saddle
def homogeneous_saddle(cfg: LatticeConfig, solve_fraction=True, sigma_bracket=None):
    """Lattice values (sigma, f) at which the central gap density and current vanish for the given alpha and channels.
    solve_fraction=False keeps f = cfg.alt_fraction and solves the gap equation for sigma inside sigma_bracket
    (the current is then reported, it vanishes by symmetry at alpha = 0, 1/2 with C-symmetric assignments)."""
    alpha = cfg.core_holonomy
    dp = 2 * np.pi / cfg.angular_sites

    def make(sig, f):
        return RadialLattice(LatticeConfig(**{**asdict(cfg), "core_sigma": sig, "alt_fraction": f}))

    if not cfg.alt_channels or not solve_fraction:
        lat = make(cfg.core_sigma, cfg.alt_fraction)
        lo_bound = -min((2 * np.sin(dp * (m - alpha) / 2) / dp) ** 2 for m in range(cfg.angular_sites)) + 1e-6
        lo, hi = (lo_bound, 0.24) if sigma_bracket is None else sigma_bracket
        lo = max(lo, lo_bound)
        sig = brentq(lambda s: lat.center_densities(s, alpha)[0], lo, hi, xtol=1e-13)
        gap, cur = lat.center_densities(sig, alpha)
        return {"sigma": float(sig), "f": cfg.alt_fraction, "gap_residual": float(gap), "current": float(cur), "converged": True}
    from scipy.optimize import fsolve

    def residuals(x):
        s, f = x
        lat = make(s, f)
        return lat.center_densities(s, alpha)

    sol, info, ier, msg = fsolve(residuals, [cfg.core_sigma, cfg.alt_fraction], full_output=True, xtol=1e-12)
    gap, cur = residuals(sol)
    return {"sigma": float(sol[0]), "f": float(sol[1]), "gap_residual": float(gap), "current": float(cur), "converged": ier == 1, "message": msg}


# ---------------------------------------------------------------------- ell = 0 coupled kernel
class CoupledKernel:
    """Kernel for (delta sigma, delta a_phi) on the hat basis about the lattice profile `state`, at frequency omega
    (Euclidean/imaginary omega = i kappa for growing modes).  sigma is eliminated by its Schur complement."""

    def __init__(self, lattice: RadialLattice, state):
        self.lat = a = lattice
        self.n = n = a.count
        self.sigma, self.gauge = a.profiles(state)
        self.contact = np.zeros((2 * n, 2 * n))
        self.pairs = []
        self.min_e2 = np.inf
        for m, alt, w in a.terms:
            e, u = a.spectrum(m, self.sigma, self.gauge, alt)
            self.min_e2 = min(self.min_e2, e[0] ** 2)
            local = (u * u) @ (1 / (2 * e))
            self.contact[n:, n:] += w * a.basis.T @ ((2 * np.cos(a.dp * (m - self.gauge)) * a.d ** 2 * local)[:, None] * a.basis)
            bs = a.d[:, None] ** 2 * a.basis
            bg = (-2 / a.dp * np.sin(a.dp * (m - self.gauge)))[:, None] * bs
            active = np.flatnonzero(np.any(np.r_[bs.T, bg.T] != 0, axis=0))
            ij = np.triu_indices(len(e))
            v = np.array([((u[active] * b[active, None]).T @ u[active])[ij] for b in np.r_[bs.T, bg.T]])
            total = e[:, None] + e[None, :]
            weight = total / (2 * e[:, None] * e[None, :])
            self.pairs.append((v, total[ij] ** 2, 2 * w * weight[ij] * np.where(ij[0] == ij[1], 1, 2) / 2))
        self.mass = a.mass

    def kernel(self, kappa=0.0):
        """Static (kappa = 0) or growing-mode (omega = i kappa) kernel in the (s, b) basis."""
        h = self.contact.copy()
        for v, total2, weight in self.pairs:
            h -= (v * (weight / (total2 + kappa * kappa))[None, :]) @ v.T
        return (h + h.T) / 2

    def reduced(self, kappa=0.0):
        h = self.kernel(kappa)
        n = self.n
        ss, sb, bb = h[:n, :n], h[:n, n:], h[n:, n:]
        return bb - sb.T @ np.linalg.solve(ss, sb), ss

    def eigen(self, kappa=0.0, vectors=False):
        red, ss = self.reduced(kappa)
        out = eigh(red, self.mass, eigvals_only=not vectors)
        return out

    def poles(self, max_modes=3):
        static = self.eigen(0.0)
        result = []
        for index in range(min(max_modes, int(np.sum(static < -1e-7)))):
            def f(logk):
                return self.eigen(np.exp(logk))[index]
            upper = -self.lat.config.core_rho
            while f(upper) < 0:
                upper += 2
            lower = upper - 25
            if f(lower) >= 0:
                raise RuntimeError("pole not bracketed")
            root = float(np.exp(brentq(f, lower, upper, xtol=2e-10)))
            vals, vec = self.eigen(root, True)
            mode = vec[:, index]
            if mode[np.argmax(abs(mode))] < 0:
                mode = -mode
            red, ss = self.reduced(root)
            h = self.kernel(root)
            n = self.n
            s_part = -np.linalg.solve(ss, h[:n, n:] @ mode)
            full = np.r_[s_part, mode]
            result.append({"index": index, "kappa": root, "eigenvalue": float(vals[index]), "mode_b": mode, "mode_s": s_part,
                           "full_residual": float(np.linalg.norm(h @ full) / (np.linalg.norm(h) * np.linalg.norm(full)))})
        return result


if __name__ == "__main__":
    # validation against the September 8 coarse run: sigma_lattice = -0.16749964, poles kappa = 0.4645073, 0.0123290
    import time
    t0 = time.time()
    base = LatticeConfig(core_rho=-2, outer_rho=6, matter_padding=5, spacing=0.2, field_spacing=0.2, angular_sites=24,
                         core_holonomy=0.5, calibration_padding=8.0)
    cal = homogeneous_saddle(base)
    print("half-flux lattice gap:", cal, f"({time.time()-t0:.0f}s)")
    lat = RadialLattice(LatticeConfig(**{**asdict(base), "core_sigma": cal["sigma"]}))
    x = np.zeros(2 * lat.count)
    raw = lat.raw(x)
    force = lat.preconditioned_force(raw["gradient"])
    print("max scalar force", np.max(abs(force[:lat.count])), "max gauge force", np.max(abs(force[lat.count:])))
    K = CoupledKernel(lat, x)
    print("static reduced eigenvalues:", K.eigen(0.0)[:4], "(Sep 8: -0.343782, -0.122377, 0.118961, 0.329346)")
    for p in K.poles(2):
        print(f"pole {p['index']}: kappa={p['kappa']:.7f} (Sep 8: 0.4645073, 0.0123290) residual {p['full_residual']:.1e}, max|s|/max|b| = {np.max(abs(p['mode_s']))/np.max(abs(p['mode_b'])):.2e}")
    print(f"done ({time.time()-t0:.0f}s)")

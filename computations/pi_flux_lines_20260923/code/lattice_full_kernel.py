#!/usr/bin/env python3
"""Full collective kernel on the radial lattice at circle momentum ell, with radial gauge component and gauge projection.

Port of CausalLatticeKernel (src/adar_piflux/radial_causal_lattice.py, September 8) to the generalized lattice with
flavor-weighted alternate channels.  Fields: delta Sigma (n hats), delta a_phi (n hats), delta a_rho (nr link functions,
derivatives of the hats).  The pair sum connects channels m and m + ell.  At ell = 0 the radial component is pure gauge
and is projected out; at ell != 0 the gauge direction is (i d_ell lambda, d_rho lambda).  The sigma block is eliminated by
its Schur complement and the physical eigenvalues are taken against the gauge-field mass matrix on the complement of
the gauge direction.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh, null_space

from radial_lattice_general import RadialLattice


class FullKernel:
    def __init__(self, lattice: RadialLattice, state):
        self.lat = a = lattice
        self.n = n = a.count
        self.sigma, self.gauge = a.profiles(state)
        all_basis = a._all_basis_at(a.rho)
        self.radial_basis = np.diff(all_basis, axis=0) / a.h
        self.nr = self.radial_basis.shape[1]
        self.size = 2 * n + self.nr
        # flavor types: (weight, set of alternate channels)
        c = a.config
        if c.alt_channels and c.alt_fraction > 0:
            self.types = [(1.0 - c.alt_fraction, frozenset()), (c.alt_fraction, frozenset(int(m) for m in c.alt_channels))]
        else:
            self.types = [(1.0, frozenset())]
        self._spec = {}
        # contact terms (seagulls) for a_phi and a_rho
        self.contact = np.zeros((self.size, self.size), complex)
        for w, altset in self.types:
            for m in a.channels:
                e, u = self.spectrum(int(m), int(m) in altset)
                local = (u * u) @ (1 / (2 * e))
                self.contact[n:2 * n, n:2 * n] += w * a.basis.T @ ((2 * np.cos(a.dp * (m - self.gauge)) * a.d ** 2 * local)[:, None] * a.basis)
                adjacent = (u[:-1] * u[1:]) @ (1 / (2 * e))
                self.contact[2 * n:, 2 * n:] += w * 2 * self.radial_basis.T @ ((a.d[:-1] * a.d[1:] * adjacent)[:, None] * self.radial_basis)
        mid = (a.rho[1:] + a.rho[:-1]) / 2
        self.gauge_mass = np.zeros((n + self.nr, n + self.nr))
        self.gauge_mass[:n, :n] = a.mass
        self.gauge_mass[n:, n:] = self.radial_basis.T @ ((a.h * np.exp(-mid))[:, None] * self.radial_basis)
        self._pairs = {}

    def spectrum(self, m, alternate):
        key = (m % self.lat.config.angular_sites, alternate)
        if key not in self._spec:
            self._spec[key] = self.lat.spectrum(key[0], self.sigma, self.gauge, alternate)
        return self._spec[key]

    def _pairs_for(self, ell):
        a = self.lat
        n = self.n
        N = a.config.angular_sites
        rows = []
        for w, altset in self.types:
            for m in a.channels:
                m = int(m)
                e, v = self.spectrum(m, m in altset)
                m2 = (m + ell) % N
                ep, u = self.spectrum(m2, m2 in altset)
                bs = a.d[:, None] ** 2 * a.basis
                angular = -2 / a.dp * np.sin(a.dp * (m + ell / 2 - self.gauge))
                diagonal = np.r_[bs.T, (angular[:, None] * bs).T]
                active = np.flatnonzero(np.any(diagonal != 0, axis=0))
                vs = [(u[active] * b[active, None]).T @ v[active] for b in diagonal]
                br = (a.d[:-1] * a.d[1:])[:, None] * self.radial_basis
                links = np.flatnonzero(np.any(br != 0, axis=1))
                brl = br[links]
                vr = [1 / a.h * ((u[links] * brl[:, j, None]).T @ v[links + 1] - (u[links + 1] * brl[:, j, None]).T @ v[links]) for j in range(self.nr)]
                vertex = np.asarray(vs + vr).reshape(self.size, -1)
                total = ep[:, None] + e[None, :]
                weight = w * total / (2 * ep[:, None] * e[None, :])
                rows.append((vertex, total.ravel() ** 2, weight.ravel()))
        return rows

    def kernel(self, omega=0j, ell=0):
        if ell not in self._pairs:
            self._pairs = {ell: self._pairs_for(ell)}
        h = self.contact.copy()
        n = self.n
        phases = np.r_[np.ones(2 * n), 1j * np.ones(self.nr)]
        for v, total2, weight in self._pairs[ell]:
            w = -weight / (total2 - omega ** 2)
            bubble = (v * w.real[None, :]) @ v.T
            if abs(complex(omega ** 2).imag) > 1e-30:
                bubble = bubble + 1j * ((v * w.imag[None, :]) @ v.T)
            h += phases.conj()[:, None] * bubble * phases[None, :]
        return h

    def reduce(self, h, ell=0):
        a = self.lat
        n = self.n
        ss, sg = h[:n, :n], h[:n, n:]
        reduced = h[n:, n:] - h[n:, :n] @ np.linalg.solve(ss, sg)
        d_ell = 2 * np.sin(a.dp * ell / 2) / a.dp
        if ell == 0:
            gauge = np.r_[np.zeros((n, self.nr)), np.eye(self.nr)]
        else:
            gauge = np.r_[1j * d_ell * np.eye(n), np.eye(self.nr, n)]
        ward = float(np.linalg.norm(reduced @ gauge) / max(np.linalg.norm(reduced), 1e-30))
        projection = null_space(gauge.conj().T @ self.gauge_mass)
        mat = projection.conj().T @ reduced @ projection
        mass = projection.conj().T @ self.gauge_mass @ projection
        mat = (mat + mat.conj().T) / 2
        values = eigh(mat, mass, eigvals_only=True)
        return {"physical_eigenvalues": values, "ward_relative": ward}

    def static_check(self, ells=(0, 1, 2)):
        out = {}
        for ell in ells:
            h = self.kernel(0j, ell)
            r = self.reduce(h, ell)
            out[ell] = {"minimum": float(r["physical_eigenvalues"][0]), "lowest3": [float(x) for x in r["physical_eigenvalues"][:3]], "ward_relative": r["ward_relative"]}
        return out

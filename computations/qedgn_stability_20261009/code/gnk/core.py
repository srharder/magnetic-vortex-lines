"""Core numerics for the sigma (Hubbard-Stratonovich) kernels of QED-GN+ on H^2 x S^1.

Conventions are those of the QED3 kernels of the paper: unit-radius H^2, channels
j in Z + 1/2 with kappa_j = j - alpha, and the channel propagator
    S_j(u) = a_j(u) gamma^{u-hat} - i b_j(u) gamma^phi + c_j(u),
with c_j = 0 for the standard channels and, at half flux, the exceptional channel (kappa = 0)
    a_e = 1/(4 pi sinh(u/2)),  b_e = cos(theta)/(4 pi cosh(u/2)),  c_e = sin(theta)/(4 pi cosh(u/2)).
Kernels are normalized as 2 pi times the polarization of one flavor (one two-component Dirac fermion), so that the
sigma kernel tends to (pi/4) sqrt(lambda_nu + ell^2) and the photon kernels to (pi/8) sqrt(lambda_nu + ell^2).

The functions gauss_grid, safe_hyp2f1 and propagator_std follow the QED3 kernel code (fermion_kernel.py) with two
changes: the radial points are passed as an argument, and propagator_std returns b with the sign of kappa (the ell = 0
bubbles contain only b^2, so the sign matters only at ell >= 1).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.special import gamma as Gamma, hyp2f1

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
ROOT = SCRIPTS.parents[2]                      # repository root
OUT = ROOT / "computations" / "qedgn_stability_20261009" / "data"
CACHE = OUT / "cache"
PHOTON_DENSE = CACHE / "ell0_dense_photon_copy.npz"   # stored QED3 photon kernel table (189 nu values)

SEGMENTS = [0.0, 0.05, 0.15, 0.4, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 120.0, 300.0]
NODES = 48


def gauss_grid(nodes=NODES, segments=SEGMENTS):
    """Composite Gauss-Legendre nodes and weights on the segments (as in fermion_kernel.py)."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    us, ws = [], []
    for lo, hi in zip(segments[:-1], segments[1:]):
        us.append(0.5 * (hi - lo) * x + 0.5 * (hi + lo)); ws.append(0.5 * (hi - lo) * w)
    return np.concatenate(us), np.concatenate(ws)


class Grid:
    """A radial quadrature grid with its conical-function table P_{-1/2+i nu}(cosh u) - 1."""

    def __init__(self, nodes=NODES, segments=SEGMENTS, tag="g48"):
        self.nodes, self.segments, self.tag = nodes, list(segments), tag
        self.U, self.W = gauss_grid(nodes, segments)
        self.w = 1.0 / np.cosh(self.U / 2) ** 2           # w = sech^2(u/2)
        self.omw = np.tanh(self.U / 2) ** 2                # 1 - w without cancellation
        self.sh = np.sinh(self.U)
        self._Pm1 = {}

    # ---------------------------------------------------------------- conical functions
    def cache_file(self):
        return CACHE / f"conical_{self.tag}.npz"

    def load_cache(self):
        f = self.cache_file()
        if f.exists():
            d = np.load(f)
            if d["U"].shape == self.U.shape and np.allclose(d["U"], self.U):
                for p, v in zip(d["ps"], d["vals"]):
                    self._Pm1[float(p)] = v

    def save_cache(self):
        ps = sorted(self._Pm1)
        np.savez(self.cache_file(), ps=np.array(ps), vals=np.array([self._Pm1[p] for p in ps]), U=self.U)

    def Pm1(self, nus, verbose=False):
        """Dict nu -> P_{-1/2+i nu}(cosh u) - 1 on the grid (mpmath, dps 20, cached in CACHE)."""
        if not self._Pm1:
            self.load_cache()
        nus = [float(n) for n in nus]
        missing = [n for n in nus if n not in self._Pm1]
        if missing:
            t0 = time.time()
            mp.mp.dps = 20
            for n in missing:
                vals = np.empty_like(self.U)
                for i, u in enumerate(self.U):
                    vals[i] = float(mp.re(mp.legenp(-mp.mpf(1) / 2 + 1j * mp.mpf(n), 0, mp.cosh(mp.mpf(float(u))))) - 1)
                self._Pm1[n] = vals
            self.save_cache()
            if verbose:
                print(f"[{self.tag}] built {len(missing)} conical columns in {time.time() - t0:.0f}s")
        return {n: self._Pm1[n] for n in nus}

    # ---------------------------------------------------------------- transforms
    def T(self, k, Pm1=None):
        """Spherical transform 2 pi Int sinh u k(u) P_nu(cosh u) du; Pm1 = P - 1 (None: constant mode P = 1)."""
        P = 1.0 if Pm1 is None else (Pm1 + 1.0)
        return 2 * np.pi * np.sum(self.W * self.sh * k * P)

    def Tsub(self, k, Pm1):
        """Subtracted transform 2 pi Int sinh u k(u) [P_nu(cosh u) - 1] du (finite for 1/u^2 kernels)."""
        return 2 * np.pi * np.sum(self.W * self.sh * k * Pm1)


def safe_hyp2f1(a, b, c, w):
    """scipy hyp2f1 with an mpmath fallback where scipy fails (large non-integer parameters near w = 1)."""
    out = hyp2f1(a, b, c, w)
    bad = ~np.isfinite(out) | (np.abs(out) > 1e300)
    if np.any(bad):
        mp.mp.dps = 20
        for i in np.flatnonzero(bad):
            out[i] = float(mp.hyp2f1(a, b, c, mp.mpf(float(w[i]))))
    return out


def propagator_std(kappa, U):
    """(a, b) of the standard channel |kappa| on the radial points U; b flips sign for kappa < 0."""
    k = abs(float(kappa))
    w = 1.0 / np.cosh(U / 2) ** 2
    if k == 0:
        return 1.0 / (4 * np.pi * np.sinh(U / 2)), 1.0 / (4 * np.pi * np.cosh(U / 2))
    F = safe_hyp2f1(k, k, 1 + 2 * k, w); dF = (k * k / (1 + 2 * k)) * safe_hyp2f1(1 + k, 1 + k, 2 + 2 * k, w)
    f = w ** k * F; g = (w / k) * (k * w ** (k - 1) * F + w ** k * dF)
    norm = Gamma(1 + k) ** 2 / (4 * np.pi * Gamma(1 + 2 * k))
    s = 1.0 if kappa >= 0 else -1.0
    return norm * f / np.sinh(U / 2), s * norm * g / np.cosh(U / 2)


def propagator_std_mp(kappa, U, dps=20):
    """(a, b) of the standard channel kappa evaluated with mpmath hypergeometric functions at every radial point.
    scipy's hyp2f1(k, k; 1+2k; w) loses accuracy for k >~ 16 at intermediate w (checked against mpmath in run_checks)."""
    k = abs(float(kappa)); s = 1.0 if kappa >= 0 else -1.0
    if k == 0:
        return propagator_std(0.0, U)
    mp.mp.dps = dps
    km = mp.mpf(k)
    norm = mp.gamma(1 + km) ** 2 / (4 * mp.pi * mp.gamma(1 + 2 * km))
    a = np.empty_like(U); b = np.empty_like(U)
    for i, u in enumerate(U):
        um = mp.mpf(float(u)); w = 1 / mp.cosh(um / 2) ** 2
        F = mp.hyp2f1(km, km, 1 + 2 * km, w); dF = (km * km / (1 + 2 * km)) * mp.hyp2f1(1 + km, 1 + km, 2 + 2 * km, w)
        f = w ** km * F; gg = (w / km) * (km * w ** (km - 1) * F + w ** km * dF)
        a[i] = float(norm * f / mp.sinh(um / 2)); b[i] = s * float(norm * gg / mp.cosh(um / 2))
    return a, b


class ChannelStore:
    """Cache of standard-channel propagators (a, b) for kappa > 0 on a grid (b for kappa < 0 is -b)."""

    def __init__(self, grid: Grid):
        self.g = grid; self.ab = {}
        self.file = CACHE / f"channels_{grid.tag}.npz"
        if self.file.exists():
            d = np.load(self.file)
            if d["U"].shape == grid.U.shape and np.allclose(d["U"], grid.U):
                for k, a, b in zip(d["ks"], d["a"], d["b"]):
                    self.ab[float(k)] = (a, b)

    def get(self, kappa):
        k = abs(float(kappa))
        if k not in self.ab:
            self.ab[k] = propagator_std_mp(k, self.g.U)
        a, b = self.ab[k]
        return (a, b) if kappa >= 0 else (a, -b)

    def save(self):
        ks = sorted(self.ab)
        np.savez(self.file, ks=np.array(ks), a=np.array([self.ab[k][0] for k in ks]),
                 b=np.array([self.ab[k][1] for k in ks]), U=self.g.U)


# ------------------------------------------------------------------------------------------------ bubbles
# Euclidean one-loop: Gamma^(2) = (1/2) Tr[S dD S dD], dD = sigma (scalar vertex), dD = -i gamma^phi b (holonomy).
# With S(x,y) = a g_n - i b g_phi + c and S(y,x) = -a g_n - i b g_phi + c:
#   tr[S(x,y) S(y,x)]                 = 2(-a a' - b b' + c c')       -> K_ss  = + T[.]
#   tr[S(x,y) g_phi S(y,x) g_phi]     = 2(+a a' - b b' + c c')       -> K_bb  = - T[.]
#   -i tr[S(y,x) g_phi S(x,y)]        = -2(b c' + c b')              -> K_bs  = + T[.]
# (primes: the second propagator of the pair; at ell = 0 both are the same channel).

def Pi_sigma_std(kappa, U):
    """tr[S S] of a standard channel at ell = 0: -2 (a^2 + b^2)."""
    a, b = propagator_std(kappa, U)
    return -2.0 * (a * a + b * b)


def Pi_sigma_exc(theta, g: Grid):
    """tr[S S] of the half-flux exceptional channel with phase theta: -2 a^2 - cos(2 theta) w / (8 pi^2)."""
    return -2.0 / (16 * np.pi ** 2) * g.w / g.omw - np.cos(2 * theta) * g.w / (8 * np.pi ** 2)


def Pi_sigma_exc_pi2(g: Grid):
    """Exceptional channel at theta = pi/2: -(1/8 pi^2) w^2/(1-w) (decays as w^2: constant mode finite in the IR)."""
    return -(1.0 / (8 * np.pi ** 2)) * g.w ** 2 / g.omw


def lam(nu):
    return 0.25 + np.asarray(nu) ** 2

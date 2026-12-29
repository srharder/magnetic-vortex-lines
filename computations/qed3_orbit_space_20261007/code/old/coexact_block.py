#!/usr/bin/env python3
"""Stage 3, step B: the coexact photon block k_B(p) and the parity-odd mixing at circle momentum zero.

The H^2 polarization bitensor of channel j is Pi_{ab'} = P g_{ab'} + Q n_a n_{b'} with
    P = 2 (a^2 + b^2 + c^2),   Q = 4 a^2      (Allen-Jacobson conventions, n = grad u, g the parallel propagator).
Gauge invariance (Ward identity, verified below) makes it co-exact: Pi = (star d)_x (star d)_y Phi with
    Phi'(u) = sinh(u) (Q - P) = 2 sinh(u) (a^2 - b^2 - c^2),    Phi(inf) = 0.
For the unit-normalized coexact one-form star dY_p / sqrt(lambda_p), lambda_p = 1/4 + p^2, the kernel eigenvalue is
    k_B(p) = -lambda_p T[Phi](p)           (minus sign: K = -Pi for the fermion loop),
finite channel by channel (the log singularity of Phi at u = 0 is integrable), theta independent (b^2 + c^2 is).
Mixing: tr[S gamma^a S gamma^phi] = 4 i a c eps^{u a}; with a c = sin(theta)/(8 pi^2 sinh u) for the massless exceptional
channel the mixed bitensor is i sin(theta) m/(2 pi^2 sinh u), whose curl is a delta function of flux i sin(theta)/pi:
    K_{b chi} = (i sin theta / pi) delta(x, y),   kappa(p) = <sin theta> / (pi sqrt(lambda_p)) on the unit-normalized B.
Effective holonomy kernel after integrating out B (real Gaussian with imaginary linear coupling):
    K_eff(p) = K_bb(p) + kappa(p)^2 / k_B(p)
             = K_std(p) - <sin^2 theta>/cosh(pi p) + <sin theta>^2 / (pi^2 lambda_p k_B(p))."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import zeta as hurwitz

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fermion_kernel import (K_MAX, NODES, SEGMENTS, U, W, HolonomyKernel, conical_table, propagator_alt,  # noqa: E402
                            propagator_std)

REPO = Path(__file__).resolve().parents[4]        # <repo>/computations/qed3_orbit_space_20261007/code/old/<file>.py
OUT = REPO / "computations" / "qed3_orbit_space_20261007" / "data" / "cache"   # conical-function caches (rebuilt on first use, not shipped)
OUT.mkdir(parents=True, exist_ok=True)
LAM = lambda p: 0.25 + p * p  # noqa: E731


def _segment_of(i):
    return i // NODES


def phi_function(PmQ_func):
    """Phi(u_i) = Int_{u_i}^inf sinh v (P - Q)(v) dv on the grid, given a callable returning (P-Q) on an array of v."""
    # full-segment integrals
    seg_int = []
    for s in range(len(SEGMENTS) - 1):
        sl = slice(s * NODES, (s + 1) * NODES)
        seg_int.append(np.sum(W[sl] * np.sinh(U[sl]) * PmQ_func(U[sl])))
    tail_after = np.array([sum(seg_int[s + 1:]) for s in range(len(seg_int))])
    # partial integrals from each node to the end of its segment (log substitution v = u e^t for the first segments)
    x, w = np.polynomial.legendre.leggauss(24)
    Phi = np.empty_like(U)
    for i, u in enumerate(U):
        s = _segment_of(i); hi = SEGMENTS[s + 1]
        if s < 3:
            T = np.log(hi / u); t = 0.5 * T * (x + 1); v = u * np.exp(t); jac = 0.5 * T * v
        else:
            v = 0.5 * (hi - u) * x + 0.5 * (hi + u); jac = 0.5 * (hi - u) * np.ones_like(v)
        Phi[i] = np.sum(w * jac * np.sinh(v) * PmQ_func(v)) + tail_after[s]
    return Phi


def transform_on_grid(k, Pfull):
    """T[k](p) = 2 pi Int sinh u k(u) P_p(cosh u) du with P_p = Pfull (= Pm1 + 1)."""
    return 2 * np.pi * np.sum(W * np.sinh(U) * k * Pfull)


class CoexactKernel:
    def __init__(self, alpha, ps, f_alt=0.0):
        self.alpha = float(alpha); self.ps = [float(p) for p in ps]; self.f_alt = float(f_alt)
        self.Pm1 = conical_table(self.ps)
        self.hol = HolonomyKernel(alpha, ps)
        self.channels = self.hol.channels

    def evaluate(self):
        t0 = time.time()
        # channel Phi functions
        from fermion_kernel import safe_hyp2f1  # noqa: F401
        import fermion_kernel as fk
        res = {p: {} for p in self.ps}
        phis = {}
        for k in self.channels:
            kk = abs(k)
            if kk == 0:
                phis[k] = -np.log(1 / np.tanh(U / 2)) / (2 * np.pi ** 2)   # -(1/2pi^2) log coth(u/2)
                continue
            def PmQ(v, kk=kk):
                saved_U = fk.U; fk.U = v
                try:
                    d = fk.a2_minus_b2(kk, "standard")
                finally:
                    fk.U = saved_U
                return -2 * d
            phis[k] = phi_function(PmQ)
        per_channel = {p: {k: -LAM(p) * transform_on_grid(phis[k], self.Pm1[p] + 1) for k in self.channels} for p in self.ps}
        for p in self.ps:
            explicit = sum(per_channel[p].values())
            ks = np.array(sorted(k for k in self.channels if k > K_MAX - 14)); rs = np.array([per_channel[p][k] for k in ks])
            A = np.vstack([ks ** -2, ks ** -4, ks ** -6]).T; c = np.linalg.lstsq(A, rs, rcond=None)[0]
            kpos = max(k for k in self.channels if k > 0); kneg = max(-k for k in self.channels if k < 0)
            tail = sum(c[0] * hurwitz(2, st) + c[1] * hurwitz(4, st) + c[2] * hurwitz(6, st) for st in (kpos + 1, kneg + 1))
            res[p]["k_B"] = explicit + tail; res[p]["tail"] = tail
            if self.f_alt > 0 and abs(self.alpha - 0.5) > 1e-12:
                ke = 0.5 - self.alpha
                def PmQ_alt(v, ke=ke):
                    saved_U = fk.U; fk.U = v
                    try:
                        d = fk.a2_minus_b2(ke, "alternate")
                    finally:
                        fk.U = saved_U
                    return -2 * d
                phi_alt = phi_function(PmQ_alt)
                res[p]["k_B_config"] = res[p]["k_B"] + self.f_alt * (-LAM(p) * transform_on_grid(phi_alt, self.Pm1[p] + 1) - per_channel[p][ke])
        self.seconds = time.time() - t0
        return res


def ward_check(kappa, us=(0.3, 1.0, 2.5)):
    """Q' - P' + A Q - (A + C) P at a few points, derivatives by central differences of the closed-form propagators."""
    import fermion_kernel as fk
    out = {}
    for u in us:
        h = 1e-4
        vals = {}
        for du in (-h, 0, h):
            saved = fk.U; fk.U = np.array([u + du])
            try:
                a, b = fk.propagator_std(kappa)
            finally:
                fk.U = saved
            vals[du] = (2 * (a * a + b * b), 4 * a * a)
        P, Q = vals[0]; Pp = (vals[h][0] - vals[-h][0]) / (2 * h); Qp = (vals[h][1] - vals[-h][1]) / (2 * h)
        A = 1 / np.tanh(u); C = -1 / np.sinh(u)
        out[u] = float(((Qp - Pp + A * Q - (A + C) * P) / (abs(Pp) + abs(Qp)))[0])
    return out


if __name__ == "__main__":
    print("Ward identity (relative residual) kappa=0.7:", ward_check(0.7), " kappa=3.5:", ward_check(3.5))
    ps = [0.0, 0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0]
    out = {}
    # vacuum: k_B vs K_bb at large p (both -> pi p/8)
    Cv = CoexactKernel(0.0, ps); rv = Cv.evaluate(); hv = HolonomyKernel(0.0, ps).evaluate()
    print(f"vacuum ({Cv.seconds:.0f}s): p, k_B, K_bb:", [(p, round(rv[p]['k_B'], 5), round(hv[p]['K_all_standard'], 5)) for p in (0.0, 1.0, 2.0, 4.0, 6.0)])
    out["vacuum"] = {str(p): {"k_B": rv[p]["k_B"], "K_bb": hv[p]["K_all_standard"]} for p in ps}
    # half flux
    Ch = CoexactKernel(0.5, ps); rh = Ch.evaluate(); hh = HolonomyKernel(0.5, ps).evaluate()
    print(f"half flux ({Ch.seconds:.0f}s): k_B(0) = {rh[0.0]['k_B']:.6f}   target 2pi*0.1136703890/2 = {np.pi*0.1136703890:.6f}")
    rows = []
    for p in ps:
        kB = rh[p]["k_B"]; Kstd = hh[p]["K_all_standard"]; D = 1 / (np.pi ** 2 * LAM(p) * kB) - 1 / np.cosh(np.pi * p)
        rows.append({"p": p, "K_std": Kstd, "k_B": kB, "D": D, "K_eff_sym_pi2": Kstd + D, "K_eff_Tsplit_pi2": Kstd - 1 / np.cosh(np.pi * p)})
        print(f"   p={p:<5} K_std={Kstd:+.6f}  k_B={kB:+.6f}  D={D:+.6f}  K_eff(sym, pi/2)={Kstd + D:+.6f}  K_eff(T-split pi/2)={Kstd - 1/np.cosh(np.pi*p):+.6f}")
    out["half_flux"] = rows
    print("HYQED check: K_eff(0) target 2pi*0.1180529451/2 =", np.pi * 0.1180529451)
    json.dump(out, open(OUT / "stageB_coexact_block.json", "w"), indent=1)

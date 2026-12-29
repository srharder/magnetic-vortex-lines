#!/usr/bin/env python3
"""Stage 1: explicit action of C, P, T on the exceptional-channel boundary condition at half flux.

Conventions (Lorentzian 2+1, metric (+,-,-)): gamma^0 = s3, gamma^1 = i s1, gamma^2 = i s2; charge-1 fermion in the
Aharonov-Bohm background a = alpha dphi.  Hamiltonian H = alpha_x (p_x - a_x) + alpha_y (p_y - a_y) with
alpha_x = -s2, alpha_y = s1.  Channel modes: psi = (u(r) e^{i m phi}, v(r) e^{i (m+1) phi}), j = m + 1/2,
kappa = j - alpha; zero-energy behaviour u ~ r^{kappa-1/2}, v ~ r^{-kappa-1/2}.  Exceptional channel at alpha = 1/2:
m = 0, kappa = 0; boundary spinor r^{1/2}(u, v)(0) = (cos(theta/2), sin(theta/2)) (real: vanishing radial current).

Each symmetry flips the flux alpha -> -alpha; the large gauge transformation exp(i phi) maps -1/2 back to +1/2 and
shifts m -> m + 1.  The script (i) derives the spinor matrices of C, P_y, T from the covariance of the Dirac
equation, (ii) transports the exceptional mode through each transformation and reads off theta', (iii) records the
parities of J_phi and psi-bar psi as the independent cross-check."""
from __future__ import annotations

import json
from pathlib import Path

import sympy as sp

REPO = Path(__file__).resolve().parents[3]        # <repo>/computations/<folder>/code/<file>.py
OUT = REPO / "computations" / "qed_boundary_conditions_20260924" / "data"
I = sp.I
s1 = sp.Matrix([[0, 1], [1, 0]]); s2 = sp.Matrix([[0, -I], [I, 0]]); s3 = sp.Matrix([[1, 0], [0, -1]])
g0, g1, g2 = s3, I * s1, I * s2
paulis = {"1": sp.eye(2), "s1": s1, "s2": s2, "s3": s3}


def find_matrix(conditions):
    """Find Pauli matrices M (up to phase) with M X M^{-1} = Y for each (X, Y) in conditions."""
    hits = []
    for name, M in paulis.items():
        if all(sp.simplify(M * X * M.inv() - Y) == sp.zeros(2) for X, Y in conditions):
            hits.append(name)
    return hits


# (i) spinor matrices.  Conjugated gammas: (g0)* = g0, (g1)* = -g1, (g2)* = g2 (s2 imaginary).
gc = {"g0": g0, "g1": -g1, "g2": g2}
results = {}
# C: psi -> M psi*, a -> -a.  Need M (g^mu)* M^-1 = s g^mu (common sign s).
for s in (1, -1):
    hit = find_matrix([(gc["g0"], s * g0), (gc["g1"], s * g1), (gc["g2"], s * g2)])
    if hit:
        results["C"] = {"matrix": hit, "sign": s}
# P_y: psi(t,x,y) -> M psi(t,x,-y), a_y -> -a_y: M g^0 M^-1 = s g^0, M g^1 M^-1 = s g^1, M g^2 M^-1 = -s g^2.
for s in (1, -1):
    hit = find_matrix([(g0, s * g0), (g1, s * g1), (g2, -s * g2)])
    if hit:
        results["P_y"] = {"matrix": hit, "sign": s}
# T: psi(t) -> M psi*(-t), a_0(t) -> a_0(-t), a_i(t) -> -a_i(-t): M (g^0)* M^-1 = s g^0, M (g^i)* M^-1 = -s g^i.
for s in (1, -1):
    hit = find_matrix([(gc["g0"], s * g0), (gc["g1"], -s * g1), (gc["g2"], -s * g2)])
    if hit:
        results["T"] = {"matrix": hit, "sign": s}
print("spinor matrices:", results)

# (ii) transport of the exceptional mode.  u0, v0 real boundary amplitudes; phi the angle.
th, phi, r = sp.symbols("theta phi r", real=True)
u0, v0 = sp.cos(th / 2), sp.sin(th / 2)
psi = sp.Matrix([u0, v0 * sp.exp(I * phi)])          # m = 0 mode at alpha = +1/2 (radial factors stripped)


def channel_and_theta(vec):
    """Given a 2-vector of the form (A e^{i m phi}, B e^{i (m+1) phi}) at flux +1/2, return m and theta'."""
    A = sp.simplify(vec[0]); B = sp.simplify(vec[1])
    # extract the phi-dependence
    mA = sp.simplify(sp.diff(A, phi) / (I * A)) if A != 0 else None
    mB = sp.simplify(sp.diff(B, phi) / (I * B)) if B != 0 else None
    A0 = sp.simplify(A * sp.exp(-I * mA * phi)) if A != 0 else sp.Integer(0)
    B0 = sp.simplify(B * sp.exp(-I * mB * phi)) if B != 0 else sp.Integer(0)
    # common phase removal: make A0 real positive-ish
    phase = sp.arg(A0) if A0 != 0 else sp.arg(B0)
    A0 = sp.simplify(A0 * sp.exp(-I * phase)); B0 = sp.simplify(B0 * sp.exp(-I * phase))
    return mA, mB, A0, B0


def transform(label):
    Mname = results[label]["matrix"][0]; M = paulis[Mname]
    if label == "P_y":
        vec = M * psi.subs(phi, -phi)                   # y -> -y is phi -> -phi
    elif label == "T":
        vec = M * psi.conjugate()                       # antiunitary; boundary amplitudes real
    elif label == "C":
        vec = M * psi.conjugate()
    # the flux is now -1/2; large gauge transformation exp(i phi) restores +1/2 and shifts m by one
    vec = sp.simplify(vec * sp.exp(I * phi))
    mA, mB, A0, B0 = channel_and_theta(vec)
    return {"matrix": Mname, "m_upper": str(mA), "m_lower": str(mB), "boundary_spinor": [str(A0), str(B0)]}


report = {}
for label in ("C", "P_y", "T"):
    report[label] = transform(label)
    print(label, report[label])

# identify theta' numerically: transport the mode at numeric theta and read 2*atan2 of the real boundary spinor
import math
def theta_prime(label, tval):
    Mname = results[label]["matrix"][0]; M = paulis[Mname]
    psi_num = psi.subs(th, tval)
    if label == "P_y":
        vec = M * psi_num.subs(phi, -phi)
    else:
        vec = M * psi_num.conjugate()
    vec = sp.simplify(vec * sp.exp(I * phi))
    A0 = complex(sp.N(vec[0].subs(phi, 0))); B0 = complex(sp.N(vec[1].subs(phi, 0)))
    ph = A0 if abs(A0) > 1e-12 else B0
    A0 /= ph / abs(ph); B0 /= ph / abs(ph)
    assert abs(A0.imag) < 1e-9 and abs(B0.imag) < 1e-9, (A0, B0)
    return 2 * math.atan2(B0.real, A0.real)
maps = {}
for label in ("C", "P_y", "T"):
    vals = [(tval, theta_prime(label, tval)) for tval in (0.3, 1.0, 2.0, 2.9)]
    cands = {"theta+pi": lambda t: t + math.pi, "pi-theta": lambda t: math.pi - t, "-theta": lambda t: -t, "theta": lambda t: t}
    fit = [name for name, f in cands.items() if all(abs(math.remainder(tp - f(t), 2 * math.pi)) < 1e-9 for t, tp in vals)]
    maps[label] = fit
    print(f"{label}: theta -> {fit}")

# (iii) bilinear parities (textbook, recorded for the cross-check): (J_phi, psibar psi, alpha)
parities = {"C": {"J_phi": -1, "M": +1, "alpha": -1}, "P": {"J_phi": -1, "M": -1, "alpha": -1}, "T": {"J_phi": -1, "M": -1, "alpha": -1}}
json.dump({"spinor_matrices": {k: v for k, v in results.items()}, "transport": report, "theta_maps": maps, "bilinear_parities": parities},
          open(OUT / "symmetry_actions.json", "w"), indent=1, default=str)
print("written", OUT / "symmetry_actions.json")

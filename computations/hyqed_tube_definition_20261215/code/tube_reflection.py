"""Which boundary condition does a tube with pi flux and a condensate winding once impose on the fermions outside?

One Yukawa pair (psi_1, psi_2) at zero energy, solved from the Dirac equation itself (no reflection-matrix flow, nothing shared with
hyqed_island_cores_20261213).  With the hole spinor phi = sigma_y psi_2^*, the singular mode has the radial functions
   psi_1 = (f, g e^{i varphi}),   phi = (k e^{-i varphi}, h),
   f' = -a f/r + i(m g - D h),       g' = -(1-a) g/r - i(m f + D k),
   h' = -a h/r - i(m k - D f),       k' = -(1-a) k/r + i(m h + D g),
a(r): holonomy inside r (0 at the centre, 1/2 outside), D(r) = |Phi|, and masses +m(r) for psi_1, -m(r) for psi_2 (the mass m_3).
Regularity at r = 0 leaves two solutions.  Outside the tube, with F = sqrt(r) f etc., the incoming waves are F-G (particle), H+K (hole), the
outgoing ones F+G, H-K.  |W| = particle -> particle, |V| = particle -> antiparticle of the partner."""
import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import iv

OUT = Path(__file__).resolve().parents[1] / "data"


# Reflection amplitudes |W|, |V| at the wall r = 1 for given profiles; 'steps' lists radii where the profiles jump
def reflection(a, D, m, steps=()):
    r0 = 1e-6

    def rhs(r, y):
        f, g, h, k = y
        A, d, mm = a(r), D(r), m(r)
        return [-A*f/r + 1j*(mm*g - d*h), -(1-A)*g/r - 1j*(mm*f + d*k), -A*h/r - 1j*(mm*k - d*f), -(1-A)*k/r + 1j*(mm*h + d*g)]

    columns = []
    for start in ([1, -1j*m(r0)*r0/2, 0, 1j*D(r0)*0], [0, 0, 1, 1j*m(r0)*r0/2]):
        y = np.array(start, complex)
        edges = [r0, *steps, 1.0]
        for left, right in zip(edges[:-1], edges[1:]):
            y = solve_ivp(rhs, (left + 1e-13, right - 1e-13), y, method="DOP853", rtol=1e-12, atol=1e-14).y[:, -1]
        columns.append(y)
    f, g, h, k = np.array(columns).T
    incoming, outgoing = np.array([f - g, h + k]), np.array([f + g, h - k])
    S = outgoing @ np.linalg.inv(incoming)
    assert np.allclose(S.conj().T @ S, np.eye(2), atol=1e-7), "reflection is not unitary"
    return abs(S[0, 0]), abs(S[1, 0])


result = {}
# 1. layered tube: centre r < 1/2 with masses +-m, the flux on the circle r = 1/2, condensate in 1/2 < r < 1
print("layered tube (centre r<1/2: masses +-m; ring 1/2<r<1: condensate).  delta = difference of the partners' phases at the centre")
rows = []
for mass in (0.0, 0.2, 1.0, 4.0, 20.0):
    for I in (0.5, 1.0, 2.0, 3.0):
        W, V = reflection(lambda r: 0.5*(r > 0.5), lambda r: 2*I*(r > 0.5), lambda r: mass*(r < 0.5), steps=(0.5,))
        delta = 4*np.arctan(iv(1, mass/2)/iv(0, mass/2))
        formula = (1 + np.sin(delta/2)**2*np.sinh(2*I)**2)**-0.5
        rows.append(dict(mass=mass, I=I, delta_over_pi=delta/np.pi, W=W, V=V, W_formula=formula))
        print(f"  m={mass:5.1f}  delta/pi={delta/np.pi:.4f}  I={I:.1f}:  |W|={W:.6f}  |V|={V:.6f}   formula |W|={formula:.6f}")
result["layered"] = rows
# 2. smooth overlapping profiles: uniform flux in the tube, condensate vanishing linearly at the centre, Gaussian mass at the centre
print("smooth tube: uniform flux, |Phi| = D0 tanh(4r), mass m exp(-(r/0.3)^2)")
rows = []
for mass in (0.0, 3.0, 10.0):
    for D0 in (2.0, 4.0, 6.0):
        W, V = reflection(lambda r: 0.5*r*r, lambda r: D0*np.tanh(4*r), lambda r: mass*np.exp(-(r/0.3)**2))
        rows.append(dict(mass=mass, D0=D0, W=W, V=V))
        print(f"  m={mass:5.1f}  D0={D0:.1f}:  |W|={W:.6f}  |V|={V:.6f}")
result["smooth"] = rows
worst = max(abs(x["W"] - x["W_formula"]) for x in result["layered"])
print("largest deviation from the formula:", worst)
(OUT / "tube_reflection.json").write_text(json.dumps(result, indent=1, default=float))

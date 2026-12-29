"""Sign of theta in eq. (C.2) of the paper.  One flavour, flux +pi at r = 1, mass M for r < 1 and mass Sigma/r outside, H = psi^dagger [s3 s^k D_k + M s3] psi (appendix A, with i psibar psi = psi^dagger s3 psi).
Singular mode (F, G), factor r^{-1/2} removed: E F = M F + (d + nu) G, E G = -(d - nu) F - M G, nu = (1/2 - a)/r.  F + iG is the outgoing wave, F - iG the incoming one.
Compared with three statements of the paper: 4 pi^2 r^2 <i psibar psi> = sin(theta); kappa_a = (theta - pi)/2pi for the level of the modes outside; standard flavours have theta*Sigma < 0."""
import json
from pathlib import Path
import numpy as np
from scipy.special import iv


# Radial Hamiltonian on a staggered grid: F at half-integer sites, G at integer sites
def radial_hamiltonian(mass_core, sigma, n, length):
    h = length / n; rF, rG = (np.arange(n) + 0.5)*h, (np.arange(n) + 1.0)*h
    mass = lambda r: np.where(r < 1, mass_core, sigma/r)
    nu = np.where(rG < 1, 0.5/rG, 0.0)
    D = np.zeros((n, n))                                           # G-row: -(d - nu) F
    for i in range(n):
        D[i, i] += 1/h + nu[i]/2
        if i + 1 < n:
            D[i, i + 1] += -1/h + nu[i]/2
    return np.block([[np.diag(mass(rF)), D.T], [D, np.diag(-mass(rG))]]), rF, rG, h


# 4 pi^2 r^2 <psi^dagger s3 psi> of the singular mode at radius r: sum over -sign(E)/2, smooth energy cutoff
def condensate(mass_core, r, n=3000, length=60.0, cutoff=12.0):
    H, rF, rG, h = radial_hamiltonian(mass_core, 0.0, n, length); E, U = np.linalg.eigh(H)
    weight = -0.5*np.sign(E)*np.exp(-(E/cutoff)**2)
    up = np.interp(r, rF, (U[:n]**2) @ weight / h); down = np.interp(r, rG, (U[n:]**2) @ weight / h)
    return 2*np.pi*r*(up - down)


# Charge of the singular mode inside and outside r = 4 (the core charge is spread over r ~ 1), same cutoff
def charges(mass_core, n=3000, length=60.0, cutoff=12.0):
    H, rF, rG, h = radial_hamiltonian(mass_core, 0.0, n, length); E, U = np.linalg.eigh(H)
    density = (U**2) @ (-0.5*np.sign(E)*np.exp(-(E/cutoff)**2)); r = np.concatenate([rF, rG])
    return density[r < 4].sum(), density[(r >= 4) & (r < length/2)].sum()


# Zero-energy solution outside a core with large mass when the mass continues as Sigma/r: reflection phase at r
def phase_with_tail(sigma, theta0, radii):
    F, G = np.cos((theta0 - np.pi)/2), np.sin((theta0 - np.pi)/2)  # outgoing/incoming = exp(i(theta0 - pi)), theta of the outgoing convention
    out = []
    for r in radii:                                                # (F - G) grows as r^Sigma, (F + G) decays as r^-Sigma
        minus, plus = (F - G)*r**sigma, (F + G)*r**(-sigma)
        f, g = (plus + minus)/2, (plus - minus)/2
        out.append(np.pi + np.angle((f + 1j*g)/(f - 1j*g)))
    return out


result = {}
print("M      sin(pi+2atan) sin(pi-2atan)   4pi^2r^2<i psibar psi> at r = 5, 8, 12")
for M in (-8.0, -1.0, 0.0, 1.0, 8.0):
    x = 2*np.arctan(iv(1, M)/iv(0, M)); c = [condensate(M, r) for r in (5.0, 8.0, 12.0)]
    result[f"M={M}"] = dict(plus=np.sin(np.pi + x), minus=np.sin(np.pi - x), condensate=c)
    print(f"{M:+.0f}   {np.sin(np.pi+x):+.4f}       {np.sin(np.pi-x):+.4f}         {np.round(c,4)}", flush=True)
print("\ntail Sigma/r outside the core, outgoing convention: theta/pi at r = 1, 10, 1000 (start at a generic phase, theta = 0.8 pi)")
for s in (0.3136, -0.3136):
    print(f"   Sigma={s:+.4f}: {np.round(np.array(phase_with_tail(s, 0.8*np.pi, (1, 10, 1000)))/np.pi,4)}")
(Path(__file__).resolve().parents[1] / "data/sign_of_theta.json").write_text(json.dumps(result, indent=1))

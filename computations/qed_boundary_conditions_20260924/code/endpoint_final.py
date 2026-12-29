#!/usr/bin/env python3
"""Stage 6, piece 5: evaluate a converged endpoint saddle (profile parameters from endpoint_saddle_*.json) on a fine
lattice for a range of cutoffs Lambda, with the same neutral Fermi filling, and extrapolate Lambda -> infinity.
Eigenvalues only (no gradients are needed): fast enough for |j| <= 3 Lambda + 6 at Lambda = 48."""
from __future__ import annotations
import numpy as np, json, sys, time
from scipy.special import erfc
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]        # <repo>/computations/<folder>/code/<file>.py
OUT = REPO / "computations" / "qed_boundary_conditions_20260924" / "data"
sys.path.insert(0, str(REPO / "computations" / "qed_boundary_conditions_20260924" / "code"))
from endpoint_sphere import Sphere
from endpoint_saddle import Saddle, cutoff, ZTOL, kappa_of_lambda

def spectra(sph, alpha, blocks, A_u, A_v, mu_u, mu_v, JMAX, config):
    """List of (weight, E array, j) for config in {'endpoint', 'line', 'vacuum'}."""
    out = []
    for j in np.arange(-JMAX + 0.5, JMAX + 0.5):
        if config == "endpoint":
            kl, kr = j - alpha, j; left, right = sph.walls(kl, kr)
            if abs(kl) < 0.5 - 1e-9:
                for th, w in blocks:
                    out.append((w, sph.spectrum(j, A_u, A_v, ("theta", th), right, mu_u=mu_u, mu_v=mu_v), j))
            else:
                out.append((1.0, sph.spectrum(j, A_u, A_v, left, right, mu_u=mu_u, mu_v=mu_v), j))
        elif config == "line":
            Au = alpha + 0 * sph.rho_u; Av = alpha + 0 * sph.rho_v; k = j - alpha
            if abs(k) < 0.5 - 1e-9:
                for th, w in blocks:
                    out.append((w, sph.spectrum(j, Au, Av, ("theta", th), ("theta", th + np.pi)), j))
            else:
                left, right = sph.walls(k, k); out.append((1.0, sph.spectrum(j, Au, Av, left, right), j))
        else:
            Au = 0 * sph.rho_u; Av = 0 * sph.rho_v; left, right = sph.walls(j, j)
            out.append((1.0, sph.spectrum(j, Au, Av, left, right), j))
    return out

def regulated_energy(spec, Lam, fill=True, frozen=None):
    """Sea energy -1/2 sum |E| erfc(|E|/Lam) over channels, plus the neutral Fermi filling (particles or holes).
    With frozen = list of (channel index, mode index, weight, fraction) the same occupation is used at every Lambda."""
    Etot = 0.0; Q = 0.0; cands = []
    for ci, (w, E, j) in enumerate(spec):
        a = np.abs(E); c, g = cutoff(a, Lam); nz = a > ZTOL
        Etot += w * (-0.5 * (a[nz] * c[nz]).sum())
        Q += w * (-0.5 * (np.sign(E)[nz] * g[nz]).sum() - 0.5 * (~nz).sum())
        for n in np.where(np.abs(E) < 3.0)[0]:
            cands.append((float(E[n]), w, float(j), ci, int(n)))
    fills = []
    if frozen is not None:
        for (ci, n, w, f) in frozen:
            e = float(spec[ci][1][n]); fills.append((e, w, f, float(spec[ci][2]), ci, n))
    elif fill:
        need = -Q
        if need > 1e-12:
            for (e, w, j, ci, n) in sorted([c for c in cands if c[0] > -ZTOL]):
                f = min(1.0, need / w); fills.append((e, w, f, j, ci, n)); need -= f * w
                if need <= 1e-12: break
        elif need < -1e-12:
            for (e, w, j, ci, n) in sorted([c for c in cands if c[0] < -ZTOL], key=lambda c: -c[0]):
                f = -min(1.0, -need / w); fills.append((e, w, f, j, ci, n)); need -= f * w
                if need >= -1e-12: break
    for (e, w, f, j, ci, n) in fills:
        if abs(e) > ZTOL: Etot += w * f * e
    return Etot, Q, [(float(e), float(w), float(f), float(j)) for (e, w, f, j, ci, n) in fills], [(ci, n, w, f) for (e, w, f, j, ci, n) in fills]

if __name__ == "__main__":
    src = sys.argv[1]; L = float(sys.argv[2]) if len(sys.argv) > 2 else 12.0; h = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
    lambdas = [float(v) for v in (sys.argv[4].split(",") if len(sys.argv) > 4 else "6,8,12,16,24,32,48".split(","))]
    rec = json.load(open(src)); which = rec["which"]; tag = "_nopunct" if "nopunct" in src else ""
    deg = np.pi / 180
    cases = {"balanced": ([(0.0, 0.5), (np.pi, 0.5)], 0.5), "symmetric": ([(np.pi / 2, 1.0)], 0.5),
             "Tfam15": ([(15 * deg, 0.5), (195 * deg, 0.5)], 0.5), "Tfam25": ([(25 * deg, 0.5), (205 * deg, 0.5)], 0.5),
             "Cpi45": ([(45 * deg, 0.5), (135 * deg, 0.5)], 0.5), "Cpi70": ([(70 * deg, 0.5), (110 * deg, 0.5)], 0.5),
             "alpha025": ([(0.0, 5 / 8), (np.pi, 3 / 8)], 0.25), "alpha010": ([(0.0, 0.7), (np.pi, 0.3)], 0.10)}
    blocks, alpha = cases[which]
    sph = Sphere(L=L, h=h); sd = Saddle(sph, blocks, Lam=8.0, alpha=alpha, **rec["basis"])
    A_u, A_v, mu_u, mu_v = sd.profiles(np.array(rec["x"]))
    JMAX = int(3 * max(lambdas)) + 6; t0 = time.time()
    S1 = spectra(sph, alpha, blocks, A_u, A_v, mu_u, mu_v, JMAX, "endpoint")
    S2 = spectra(sph, alpha, blocks, None, None, None, None, JMAX, "line")
    S0 = spectra(sph, alpha, blocks, None, None, None, None, JMAX, "vacuum")
    print(f"[{which}] spectra done in {time.time()-t0:.0f} s (JMAX={JMAX}, L={L}, h={h})")
    rows = []; LAM_REF = 8.0
    _, _, _, frozen = regulated_energy(S1, LAM_REF)                    # particle content fixed at the reference cutoff
    print(f"[{which}] occupation frozen at Lambda = {LAM_REF}: {[(round(spec_e, 4), w, round(f, 4)) for (ci, n, w, f) in frozen for spec_e in [float(S1[ci][1][n])]]}")
    for Lam in lambdas:
        E1, Q, fills, _ = regulated_energy(S1, Lam, frozen=frozen); E2, _, _, _ = regulated_energy(S2, Lam, fill=False); E0, _, _, _ = regulated_energy(S0, Lam, fill=False)
        I2 = float((sd.area_u * mu_u ** 2).sum() + (sd.area_v * mu_v ** 2).sum()); kap = kappa_of_lambda(Lam)
        D = E1 - 0.5 * (E2 + E0) - kap * I2; rows.append((Lam, D, Q, fills))
        print(f"   Lambda={Lam:5.1f}: Delta = {D:.6f} (kappa I2 = {kap * I2:.6f})   Q_sea(reg) = {Q:+.4f}   fills = {[(round(e,4), w, round(f,4), j) for (e,w,f,j) in fills]}")
    X = np.array([r[0] for r in rows]); D = np.array([r[1] for r in rows])
    fits = {}
    for name, sel, nterm in (("3-term, Lam>=8", X >= 8, 3), ("4-term, Lam>=6", X >= 6, 4), ("3-term, Lam>=12", X >= 12, 3)):
        Xs, Ds = X[sel], D[sel]
        M = np.vstack([Xs ** (-k) for k in range(nterm)]).T
        coef = np.linalg.lstsq(M, Ds, rcond=None)[0]; fits[name] = float(coef[0])
    print(f"[{which}] extrapolations: " + ", ".join(f"{k}: {v:.5f}" for k, v in fits.items()))
    json.dump({"which": which, "source": src, "L": L, "h": h, "lambdas": lambdas, "Delta": D.tolist(),
               "Q_sea": [r[2] for r in rows], "fills": [r[3] for r in rows], "fits": fits},
              open(OUT / f"endpoint_final_{which}{tag}_L{L:g}_h{h:g}.json", "w"), indent=1)

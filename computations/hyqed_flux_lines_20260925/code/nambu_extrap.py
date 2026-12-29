#!/usr/bin/env python3
"""Minimize the extrapolated endpoint energy: proper-time energies at cutoffs (4, 8, 12) combined with the weights that
cancel 1/L and log(L)/L (Sep 18 form), on two lattices h = 0.04 and 0.02 combined by Richardson (artifact ~ h^2):
    F = (4/3) F_{0.02} - (1/3) F_{0.04},   F_h = sum_i w_i E_h(Lam_i).
Saddle: minimum in (A, S), maximum in mu (Gauss); Newton with the Jacobian of F_{0.04} (finite differences, cached).
usage: nambu_extrap.py <case> [start: seed | json] [s_star]"""
import sys, json, time, os, numpy as np
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]   # <repo>/computations/<folder>/code/<file>.py
sys.path.insert(0, str(REPO / "computations" / "hyqed_flux_lines_20260925" / "code"))
from nambu_sphere import NambuSphere, S_STAR
from nambu_saddle import NambuSaddle, CASES
OUT = str(REPO / "computations" / "hyqed_flux_lines_20260925" / "data")
LAMS = (4.0, 8.0, 12.0)

def weights(lams):
    x = np.array(lams); A = np.vstack([np.ones_like(x), 1 / x, np.log(x) / x]); return np.linalg.solve(A, np.array([1.0, 0, 0]))

def main():
    case = sys.argv[1]; start = sys.argv[2] if len(sys.argv) > 2 else "seed"
    s_star = float(sys.argv[3]) if len(sys.argv) > 3 else S_STAR
    w = weights(LAMS); lams = list(zip(LAMS, w))
    P = PS = 6; nM = 4; blocks = CASES[case]; L = float(os.environ.get("NAMBU_L", "10.0"))
    sdc = NambuSaddle(NambuSphere(L=L, h=0.04), blocks, Lam=lams, P=P, PS=PS, s_star=s_star, workers=1)
    sdf = NambuSaddle(NambuSphere(L=L, h=0.02), blocks, Lam=lams, P=P, PS=PS, s_star=s_star, workers=1)
    def F(x):
        Dc, gc, dc = sdc.delta(x); Df, gf, df = sdf.delta(x)
        return (4 * Df - Dc) / 3, (4 * gf - gc) / 3, df, (Dc, Df)
    x0 = np.zeros(P + PS + nM) if start == "seed" else np.array(json.load(open(start))["x"])
    t0 = time.time(); D0, g0, d0, (Dc, Df) = F(x0)
    use_mu = d0["max_rho"] > 1e-7 and os.environ.get("NAMBU_NOMU", "0") != "1"; nvar = P + PS + (nM if use_mu else 0)
    print(f"[{case}] weights {np.round(w, 4).tolist()} at Lambda = {LAMS}; start F = {D0:.6f} (h=0.04: {Dc:.6f}, h=0.02: {Df:.6f}) "
          f"|g| = {np.linalg.norm(g0[:nvar]):.3e} max|rho| = {d0['max_rho']:.2e} mu {'on' if use_mu else 'off'}  [{time.time()-t0:.0f}s]", flush=True)
    jac_file = f"{OUT}/jacX_{case}_s{s_star:.4f}_L{L:g}.npy"
    alt = os.environ.get("NAMBU_JAC", "")
    if alt and os.path.exists(alt):
        J = np.load(alt)[:nvar, :nvar]
    elif os.path.exists(jac_file):
        J = np.load(jac_file)[:nvar, :nvar]
    else:
        gc0 = sdc.delta(x0)[1][:nvar]; J = np.zeros((nvar, nvar)); step = 1e-4
        for k in range(nvar):
            xp = x0.copy(); xp[k] += step; J[:, k] = (sdc.delta(xp)[1][:nvar] - gc0) / step
        J = 0.5 * (J + J.T); np.save(jac_file, J)
    print(f"[{case}] Jacobian (h=0.04) eigenvalues: {np.round(np.linalg.eigvalsh(J), 5).tolist()}  [{time.time()-t0:.0f}s]", flush=True)
    def save(x, D, g, d):
        json.dump({"which": case, "L": L, "hs": [0.04, 0.02], "lams": LAMS, "weights": w.tolist(), "P": P, "PS": PS, "mu_P": nM,
                   "s_star": s_star, "x": x.tolist(), "F_per_N": D, "grad": float(np.linalg.norm(g)), "use_mu": bool(use_mu),
                   "zeros": d["zeros"], "start": start}, open(f"{OUT}/nambu_extrap_{case}_L{L:g}.json", "w"), indent=1)
    x = x0.copy(); g = g0[:nvar]; D = D0; d = d0
    for it in range(12):
        dx = -np.linalg.solve(J, g); lam = 1.0
        for bt in range(5):
            xt = x.copy(); xt[:nvar] += lam * dx
            Dt, gt, dt, (Dc, Df) = F(xt)
            if np.linalg.norm(gt[:nvar]) < np.linalg.norm(g) or bt == 4: break
            lam *= 0.5
        x, g, D, d = xt, gt[:nvar], Dt, dt
        print(f"    newton {it}: F = {D:.7f} (h=0.04: {Dc:.6f}, h=0.02: {Df:.6f})  |g| = {np.linalg.norm(g):.3e}  step {lam:g}  "
              f"max|rho| = {d['max_rho']:.1e} zeros = {[(z[0], z[1], z[2]) for z in d['zeros']]}  [{time.time()-t0:.0f}s]", flush=True)
        save(x, D, g, d)
        if np.linalg.norm(g) < float(os.environ.get("NAMBU_GTOL", "3e-6")): break
    sph = sdf.sph; idx = [int(i) for i in np.linspace(0, sph.N, 11)]
    print(f"[{case}] result: F = {D:.7f} per N = {D/2:.7f} per flavor, |g| = {np.linalg.norm(g):.2e}")
    print("   x =", np.round(x, 6).tolist())
    for lab, key in (("A", "A_u"), ("S", "S_u"), ("mu", "mu_u")):
        print(f"   {lab}(rho):", [(round(float(sph.rho_u[i]), 1), round(float(d[key][i]), 5)) for i in idx])
    json.dump({"which": case, "L": L, "hs": [0.04, 0.02], "lams": LAMS, "weights": w.tolist(), "P": P, "PS": PS, "mu_P": nM, "s_star": s_star,
               "x": x.tolist(), "F_per_N": D, "grad": float(np.linalg.norm(g)), "use_mu": bool(use_mu), "zeros": d["zeros"], "start": start},
              open(f"{OUT}/nambu_extrap_{case}_L{L:g}.json", "w"), indent=1)

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Stage 6, piece 4: leading-order endpoint saddle of a holonomy line.

State at leading order: a Slater determinant of the one-body Hamiltonian H_eff = H_j[A] - mu Omega with the Fermi level at
zero; the regulated sea energy -1/2 sum |E| erfc(|E|/Lambda) plus the energies of the particles (or holes) that make the
total gauge charge vanish.  Saddle equations: dE/dA(rho) = 0 (no azimuthal current) and dE/dmu(rho) = 0 (no charge density).
Profiles:  A = 1/2 - (1/2) sum_k c_k t^{p_k} (sum c_k = 1),  mu = sum_m d_m t^{q_m},  t = (1 + tanh rho)/2 = sin^2(vartheta/2).
Reference: Delta = E_1 - (E_2 + E_0)/2 with the through-going line and the empty sphere on the same lattice."""
from __future__ import annotations
import numpy as np, json, sys, time
from scipy.special import erfc
from scipy.optimize import minimize, least_squares
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]        # <repo>/computations/<folder>/code/<file>.py
OUT = REPO / "computations" / "qed_boundary_conditions_20260924" / "data"
sys.path.insert(0, str(REPO / "computations" / "qed_boundary_conditions_20260924" / "code"))
from endpoint_sphere import Sphere, profile_arrays
from endpoint_energy import Endpoint, sea_energy

ZTOL = 1e-8

def cutoff(a, Lam):
    """erfc weight and its energy derivative d[E erfc(E/L)]/dE for E = a >= 0."""
    c = erfc(a / Lam); g = c - (2 * a / (Lam * np.sqrt(np.pi))) * np.exp(-(a / Lam) ** 2)
    return c, g


def kappa_of_lambda(Lam, path=str(OUT / "endpoint_mu_artifact.json")):
    """Spurious coefficient of int sqrt(g) mu^2 in the erfc-regulated sea energy, from the measurement on the empty
    sphere (constant potential, c = 0.1), fitted as k1 Lambda + k0 + k2/Lambda over the measured cutoffs."""
    import os
    if not os.path.exists(path):
        return 0.0
    rec = json.load(open(path)); lam = np.array(rec["lambdas"]); kap = np.array(rec["results"]["vacuum_const_0.1"]["kappa"])
    return float(np.interp(Lam, lam, kap))

class Saddle:
    def __init__(self, sph, blocks, Lam=8.0, JMAX=None, P=6, punct=(0.5, 0.75), mu_punct=(0.5, 1.0), mu_P=3, alpha=0.5, **_):
        """Smooth basis on the sphere.  A = alpha [ (1 - t) + sum_j a_j (1 - x^2) P_j(x) + sum_k b_k (t^{p_k} - t) ],
        mu = sum_k d_k t^{q_k} + sum_{j>=1} e_j (1 - x) P_j(x),  with x = cos(vartheta) = -tanh(rho), t = (1 - x)/2.
        Every basis function vanishes at the puncture (A -> alpha) and, for A, at the regular pole."""
        from numpy.polynomial import legendre as Leg
        self.sph = sph; self.blocks = blocks; self.Lam = Lam; self.alpha = alpha
        self.JMAX = JMAX or int(3 * Lam) + 6
        self.js = np.arange(-self.JMAX + 0.5, self.JMAX + 0.5)
        self.basis = {"P": P, "punct": list(punct), "mu_punct": list(mu_punct), "mu_P": mu_P}
        self.kappa = kappa_of_lambda(Lam)                       # subtracted: kappa * int sqrt(g) mu^2
        self.area_u = 0.5 * sph.h * 2 * np.pi * sph.Om_u ** 2; self.area_v = 0.5 * sph.h * 2 * np.pi * sph.Om_v ** 2
        def make(rho):
            x = -np.tanh(rho); t = (1 - x) / 2
            colsA = [(1 - x ** 2) * Leg.legval(x, [0] * j + [1]) for j in range(P)] + [t ** pk - t for pk in punct]
            colsM = [t ** qk for qk in mu_punct] + [(1 - x) * Leg.legval(x, [0] * j + [1]) for j in (range(0, mu_P) if not mu_punct else range(1, mu_P + 1))]
            return np.array(colsA).T, np.array(colsM).T, t
        self.BA_u, self.BM_u, self.t_u = make(sph.rho_u); self.BA_v, self.BM_v, self.t_v = make(sph.rho_v)
        self.nA = self.BA_u.shape[1]; self.nM = self.BM_u.shape[1]
        self._ref = None

    # ---- profiles from parameters (c_0 eliminated by the constraint) ----
    def profiles(self, x):
        a = x[:self.nA]; d = x[self.nA:]
        A_u = self.alpha * ((1 - self.t_u) + self.BA_u @ a); A_v = self.alpha * ((1 - self.t_v) + self.BA_v @ a)
        return A_u, A_v, self.BM_u @ d, self.BM_v @ d

    # ---- one channel: sea energy, site derivatives, list of candidate levels ----
    def channel(self, j, A_u, A_v, mu_u, mu_v, left, right):
        sph = self.sph; h = sph.h; N = sph.N; M = 2 * N + 1
        E, X = sph.spectrum(j, A_u, A_v, left, right, vectors=True, mu_u=mu_u, mu_v=mu_v)
        a = np.abs(E); c, g = cutoff(a, self.Lam)
        nz = a > ZTOL
        e_sea = -0.5 * (a[nz] * c[nz]).sum()
        wgt = np.where(nz, -0.5 * np.sign(E) * g, 0.0)             # dE_sea/dE_n
        # bond products and site squares for every mode, weighted
        Xu = X[0::2]; Xv = X[1::2]                                     # (N+1, modes), (N, modes)
        P = 2 * Xu[:-1] * Xv; Q = 2 * Xv * Xu[1:]                      # (N, modes) each
        dA_u = np.zeros(N + 1); dA_v = np.zeros(N)
        dA_u[:-1] += -0.25 * (P @ wgt); dA_u[1:] += -0.25 * (Q @ wgt); dA_v += -0.25 * ((P + Q) @ wgt)
        if isinstance(left, tuple):
            t = np.tan(left[1] / 2)
            if abs(t) <= 50: dA_u[0] += -(t / 2) * (Xu[0] ** 2 @ wgt)
        if isinstance(right, tuple):
            t = np.tan(right[1] / 2)
            if abs(t) <= 50: dA_u[-1] += (t / 2) * (Xu[-1] ** 2 @ wgt)
        dmu_u = -sph.Om_u * (Xu ** 2 @ wgt); dmu_v = -sph.Om_v * (Xv ** 2 @ wgt)   # = -(sea charge density)
        q_sea = -0.5 * float((np.sign(E)[nz] * g[nz]).sum()) - 0.5 * float((~nz).sum())  # zero modes empty
        # candidate levels for filling: zero modes and positive levels (particles), negative levels (holes)
        cand = []
        for n in np.argsort(E):
            cand.append((float(E[n]), n))
        return dict(E=E, X=X, e_sea=e_sea, dA_u=dA_u, dA_v=dA_v, dmu_u=dmu_u, dmu_v=dmu_v, q_sea=q_sea, cand=cand,
                    left=left, right=right, j=j)

    def evaluate(self, x, verbose=False):
        """Energy per flavor, its gradient in (c, d), and diagnostics, for the neutral Fermi-filled state."""
        A_u, A_v, mu_u, mu_v = self.profiles(x)
        sph = self.sph; N = sph.N
        Etot = 0.0; gA_u = np.zeros(N + 1); gA_v = np.zeros(N); gm_u = np.zeros(N + 1); gm_v = np.zeros(N)
        Q = 0.0; levels = []                                            # (E, weight, channel record, mode index)
        recs = []
        for j in self.js:
            kl, kr = j - self.alpha, j; left, right = sph.walls(kl, kr)
            if abs(kl) < 0.5 - 1e-9:
                for th, w in self.blocks:
                    r = self.channel(j, A_u, A_v, mu_u, mu_v, ("theta", th), right); r["w"] = w; recs.append(r)
            else:
                r = self.channel(j, A_u, A_v, mu_u, mu_v, left, right); r["w"] = 1.0; recs.append(r)
        for r in recs:
            w = r["w"]; Etot += w * r["e_sea"]; Q += w * r["q_sea"]
            gA_u += w * r["dA_u"]; gA_v += w * r["dA_v"]; gm_u += w * r["dmu_u"]; gm_v += w * r["dmu_v"]
            for (E, n) in r["cand"]:
                levels.append((E, w, r, n))
        # Fermi filling: sea has charge Q (zero modes empty); add particles into the lowest levels with E >= -ZTOL
        # (zero modes first, then positive levels), or holes into the highest negative levels, until neutral.
        fills = []
        need = -Q                                                       # charge to add
        if need > 1e-12:
            for (E, w, r, n) in sorted([l for l in levels if l[0] > -ZTOL], key=lambda l: l[0]):
                f = min(1.0, need / w); fills.append((E, w, r, n, f)); need -= f * w
                if need <= 1e-12: break
        elif need < -1e-12:
            for (E, w, r, n) in sorted([l for l in levels if l[0] < -ZTOL], key=lambda l: -l[0]):
                f = -min(1.0, -need / w); fills.append((E, w, r, n, f)); need -= f * w
                if need >= -1e-12: break
        for (E, w, r, n, f) in fills:
            if abs(E) < ZTOL: continue                                  # zero modes: no energy, but they carry charge
            Etot += w * f * E
            X = r["X"][:, n]; Xu = X[0::2]; Xv = X[1::2]; P = 2 * Xu[:-1] * Xv; Qb = 2 * Xv * Xu[1:]
            gA_u[:-1] += w * f * (-0.25 * P); gA_u[1:] += w * f * (-0.25 * Qb); gA_v += w * f * (-0.25 * (P + Qb))
            for side, key in ((r["left"], 0), (r["right"], -1)):
                if isinstance(side, tuple):
                    t = np.tan(side[1] / 2)
                    if abs(t) <= 50: gA_u[key] += w * f * ((-1 if key == 0 else 1) * (t / 2) * Xu[key] ** 2)
            gm_u += w * f * (-sph.Om_u * Xu ** 2); gm_v += w * f * (-sph.Om_v * Xv ** 2)
        # zero-mode charge densities of partially filled zero modes
        for (E, w, r, n, f) in fills:
            if abs(E) < ZTOL:
                X = r["X"][:, n]; Xu = X[0::2]; Xv = X[1::2]
                gm_u += w * (f - 0.5) * (-sph.Om_u * Xu ** 2) * 0 + w * f * (-sph.Om_u * Xu ** 2)
                gm_v += w * f * (-sph.Om_v * Xv ** 2)
        # remove the regulator artifact kappa(Lambda) int sqrt(g) mu^2 (a constant potential must cost nothing)
        Etot -= self.kappa * float((self.area_u * mu_u ** 2).sum() + (self.area_v * mu_v ** 2).sum())
        gm_u -= 2 * self.kappa * self.area_u * mu_u; gm_v -= 2 * self.kappa * self.area_v * mu_v
        # chain rule to the parameters
        gc = self.alpha * (self.BA_u.T @ gA_u + self.BA_v.T @ gA_v)
        gd = self.BM_u.T @ gm_u + self.BM_v.T @ gm_v
        diag = dict(Q_sea=Q, fills=[(round(E, 6), w, round(f, 6), float(r["j"]), str(r["left"])) for (E, w, r, n, f) in fills],
                    current_u=gA_u, charge_u=-gm_u, A_u=A_u, mu_u=mu_u)
        return Etot, np.concatenate([gc, gd]), diag

    def reference(self):
        """(E_2 + E_0)/2 at this cutoff: through-going line (A = alpha, conditions theta_b and theta_b + pi) and empty sphere."""
        if self._ref is None:
            sph = self.sph; tot = 0.0
            Au = self.alpha + 0 * sph.rho_u; Av = self.alpha + 0 * sph.rho_v; Zu = 0 * sph.rho_u; Zv = 0 * sph.rho_v
            def sea(E):
                a = np.abs(E); return -0.5 * (a * erfc(a / self.Lam)).sum()
            for j in self.js:
                k = j - self.alpha
                if abs(k) < 0.5 - 1e-9:
                    for th, w in self.blocks:
                        tot += 0.5 * w * sea(sph.spectrum(j, Au, Av, ("theta", th), ("theta", th + np.pi)))
                else:
                    left, right = sph.walls(k, k); tot += 0.5 * sea(sph.spectrum(j, Au, Av, left, right))
                left, right = sph.walls(j, j); tot += 0.5 * sea(sph.spectrum(j, Zu, Zv, left, right))
            self._ref = tot
        return self._ref

    def delta(self, x):
        E, g, d = self.evaluate(x)
        return E - self.reference(), g, d

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "balanced"
    L = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0; h = float(sys.argv[3]) if len(sys.argv) > 3 else 0.04
    Lam = float(sys.argv[4]) if len(sys.argv) > 4 else 8.0
    deg = np.pi / 180
    cases = {"balanced": ([(0.0, 0.5), (np.pi, 0.5)], 0.5), "symmetric": ([(np.pi / 2, 1.0)], 0.5),
             "Tfam15": ([(15 * deg, 0.5), (195 * deg, 0.5)], 0.5), "Tfam25": ([(25 * deg, 0.5), (205 * deg, 0.5)], 0.5),
             "Cpi45": ([(45 * deg, 0.5), (135 * deg, 0.5)], 0.5), "Cpi70": ([(70 * deg, 0.5), (110 * deg, 0.5)], 0.5),
             "alpha025": ([(0.0, 5 / 8), (np.pi, 3 / 8)], 0.25), "alpha010": ([(0.0, 0.7), (np.pi, 0.3)], 0.10)}
    blocks, alpha = cases[which]
    P = int(sys.argv[5]) if len(sys.argv) > 5 else 8; tagP = f"_P{P}" if P != 8 else ""
    punct = () if (len(sys.argv) > 6 and sys.argv[6] == "none") else (0.5,); tagP += "_nopunct" if punct == () else ""
    mu_kw = dict(mu_punct=(), mu_P=4) if punct == () else {}          # Legendre-only: (1 - x) P_j, j = 0..3, for mu as well
    sph = Sphere(L=L, h=h); sd = Saddle(sph, blocks, Lam=Lam, alpha=alpha, P=P, punct=punct, **mu_kw)
    x0 = np.zeros(sd.nA + sd.nM)                                             # start from the trial profile alpha (1 - t)
    restart = str(OUT / f"endpoint_saddle_{which}_L{L:g}_h{h:g}_Lam{Lam:g}{tagP}.json")
    import os
    coarse_start = str(OUT / "archive_nokappa" / f"endpoint_saddle_{which}_L10_h0.04_Lam12_P6_nopunct.json")
    if os.path.exists(restart):
        x0 = np.array(json.load(open(restart))["x"]); print(f"[{which}] restarting from {restart}")
    elif os.path.exists(coarse_start):
        x0 = np.array(json.load(open(coarse_start))["x"]); print(f"[{which}] starting from the coarse solution {coarse_start}")
    # orthonormalize the bases in the L^2 norm of the sphere: columns (t^{p_k} - t^{p_0}) and t^{q_m} on all sites
    w = np.sqrt(np.concatenate([sph.Om_u, sph.Om_v]) * h)
    BA = np.vstack([sd.BA_u, sd.BA_v]) * w[:, None]
    BM = np.vstack([sd.BM_u, sd.BM_v]) * w[:, None]
    RA = np.linalg.qr(BA)[1]; RM = np.linalg.qr(BM)[1]
    def to_x(y): return np.concatenate([np.linalg.solve(RA, y[:sd.nA]), np.linalg.solve(RM, y[sd.nA:])])
    def to_gy(gx): return np.concatenate([np.linalg.solve(RA.T, gx[:sd.nA]), np.linalg.solve(RM.T, gx[sd.nA:])])
    y0 = np.concatenate([RA @ x0[:sd.nA], RM @ x0[sd.nA:]])
    t0 = time.time(); D0, g0, d0 = sd.delta(x0)
    print(f"[{which}] kappa(Lambda={Lam}) = {sd.kappa:.5f} subtracted", flush=True)
    print(f"[{which}] start: Delta = {D0:.6f}, |grad| = {np.linalg.norm(g0):.3e}, Q_sea = {d0['Q_sea']:.4f}, fills = {d0['fills']}  [{time.time()-t0:.0f} s]", flush=True)
    nvar = sd.nA + (0 if which in ("balanced", "alpha025", "alpha010") else sd.nM)   # mu = 0 exactly for neutral seas
    def resid(yv):
        y = np.concatenate([yv, np.zeros(sd.nA + sd.nM - nvar)]); D, g, d = sd.delta(to_x(y)); gy = to_gy(g)
        print(f"    eval: Delta = {D:.6f}  |g_y| = {np.linalg.norm(gy[:nvar]):.3e}", flush=True); return gy[:nvar]
    if len(sys.argv) > 7 and sys.argv[7] == "fixedjac":
        # Newton iterations on this lattice with a Jacobian computed once on the coarse lattice (h = 0.04), raw coordinates
        coarse = Sphere(L=L, h=0.04); sdc = Saddle(coarse, blocks, Lam=Lam, alpha=alpha, P=P, punct=punct, **mu_kw)
        def gvec(sdx, xv):
            xx = np.concatenate([xv, np.zeros(sd.nA + sd.nM - nvar)]); return sdx.delta(xx)[1][:nvar]
        x0v = x0[:nvar]; g0c = gvec(sdc, x0v); J = np.zeros((nvar, nvar)); step = 1e-4
        for k in range(nvar):
            xp = x0v.copy(); xp[k] += step; J[:, k] = (gvec(sdc, xp) - g0c) / step
        print(f"[{which}] coarse Jacobian done, cond = {np.linalg.cond(J):.2e}", flush=True)
        xv = x0v.copy()
        for it in range(8):
            gf = gvec(sd, xv); Dnow = sd.delta(np.concatenate([xv, np.zeros(sd.nA + sd.nM - nvar)]))[0]
            print(f"    newton {it}: Delta = {Dnow:.6f}  |g| = {np.linalg.norm(gf):.3e}", flush=True)
            if np.linalg.norm(gf) < 3e-6: break
            xv = xv - np.linalg.solve(J, gf)
        x = np.concatenate([xv, np.zeros(sd.nA + sd.nM - nvar)])
    else:
        res = least_squares(resid, y0[:nvar], diff_step=1e-4, xtol=1e-9, ftol=1e-12, gtol=1e-9, max_nfev=6)
        x = to_x(np.concatenate([res.x, np.zeros(sd.nA + sd.nM - nvar)]))
    D, g, d = sd.delta(x)
    print(f"[{which}] converged: Delta = {D:.6f}, |grad| = {np.linalg.norm(g):.3e}, Q_sea = {d['Q_sea']:.4f}, fills = {d['fills']}  [{time.time()-t0:.0f} s]")
    print("   a (Legendre), b (puncture):", np.round(x[:sd.nA], 5).tolist(), "  mu coefficients:", np.round(x[sd.nA:], 5).tolist())
    print("   max |current| on sites:", float(np.abs(d["current_u"]).max()), " max |charge| on sites:", float(np.abs(d["charge_u"]).max()))
    idx = [int(i) for i in np.linspace(0, sph.N, 9)]
    print("   A(rho):", [(round(float(sph.rho_u[i]), 1), round(float(d["A_u"][i]), 4)) for i in idx])
    print("   mu(rho):", [(round(float(sph.rho_u[i]), 1), round(float(d["mu_u"][i]), 4)) for i in idx])
    json.dump({"which": which, "L": L, "h": h, "Lam": Lam, "x": x.tolist(), "basis": sd.basis, "alpha": alpha, "blocks": [(float(t), float(w)) for t, w in blocks],
               "Delta": D, "grad": g.tolist(), "Q_sea": d["Q_sea"], "fills": d["fills"]},
              open(OUT / f"endpoint_saddle_{which}_L{L:g}_h{h:g}_Lam{Lam:g}{tagP}.json", "w"), indent=1)

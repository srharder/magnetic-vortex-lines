#!/usr/bin/env python3
"""Leading-order endpoint saddle of a half-flux line in HYQED with the pairing field (Nambu blocks).

Profiles (x = cos vartheta = -tanh rho, t = (1 - x)/2):
    A  = (1/2)(1 - t) + sum_j a_j (1 - x^2) P_j(x)                      (A -> 1/2 puncture, -> 0 smooth pole)
    S  = s* (1 - t)   + sum_j b_j (1 - x^2) P_j(x)                      (S -> s* puncture, -> 0 quadratically at the pole)
    mu = sum_j e_j (1 - x) P_j(x)                                       (electric potential, mu_basis = "puncture0", vanishes at the puncture)
    mu = sum_j e_j P_j(2u - 1),  u = sin(vartheta/2) = sqrt((1 - x)/2)     (mu_basis = "sinhalf": constant mode and odd powers of
         vartheta at the puncture, smooth at the pole; needed for charged seas, whose potential tends to a constant at the puncture)
    mu = sum_j e_j P_j(x)                                              (mu_basis = "legendre": zonal harmonics, resolution pi/mu_P everywhere;
         a regulator Lambda on sphere energies resolves angles only down to ~1/Lambda, so this is the consistent choice for mu_P < pi Lambda)
Blocks: list of (spec_m0, weight, name): the puncture domain in the exceptional channel m = 0 and the energy weight
(1 for a pair block (psi_1, psi_2^c), 1/2 for a Takagi block (eta, eta^c) because of the Nambu doubling).
All other channels use the standard paired domain.  Energy = -1/2 sum |E| erfc(|E|/Lambda) per block eigenvalue,
summed over m in [-JMAX, JMAX]; reference (E_line + E_vac)/2 on the same lattice; Gauss law dE/dmu = 0 (max in mu)."""
from __future__ import annotations
import numpy as np, json, sys, time, os
from scipy.special import erfc
from numpy.polynomial import legendre as Leg
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]   # <repo>/computations/<folder>/code/<file>.py
from nambu_sphere import NambuSphere, S_STAR

ZTOL = 1e-7
_POOL = None
_WORKER_STATE = {}


def _init_worker(L, h):
    """Worker initializer: one lattice per process, single-threaded linear algebra."""
    import os
    os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    _WORKER_STATE["sph"] = NambuSphere(L=L, h=h)


def _channel_job(args):
    """Eigenpairs of one channel and the reduced quantities needed for energy, gradients and charge (runs in a worker)."""
    (m, prof, left, right, s_star, Lam, scheme, need_vectors) = args
    lams = Lam if isinstance(Lam, (list, tuple)) else [(Lam, 1.0)]
    Lmax = max(l for l, _ in lams)
    sph = _WORKER_STATE["sph"]; N = sph.N
    A_u, A_v, S_u, S_v, mu_u, mu_v = prof
    if not need_vectors:
        E = sph.spectrum(m, A_u, A_v, S_u, S_v, left, right, vectors=False, mu_u=mu_u, mu_v=mu_v, s_star=s_star)
        return dict(E=E)
    E_all, E, X = sph.spectrum(m, A_u, A_v, S_u, S_v, left, right, vectors=True, mu_u=mu_u, mu_v=mu_v, s_star=s_star,
                               emax=5.0 * Lmax + 4.0)
    aa = np.abs(E_all); nza = aa > ZTOL; a = np.abs(E); nz = a > ZTOL
    e_sea = 0.0; wgt = np.zeros_like(E)
    for Lk, wk in lams:                                                    # weighted sum over cutoffs (extrapolated functional)
        ca, ga = cutoff(aa, Lk); c, g = cutoff(a, Lk)
        e_sea += wk * (-0.5 * float((aa[nza] * ca[nza]).sum()))
        if scheme == "pt":
            e_sea += wk * Lk / (2 * np.sqrt(np.pi)) * float(np.exp(-(aa / Lk) ** 2).sum())
            wgt += wk * np.where(nz, -0.5 * np.sign(E) * c, 0.0)
        else:
            wgt += wk * np.where(nz, -0.5 * np.sign(E) * g, 0.0)
    Xu1 = X[0::4]; Xu2 = X[1::4]; Xv1 = X[2::4]; Xv2 = X[3::4]
    P0 = 2 * Xu1[:-1] * Xv1; Q0 = 2 * Xv1 * Xu1[1:]; P1 = 2 * Xu2[:-1] * Xv2; Q1 = 2 * Xv2 * Xu2[1:]
    dA_u = np.zeros(N + 1); dA_v = np.zeros(N)
    dA_u[:-1] += (-0.25 * P0 + 0.25 * P1) @ wgt; dA_u[1:] += (-0.25 * Q0 + 0.25 * Q1) @ wgt
    dA_v += (-0.25 * (P0 + Q0) + 0.25 * (P1 + Q1)) @ wgt
    dS_u = (2 * Xu1 * Xu2) @ wgt; dS_v = (-2 * Xv1 * Xv2) @ wgt
    rho_u = sph.Om_u * ((Xu1 ** 2 - Xu2 ** 2) @ wgt); rho_v = sph.Om_v * ((Xv1 ** 2 - Xv2 ** 2) @ wgt)
    sgn = np.tile([1, -1, 1, -1], N + 1)[:sph.M]
    q_zero = [float(np.sum(sph.wgt * X[:, k] ** 2 * sgn)) for k in np.where(~nz)[0]]
    return dict(E=E_all, e_sea=e_sea, dA_u=dA_u, dA_v=dA_v, dS_u=dS_u, dS_v=dS_v, rho_u=rho_u, rho_v=rho_v,
                n_zero=int((~nza).sum()), q_zero=q_zero, q_sea=float(rho_u.sum() + rho_v.sum()))


def get_pool(L, h, workers=6):
    """Persistent process pool bound to one lattice (one pool per lattice, so alternating lattices do not restart pools)."""
    global _POOL
    from concurrent.futures import ProcessPoolExecutor
    if _POOL is None: _POOL = {}
    if (L, h) not in _POOL:
        _POOL[(L, h)] = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(L, h))
    return _POOL[(L, h)]


def cutoff(a, Lam):
    c = erfc(a / Lam); g = c - (2 * a / (Lam * np.sqrt(np.pi))) * np.exp(-(a / Lam) ** 2)
    return c, g


def reflect(spec):
    """Far-puncture domain of a through-going line for a given near-puncture domain."""
    if spec[0] == "paired":
        return ("paired",)
    if spec[0] == "theta":
        return ("theta", (spec[1][0] + np.pi, spec[1][1] + np.pi))
    raise ValueError(spec)


class NambuSaddle:
    def __init__(self, sph, blocks, Lam=8.0, JMAX=None, P=6, PS=6, mu_P=4, s_star=S_STAR, use_mu=True, pair_on=True, scheme="pt", workers=6,
                 mu_basis="puncture0"):
        """scheme = 'pt': proper-time weight  Lam/(2 sqrt pi) exp(-E^2/Lam^2) - |E|/2 erfc(|E|/Lam)  per level plus the folded
        counterterm (Lam/sqrt pi) I[S] per pair (Sep 18 scheme; well behaved at finite Lam).  scheme = 'erfc': -|E|/2 erfc only
        (same limit, but at finite Lam it rewards sharp pairing profiles: archived runs of 2026-09-25)."""
        self.lams = [(float(l), float(w)) for l, w in Lam] if isinstance(Lam, (list, tuple)) else [(float(Lam), 1.0)]
        Lam = max(l for l, _ in self.lams)
        self.sph = sph; self.blocks = blocks; self.Lam = Lam; self.s_star = s_star; self.scheme = scheme
        self.workers = workers
        self.wsum = float(sum(w for _, w, _ in blocks))
        self.JMAX = JMAX or int(3 * Lam) + 6
        self.ms = np.arange(-self.JMAX, self.JMAX + 1)
        self.P, self.PS, self.mu_P = P, PS, mu_P
        self.use_mu = use_mu; self.pair_on = pair_on; self.mu_basis = mu_basis
        def make(rho):
            x = -np.tanh(rho); t = (1 - x) / 2
            BA = np.array([(1 - x ** 2) * Leg.legval(x, [0] * j + [1]) for j in range(P)]).T
            BS = np.array([(1 - x ** 2) * Leg.legval(x, [0] * j + [1]) for j in range(PS)]).T
            if mu_basis == "puncture0":
                BM = np.array([(1 - x) * Leg.legval(x, [0] * j + [1]) for j in range(mu_P)]).T
            elif mu_basis == "legendre":                   # zonal harmonics l < mu_P: uniform angular resolution pi/mu_P
                BM = np.array([Leg.legval(x, [0] * j + [1]) for j in range(mu_P)]).T
            elif mu_basis == "sinhalf":
                y = 2 * np.sqrt(0.5 * (1 - x)) - 1
                BM = np.array([Leg.legval(y, [0] * j + [1]) for j in range(mu_P)]).T
            else:
                raise ValueError(mu_basis)
            return BA, BS, BM, t
        self.BA_u, self.BS_u, self.BM_u, self.t_u = make(sph.rho_u); self.BA_v, self.BS_v, self.BM_v, self.t_v = make(sph.rho_v)
        self.nA, self.nS, self.nM = P, PS, mu_P
        self._ref = None

    def profiles(self, x):
        a = x[:self.nA]; b = x[self.nA:self.nA + self.nS]; e = x[self.nA + self.nS:]
        A_u = 0.5 * (1 - self.t_u) + self.BA_u @ a; A_v = 0.5 * (1 - self.t_v) + self.BA_v @ a
        S_u = self.s_star * (1 - self.t_u) + self.BS_u @ b; S_v = self.s_star * (1 - self.t_v) + self.BS_v @ b
        mu_u = self.BM_u @ e; mu_v = self.BM_v @ e
        return A_u, A_v, S_u, S_v, mu_u, mu_v

    def channel(self, m, A_u, A_v, S_u, S_v, mu_u, mu_v, left, right, vectors=True):
        sph = self.sph; N = sph.N
        E, X = sph.spectrum(m, A_u, A_v, S_u, S_v, left, right, vectors=True, mu_u=mu_u, mu_v=mu_v, s_star=self.s_star)
        a = np.abs(E); c, g = cutoff(a, self.Lam); nz = a > ZTOL
        e_sea = -0.5 * float((a[nz] * c[nz]).sum())
        if self.scheme == "pt":
            e_sea += self.Lam / (2 * np.sqrt(np.pi)) * float(np.exp(-(a / self.Lam) ** 2).sum())
            wgt = np.where(nz, -0.5 * np.sign(E) * c, 0.0)          # Gaussian pieces cancel in dE/dE_n
        else:
            wgt = np.where(nz, -0.5 * np.sign(E) * g, 0.0)
        Xu1 = X[0::4]; Xu2 = X[1::4]; Xv1 = X[2::4]; Xv2 = X[3::4]          # (N+1, K), (N+1, K), (N, K), (N, K)
        # bonds: P_t(n) = 2 u_t(n) v_t(n+1/2), Q_t(n) = 2 v_t(n+1/2) u_t(n+1)
        P0 = 2 * Xu1[:-1] * Xv1; Q0 = 2 * Xv1 * Xu1[1:]; P1 = 2 * Xu2[:-1] * Xv2; Q1 = 2 * Xv2 * Xu2[1:]
        dA_u = np.zeros(N + 1); dA_v = np.zeros(N)
        dA_u[:-1] += (-0.25 * P0 + 0.25 * P1) @ wgt; dA_u[1:] += (-0.25 * Q0 + 0.25 * Q1) @ wgt
        dA_v += (-0.25 * (P0 + Q0) + 0.25 * (P1 + Q1)) @ wgt
        dS_u = (2 * Xu1 * Xu2) @ wgt; dS_v = (-2 * Xv1 * Xv2) @ wgt
        rho_u = sph.Om_u * ((Xu1 ** 2 - Xu2 ** 2) @ wgt); rho_v = sph.Om_v * ((Xv1 ** 2 - Xv2 ** 2) @ wgt)   # regulated charge density
        q_zero = [float(np.sum(sph.wgt * X[:, k] ** 2 * np.tile([1, -1, 1, -1], N + 1)[:sph.M])) for k in np.where(~nz)[0]]
        return dict(E=E, e_sea=e_sea, dA_u=dA_u, dA_v=dA_v, dS_u=dS_u, dS_v=dS_v, rho_u=rho_u, rho_v=rho_v,
                    n_zero=int((~nz).sum()), q_zero=q_zero, q_sea=float(rho_u.sum() + rho_v.sum()))

    def evaluate(self, x):
        A_u, A_v, S_u, S_v, mu_u, mu_v = self.profiles(x)
        sph = self.sph; N = sph.N
        Etot = 0.0; gA_u = np.zeros(N + 1); gA_v = np.zeros(N); gS_u = np.zeros(N + 1); gS_v = np.zeros(N)
        rho_u = np.zeros(N + 1); rho_v = np.zeros(N); Q = 0.0; zeros = []
        jobs = []; meta = []
        prof = (A_u, A_v, S_u, S_v, mu_u, mu_v)
        for m in self.ms:
            for spec, w, name in self.blocks:
                left = spec if m == 0 else ("paired",)
                jobs.append((int(m), prof, left, ("regular",), self.s_star, self.lams, self.scheme, True)); meta.append((m, w, name))
        pool = get_pool(sph.L, sph.h, self.workers) if self.workers > 1 else None
        results = list(pool.map(_channel_job, jobs, chunksize=2)) if pool else [self._serial(j) for j in jobs]
        for (m, w, name), r in zip(meta, results):
            Etot += w * r["e_sea"]; gA_u += w * r["dA_u"]; gA_v += w * r["dA_v"]; gS_u += w * r["dS_u"]; gS_v += w * r["dS_v"]
            rho_u += w * r["rho_u"]; rho_v += w * r["rho_v"]; Q += w * r["q_sea"]
            if r["n_zero"]: zeros.append((int(m), name, r["n_zero"], [round(q, 5) for q in r["q_zero"]]))
        gm_u = np.zeros(N + 1); gm_v = np.zeros(N)
        if self.scheme == "pt":
            ct, dct_u, dct_v = self.counterterm(S_u, S_v)
            Etot += self.wsum * ct; gS_u += self.wsum * dct_u; gS_v += self.wsum * dct_v
            # the Gaussian term of the proper-time weight contains a spurious +(Lam/(2 pi sqrt pi)) int mu^2 dA per block (the
            # V^2 part of the heat-kernel coefficient); a constant potential must cost nothing, so it is subtracted.
            cmu = sum(wk * Lk for Lk, wk in self.lams) / (2 * np.pi * np.sqrt(np.pi))
            area_u = 0.5 * sph.h * 2 * np.pi * sph.Om_u ** 2; area_v = 0.5 * sph.h * 2 * np.pi * sph.Om_v ** 2
            Imu = float((area_u * mu_u ** 2).sum() + (area_v * mu_v ** 2).sum())
            Etot -= self.wsum * cmu * Imu
            gm_u -= self.wsum * cmu * 2 * area_u * mu_u; gm_v -= self.wsum * cmu * 2 * area_v * mu_v
        gc = self.BA_u.T @ gA_u + self.BA_v.T @ gA_v
        gb = self.BS_u.T @ gS_u + self.BS_v.T @ gS_v
        ge = -(self.BM_u.T @ rho_u + self.BM_v.T @ rho_v) + (self.BM_u.T @ gm_u + self.BM_v.T @ gm_v)   # Gauss law
        # physical charge: -dE/dmu including the potential counterterm (proper time); equals Q_sea in the erfc scheme
        Q_phys = Q - float(gm_u.sum() + gm_v.sum())
        diag = dict(Q_sea=Q, Q_phys=Q_phys, zeros=zeros, rho_u=rho_u, rho_phys_u=rho_u - gm_u, rho_phys_v=rho_v - gm_v, A_u=A_u, S_u=S_u, mu_u=mu_u,
                    max_rho=float(np.abs(rho_u).max()))
        return Etot, np.concatenate([gc, gb, ge]), diag

    def _serial(self, job):
        _WORKER_STATE["sph"] = self.sph
        return _channel_job(job)

    def counterterm(self, S_u, S_v):
        """(Lam/sqrt pi) I[S], I = 1/2 int drho [S(rho)^2 + S(-rho)^2 - s*^2], averaged over the u and v grids (both are
        symmetric under rho -> -rho); returns the value and its site derivatives."""
        h = self.sph.h; f = sum(wk * Lk for Lk, wk in self.lams) / np.sqrt(np.pi)
        Iu = 0.5 * h * float(np.sum(S_u ** 2 + S_u[::-1] ** 2 - self.s_star ** 2))
        Iv = 0.5 * h * float(np.sum(S_v ** 2 + S_v[::-1] ** 2 - self.s_star ** 2))
        I = 0.5 * (Iu + Iv)
        return f * I, f * 0.5 * (2 * h * S_u), f * 0.5 * (2 * h * S_v)

    def reference(self):
        """(E_line + E_vac)/2 on the same lattice, same blocks."""
        if self._ref is None:
            sph = self.sph; tot = 0.0
            Hu = 0.5 + 0 * sph.rho_u; Hv = 0.5 + 0 * sph.rho_v; Su = self.s_star + 0 * sph.rho_u; Sv = self.s_star + 0 * sph.rho_v
            Zu = 0 * sph.rho_u; Zv = 0 * sph.rho_v
            def sea(E):
                a = np.abs(E); val = 0.0
                for Lk, wk in self.lams:
                    val += wk * (-0.5 * float((a * erfc(a / Lk)).sum()))
                    if self.scheme == "pt":
                        val += wk * Lk / (2 * np.sqrt(np.pi)) * float(np.exp(-(a / Lk) ** 2).sum())
                return val
            for m in self.ms:
                for spec, w, name in self.blocks:
                    left = spec if m == 0 else ("paired",)
                    tot += 0.5 * w * sea(sph.spectrum(m, Hu, Hv, Su, Sv, left, reflect(left), s_star=self.s_star))
                    tot += 0.5 * w * sea(sph.spectrum(m, Zu, Zv, Zu, Zv, ("regular",), ("regular",)))
            self._ref = tot
        return self._ref

    def delta(self, x):
        E, g, d = self.evaluate(x)
        return E - self.reference(), g, d


CASES = {
    "symmetric": [(("paired",), 1.0, "pair")],                                           # pair block, all standard
    # Majorana split L(0,N): one Takagi flavor of each pair in U_- (v = -i u; tau_1 = -1 sector alternate), the other in P
    "Lplus": [(("theta", (-np.pi / 2, -np.pi / 2)), 0.5, "eta+ U-"), (("paired",), 0.5, "eta- P")],
}

if __name__ == "__main__":
    which = sys.argv[1]; L = float(sys.argv[2]); h = float(sys.argv[3]); Lam = float(sys.argv[4])
    P = int(sys.argv[5]) if len(sys.argv) > 5 else 6; PS = int(sys.argv[6]) if len(sys.argv) > 6 else 6
    s_star = float(sys.argv[7]) if len(sys.argv) > 7 else S_STAR
    OUT = str(REPO / "computations" / "hyqed_flux_lines_20260925" / "data")
    blocks = CASES[which]
    sph = NambuSphere(L=L, h=h); sd = NambuSaddle(sph, blocks, Lam=Lam, P=P, PS=PS, s_star=s_star, scheme="pt")
    tag = f"nambu_saddle_{which}_L{L:g}_h{h:g}_Lam{Lam:g}_P{P}_PS{PS}"
    x0 = np.zeros(sd.nA + sd.nS + sd.nM)
    prev = sorted([f for f in os.listdir(OUT) if f.startswith(f"nambu_saddle_{which}_") and f.endswith(f"_P{P}_PS{PS}.json")])
    if prev:
        x0 = np.array(json.load(open(os.path.join(OUT, prev[-1])))["x"]); print("start from", prev[-1], flush=True)
    t0 = time.time(); D0, g0, d0 = sd.delta(x0)
    print(f"[{which}] start: Delta/N = {D0:.6f}  (per flavor {D0/2:.6f})  |gA| = {np.linalg.norm(g0[:sd.nA]):.2e} |gS| = {np.linalg.norm(g0[sd.nA:sd.nA+sd.nS]):.2e} "
          f"|gmu| = {np.linalg.norm(g0[sd.nA+sd.nS:]):.2e}  Q_sea = {d0['Q_sea']:+.3e} max|rho| = {d0['max_rho']:.2e}  zeros = {d0['zeros']}  [{time.time()-t0:.0f}s]", flush=True)
    use_mu = d0["max_rho"] > 1e-6
    nvar = sd.nA + sd.nS + (sd.nM if use_mu else 0)
    print(f"[{which}] electric potential {'included' if use_mu else 'not needed (pointwise neutral)'}; nvar = {nvar}", flush=True)
    w = np.sqrt(np.concatenate([sph.Om_u, sph.Om_v]) * h)
    def qr(Bu, Bv):
        B = np.vstack([Bu, Bv]) * w[:, None]; return np.linalg.qr(B)[1]
    RA = qr(sd.BA_u, sd.BA_v); RS = qr(sd.BS_u, sd.BS_v); RM = qr(sd.BM_u, sd.BM_v)
    Rs = [RA, RS] + ([RM] if use_mu else [])
    from scipy.linalg import block_diag
    R = block_diag(*Rs)
    def to_x(y): return np.concatenate([np.linalg.solve(R, y), np.zeros(sd.nA + sd.nS + sd.nM - nvar)])
    def to_gy(gx): return np.linalg.solve(R.T, gx[:nvar])
    y0 = R @ x0[:nvar]
    from scipy.optimize import least_squares
    def resid(yv):
        D, g, d = sd.delta(to_x(yv)); gy = to_gy(g)
        # the Gauss law is a maximum in mu: flip the sign of its gradient so that least squares treats it uniformly
        print(f"    eval: Delta/N = {D:.6f}  |g_y| = {np.linalg.norm(gy):.3e}  Q = {d['Q_sea']:+.2e} max|rho| = {d['max_rho']:.1e} zeros = {[(z[0], z[1], z[2]) for z in d['zeros']]}", flush=True)
        return gy
    res = least_squares(resid, y0, diff_step=1e-4, xtol=1e-10, ftol=1e-14, gtol=1e-10, max_nfev=10)
    x = to_x(res.x)
    D, g, d = sd.delta(x)
    print(f"[{which}] converged: Delta/N = {D:.6f} (per flavor {D/2:.6f}), |grad| = {np.linalg.norm(g[:nvar]):.2e}, Q_sea = {d['Q_sea']:+.2e}, zeros = {d['zeros']}  [{time.time()-t0:.0f}s]")
    idx = [int(i) for i in np.linspace(0, sph.N, 11)]
    print("   A(rho):", [(round(float(sph.rho_u[i]), 1), round(float(d["A_u"][i]), 4)) for i in idx])
    print("   S(rho):", [(round(float(sph.rho_u[i]), 1), round(float(d["S_u"][i]), 4)) for i in idx])
    print("   mu(rho):", [(round(float(sph.rho_u[i]), 1), round(float(d["mu_u"][i]), 4)) for i in idx])
    json.dump({"which": which, "L": L, "h": h, "Lam": Lam, "P": P, "PS": PS, "mu_P": sd.mu_P, "s_star": s_star, "x": x.tolist(),
               "Delta_per_N": D, "grad": g.tolist(), "Q_sea": d["Q_sea"], "zeros": d["zeros"], "use_mu": bool(use_mu), "scheme": sd.scheme},
              open(os.path.join(OUT, tag + ".json"), "w"), indent=1)

#!/usr/bin/env python3
"""Production cluster job for Stage A:
Charge-two Higgs (Phi) fluctuation kernel K_Phi on the once-pierced sphere around
QED3 endpoint saddles at |q_M| = 1/2.

Runs in parallel across available cores (default 12; --smoke runs a fast
local verification subset). Saves per-task intermediate JSON checkpoints into ./out/
and aggregates into stageA_production_summary.json.

Coverage:
1. Primary fine-grid scan (L=10, h=0.02, Lam in {8, 12, 16, 20, 24}, JMAX=88,
   hybrid basis n_leg=12, n_fourier=10 -> P_Phi=32, windings w in {-2,-1,0,1,2,3}):
   - All 6 stored 12-Oct QED3 endpoint saddles: L[+-pi/2] (SO(2N)), C-family 70 & 45 deg,
     L[(0)^N,(pi)^N], T-family 15 & 25 deg (all in O(N)xO(N) version; plus split-U(N)
     mutation controls for the 5 splittable lines).
   - Freshly solved C-family 20 deg and T-family 10 deg saddles (exact DressedSaddle
     equations with kappa(Lam=8) subtraction, completing all 8 entries of eq:qed-Dend),
     followed by the same fine-grid K_Phi scan (plus split-U(N) controls).
   - Root-finding for excitation energies Delta_+ (charge +2 Phi) and Delta_-
     (charge -2 Phi*) at w = 0, 1 across Lam in {12, 16, 20, 24}.
2. Convergence & sensitivity checks (h = 0.04, Lam in {8, 12, 16, 20}, JMAX=74, w in {0, 1}):
   - Box length L = 8 on L[+-pi/2] and L = 12 on L[+-pi/2], L[(0)^N,(pi)^N], T-family 25 deg
     (compared against L = 10 from run_stageA_fast.py).
   - Basis size P_Phi = 20 (n_leg=8, n_fourier=6) and P_Phi = 50 (n_leg=18, n_fourier=16)
     on L[+-pi/2] (compared against P_Phi = 26 and P_Phi = 32).
   - Saddle-revision sensitivity: 24-Sep (kappa=0) vs 12-Oct (kappa-corrected) for the
     5 charged saddles (L[+-pi/2], C-family 70 & 45 deg, T-family 15 & 25 deg).
   - Occupation sensitivity: exact continuum n_* vs Lam=8 regulated n_*^reg (on L[+-pi/2],
     C-family 70 & 45 deg, T-family 15 & 25 deg).
   - Real-frequency Hermitian kernel Re K_Phi(omega) for omega in {0, 0.2, 0.5, 1.0, 2.0}
     on L[+-pi/2], L[(0)^N,(pi)^N], and T-family 25 deg at Lam = 24.
3. Fine-grid benchmarks (L=10, h=0.02, Lam in {8, 12, 16, 20, 24}):
   - Empty sphere (A=0, mu=0) vs exact conformal K_vac^{S^2}(ell, 0).
   - Unit monopole (q_M=1, half-filled zero mode) vs exact Wigner-3j values.
   - Straight pi-flux line (twice-pierced sphere, w=1, q=+1 and q=-1).
"""
import os
# Unconditionally force 1 BLAS thread per worker BEFORE importing numpy/scipy
# (overrides a scheduler setting such as OMP_NUM_THREADS=12 and prevents Linux OpenBLAS deadlock)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, json, time, math, argparse, signal, multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.linalg import eigh
from scipy.special import erfc, eval_legendre
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import phi_kernel as pk

DEG = math.pi / 180.0
SQPI = math.sqrt(math.pi)


# ---------------------------------------------------------------------------
# Helpers: extrapolation, eigenfunction diagnostics, exact Delta_+/- finder
# ---------------------------------------------------------------------------
def extrap_fits(Lams, vals):
    """Return 3-term fit on Lam >= 12 (headline), 3-term all, and 2-term linear on last two."""
    L = np.asarray(Lams, dtype=float)
    Y = np.asarray(vals, dtype=float)
    V_all = np.vstack([np.ones_like(L), 1.0 / L, 1.0 / (L ** 2)]).T
    c_all = float(np.linalg.lstsq(V_all, Y, rcond=None)[0][0])
    hi = L >= 12.0 - 1e-9
    if np.sum(hi) >= 3:
        V_hi = np.vstack([np.ones(np.sum(hi)), 1.0 / L[hi], 1.0 / (L[hi] ** 2)]).T
        c_hi = float(np.linalg.lstsq(V_hi, Y[hi], rcond=None)[0][0])
    else:
        c_hi = c_all
    V2 = np.vstack([np.ones(2), 1.0 / L[-2:]]).T
    c_lin = float(np.linalg.solve(V2, Y[-2:])[0])
    return dict(fit3_hi=c_hi, fit3_all=c_all, fit2_hi=c_lin)


def eigen_diag(sph, Phi, G_S2, Q):
    ev, vecs = eigh(Q, G_S2)
    phi0 = Phi @ vecs[:, 0]
    wS2 = 2.0 * math.pi * sph.h * (sph.Om_v ** 2)
    prob = wS2 * (phi0 ** 2)
    prob /= prob.sum()
    th = sph.th_v
    # Also compute H^2-norm Rayleigh quotient of phi0 as a sanity diagnostic
    wH2 = 2.0 * math.pi * sph.h * sph.Om_v
    norm_H2 = float(np.sum(wH2 * (phi0 ** 2)))
    norm_S2 = float(np.sum(wS2 * (phi0 ** 2)))
    return ev[:4].tolist(), dict(
        frac_north=float(prob[th < 0.5 * math.pi].sum()),
        frac_cap02=float(prob[th < 0.2].sum()),
        frac_cap005=float(prob[th < 0.05].sum()),
        mean_theta=float(np.sum(prob * th)),
        s2_over_h2_ratio=float(norm_S2 / norm_H2),
    )


def find_thresholds(dcache, mu_F, w, plist):
    Om_p, Om_m = np.inf, np.inf
    for (_, tha, thb, fva, fvb, vja, vjb) in plist:
        for j in np.arange(-5.5, 6.5):
            jp = w - j
            tha_u = tha if dcache.is_singular(j) else None
            thb_u = thb if dcache.is_singular(jp) else None
            Ea_raw, _, _ = dcache.get(j, tha_u)
            Eb_raw, _, _ = dcache.get(jp, thb_u)
            fa_u = fva if (fva is not None and vja is not None and abs(j - vja) < 1e-9) else None
            fb_u = fvb if (fvb is not None and vjb is not None and abs(jp - vjb) < 1e-9) else None
            Ea, oa = pk._occupations(Ea_raw, mu_F, valence_tol=2e-4, f_val=fa_u)
            Eb, ob = pk._occupations(Eb_raw, mu_F, valence_tol=2e-4, f_val=fb_u)
            ma = np.abs(Ea) < 3.5
            mb = np.abs(Eb) < 3.5
            ea, oa_ = Ea[ma], oa[ma]
            eb, ob_ = Eb[mb], ob[mb]
            same_j = (tha_u == thb_u) and (fa_u == fb_u) and (abs(j - jp) < 1e-9)
            for i in range(len(ea)):
                for k in range(len(eb)):
                    if same_j and i == k:
                        continue
                    s = ea[i] + eb[k]
                    if oa_[i] < 1.0 - 1e-9 and ob_[k] < 1.0 - 1e-9 and s > 1e-6:
                        Om_p = min(Om_p, float(s))
                    if oa_[i] > 1e-9 and ob_[k] > 1e-9 and s < -1e-6:
                        Om_m = min(Om_m, float(-s))
    return Om_p, Om_m


def extract_delta_roots_from_res(res_Q_ON, G_S2, eg, Lams_eps_check, Om_p, Om_m):
    """Extract Delta_+ (charge +2) and Delta_- (charge -2) from precomputed Q(Lam, eps)
    via cubic spline + brentq (zero extra M_flat evaluations!)."""
    from scipy.interpolate import CubicSpline
    from scipy.optimize import brentq

    out = {"Om_plus_min": Om_p, "Om_minus_min": Om_m, "by_Lam": {}}
    dp_list, dm_list, lmax_list = [], [], []
    for L in Lams_eps_check:
        lams = np.array([float(eigh(res_Q_ON[(float(L), 0.0 if abs(e) < 1e-12 else float(e))], G_S2, eigvals_only=True)[0]) for e in eg])
        cs = CubicSpline(eg, lams)
        dp = None
        neg_idx = np.where(eg <= 1e-12)[0]
        for i in range(len(neg_idx) - 1):
            i0, i1 = neg_idx[i], neg_idx[i + 1]
            if lams[i0] * lams[i1] <= 0.0:
                dp = -float(brentq(cs, eg[i0], eg[i1]))
                break
        dm = None
        pos_idx = np.where(eg >= -1e-12)[0]
        for i in range(len(pos_idx) - 1):
            i0, i1 = pos_idx[i], pos_idx[i + 1]
            if lams[i0] * lams[i1] <= 0.0:
                dm = float(brentq(cs, eg[i0], eg[i1]))
                break
        efine = np.linspace(eg[0], eg[-1], 401)
        vfine = cs(efine)
        im = int(np.argmax(vfine))
        out["by_Lam"][str(int(L))] = dict(
            Delta_plus=dp, Delta_minus=dm,
            lam_at_0=float(cs(0.0)), lam_max=float(vfine[im]), eps_at_max=float(efine[im]),
        )
        dp_list.append(dp)
        dm_list.append(dm)
        lmax_list.append(float(vfine[im]))
    if all(v is not None for v in dp_list):
        out["Delta_plus_extrap"] = extrap_fits(Lams_eps_check, dp_list)
    if all(v is not None for v in dm_list):
        out["Delta_minus_extrap"] = extrap_fits(Lams_eps_check, dm_list)
    out["lam_max_extrap"] = extrap_fits(Lams_eps_check, lmax_list)
    return out


# ---------------------------------------------------------------------------
# Fresh QED3 endpoint saddle solver for Cpi20 and Tfam10 (matching dressed_saddle.py)
# ---------------------------------------------------------------------------
def solve_qed3_saddle_fresh(case_name, blocks, start_rec, kappa_path, L=10.0, h=0.02, Lam=8.0):
    """Reproduce the exact undressed_free saddle equation of dressed_saddle.py (P_A=6, P_mu=4)
    to generate converged saddles for Cpi20 and Tfam10."""
    krec = json.load(open(kappa_path))
    kappa = float(np.interp(Lam, np.array(krec["lambdas"]), np.array(krec["results"]["vacuum_const_0.1"]["kappa"])))
    P_A, P_mu = 6, 4
    alpha = 0.5

    def make_basis_mats(sph):
        def b(rho):
            x = -np.tanh(rho); t = 0.5 * (1.0 - x)
            BA = np.array([(1.0 - x * x) * eval_legendre(k, x) for k in range(P_A)]).T
            BM = np.array([(1.0 - x) * eval_legendre(k, x) for k in range(P_mu)]).T
            return BA, BM, t
        BAu, BMu, tu = b(sph.rho_u)
        BAv, BMv, tv = b(sph.rho_v)
        area_u = 0.5 * sph.h * 2.0 * math.pi * (sph.Om_u ** 2)
        area_v = 0.5 * sph.h * 2.0 * math.pi * (sph.Om_v ** 2)
        return BAu, BAv, BMu, BMv, tu, tv, area_u, area_v

    def eval_grad(sph, mats, xvec):
        BAu, BAv, BMu, BMv, tu, tv, area_u, area_v = mats
        a = xvec[:P_A]; d = xvec[P_A:]
        Au = alpha * ((1.0 - tu) + BAu @ a); Av = alpha * ((1.0 - tv) + BAv @ a)
        mu_u = BMu @ d; mu_v = BMv @ d
        JMAX = int(3 * Lam) + 6
        js = np.arange(-JMAX + 0.5, JMAX + 0.5)
        N = sph.N
        Etot = 0.0; Q = 0.0
        gAu = np.zeros(N + 1); gAv = np.zeros(N); gmu = np.zeros(N + 1); gmv = np.zeros(N)
        levels = []
        ZTOL = 1e-8
        for j in js:
            kl, kr = j - alpha, j
            left, right = sph.walls(kl, kr)
            sides = [(("theta", th), right, wb) for th, wb in blocks] if abs(kl) < 0.5 - 1e-9 else [(left, right, 1.0)]
            for lft, rgt, wb in sides:
                E, X = sph.spectrum(j, Au, Av, lft, rgt, vectors=True, mu_u=mu_u, mu_v=mu_v)
                ae = np.abs(E)
                c = erfc(ae / Lam)
                g = c - (2.0 * ae / (Lam * SQPI)) * np.exp(-(ae / Lam) ** 2)
                nz = ae > ZTOL
                Etot += wb * (-0.5 * float((ae[nz] * c[nz]).sum()))
                wgt = np.where(nz, -0.5 * np.sign(E) * g, 0.0)
                Xu = X[0::2, :]; Xv = X[1::2, :]
                P = 2.0 * Xu[:-1, :] * Xv; Qb = 2.0 * Xv * Xu[1:, :]
                gAu[:-1] += wb * (-0.25 * (P @ wgt))
                gAu[1:] += wb * (-0.25 * (Qb @ wgt))
                gAv += wb * (-0.25 * ((P + Qb) @ wgt))
                if isinstance(lft, tuple):
                    tv_ = math.tan(lft[1] / 2.0)
                    if abs(tv_) <= 50.0:
                        gAu[0] += wb * (-(tv_ / 2.0) * float((Xu[0] ** 2) @ wgt))
                gmu += wb * (-sph.Om_u * ((Xu ** 2) @ wgt))
                gmv += wb * (-sph.Om_v * ((Xv ** 2) @ wgt))
                Q += wb * (-0.5 * float((np.sign(E)[nz] * g[nz]).sum()) - 0.5 * float((~nz).sum()))
                for n in np.where(ae < 5.0)[0]:
                    levels.append((float(E[n]), wb, X[:, n].copy(), lft, rgt, float(j)))
        fills = []; need = -Q
        if need > 1e-12:
            for lv in sorted([l for l in levels if l[0] > -ZTOL], key=lambda l: l[0]):
                f = min(1.0, need / lv[1]); fills.append(lv + (f,)); need -= f * lv[1]
                if need <= 1e-12: break
        elif need < -1e-12:
            for lv in sorted([l for l in levels if l[0] < -ZTOL], key=lambda l: -l[0]):
                f = -min(1.0, -need / lv[1]); fills.append(lv + (f,)); need -= f * lv[1]
                if need >= -1e-12: break
        for (Ev, wb, Xv_, lft, rgt, jv, f) in fills:
            Xu = Xv_[0::2]; Xv = Xv_[1::2]
            if abs(Ev) >= ZTOL:
                Etot += wb * f * Ev
                P = 2.0 * Xu[:-1] * Xv; Qb = 2.0 * Xv * Xu[1:]
                gAu[:-1] += wb * f * (-0.25 * P); gAu[1:] += wb * f * (-0.25 * Qb); gAv += wb * f * (-0.25 * (P + Qb))
                if isinstance(lft, tuple):
                    tv_ = math.tan(lft[1] / 2.0)
                    if abs(tv_) <= 50.0:
                        gAu[0] += wb * f * (-(tv_ / 2.0) * (Xu[0] ** 2))
            gmu += wb * f * (-sph.Om_u * (Xu ** 2)); gmv += wb * f * (-sph.Om_v * (Xv ** 2))
        Etot -= kappa * float((area_u * mu_u ** 2).sum() + (area_v * mu_v ** 2).sum())
        gmu -= 2.0 * kappa * area_u * mu_u; gmv -= 2.0 * kappa * area_v * mu_v
        gc = alpha * (BAu.T @ gAu + BAv.T @ gAv)
        gd = BMu.T @ gmu + BMv.T @ gmv
        fills_out = [(round(Ev, 6), wb, round(f, 6), jv, str(lft)) for (Ev, wb, _, lft, _, jv, f) in fills]
        return Etot, np.concatenate([gc, gd]), Q, fills_out

    # Step 1: solve on coarse grid h=0.04 via lsq
    sph_c = pk.Sphere(L=L, h=0.04)
    mats_c = make_basis_mats(sph_c)
    x0 = np.asarray(start_rec["x"], dtype=float).copy()
    w_c = np.sqrt(np.concatenate([sph_c.Om_u, sph_c.Om_v]) * sph_c.h)
    RA = np.linalg.qr(np.vstack([mats_c[0], mats_c[1]]) * w_c[:, None])[1]
    RM = np.linalg.qr(np.vstack([mats_c[2], mats_c[3]]) * w_c[:, None])[1]
    to_x = lambda y: np.concatenate([np.linalg.solve(RA, y[:P_A]), np.linalg.solve(RM, y[P_A:])])
    to_gy = lambda gx: np.concatenate([np.linalg.solve(RA.T, gx[:P_A]), np.linalg.solve(RM.T, gx[P_A:])])
    y0 = np.concatenate([RA @ x0[:P_A], RM @ x0[P_A:]])
    res_c = least_squares(lambda y: to_gy(eval_grad(sph_c, mats_c, to_x(y))[1]), y0,
                          diff_step=1e-4, xtol=1e-9, ftol=1e-12, gtol=1e-8, max_nfev=8)
    xc = to_x(res_c.x)
    # Build coarse Jacobian at xc and polish with fixedjac on target h (0.02)
    g0c = eval_grad(sph_c, mats_c, xc)[1]
    J = np.zeros((P_A + P_mu, P_A + P_mu))
    step = 1e-4
    for k in range(P_A + P_mu):
        xp = xc.copy(); xp[k] += step
        J[:, k] = (eval_grad(sph_c, mats_c, xp)[1] - g0c) / step
    sph_f = pk.Sphere(L=L, h=h)
    mats_f = make_basis_mats(sph_f)
    xf = xc.copy()
    for it in range(10):
        _, gf, Qf, fills_f = eval_grad(sph_f, mats_f, xf)
        if np.linalg.norm(gf) < 3e-6:
            break
        xf = xf - np.linalg.solve(J, gf)
    _, gf, Qf, fills_f = eval_grad(sph_f, mats_f, xf)
    rec_out = dict(
        case=case_name, mode="undressed", muvar="free", P_mu=P_mu, P_A=P_A, L=L, h=h, Lam=Lam,
        x=xf.tolist(), basis=dict(P=P_A, punct=[], mu_punct=[], mu_P=P_mu),
        alpha=alpha, blocks=[(float(t), float(w)) for t, w in blocks],
        grad_norm=float(np.linalg.norm(gf)), Q_sea=float(Qf), fills=fills_f, kappa=kappa,
    )
    return rec_out


# ---------------------------------------------------------------------------
# Worker tasks
# ---------------------------------------------------------------------------
def run_saddle_task(cfg):
    t0 = time.time()
    key = cfg["key"]
    print(f"[START] {key} (L={cfg['L']}, h={cfg['h']}, windings={cfg['windings']})", flush=True)
    label = cfg["label"]
    L = cfg["L"]; h = cfg["h"]
    Lams = cfg["Lams"]
    JMAX = cfg["JMAX"]
    windings = cfg["windings"]
    n_leg = cfg["n_leg"]; n_fourier = cfg["n_fourier"]
    n_val_exact = cfg["n_val_exact"]
    has_split = cfg["has_split"]
    do_eps = cfg.get("do_eps", True)
    do_real_omega = cfg.get("do_real_omega", False)

    if cfg.get("solve_fresh"):
        start_rec = json.load(open(cfg["start_json"]))
        rec = solve_qed3_saddle_fresh(key, cfg["blocks_fresh"], start_rec, cfg["kappa_path"], L=10.0, h=h, Lam=8.0)
        # Save freshly solved saddle
        os.makedirs(cfg["out_dir"], exist_ok=True)
        json.dump(rec, open(os.path.join(cfg["out_dir"], f"fresh_saddle_{key}.json"), "w"), indent=2)
    else:
        rec = json.load(open(cfg["saddle_json"]))

    sph = pk.Sphere(L=L, h=h)
    Au, Av, mu_u, mu_v = pk.saddle_profiles(sph, rec)
    blocks = rec["blocks"]
    fill_info = rec["fills"][0]
    E_fill_stored = float(fill_info[0])
    j_fill = float(fill_info[3])

    dcache = pk.DiracCache(sph, Au, Av, mu_u, mu_v, alpha_L=0.5, alpha_R=0.0, far_puncture=False)
    val_block_idx = None
    mu_F = None
    for bi, (th, wb) in enumerate(blocks):
        E, _, _ = dcache.get(j_fill, th)
        idx = int(np.argmin(np.abs(E - E_fill_stored)))
        if abs(E[idx] - E_fill_stored) < 0.08:
            val_block_idx = bi
            mu_F = float(E[idx])
    assert val_block_idx is not None, f"valence level not found for {key}"

    # Also compute regulated occupation n_val_reg for sensitivity check
    f_stored = float(fill_info[2])
    n_val_reg = f_stored if f_stored >= 0.0 else (1.0 + f_stored)

    plist_ON = []
    plist_ON_reg = []
    for bi, (th, wb) in enumerate(blocks):
        fv = n_val_exact if bi == val_block_idx else None
        fv_r = n_val_reg if bi == val_block_idx else None
        vj = j_fill if bi == val_block_idx else None
        plist_ON.append((wb, th, th, fv, fv, vj, vj))
        plist_ON_reg.append((wb, th, th, fv_r, fv_r, vj, vj))

    pairings = {"ONxON": plist_ON}
    if abs(n_val_reg - n_val_exact) > 1e-4:
        pairings["ONxON_reg_occ"] = plist_ON_reg
    q_bar_split = None
    if has_split:
        th0, _ = blocks[0]; th1, _ = blocks[1]
        q_bar_split = math.cos(th0 - th1)
        fv0 = n_val_exact if 0 == val_block_idx else None
        fv1 = n_val_exact if 1 == val_block_idx else None
        vj0 = j_fill if 0 == val_block_idx else None
        vj1 = j_fill if 1 == val_block_idx else None
        pairings["split_UN"] = [(1.0, th0, th1, fv0, fv1, vj0, vj1)]

    out = dict(
        key=key, label=label, L=L, h=h, Lams=Lams, JMAX=JMAX,
        n_leg=n_leg, n_fourier=n_fourier,
        mu_F=mu_F, mu_F_stored=E_fill_stored, n_val_exact=n_val_exact, n_val_reg=n_val_reg,
        val_block_idx=val_block_idx, q_bar_split=q_bar_split,
        solved_fresh=bool(cfg.get("solve_fresh", False)),
        fresh_grad_norm=(float(rec["grad_norm"]) if cfg.get("solve_fresh") else None),
        windings={},
    )

    Lams_eps0 = [(float(Lm), 0.0) for Lm in Lams]
    for w in windings:
        Phi = pk.make_basis(sph, w=w, kind="hybrid", n_leg=n_leg, n_fourier=n_fourier, alpha_L=0.5, alpha_R=0.0)
        Lams_eps_all = list(Lams_eps0)
        eg = None
        Lams_eps_check = None
        Om_p, Om_m = None, None
        if do_eps and w in (0, 1):
            Om_p, Om_m = find_thresholds(dcache, mu_F, w, plist_ON)
            Lams_eps_check = [Lm for Lm in Lams if Lm >= 12.0]
            if len(Lams_eps_check) < 2:
                Lams_eps_check = list(Lams)
            eg_neg = np.linspace(-0.96 * Om_p, 0.0, 13)
            eg_pos = np.linspace(0.0, 0.96 * Om_m, 13)
            eg = np.unique(np.concatenate([eg_neg, eg_pos]))
            for Lm in Lams_eps_check:
                for e in eg:
                    if abs(e) > 1e-12:
                        Lams_eps_all.append((float(Lm), float(e)))
        res = pk.compute_K_multi(
            dcache, w=w, Phi_basis=Phi, Lams_and_eps=Lams_eps_all,
            JMAX=JMAX, pairings=pairings, mu_F=mu_F, E_keep_factor=5.0
        )
        G_S2 = res["G_S2"]
        w_rec = dict(P_Phi=int(Phi.shape[1]), pairings={})
        for pname in pairings:
            ev_by_L = {}
            loc_hi = None
            for Lm in Lams:
                ev4, loc = eigen_diag(sph, Phi, G_S2, res["Q"][pname][(float(Lm), 0.0)])
                ev_by_L[str(int(Lm))] = ev4
                if Lm == Lams[-1]:
                    loc_hi = loc
            fits0 = extrap_fits(Lams, [ev_by_L[str(int(Lm))][0] for Lm in Lams])
            fits_modes = [extrap_fits(Lams, [ev_by_L[str(int(Lm))][m] for Lm in Lams])["fit3_hi"] for m in range(3)]
            w_rec["pairings"][pname] = dict(
                by_Lam=ev_by_L,
                extrap=fits0,
                extrap_modes_012=fits_modes,
                loc_max_Lam=loc_hi,
                max_val_ov=float(res["max_val_ov"][pname]),
            )

        if do_eps and w in (0, 1):
            w_rec["excitation_scan_ONxON"] = extract_delta_roots_from_res(
                res["Q"]["ONxON"], G_S2, eg, Lams_eps_check, Om_p, Om_m
            )

        if do_real_omega and w in (0, 1):
            # Explicitly check Hermitian real-frequency kernel Re K_Phi(omega) >= K_Phi(0) at Lam = max(Lams)
            Lm_hi = float(Lams[-1])
            omegas = [0.0, 0.2, 0.5, 1.0, 2.0]
            w_vals = {}
            # Compute via direct sum over channel pairs at Lm_hi
            P = Phi.shape[1]
            W_phi = sph.Om_v[:, None] * Phi
            Q_om = {om: (Lm_hi / (2.0 * math.pi * SQPI)) * G_S2.copy() for om in omegas}
            js = np.arange(-JMAX + 0.5, JMAX + 0.5)
            for (wb, tha, thb, fva, fvb, vja, vjb) in plist_ON:
                seen = set()
                for j in js:
                    jf = float(j); jp = float(w - jf)
                    if abs(jp) > JMAX: continue
                    pk_ = (min(jf, jp), max(jf, jp))
                    if pk_ in seen: continue
                    seen.add(pk_)
                    mult = 1.0 if abs(jf - jp) < 1e-9 else 2.0
                    tha_u = tha if dcache.is_singular(jf) else None
                    thb_u = thb if dcache.is_singular(jp) else None
                    Ea_r, Aua, Ava = dcache.get(jf, tha_u)
                    Eb_r, Aub, Avb = dcache.get(jp, thb_u)
                    fa_u = fva if (fva is not None and vja is not None and abs(jf - vja) < 1e-9) else None
                    fb_u = fvb if (fvb is not None and vjb is not None and abs(jp - vjb) < 1e-9) else None
                    Ea, oa = pk._occupations(Ea_r, mu_F, valence_tol=2e-4, f_val=fa_u)
                    Eb, ob = pk._occupations(Eb_r, mu_F, valence_tol=2e-4, f_val=fb_u)
                    act_a = np.abs(Ea) < 5.0 * Lm_hi
                    act_b = np.abs(Eb) < 5.0 * Lm_hi
                    for ia, ib in [(act_a, act_b), (act_a, ~act_b), (~act_a, act_b)]:
                        if not np.any(ia) or not np.any(ib): continue
                        ea, oa_ = Ea[ia], oa[ia]; eb, ob_ = Eb[ib], ob[ib]
                        sa = (1.0 - 2.0 * oa_) * erfc(np.abs(ea) / Lm_hi)
                        sb = (1.0 - 2.0 * ob_) * erfc(np.abs(eb) / Lm_hi)
                        num = sa[:, None] + sb[None, :]
                        den = ea[:, None] + eb[None, :]
                        ma, mb = int(np.sum(ia)), int(np.sum(ib))
                        M_flat = np.empty((ma * mb, P), dtype=float)
                        Aua_m, Ava_m = Aua[:, ia], Ava[:, ia]
                        Aub_m, Avb_m = Aub[:, ib], Avb[:, ib]
                        for p in range(P):
                            wp = W_phi[:, p]
                            M_flat[:, p] = ((Aua_m.T * wp[None, :]) @ Avb_m - (Ava_m.T * wp[None, :]) @ Aub_m).ravel()
                        for om in omegas:
                            if om == 0.0:
                                W = pk._weight_matrix(ea, eb, Lm_hi, oa_, ob_, eps=0.0)
                            else:
                                W = (num * den) / (den * den + om * om)
                            Q_om[om][:] += (-0.5 * wb * mult) * ((M_flat.T * W.ravel()[None, :]) @ M_flat)
            for om in omegas:
                Qm = 0.5 * (Q_om[om] + Q_om[om].T)
                w_vals[str(om)] = float(eigh(Qm, G_S2, eigvals_only=True)[0])
            w_rec["real_omega_Lam_max"] = w_vals

        out["windings"][str(w)] = w_rec

    out["seconds"] = time.time() - t0
    os.makedirs(cfg["out_dir"], exist_ok=True)
    json.dump(out, open(os.path.join(cfg["out_dir"], f"task_{key}.json"), "w"), indent=2)
    print(f"[DONE] {key} ({out['seconds']:.1f}s) w=0 ext={out['windings'].get('0',{}).get('pairings',{}).get('ONxON',{}).get('extrap',{}).get('fit3_hi')}", flush=True)
    return key, out


def run_benchmark_task(cfg):
    t0 = time.time()
    print(f"[START] benchmarks (L={cfg['L']}, h={cfg['h']})", flush=True)
    L = cfg["L"]; h = cfg["h"]; Lams = cfg["Lams"]; JMAX = cfg["JMAX"]
    sph = pk.Sphere(L=L, h=h)
    Zu, Zv = np.zeros_like(sph.rho_u), np.zeros_like(sph.rho_v)
    Lams_eps0 = [(float(Lm), 0.0) for Lm in Lams]
    out = dict(L=L, h=h, Lams=Lams, JMAX=JMAX)

    # 1. Empty sphere
    dc_vac = pk.DiracCache(sph, Zu, Zv, Zu, Zv, alpha_L=0.0, alpha_R=0.0, far_puncture=False)
    vac_out = {}
    for w in (0, 1, 2):
        Phi = pk.make_basis(sph, w=w, kind="sphere_leg", n_leg=10, alpha_L=0.0, alpha_R=0.0)
        res = pk.compute_K_multi(dc_vac, w=w, Phi_basis=Phi, Lams_and_eps=Lams_eps0, JMAX=JMAX,
                                 pairings={"vac": [(1.0, None, None, None, None, None, None)]}, mu_F=0.0, E_keep_factor=5.0)
        by_L = {str(int(Lm)): eigh(res["Q"]["vac"][(float(Lm), 0.0)], res["G_S2"], eigvals_only=True)[:4].tolist() for Lm in Lams}
        ext = [extrap_fits(Lams, [by_L[str(int(Lm))][m] for Lm in Lams])["fit3_hi"] for m in range(4)]
        exact = [pk.vacuum_sphere_kernel_exact(w + m, 0.0) for m in range(4)]
        vac_out[str(w)] = dict(by_Lam=by_L, extrap=ext, exact=exact, abs_err=[abs(a - b) for a, b in zip(ext, exact)])
    out["empty_sphere"] = vac_out

    # 2. Unit monopole (q_M = 1, A = (1 + cos th)/2, half-filled j=1/2 zero mode)
    Au_m = 0.5 * (1.0 + sph.x_u); Av_m = 0.5 * (1.0 + sph.x_v)
    dc_mon = pk.DiracCache(sph, Au_m, Av_m, Zu, Zv, alpha_L=1.0, alpha_R=0.0, far_puncture=False)
    mon_out = {}
    for w in (0, 1, 2):
        Phi = pk.make_basis(sph, w=w, kind="sphere_leg", n_leg=10, alpha_L=1.0, alpha_R=0.0)
        res = pk.compute_K_multi(dc_mon, w=w, Phi_basis=Phi, Lams_and_eps=Lams_eps0, JMAX=JMAX,
                                 pairings={"mon": [(1.0, None, None, 0.5, 0.5, 0.5, 0.5)]}, mu_F=0.0, E_keep_factor=5.0)
        by_L = {str(int(Lm)): eigh(res["Q"]["mon"][(float(Lm), 0.0)], res["G_S2"], eigvals_only=True)[:3].tolist() for Lm in Lams}
        ext = [extrap_fits(Lams, [by_L[str(int(Lm))][m] for Lm in Lams])["fit3_hi"] for m in range(3)]
        mon_out[str(w)] = dict(by_Lam=by_L, extrap=ext)
    out["unit_monopole"] = mon_out

    # 3. Straight pi-flux line (twice-pierced sphere, w=1, smooth basis & phi=1)
    Au_l = 0.5 + 0.0 * sph.rho_u; Av_l = 0.5 + 0.0 * sph.rho_v
    dc_lin = pk.DiracCache(sph, Au_l, Av_l, Zu, Zv, alpha_L=0.5, alpha_R=0.5, far_puncture=True)
    Phi_l = pk.make_basis(sph, w=0, kind="sphere_leg", n_leg=12, alpha_L=0.0, alpha_R=0.0)
    Phi_1 = np.ones((sph.N, 1))
    pair_lin = {
        "q_plus1_pi2": [(1.0, math.pi / 2, math.pi / 2, None, None, None, None)],
        "q_plus1_0": [(1.0, 0.0, 0.0, None, None, None, None)],
        "q_minus1_split": [(1.0, 0.0, math.pi, None, None, None, None)],
    }
    res_l = pk.compute_K_multi(dc_lin, w=1, Phi_basis=Phi_l, Lams_and_eps=Lams_eps0, JMAX=JMAX,
                               pairings=pair_lin, mu_F=0.0, E_keep_factor=5.0)
    res_1 = pk.compute_K_multi(dc_lin, w=1, Phi_basis=Phi_1, Lams_and_eps=Lams_eps0, JMAX=JMAX,
                               pairings=pair_lin, mu_F=0.0, E_keep_factor=5.0)
    lin_out = {"basis12": {}, "phi_const": {}}
    for pname in pair_lin:
        by_L = {str(int(Lm)): eigh(res_l["Q"][pname][(float(Lm), 0.0)], res_l["G_S2"], eigvals_only=True)[:3].tolist() for Lm in Lams}
        lin_out["basis12"][pname] = dict(by_Lam=by_L, extrap=[extrap_fits(Lams, [by_L[str(int(Lm))][m] for Lm in Lams])["fit3_hi"] for m in range(3)])
        by_L1 = {str(int(Lm)): float(res_1["Q"][pname][(float(Lm), 0.0)][0, 0] / res_1["G_S2"][0, 0]) for Lm in Lams}
        lin_out["phi_const"][pname] = dict(by_Lam=by_L1, extrap=extrap_fits(Lams, [by_L1[str(int(Lm))] for Lm in Lams]))
    out["straight_line"] = lin_out
    out["seconds"] = time.time() - t0
    os.makedirs(cfg["out_dir"], exist_ok=True)
    json.dump(out, open(os.path.join(cfg["out_dir"], "task_benchmarks.json"), "w"), indent=2)
    print(f"[DONE] benchmarks ({out['seconds']:.1f}s)", flush=True)
    return "benchmarks", out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    in_dir = os.path.join(HERE, "inputs")
    out_dir = os.path.join(HERE, "out")
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    if args.smoke:
        tasks = [
            ("saddle", dict(
                key="smoke_L_pi2", label="smoke L[+-pi/2]",
                saddle_json=os.path.join(in_dir, "saddle_symmetric_12oct.json"),
                L=8.0, h=0.08, Lams=[8.0, 12.0], JMAX=36, windings=[0, 1],
                n_leg=6, n_fourier=4, n_val_exact=0.25, has_split=False,
                do_eps=True, do_real_omega=True, out_dir=out_dir,
            )),
            ("bench", dict(L=8.0, h=0.08, Lams=[8.0, 12.0], JMAX=36, out_dir=out_dir)),
        ]
    else:
        Lams_fine = [8.0, 12.0, 16.0, 20.0, 24.0]
        JMAX_fine = int(3.5 * 24.0) + 4  # 88
        Lams_conv = [8.0, 12.0, 16.0, 20.0]
        JMAX_conv = int(3.5 * 20.0) + 4  # 74
        w_all = [-2, -1, 0, 1, 2, 3]

        tasks = [
            # --- 1. Primary fine-grid (L=10, h=0.02, Lam=8..24) for all 6 stored + 2 fresh saddles ---
            ("saddle", dict(
                key="L_pi2_h002", label="L[+-pi/2] (SO(2N))",
                saddle_json=os.path.join(in_dir, "saddle_symmetric_12oct.json"),
                L=10.0, h=0.02, Lams=Lams_fine, JMAX=JMAX_fine, windings=w_all,
                n_leg=12, n_fourier=10, n_val_exact=0.25, has_split=False,
                do_eps=True, do_real_omega=True, out_dir=out_dir,
            )),
            ("saddle", dict(
                key="Cpi70_h002", label="C-family 70 deg",
                saddle_json=os.path.join(in_dir, "saddle_Cpi70_12oct.json"),
                L=10.0, h=0.02, Lams=Lams_fine, JMAX=JMAX_fine, windings=w_all,
                n_leg=12, n_fourier=10, n_val_exact=0.50, has_split=True,
                do_eps=True, do_real_omega=False, out_dir=out_dir,
            )),
            ("saddle", dict(
                key="Cpi45_h002", label="C-family 45 deg",
                saddle_json=os.path.join(in_dir, "saddle_Cpi45_12oct.json"),
                L=10.0, h=0.02, Lams=Lams_fine, JMAX=JMAX_fine, windings=w_all,
                n_leg=12, n_fourier=10, n_val_exact=0.50, has_split=True,
                do_eps=True, do_real_omega=False, out_dir=out_dir,
            )),
            ("saddle", dict(
                key="Cpi20_h002", label="C-family 20 deg (fresh saddle)",
                solve_fresh=True,
                blocks_fresh=[(20.0 * DEG, 0.5), (160.0 * DEG, 0.5)],
                start_json=os.path.join(in_dir, "saddle_Cpi45_12oct.json"),
                kappa_path=os.path.join(in_dir, "endpoint_mu_artifact.json"),
                L=10.0, h=0.02, Lams=Lams_fine, JMAX=JMAX_fine, windings=w_all,
                n_leg=12, n_fourier=10, n_val_exact=0.50, has_split=True,
                do_eps=True, do_real_omega=False, out_dir=out_dir,
            )),
            ("saddle", dict(
                key="balanced_h002", label="L[(0)^N,(pi)^N]",
                saddle_json=os.path.join(in_dir, "saddle_balanced_12oct.json"),
                L=10.0, h=0.02, Lams=Lams_fine, JMAX=JMAX_fine, windings=w_all,
                n_leg=12, n_fourier=10, n_val_exact=0.50, has_split=True,
                do_eps=True, do_real_omega=True, out_dir=out_dir,
            )),
            ("saddle", dict(
                key="Tfam10_h002", label="T-family 10 deg (fresh saddle)",
                solve_fresh=True,
                blocks_fresh=[(10.0 * DEG, 0.5), (190.0 * DEG, 0.5)],
                start_json=os.path.join(in_dir, "saddle_Tfam15_12oct.json"),
                kappa_path=os.path.join(in_dir, "endpoint_mu_artifact.json"),
                L=10.0, h=0.02, Lams=Lams_fine, JMAX=JMAX_fine, windings=w_all,
                n_leg=12, n_fourier=10, n_val_exact=(1.0 - (2.0 / 9.0) / 0.5), has_split=True,
                # Check Tfam10 Q_exact: th0 = 10 deg -> -10/360, th1 = 190 deg = -170 deg -> +170/360;
                # Q_exact = 0.5*(-10 + 170)/360 = 80/360 = 2/9! Removing (2/9)/0.5 = 4/9 holes -> n_val = 5/9!
                do_eps=True, do_real_omega=False, out_dir=out_dir,
            )),
            ("saddle", dict(
                key="Tfam15_h002", label="T-family 15 deg",
                saddle_json=os.path.join(in_dir, "saddle_Tfam15_12oct.json"),
                L=10.0, h=0.02, Lams=Lams_fine, JMAX=JMAX_fine, windings=w_all,
                n_leg=12, n_fourier=10, n_val_exact=7.0 / 12.0, has_split=True,
                do_eps=True, do_real_omega=False, out_dir=out_dir,
            )),
            ("saddle", dict(
                key="Tfam25_h002", label="T-family 25 deg",
                saddle_json=os.path.join(in_dir, "saddle_Tfam25_12oct.json"),
                L=10.0, h=0.02, Lams=Lams_fine, JMAX=JMAX_fine, windings=w_all,
                n_leg=12, n_fourier=10, n_val_exact=23.0 / 36.0, has_split=True,
                do_eps=True, do_real_omega=True, out_dir=out_dir,
            )),

            # --- 2. Fine-grid benchmarks (L=10, h=0.02, Lam=8..24) ---
            ("bench", dict(L=10.0, h=0.02, Lams=Lams_fine, JMAX=JMAX_fine, out_dir=out_dir)),

            # --- 3. Convergence checks: L = 8, 12 and basis P_Phi = (8,6), (18,16) ---
            ("saddle", dict(
                key="conv_L_pi2_L8", label="conv L=8 L[+-pi/2]",
                saddle_json=os.path.join(in_dir, "saddle_symmetric_12oct.json"),
                L=8.0, h=0.04, Lams=Lams_conv, JMAX=JMAX_conv, windings=[0, 1],
                n_leg=12, n_fourier=10, n_val_exact=0.25, has_split=False, do_eps=False, out_dir=out_dir,
            )),
            ("saddle", dict(
                key="conv_L_pi2_L12", label="conv L=12 L[+-pi/2]",
                saddle_json=os.path.join(in_dir, "saddle_symmetric_12oct.json"),
                L=12.0, h=0.04, Lams=Lams_conv, JMAX=JMAX_conv, windings=[0, 1],
                n_leg=12, n_fourier=10, n_val_exact=0.25, has_split=False, do_eps=False, out_dir=out_dir,
            )),
            ("saddle", dict(
                key="conv_L_pi2_Psmall", label="conv P=(8,6) L[+-pi/2]",
                saddle_json=os.path.join(in_dir, "saddle_symmetric_12oct.json"),
                L=10.0, h=0.04, Lams=Lams_conv, JMAX=JMAX_conv, windings=[0, 1],
                n_leg=8, n_fourier=6, n_val_exact=0.25, has_split=False, do_eps=False, out_dir=out_dir,
            )),
            ("saddle", dict(
                key="conv_L_pi2_Pbig", label="conv P=(18,16) L[+-pi/2]",
                saddle_json=os.path.join(in_dir, "saddle_symmetric_12oct.json"),
                L=10.0, h=0.04, Lams=Lams_conv, JMAX=JMAX_conv, windings=[0, 1],
                n_leg=18, n_fourier=16, n_val_exact=0.25, has_split=False, do_eps=False, out_dir=out_dir,
            )),
            ("saddle", dict(
                key="conv_Tfam25_L12", label="conv L=12 Tfam25",
                saddle_json=os.path.join(in_dir, "saddle_Tfam25_12oct.json"),
                L=12.0, h=0.04, Lams=Lams_conv, JMAX=JMAX_conv, windings=[0, 1],
                n_leg=12, n_fourier=10, n_val_exact=23.0 / 36.0, has_split=False, do_eps=False, out_dir=out_dir,
            )),
            ("saddle", dict(
                key="conv_balanced_L12", label="conv L=12 balanced",
                saddle_json=os.path.join(in_dir, "saddle_balanced_12oct.json"),
                L=12.0, h=0.04, Lams=Lams_conv, JMAX=JMAX_conv, windings=[0, 1],
                n_leg=12, n_fourier=10, n_val_exact=0.50, has_split=False, do_eps=False, out_dir=out_dir,
            )),

            # --- 4. Saddle revision sensitivity: 24-Sep (kappa=0) profiles ---
            ("saddle", dict(
                key="sep24_L_pi2", label="24-Sep L[+-pi/2]",
                saddle_json=os.path.join(in_dir, "saddle_symmetric_24sep.json"),
                L=10.0, h=0.04, Lams=Lams_conv, JMAX=JMAX_conv, windings=[0, 1],
                n_leg=12, n_fourier=10, n_val_exact=0.25, has_split=False, do_eps=False, out_dir=out_dir,
            )),
            ("saddle", dict(
                key="sep24_Cpi70", label="24-Sep Cpi70",
                saddle_json=os.path.join(in_dir, "saddle_Cpi70_24sep.json"),
                L=10.0, h=0.04, Lams=Lams_conv, JMAX=JMAX_conv, windings=[0, 1],
                n_leg=12, n_fourier=10, n_val_exact=0.50, has_split=False, do_eps=False, out_dir=out_dir,
            )),
            ("saddle", dict(
                key="sep24_Cpi45", label="24-Sep Cpi45",
                saddle_json=os.path.join(in_dir, "saddle_Cpi45_24sep.json"),
                L=10.0, h=0.04, Lams=Lams_conv, JMAX=JMAX_conv, windings=[0, 1],
                n_leg=12, n_fourier=10, n_val_exact=0.50, has_split=False, do_eps=False, out_dir=out_dir,
            )),
            ("saddle", dict(
                key="sep24_Tfam15", label="24-Sep Tfam15",
                saddle_json=os.path.join(in_dir, "saddle_Tfam15_24sep.json"),
                L=10.0, h=0.04, Lams=Lams_conv, JMAX=JMAX_conv, windings=[0, 1],
                n_leg=12, n_fourier=10, n_val_exact=7.0 / 12.0, has_split=False, do_eps=False, out_dir=out_dir,
            )),
            ("saddle", dict(
                key="sep24_Tfam25", label="24-Sep Tfam25",
                saddle_json=os.path.join(in_dir, "saddle_Tfam25_24sep.json"),
                L=10.0, h=0.04, Lams=Lams_conv, JMAX=JMAX_conv, windings=[0, 1],
                n_leg=12, n_fourier=10, n_val_exact=23.0 / 36.0, has_split=False, do_eps=False, out_dir=out_dir,
            )),
        ]

    print(f"Launching {len(tasks)} tasks across {args.workers} workers (spawn)...", flush=True)
    summary = {"tasks": {}, "total_seconds": None}
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = []
        for kind, cfg in tasks:
            fn = run_saddle_task if kind == "saddle" else run_benchmark_task
            futs.append(ex.submit(fn, cfg))
        for fut in as_completed(futs):
            k, res = fut.result()
            summary["tasks"][k] = res
            json.dump(summary, open(os.path.join(HERE, "stageA_production_summary.json"), "w"), indent=2)

    summary["total_seconds"] = time.time() - t_start
    json.dump(summary, open(os.path.join(HERE, "stageA_production_summary.json"), "w"), indent=2)
    print(f"ALL {len(tasks)} TASKS COMPLETE in {summary['total_seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    main()

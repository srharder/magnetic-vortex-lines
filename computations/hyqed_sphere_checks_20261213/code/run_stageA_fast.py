#!/usr/bin/env python3
"""Fast Stage A scan using DiracCache + compute_K_multi (reusing regular channels across
all cutoffs Lam, frequencies eps, and O(N)xO(N) vs split U(N) pairings).

1. Verifies compute_K_multi == compute_K_matrix to < 1e-13.
2. Evaluates all 6 stored QED3 endpoint saddles (L[+-pi/2], C-family 70 & 45 deg,
   L[(0)^N,(pi)^N], T-family 15 & 25 deg) at L=10, h=0.04, Lam in {8, 12, 16, 20},
   windings w in {-1, 0, 1, 2, 3}, for BOTH:
     - O(N)xO(N) (and SO(2N) for L[+-pi/2]) pairings (q_bar = +1, stable on the line),
     - Split U(N) pairings (mutation test: q_bar = cos(th0 - th1); stable on line for Cpi70
       (q_bar = +0.766), unstable on line for Cpi45 (0), balanced (-1), Tfam15 (-1), Tfam25 (-1)).
3. Also computes excitation energies Delta_+ (charge +2 Phi) and Delta_- (charge -2 Phi*)
   via the exact concave kernel K_Phi(i*eps) at w = 0 and w = 1, plus lowest eigenfunction
   localization diagnostics (northern hemisphere fraction, polar cap weight).
"""
import signal
signal.alarm(2700)

import os, sys, json, time, math
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import phi_kernel as pk


def verify_multi_matches_single():
    sph = pk.Sphere(L=6.0, h=0.08)
    Au = 0.25 * (1.0 + sph.x_u) + 0.05 * (1.0 - sph.x_u ** 2)
    Av = 0.25 * (1.0 + sph.x_v) + 0.05 * (1.0 - sph.x_v ** 2)
    mu_u = -0.1 * (1.0 - sph.x_u)
    mu_v = -0.1 * (1.0 - sph.x_v)
    Phi = pk.make_basis(sph, w=1, kind="hybrid", n_leg=4, n_fourier=3)
    dcache = pk.DiracCache(sph, Au, Av, mu_u, mu_v, alpha_L=0.5, alpha_R=0.0)
    pairings = {
        "ON": [(0.5, 0.7, 0.7, 0.5, 0.5, 0.5, 0.5), (0.5, 2.4, 2.4, None, None, None, None)],
        "split": [(1.0, 0.7, 2.4, 0.5, None, 0.5, None)],
    }
    res_m = pk.compute_K_multi(dcache, w=1, Phi_basis=Phi, Lams_and_eps=[(8.0, 0.0), (8.0, 0.15)],
                               JMAX=12, pairings=pairings, mu_F=0.2, E_keep_factor=5.5)
    # Compare against compute_K_matrix
    r0 = pk.compute_K_matrix(sph, Au, Av, mu_u, mu_v, w=1, Phi_basis=Phi, Lam=8.0, JMAX=12,
                             theta_a=0.7, theta_b=0.7, mu_F=0.2, f_val_a=0.5, f_val_b=0.5, val_j_a=0.5, val_j_b=0.5, eps=0.15)
    r1 = pk.compute_K_matrix(sph, Au, Av, mu_u, mu_v, w=1, Phi_basis=Phi, Lam=8.0, JMAX=12,
                             theta_a=2.4, theta_b=2.4, mu_F=0.2, eps=0.15)
    Q_ref_ON = 0.5 * r0["Q"] + 0.5 * r1["Q"]
    rs = pk.compute_K_matrix(sph, Au, Av, mu_u, mu_v, w=1, Phi_basis=Phi, Lam=8.0, JMAX=12,
                             theta_a=0.7, theta_b=2.4, mu_F=0.2, f_val_a=0.5, f_val_b=None, val_j_a=0.5, val_j_b=None, eps=0.15)
    err_ON = float(np.max(np.abs(res_m["Q"]["ON"][(8.0, 0.15)] - Q_ref_ON)))
    err_sp = float(np.max(np.abs(res_m["Q"]["split"][(8.0, 0.15)] - rs["Q"])))
    print(f"[check] compute_K_multi vs compute_K_matrix: err_ON={err_ON:.2e}, err_split={err_sp:.2e}", flush=True)
    assert err_ON < 1e-12 and err_sp < 1e-12


def extrapolate_1overLam(Lams, vals):
    """3-term fit c0 + c1/Lam + c2/Lam^2 (using all Lams via least squares) and 2-term linear fit on last two."""
    L = np.asarray(Lams, dtype=float)
    Y = np.asarray(vals, dtype=float)
    V3 = np.vstack([np.ones_like(L), 1.0 / L, 1.0 / (L ** 2)]).T
    c3, *_ = np.linalg.lstsq(V3, Y, rcond=None)
    # Also 3-term on last 3 points (Lam >= 12) and linear on last 2 (16, 20)
    V3_hi = np.vstack([np.ones(3), 1.0 / L[-3:], 1.0 / (L[-3:] ** 2)]).T
    c3_hi = np.linalg.solve(V3_hi, Y[-3:])
    V2_hi = np.vstack([np.ones(2), 1.0 / L[-2:]]).T
    c2_hi = np.linalg.solve(V2_hi, Y[-2:])
    return c3[0], c3_hi[0], c2_hi[0]


def eigen_diagnostics(sph, Phi, G_S2, Q):
    """Return lowest 4 eigenvalues (S^2 norm) and spatial localization of the lowest eigenfunction."""
    ev, vecs = eigh(Q, G_S2)
    phi0 = Phi @ vecs[:, 0]
    wS2 = 2.0 * math.pi * sph.h * (sph.Om_v ** 2)
    prob = wS2 * (phi0 ** 2)
    prob /= prob.sum()
    th = sph.th_v
    frac_north = float(prob[th < 0.5 * math.pi].sum())
    frac_cap02 = float(prob[th < 0.2].sum())
    frac_cap005 = float(prob[th < 0.05].sum())
    mean_th = float(np.sum(prob * th))
    return ev[:4], dict(frac_north=frac_north, frac_cap02=frac_cap02, frac_cap005=frac_cap005, mean_theta=mean_th)


def find_gaps_and_thresholds(dcache, blocks, val_block_idx, j_fill, mu_F, w, pairing_list):
    """Find the lowest 2-particle (Omega_+^min) and 2-hole (Omega_-^min) continuum thresholds
    for the given winding w and pairing_list, so we know the exact analyticity interval
    (-Omega_+^min, +Omega_-^min) of K_Phi(i*eps)."""
    Om_plus = np.inf
    Om_minus = np.inf
    for (_, tha, thb, fva, fvb, vja, vjb) in pairing_list:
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
            # Only consider low-lying levels |E| < 3
            ma = np.abs(Ea) < 3.0
            mb = np.abs(Eb) < 3.0
            ea = Ea[ma]; oa_ = oa[ma]
            eb = Eb[mb]; ob_ = ob[mb]
            same_flav_same_j = (tha_u == thb_u) and (fa_u == fb_u) and (abs(j - jp) < 1e-9)
            for i in range(len(ea)):
                for k in range(len(eb)):
                    if same_flav_same_j and i == k:
                        continue  # M_ii = 0 identically
                    s = ea[i] + eb[k]
                    if oa_[i] < 1.0 - 1e-9 and ob_[k] < 1.0 - 1e-9 and s > 1e-6:
                        if s < Om_plus:
                            Om_plus = float(s)
                    if oa_[i] > 1e-9 and ob_[k] > 1e-9 and s < -1e-6:
                        if -s < Om_minus:
                            Om_minus = float(-s)
    return Om_plus, Om_minus


def run_all():
    t0 = time.time()
    verify_multi_matches_single()

    sph = pk.Sphere(L=10.0, h=0.04)
    cl_dir = os.path.join(REPO, "computations", "qed3_dressed_endpoints_20261012", "data", "cluster")
    dt_dir = os.path.join(REPO, "computations", "qed3_dressed_endpoints_20261012", "data")

    cases = [
        ("L_pi2", "L[+-pi/2] (SO(2N))", os.path.join(cl_dir, "saddle_symmetric_undressed_free_Pmu4_L10_h0.01_Lam8.json"), 0.25, False),
        ("Cpi70", "C-family 70 deg", os.path.join(cl_dir, "saddle_Cpi70_undressed_free_Pmu4_L10_h0.01_Lam8.json"), 0.50, True),
        ("Cpi45", "C-family 45 deg", os.path.join(cl_dir, "saddle_Cpi45_undressed_free_Pmu4_L10_h0.01_Lam8.json"), 0.50, True),
        ("balanced", "L[(0)^N,(pi)^N]", os.path.join(dt_dir, "saddle_balanced_undressed_mu0_Pmu4_L10_h0.04_Lam12.json"), 0.50, True),
        ("Tfam15", "T-family 15 deg", os.path.join(cl_dir, "saddle_Tfam15_undressed_free_Pmu4_L10_h0.01_Lam8.json"), 7.0 / 12.0, True),
        ("Tfam25", "T-family 25 deg", os.path.join(cl_dir, "saddle_Tfam25_undressed_free_Pmu4_L10_h0.01_Lam8.json"), 23.0 / 36.0, True),
    ]

    Lams = [8.0, 12.0, 16.0, 20.0]
    JMAX = int(3.5 * max(Lams)) + 4  # 74
    windings = [-1, 0, 1, 2, 3]

    out = {"grid": {"L": 10.0, "h": 0.04, "Lams": Lams, "JMAX": JMAX, "windings": windings}, "cases": {}}

    for key, label, fpath, n_val_exact, has_split in cases:
        tc = time.time()
        rec = json.load(open(fpath))
        Au, Av, mu_u, mu_v = pk.saddle_profiles(sph, rec)
        blocks = rec["blocks"]
        fill_info = rec["fills"][0]
        E_fill_stored = float(fill_info[0])
        j_fill = float(fill_info[3])

        dcache = pk.DiracCache(sph, Au, Av, mu_u, mu_v, alpha_L=0.5, alpha_R=0.0, far_puncture=False)
        # Locate valence block and exact mu_F on this grid
        val_block_idx = None
        mu_F = None
        for bi, (th, wb) in enumerate(blocks):
            E, _, _ = dcache.get(j_fill, th)
            idx = int(np.argmin(np.abs(E - E_fill_stored)))
            if abs(E[idx] - E_fill_stored) < 0.05:
                val_block_idx = bi
                mu_F = float(E[idx])
        assert val_block_idx is not None

        # Build pairings dict
        plist_ON = []
        for bi, (th, wb) in enumerate(blocks):
            fv = n_val_exact if bi == val_block_idx else None
            vj = j_fill if bi == val_block_idx else None
            plist_ON.append((wb, th, th, fv, fv, vj, vj))
        pairings = {"ONxON": plist_ON}
        q_bar_split = None
        if has_split:
            th0, _ = blocks[0]
            th1, _ = blocks[1]
            q_bar_split = math.cos(th0 - th1)
            fv0 = n_val_exact if 0 == val_block_idx else None
            fv1 = n_val_exact if 1 == val_block_idx else None
            vj0 = j_fill if 0 == val_block_idx else None
            vj1 = j_fill if 1 == val_block_idx else None
            pairings["split_UN"] = [(1.0, th0, th1, fv0, fv1, vj0, vj1)]

        print(f"\n==================== {label} (mu_F={mu_F:+.6f}, n_val={n_val_exact:.4f}) ====================", flush=True)
        case_out = {"label": label, "source": os.path.basename(fpath), "mu_F": mu_F,
                    "mu_F_stored": E_fill_stored, "n_val_exact": n_val_exact,
                    "val_block_idx": val_block_idx, "q_bar_split": q_bar_split, "windings": {}}

        for w in windings:
            Phi = pk.make_basis(sph, w=w, kind="hybrid", n_leg=10, n_fourier=8, alpha_L=0.5, alpha_R=0.0)
            Lams_eps = [(L, 0.0) for L in Lams]
            # For w in (0, 1), also scan eps at Lam=16 to map K_Phi(i*eps) and extract Delta_+, Delta_-!
            eps_grid = []
            Om_p, Om_m = find_gaps_and_thresholds(dcache, blocks, val_block_idx, j_fill, mu_F, w, plist_ON)
            if w in (0, 1):
                # Sample inside (-0.95*Om_p, +0.95*Om_m)
                eps_grid = np.unique(np.concatenate([
                    np.linspace(-0.92 * Om_p, 0.0, 9),
                    np.linspace(0.0, 0.92 * Om_m, 9),
                ])).tolist()
                for e in eps_grid:
                    if abs(e) > 1e-12:
                        Lams_eps.append((16.0, float(e)))

            res = pk.compute_K_multi(dcache, w=w, Phi_basis=Phi, Lams_and_eps=Lams_eps,
                                     JMAX=JMAX, pairings=pairings, mu_F=mu_F, E_keep_factor=5.0)
            G_S2 = res["G_S2"]
            w_rec = {"Om_plus_min": Om_p, "Om_minus_min": Om_m, "pairings": {}}

            for pname in pairings:
                ev_by_Lam = {}
                loc_last = None
                for L in Lams:
                    ev4, loc = eigen_diagnostics(sph, Phi, G_S2, res["Q"][pname][(L, 0.0)])
                    ev_by_Lam[L] = ev4
                    if L == Lams[-1]:
                        loc_last = loc
                c3_all, c3_hi, c2_hi = extrapolate_1overLam(Lams, [ev_by_Lam[L][0] for L in Lams])
                # Also extrapolate modes 0..2 on last 3 cutoffs
                c3_modes = [extrapolate_1overLam(Lams, [ev_by_Lam[L][m] for L in Lams])[1] for m in range(3)]
                p_rec = {
                    "by_Lam": {str(int(L)): ev_by_Lam[L].tolist() for L in Lams},
                    "extrap_3term_all": float(c3_all),
                    "extrap_3term_hi": float(c3_hi),
                    "extrap_2term_hi": float(c2_hi),
                    "extrap_modes_012": [float(v) for v in c3_modes],
                    "loc_Lam20": loc_last,
                    "max_val_ov": float(res["max_val_ov"][pname]),
                }

                # Extract Delta_+ and Delta_- from eps_grid at Lam=16 for ONxON
                if w in (0, 1) and pname == "ONxON":
                    lam_eps = []
                    for e in eps_grid:
                        ev_e = eigh(res["Q"][pname][(16.0, 0.0 if abs(e) < 1e-12 else float(e))], G_S2, eigvals_only=True)
                        lam_eps.append(float(ev_e[0]))
                    lam_eps = np.array(lam_eps)
                    eg = np.array(eps_grid)
                    # Find negative root eps_1 < 0 (Delta_+ = -eps_1) and positive root eps_2 > 0 (Delta_- = +eps_2)
                    def find_root_bracket(xs, ys):
                        for i in range(len(xs) - 1):
                            if ys[i] * ys[i + 1] <= 0.0:
                                # Linear interp (concave, refined below if needed)
                                t = -ys[i] / (ys[i + 1] - ys[i]) if ys[i + 1] != ys[i] else 0.5
                                return float(xs[i] + t * (xs[i + 1] - xs[i]))
                        return None
                    neg_m = eg <= 1e-12
                    pos_m = eg >= -1e-12
                    r_neg = find_root_bracket(eg[neg_m], lam_eps[neg_m])
                    r_pos = find_root_bracket(eg[pos_m], lam_eps[pos_m])
                    p_rec["eps_scan_Lam16"] = {
                        "eps": eg.tolist(),
                        "lam0": lam_eps.tolist(),
                        "Delta_plus_approx": (-r_neg if r_neg is not None else None),
                        "Delta_minus_approx": (r_pos if r_pos is not None else None),
                        "lam_max_grid": float(np.max(lam_eps)),
                        "eps_at_max": float(eg[int(np.argmax(lam_eps))]),
                    }
                    dp_s = f"{-r_neg:.4f}" if r_neg is not None else f">{0.92*Om_p:.3f}"
                    dm_s = f"{r_pos:.4f}" if r_pos is not None else f">{0.92*Om_m:.3f}"
                    extra = f" | Om+={Om_p:.3f} Om-={Om_m:.3f} -> D+~{dp_s}, D-~{dm_s}"
                else:
                    extra = ""

                w_rec["pairings"][pname] = p_rec
                tag_p = "ONxON" if pname == "ONxON" else f"SPLIT(q={q_bar_split:+.2f})"
                print(f"  w={w:+d} [{tag_p:14s}]: L8={ev_by_Lam[8.0][0]:+.5f} L12={ev_by_Lam[12.0][0]:+.5f} "
                      f"L16={ev_by_Lam[16.0][0]:+.5f} L20={ev_by_Lam[20.0][0]:+.5f} | ext={c3_hi:+.5f} "
                      f"(N={loc_last['frac_north']:.2f}, cap0.2={loc_last['frac_cap02']:.2f}, val_ov={res['max_val_ov'][pname]:.1e}){extra}",
                      flush=True)
            case_out["windings"][str(w)] = w_rec
        print(f"  [{key} done in {time.time() - tc:.1f} s]", flush=True)
        out["cases"][key] = case_out

    out_path = os.path.join(HERE, "..", "data", "stageA_fast_scan.json")
    json.dump(out, open(out_path, "w"), indent=2)
    print(f"\nAll 6 saddles + split mutation tests saved to {out_path} in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    run_all()

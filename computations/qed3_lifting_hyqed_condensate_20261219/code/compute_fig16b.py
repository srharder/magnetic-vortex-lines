"""Compute the condensate profiles of Higgs-Yukawa-QED3 in figure 16(b): paired lines at lambda_4/y^2 = 0, 1, 10
and the normal line L[pi/2], with s = 0 at the tube y^2 epsilon = e^-8.

Part 1: the curves, with the Riccati solver hyqed_split_flows_20261213/code/nambu_riccati_split.py.
Part 2: an independent lattice solver, hyqed_split_flows_20261213/code/bdg_split.py, at lambda_4 = 0.
Part 3: independence of lambda, with the gauge field dynamical; uses hyqed_tube_flow_20261215 for the tube of appendix C.2.

Usage: python compute_fig16b.py      (about 7 min; writes ../data/fig16b_profiles.npz and fig16b_checks.json)
"""
import importlib.util
import json
import os
import sys
from pathlib import Path
from time import monotonic

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np

REPO = Path(__file__).resolve().parents[3]
COMP = Path(__file__).resolve().parents[1]
SPLIT_CODE = REPO / "computations" / "hyqed_split_flows_20261213" / "code"
TUBE_CODE = REPO / "computations" / "hyqed_tube_flow_20261215" / "code"
TUBE_DATA = REPO / "computations" / "hyqed_tube_flow_20261215" / "data"

S0_CONT = 0.3135855777026853  # exact continuum root of eq:app-gap


# Load a Python module from an explicit file path without polluting sys.modules names.
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Import the solvers of the two other computation folders.
def import_solvers():
    sys.path.insert(0, str(SPLIT_CODE))
    nr = load_module("nambu_riccati_split", SPLIT_CODE / "nambu_riccati_split.py")
    bs = load_module("bdg_split", SPLIT_CODE / "bdg_split.py")
    sys.path.insert(0, str(TUBE_CODE))
    tf = load_module("tube_flow", TUBE_CODE / "tube_flow.py")
    return nr, bs, tf


# Part 1: Continuum-calibrated NambuFine recomputation for lam4/y^2 in {0, 1, 10} and normal L[pi/2].
def run_nambufine_curves(nr):
    t0 = monotonic()
    results = {}
    arrays = {}

    for quart, xmax in [(0.0, 16.0), (1.0, 16.0), (10.0, 20.0)]:
        tag = f"lam4_{int(quart)}"
        # Coarse grid h=0.25, K=12
        tc = monotonic()
        gc = nr.NambuFine(
            [(("paired", 0.0), 1.0)], w=1, alpha=0.5, lam=1.0, quart=quart, M=0.0,
            xmin=-8.0, xmax=xmax, h=0.25, K=12, pad=8.0,
        )
        Y0 = np.zeros((3, gc.n))
        Y0[0] = 0.5
        Y0[1] = S0_CONT / (1.0 + np.exp(-(gc.x - (1.0 if quart == 10.0 else 0.2))))
        Y0[1, 0] = 0.0
        Yc, hc, _ = gc.newton(Y0, ids=(1,), tol=1e-10, maxit=40, refresh_K_coarse=5)
        dtc = monotonic() - tc

        # Fine grid h=0.125, K=14 warm-started from coarse solution
        tf = monotonic()
        gf = nr.NambuFine(
            [(("paired", 0.0), 1.0)], w=1, alpha=0.5, lam=1.0, quart=quart, M=0.0,
            xmin=-8.0, xmax=xmax, h=0.125, K=14, pad=8.0,
        )
        Y0f = np.zeros((3, gf.n))
        Y0f[0] = 0.5
        Y0f[1] = np.interp(gf.x, gc.x, Yc[1])
        Y0f[1, 0] = 0.0
        Yf, hf, _ = gf.newton(Y0f, ids=(1,), tol=1e-10, maxit=40, refresh_K_coarse=5)
        dtf = monotonic() - tf

        # Richardson h^2 -> 0 estimate on common coarse nodes
        s_fine_on_c = np.interp(gc.x, gf.x, Yf[1])
        diff_h = float(np.max(np.abs(s_fine_on_c - Yc[1])))
        # Estimate discretization uncertainty as |s_fine - s_coarse|/3 (for O(h^2)) plus safety factor -> report full |s_fine - s_coarse|

        # Compute half-point rho_half where s = s0 / 2
        idx_h = int(np.argmax(Yf[1] > 0.5 * S0_CONT))
        rho_half = float(np.interp(0.5 * S0_CONT, Yf[1, idx_h - 1 : idx_h + 1], gf.x[idx_h - 1 : idx_h + 1]))

        # Extra sensitivity checks for quart=0: K=18 at h=0.125 and xmax=20 at h=0.25
        sens = {}
        if quart == 0.0:
            tk = monotonic()
            gk = nr.NambuFine(
                [(("paired", 0.0), 1.0)], w=1, alpha=0.5, lam=1.0, quart=0.0, M=0.0,
                xmin=-8.0, xmax=xmax, h=0.125, K=18, pad=8.0,
            )
            Yk, hk, _ = gk.newton(Yf, ids=(1,), tol=1e-10, maxit=30, refresh_K_coarse=5)
            sens["K18_vs_K14_h0125_max_ds"] = float(np.max(np.abs(Yk[1] - Yf[1])))
            sens["K18_runtime_s"] = monotonic() - tk
            sens["K18_peak"] = float(Yk[1].max())

            gb = nr.NambuFine(
                [(("paired", 0.0), 1.0)], w=1, alpha=0.5, lam=1.0, quart=0.0, M=0.0,
                xmin=-8.0, xmax=20.0, h=0.25, K=12, pad=8.0,
            )
            Y0b = np.zeros((3, gb.n)); Y0b[0] = 0.5
            Y0b[1] = np.interp(gb.x, gc.x, Yc[1], right=Yc[1, -1]); Y0b[1, 0] = 0.0
            Yb, _, _ = gb.newton(Y0b, ids=(1,), tol=1e-10, maxit=30, refresh_K_coarse=5)
            sens["xmax20_vs_16_h025_on_m8_12_max_ds"] = float(
                np.max(np.abs(np.interp(gc.x[gc.x <= 12.0], gb.x, Yb[1]) - Yc[1, gc.x <= 12.0]))
            )

        rec = dict(
            lam4_over_y2=quart,
            xmax=xmax,
            coarse=dict(h=0.25, K=12, res=float(hc[-1]), s_max=float(Yc[1].max()),
                        x_peak=float(gc.x[Yc[1].argmax()]), s_at_12=float(np.interp(12.0, gc.x, Yc[1])), runtime_s=dtc),
            fine=dict(h=0.125, K=14, res=float(hf[-1]), s_max=float(Yf[1].max()),
                      x_peak=float(gf.x[Yf[1].argmax()]), s_at_12=float(np.interp(12.0, gf.x, Yf[1])),
                      s_end=float(Yf[1, -1]), rho_half=rho_half, y2r_half=float(np.exp(rho_half)), runtime_s=dtf),
            max_abs_diff_h0125_vs_h025=diff_h,
            extra_sensitivity=sens,
        )
        results[tag] = rec
        arrays[f"x_{tag}"] = gf.x
        arrays[f"s_{tag}"] = Yf[1]
        arrays[f"x_{tag}_coarse"] = gc.x
        arrays[f"s_{tag}_coarse"] = Yc[1]
        print(f"[Part 1] NambuFine {tag}: coarse peak={Yc[1].max():.6f} ({dtc:.1f}s), fine peak={Yf[1].max():.6f} "
              f"at x={gf.x[Yf[1].argmax()]:.3f} ({dtf:.1f}s), |fine-coarse|={diff_h:.2e}")

    # Normal line L[pi/2]: verify Newton collapses a nonzero seed back to s = 0, and check F = 0, Q = 0
    gn = nr.NambuFine(
        [(("normal", 0.5 * np.pi, 0.5 * np.pi), 1.0)], w=1, alpha=0.5, lam=1.0, quart=0.0, M=0.0,
        xmin=-8.0, xmax=16.0, h=0.25, K=10, pad=8.0,
    )
    Yn0 = np.zeros((3, gn.n))
    Yn0[0] = 0.5
    Yn0[1] = 0.15 * S0_CONT * np.exp(-0.1 * (gn.x - 2.0) ** 2)
    Yn0[1, 0] = 0.0
    Yn, hn, _ = gn.newton(Yn0, ids=(1,), tol=1e-10, maxit=40, refresh_K_coarse=4)
    Rn_full = gn.residual(Yn)

    # Also evaluate L[pi] at (a=1/2, s=0, U=0): G = 0 (no pairing source), but F != 0 (screens holonomy)
    gpi = nr.NambuFine(
        [(("normal", np.pi, np.pi), 1.0)], w=1, alpha=0.5, lam=1.0, quart=0.0, M=0.0,
        xmin=-8.0, xmax=16.0, h=0.25, K=10, pad=8.0,
    )
    Ypi0 = np.zeros((3, gpi.n)); Ypi0[0] = 0.5
    F_pi, G_pi, Q_pi = gpi.source(Ypi0)
    results["normal_Lpi2"] = dict(
        res=float(hn[-1]),
        max_abs_s_after_collapse=float(np.max(np.abs(Yn[1]))),
        full_3field_residual_max=np.max(np.abs(Rn_full), axis=1).tolist(),
        Lpi_at_half_flux_max_FGQ=[float(np.max(np.abs(F_pi))), float(np.max(np.abs(G_pi))), float(np.max(np.abs(Q_pi)))],
    )
    arrays["x_normal"] = gn.x
    arrays["s_normal"] = np.zeros_like(gn.x)
    print(f"[Part 1] Normal L[pi/2] collapse from 0.15*s0: max|s|={np.max(np.abs(Yn[1])):.2e}, "
          f"max|F,G,Q|={np.max(np.abs(Rn_full), axis=1)}; L[pi] at a=1/2 has max|F|={np.max(np.abs(F_pi)):.4f}, max|G|={np.max(np.abs(G_pi)):.2e}")
    results["total_runtime_s"] = monotonic() - t0
    return results, arrays


# Part 2: Independent second solver cross-check using bdg_split.py with phi-hat basis at lam4=0.
def run_bdg_phihat_crosscheck(bs, nf_x, nf_s):
    t0 = monotonic()
    spec = bs.LineSpec([(1.0, ("fixed", 1.0))], name="Andreev core", pair_bcs=[(1.0, ("fixed", 1.0), ("fixed", 1.0))])
    rc, rb, H, pf, pout = -8.0, 12.0, 0.25, 5.0, 6.0

    out = {}
    J_prev = None
    c_prev = None
    profs = {}
    for h in (0.1, 0.05):
        th = monotonic()
        C, s_lat = bs.conformal_lattice_data(h)
        lat = bs.Lattice(rc - pf, rb + pout, h)
        fg = bs.FieldGrid(lat, rc, rb, H, free_ir=False, basis="phi")
        bg = fg.pinned_ir_background(lat, s_lat)
        prob = bs.Problem(lat, spec, C, M=0.0, y2=1.0, lam4=0.0, field=fg, background=bg)
        if c_prev is None:
            # Initialize near NambuFine profile in phi-hat coefficients: c_j = s(rho_j) - bg(rho_j)
            s_init = np.interp(fg.nodes[1:-1], nf_x, nf_s)
            bg_nodes = np.interp(fg.nodes[1:-1], lat.rho, bg)
            c0 = s_init - bg_nodes
        else:
            c0 = c_prev.copy()
        sol = prob.newton(c0, J=J_prev, tol=1e-10, maxit=40, verbose=False)
        J_prev = sol["J"]
        c_prev = sol["c"]
        Sn = np.interp(fg.nodes, lat.rho, sol["m"])
        profs[h] = (fg.nodes, Sn)
        nf_on_nodes = np.interp(fg.nodes, nf_x, nf_s)
        diff_nf = float(np.max(np.abs(Sn - nf_on_nodes)))
        out[f"h={h:g}"] = dict(
            C=float(C),
            s_lat=float(s_lat),
            galerkin_residual_max=float(np.max(np.abs(sol["r"]))),
            newton_iters=len(sol["hist"]),
            gradient_calls=int(sol["calls"]),
            s_max=float(Sn.max()),
            x_peak=float(fg.nodes[Sn.argmax()]),
            s_at_1p25=float(np.interp(1.25, fg.nodes, Sn)),
            max_abs_diff_vs_NambuFine=diff_nf,
            runtime_s=monotonic() - th,
        )
        print(f"[Part 2] bdg_split phi-hat h={h:g} ({monotonic()-th:.1f}s): res={np.max(np.abs(sol['r'])):.2e}, "
              f"peak={Sn.max():.6f}, s(1.25)={np.interp(1.25, fg.nodes, Sn):.6f}, max|BdG_phi - NF|={diff_nf:.5f}")

    # Linear h -> 0 extrapolation from h=0.1 and h=0.05
    nodes = profs[0.1][0]
    s_extrap = 2.0 * profs[0.05][1] - profs[0.1][1]
    nf_on_nodes = np.interp(nodes, nf_x, nf_s)
    diff_extrap_nf = np.abs(s_extrap - nf_on_nodes)
    imax = int(np.argmax(diff_extrap_nf))
    out["linear_h0_extrap"] = dict(
        s_max=float(s_extrap.max()),
        x_peak=float(nodes[s_extrap.argmax()]),
        s_at_1p25=float(np.interp(1.25, nodes, s_extrap)),
        s_at_12=float(s_extrap[-1]),
        max_abs_diff_vs_NambuFine=float(diff_extrap_nf[imax]),
        x_at_max_diff=float(nodes[imax]),
        rms_diff_vs_NambuFine=float(np.sqrt(np.mean(diff_extrap_nf**2))),
    )
    out["total_runtime_s"] = monotonic() - t0
    print(f"[Part 2] bdg_split phi-hat linear h->0: peak={s_extrap.max():.6f}, s(1.25)={np.interp(1.25, nodes, s_extrap):.6f}, "
          f"max|BdG_phi(h->0) - NF(h=0.125)|={diff_extrap_nf[imax]:.5f} at x={nodes[imax]:.2f}")
    return out, nodes, s_extrap


# Part 3: Falsifiable test of lambda-independence in full 3-field coupled (a, s, U) NambuFine
# at two values of lambda/y^2 (0.1 and 10.0), starting from deliberately perturbed (a, s, U).
def test_lambda_independence(nr, tf, s_ref_x, s_ref_0):
    t0 = monotonic()
    sols = {}
    out = dict(paired_dirichlet_3field={}, appendix_C2_well_3field={})

    for lam in (0.1, 10.0):
        tl = monotonic()
        g = nr.NambuFine(
            [(("paired", 0.0), 1.0)], w=1, alpha=0.5, lam=lam, quart=0.0, M=0.0,
            xmin=-8.0, xmax=16.0, h=0.25, K=10, pad=8.0,
        )
        # Deliberately perturb ALL THREE fields: holonomy a, condensate s, electric potential U
        bump = np.exp(-((g.x - 2.0) ** 2) / 8.0)
        bump[0] = 0.0
        Y0 = np.zeros((3, g.n))
        Y0[0] = 0.5 + 0.08 * bump
        Y0[1] = 0.9 * np.interp(g.x, s_ref_x, s_ref_0)
        Y0[1, 0] = 0.0
        Y0[2] = 0.05 * bump
        Y, hist, _ = g.newton(Y0, ids=(0, 1, 2), tol=1e-10, maxit=40, refresh_K_coarse=4)
        sols[lam] = Y
        out["paired_dirichlet_3field"][f"lam={lam:g}"] = dict(
            lam_over_y2=lam,
            init_max_da=float(np.max(np.abs(Y0[0] - 0.5))),
            init_max_U=float(np.max(np.abs(Y0[2]))),
            final_res=float(hist[-1]),
            newton_iters=len(hist) - 1,
            max_abs_a_minus_half=float(np.max(np.abs(Y[0] - 0.5))),
            max_abs_U=float(np.max(np.abs(Y[2]))),
            s_max=float(Y[1].max()),
            runtime_s=monotonic() - tl,
        )
        print(f"[Part 3] 3-field coupled paired flow at lam/y^2={lam:g} ({monotonic()-tl:.1f}s): "
              f"res={hist[-1]:.2e}, max|a-1/2|={np.max(np.abs(Y[0]-0.5)):.2e}, max|U|={np.max(np.abs(Y[2])):.2e}")

    diff_s_lam = float(np.max(np.abs(sols[0.1][1] - sols[10.0][1])))
    out["paired_dirichlet_3field"]["max_abs_s_diff_lam0p1_vs_lam10"] = diff_s_lam
    print(f"[Part 3] max|s(lam=0.1) - s(lam=10)| = {diff_s_lam:.2e}")

    # Also verify exact F=Q=0 3-field residuals on the stored Appendix C.2 tube solution
    # (dtheta=180 deg, log_eps=-8, V0=6, quart=1) at lam/y^2 = 0.1 and 10.0
    prod = json.loads((TUBE_DATA / "production.json").read_text())
    rec = next(r for r in prod if r["dtheta"] == 180.0 and r["lam"] is None and r["quart"] == 1.0 and r["log_eps"] == -8.0 and r["V0"] == 6.0)
    x_t = np.array(rec["x"], float)
    s_t = np.array(rec["s"], float)
    for lam in (0.1, 10.0):
        tg = tf.TubeGrid(
            np.pi, -8.0, float(x_t[0]), 6.0,
            centre=(0.5 * np.pi, 1.5 * np.pi), quart=1.0, lam=lam,
            xmax=float(x_t[-1]), h=float(x_t[1] - x_t[0]), K=16, pad=8.0,
        )
        Yt = np.zeros((3, tg.n))
        Yt[0] = 0.5
        Yt[1] = s_t
        Rt = tg.residual(Yt)
        out["appendix_C2_well_3field"][f"lam={lam:g}"] = dict(
            lam_over_y2=lam,
            dtheta_deg=180.0,
            V0=6.0,
            quart=1.0,
            log_eps=-8.0,
            max_res_a_s_U=np.max(np.abs(Rt), axis=1).tolist(),
        )
    out["total_runtime_s"] = monotonic() - t0
    return out


# Run the three parts and save the profiles and checks.
def main():
    t_start = monotonic()
    nr, bs, tf = import_solvers()
    nf_res, nf_arrs = run_nambufine_curves(nr)
    bdg_phi_res, bdg_phi_x, bdg_phi_s = run_bdg_phihat_crosscheck(bs, nf_arrs["x_lam4_0"], nf_arrs["s_lam4_0"])
    lam_res = test_lambda_independence(nr, tf, nf_arrs["x_lam4_0_coarse"], nf_arrs["s_lam4_0_coarse"])

    out_data = COMP / "data"
    out_data.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_data / "fig16b_profiles.npz",
        s0=np.array(S0_CONT),
        bdg_phi_extrap_x=bdg_phi_x,
        bdg_phi_extrap_s=bdg_phi_s,
        **nf_arrs,
    )

    audit = dict(
        total_runtime_s=float(monotonic() - t_start),
        s0_continuum=S0_CONT,
        nambufine_recomputation=nf_res,
        bdg_phihat_crosscheck=bdg_phi_res,
        lambda_independence_test=lam_res,
    )
    (out_data / "fig16b_checks.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"\nSaved data/fig16b_profiles.npz and data/fig16b_checks.json in {monotonic() - t_start:.1f} s total.")


if __name__ == "__main__":
    main()

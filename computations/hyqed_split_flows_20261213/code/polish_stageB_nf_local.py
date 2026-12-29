#!/usr/bin/env python3
"""Polish all near-threshold Stage B NambuFine cases to res <= 1e-10 on the nodeless ground state.

Seeds every case strictly to the left of the nodeless ground state (rho_init ~ pi/nu_0 - 9.0,
matching the UV tube at rho_c = -8) with NambuFine(K_coarse=4, use_fine=True) Jacobian, verifies
nodelessness (min(s) >= -1e-9), and saves intermediate results after every case.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

signal.alarm(2400)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(HERE, "..", "data"))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import bdg_split as bs
import nambu_riccati_split as nr
import run_stageB_e_frozen_cluster as rbe
import run_stageB_f_cluster as rbf

S0_CONT = 0.3135855777026853


def _run_one(job):
    t0 = time.time()
    group = job["group"]
    label = job["label"]
    h = float(job["h"])
    K = int(job["K"])
    xmin = float(job.get("xmin", -8.0))
    xmax = float(job["xmax"])
    quart = float(job.get("quart", 0.0))
    ri = float(job["rho_init"])

    if group == "e":
        dth_deg = float(job["dtheta_deg"])
        dth = float(np.deg2rad(dth_deg))
        s_ref = S0_CONT
        g = nr.NambuFine([(("normal", 0.0, dth), 1.0)], w=1, alpha=0.5, lam=1.0,
                         quart=quart, M=0.0, xmin=xmin, xmax=xmax, h=h, K=K, pad=8.0)
    else:
        frac = float(job["frac_split"])
        p_alt = 0.5 * (1.0 - frac)
        s_ref = float(bs.continuum_conformal_root(p_alt))
        g = nr.NambuFine(rbf._pair_bcs_partial(frac), w=1, alpha=0.5, lam=1.0,
                         quart=quart, M=0.0, xmin=xmin, xmax=xmax, h=h, K=K, pad=8.0)

    Y = np.zeros((3, g.n))
    Y[0] = 0.5
    Y[1] = s_ref / (1.0 + np.exp(-(g.x - ri)))
    Y[1, 0] = 0.0

    J0 = g.jac_coarse(Y, ids=(1,), K_coarse=4, use_fine=True)
    T, hist, _ = g.newton(Y, ids=(1,), J=J0, tol=1e-10, maxit=35, refresh_every=0)
    if hist[-1] > 1e-8:
        J1 = g.jac_coarse(T, ids=(1,), K_coarse=4, use_fine=True)
        T2, hist2, _ = g.newton(T, ids=(1,), J=J1, tol=1e-10, maxit=30, refresh_every=0)
        if hist2[-1] < hist[-1]:
            T, hist = T2, hist2

    s = T[1]
    rh = rbe._half_radius(g.x, s, s_ref)
    out = dict(job)
    out.update({
        "res": float(hist[-1]),
        "n_it": len(hist) - 1,
        "s_max": float(np.max(s)),
        "s_min": float(np.min(s)),
        "nodeless": bool(np.min(s) >= -1e-9),
        "s_end": float(s[-1]),
        "rho_half": rh,
        "y2r_half": float(np.exp(rh)) if rh is not None else None,
        "polished": True,
        "wall_s": round(time.time() - t0, 2),
    })
    stride = max(1, int(round(0.5 / h)))
    out["rho_sample"] = [round(float(v), 4) for v in g.x[::stride]]
    out["s_sample"] = [round(float(v), 8) for v in s[::stride]]

    if group == "e":
        dth_deg = float(job["dtheta_deg"])
        dth = float(np.deg2rad(dth_deg))
        out["w"] = 1; out["c_rel"] = 0
        out["cos_dtheta"] = float(np.cos(dth))
        out["s_end_minus_s0"] = float(s[-1] - S0_CONT)
        out["kappa_uv_exact"] = -dth_deg / 360.0
        out["dQ_friedel_exact"] = -(0.5 - dth_deg / 360.0)
        if rh is not None and s[-1] > 0.5 * S0_CONT:
            Z = g.zero_energy_Z(T, kbar=0.0)
            I_cum = np.zeros(g.n)
            I_cum[1:] = np.cumsum(0.5 * (s[:-1] + s[1:]) * h)
            ex = bs.reflection_matrix_exact(0.0, dth, I_cum)
            kap_Z = rbe._kappa_from_Z(Z)
            out["bc_flow"] = {
                "W11_end": float(abs(Z[-1, 0, 0])),
                "V12_end": [float(Z[-1, 0, 1].real), float(Z[-1, 0, 1].imag)],
                "max_err_W_vs_exact": float(np.max(np.abs(np.abs(Z[:, 0, 0]) - ex["norm_W"]))),
                "max_err_V_vs_exact": float(np.max(np.abs(np.abs(Z[:, 0, 1]) - ex["norm_V"]))),
                "kappa_Z_start": float(kap_Z[0]),
                "kappa_Z_end": float(kap_Z[-1]),
            }
            _, qf = g.source(T, return_qf=True)
            q_pair = 2.0 * qf
            q_tot = float(np.trapezoid(q_pair, g.x))
            q_tail_est = float(q_pair[-1] / (2.0 * S0_CONT))
            mQ = (g.x >= rh + 5.0) & (g.x <= xmax - 3.0) & (np.abs(q_pair) > 1e-8)
            q_tail_exp = None
            if np.sum(mQ) >= 5 and np.all(np.sign(q_pair[mQ]) == np.sign(q_pair[mQ][0])):
                q_tail_exp = float(-np.polyfit(g.x[mQ], np.log(np.abs(q_pair[mQ])), 1)[0])
            dQ_ex = -(0.5 - dth_deg / 360.0)
            out["flavor_charge"] = {
                "Q_pair_total_box": q_tot,
                "Q_pair_plus_tail": float(q_tot + q_tail_est),
                "dQ_friedel_exact": float(dQ_ex),
                "rel_err_vs_exact": float(abs((q_tot + q_tail_est) - dQ_ex) / max(abs(dQ_ex), 1e-12)),
                "Q_tail_exp": q_tail_exp,
            }
    else:
        frac = float(job["frac_split"])
        out["p_alt"] = 0.5 * (1.0 - frac)
        out["qbar"] = 1.0 - 2.0 * frac
        out["s_cont"] = s_ref
        out["s_end_minus_cont"] = float(s[-1] - s_ref)
        if rh is not None and s[-1] > 0.5 * s_ref:
            z0_sp = nr.normal_pair_z0(0.0, np.pi).reshape(2, 2)
            z0_un = nr.normal_pair_z0(0.5 * np.pi, 0.5 * np.pi).reshape(2, 2)
            Z_sp = g.zero_energy_Z(T, kbar=0.0, z0=z0_sp)
            Z_un = g.zero_energy_Z(T, kbar=0.0, z0=z0_un)
            out["Z_check"] = {
                "split_W_end": float(abs(Z_sp[-1, 0, 0])),
                "split_V_end": float(abs(Z_sp[-1, 0, 1])),
                "unsplit_max_V": float(np.max(np.abs(Z_un[:, 0, 1]))),
                "unsplit_W_end": float(abs(Z_un[-1, 0, 0])),
            }
    return out


def main():
    t0 = time.time()
    # Seeds strictly left of true nodeless ground state (~ pi/nu_0 - 9.0 for e, ~ pi/nu_0 - 7.0 for f)
    jobs = [
        {"group": "e", "label": "nf_d110_h25",  "dtheta_deg": 110.0, "xmax": 32.0, "h": 0.25,  "K": 14, "rho_init":  6.0},
        {"group": "e", "label": "nf_d100_h25",  "dtheta_deg": 100.0, "xmax": 34.0, "h": 0.25,  "K": 14, "rho_init":  8.0},
        {"group": "e", "label": "nf_d095_h25",  "dtheta_deg":  95.0, "xmax": 36.0, "h": 0.25,  "K": 14, "rho_init":  9.5},
        {"group": "e", "label": "nf_d090_h25",  "dtheta_deg":  90.0, "xmax": 40.0, "h": 0.25,  "K": 14, "rho_init": 12.5},
        {"group": "e", "label": "nf_d088_h25",  "dtheta_deg":  88.0, "xmax": 44.0, "h": 0.25,  "K": 14, "rho_init": 15.0},
        {"group": "e", "label": "nf_d087_h25",  "dtheta_deg":  87.0, "xmax": 48.0, "h": 0.25,  "K": 14, "rho_init": 17.5},
        {"group": "e", "label": "nf_d086_h25",  "dtheta_deg":  86.0, "xmax": 54.0, "h": 0.25,  "K": 14, "rho_init": 21.5},
        {"group": "e", "label": "nf_d085_h25",  "dtheta_deg":  85.0, "xmax": 62.0, "h": 0.25,  "K": 14, "rho_init": 28.0},
        {"group": "e", "label": "nf_d100_h125", "dtheta_deg": 100.0, "xmax": 32.0, "h": 0.125, "K": 14, "rho_init":  8.3},
        {"group": "f", "label": "nf_scan_f0550_h25", "frac_split": 0.55, "quart": 0.0,  "xmax": 38.0, "h": 0.25,  "K": 14, "rho_init": 10.5},
        {"group": "f", "label": "nf_f050_q0_h25",    "frac_split": 0.50, "quart": 0.0,  "xmax": 42.0, "h": 0.25,  "K": 14, "rho_init": 14.5},
        {"group": "f", "label": "nf_f050_q1_h25",    "frac_split": 0.50, "quart": 1.0,  "xmax": 42.0, "h": 0.25,  "K": 14, "rho_init": 14.5},
        {"group": "f", "label": "nf_f050_q10_h25",   "frac_split": 0.50, "quart": 10.0, "xmax": 42.0, "h": 0.25,  "K": 14, "rho_init": 14.5},
        {"group": "f", "label": "nf_scan_f0480_h25", "frac_split": 0.48, "quart": 0.0,  "xmax": 48.0, "h": 0.25,  "K": 14, "rho_init": 18.0},
        {"group": "f", "label": "nf_scan_f0460_h25", "frac_split": 0.46, "quart": 0.0,  "xmax": 58.0, "h": 0.25,  "K": 14, "rho_init": 26.5},
        {"group": "f", "label": "nf_scan_f0450_h25", "frac_split": 0.45, "quart": 0.0,  "xmax": 74.0, "h": 0.25,  "K": 14, "rho_init": 40.0},
        {"group": "f", "label": "nf_f050_q0_h125",   "frac_split": 0.50, "quart": 0.0,  "xmax": 38.0, "h": 0.125, "K": 14, "rho_init": 15.5},
    ]
    out_path = os.path.join(DATA_DIR, "stageB_nf_polished.json")
    print(f"Polishing {len(jobs)} Stage B NambuFine cases (nodeless seeds, incremental save) on 2 workers...", flush=True)
    _gw = nr.NambuFine([(("normal", 0.0, np.deg2rad(120.0)), 1.0)], w=1, alpha=0.5, lam=1.0, xmin=-4.0, xmax=4.0, h=0.5, K=4, pad=4.0)
    _gw.source(np.zeros((3, _gw.n)), return_qf=True)

    polished = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(_run_one, j): j["label"] for j in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            polished.append(res)
            polished.sort(key=lambda r: (r["group"], r["label"]))
            with open(out_path, "w") as fp:
                json.dump({"total_wall_s": round(time.time() - t0, 2), "polished": polished}, fp, indent=2)
            print(
                f"  [POLISH-{res['group']}] {res['label']:20s} ({res['wall_s']:5.1f}s): "
                f"res={res['res']:.1e} it={res['n_it']:2d} nodeless={res['nodeless']} s_end={res['s_end']:.6f} rh={res['rho_half']}",
                flush=True,
            )
    print(f"ALL DONE -> {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Step 1 summary: the UV-defined pi-flux line along the trajectories u/lambda in {inf, 100, 10, 1, 0.1, 0.01, 1e-3,
1e-4, 0}.  Reuses the saddles of 2026-10-22 (u = inf, 10, 1, 0.1) and the new ones of this track.  Writes
step1_table.json (numbers with provenance), step1_profiles.json (a and Sigma versus log(lambda r) of every screened and
C-symmetric saddle) and step1_scans.json (negative modes of the C-symmetric profile versus box size, mode spacings)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from ff_common import OUT, OLDOUT, virial, screening_numbers, profile_table, dump  # noqa: E402

P0 = 0.8280158369806838          # continuum complex dimension of the critical-AHM pi-flux line (Sept 2026)

SOURCES = [  # (label, u/lambda, file, directory)
    ("inf", None, "saddle_main_l1.json", OLDOUT),
    ("100", 100.0, "saddle_u100.json", OUT),
    ("10", 10.0, "saddle_u_10lam.json", OLDOUT),
    ("1", 1.0, "saddle_u_eq_lam.json", OLDOUT),
    ("0.1", 0.1, "saddle_u_0.1lam.json", OLDOUT),
    ("0.01", 0.01, "saddle_u0.01.json", OUT),
    ("0.001", 0.001, "saddle_u0.001.json", OUT),
    ("0.0001", 0.0001, "saddle_u0.0001.json", OUT),
    ("0", 0.0, "saddle_u0_outer20.json", OUT),
]
CHECKS = [("0.01 outer18", 0.01, "saddle_u0.01_outer18.json", OUT), ("0.01 core-8", 0.01, "saddle_u0.01_core-8.json", OUT),
          ("100 core-10", 100.0, "saddle_u100_core-10.json", OUT), ("0 outer22", 0.0, "saddle_u0_outer22.json", OUT),
          ("0 outer16", 0.0, "saddle_u0_outer16.json", OUT)]


def crossings_from_scan(rows, kmax=8):
    L = np.array([r["outer_rho"] for r in rows]); E = np.array([r["eigenvalues"][:kmax] for r in rows])
    out = []
    for k in range(kmax):
        y = E[:, k]
        idx = np.where((y[:-1] > 0) & (y[1:] <= 0))[0]
        if idx.size:
            i = idx[0]
            out.append(float(L[i] + y[i] * (L[i + 1] - L[i]) / (y[i] - y[i + 1])))
    return out


def one(label, ul, fname, d):
    path = d / fname
    if not path.exists():
        return None
    R = json.load(open(path))
    sym = R["symmetric"]
    scr = [s for s in R["screened"] if s.get("converged")]
    if not scr:
        return {"label": label, "file": str(path), "missing_screened": True}
    to0 = [s for s in scr if s["a_nodes"][-1] < 0.5]              # the branch screened toward a_IR = 0 (its C-partner
    pool = to0 if to0 else scr                                    # toward 1 has the same action and radius)
    best = min(pool, key=lambda s: s["action"])                   # lowest action = ground saddle
    u = None if ul is None else ul * R["meta"]["lam"]
    num = screening_numbers(best, lam=R["meta"]["lam"], alpha=0.5, u=u if u else None)
    vir = virial(best, sym)
    row = {"label": label, "u_over_lambda": ul, "file": str(path), "core_rho": R["meta"]["core_rho"],
           "outer_rho": R["meta"]["outer_rho"], "lam_rs": num["lam_rs"], "log_lam_rs": num["x_s"],
           "u_rs": (ul * num["lam_rs"]) if ul not in (None, 0.0) else None, "dE": vir["dE"],
           "dE_scalars": vir["dE_scalars"], "E_maxwell": vir["E_maxwell"], "dE_quartic": vir["dE_quartic"],
           "virial_residual": vir["virial_residual"], "virial_rel": vir["virial_rel"], "lowest_reduced": num["lowest"],
           "n_negative_screened": num["n_negative"], "a_out": num["a_out"], "Sigma_min": num["Sigma_min"],
           "symmetric_n_negative": sym["n_negative"], "symmetric_lowest": [float(v) for v in sym["reduced_hessian"][:6]],
           "force_norm": best.get("force_norm", best.get("force_norm_gauge")), "n_screened_converged": len(scr),
           "all_starts_lam_rs": [screening_numbers(s, lam=R["meta"]["lam"], alpha=0.5)["lam_rs"] for s in scr]}
    excited = [s for s in scr if s["n_negative"] >= 1]
    if excited:
        e = excited[0]
        ne = screening_numbers(e, lam=R["meta"]["lam"], alpha=0.5)
        row["excited_n1"] = {"lam_rs": ne["lam_rs"], "dE": e["action"] - sym["action"], "n_negative": e["n_negative"],
                             "crossings_of_half": ne["crossings_of_half"], "a_max": ne["a_max"],
                             "ratio_to_ground": ne["lam_rs"] / num["lam_rs"],
                             "log_ratio_to_ground": float(np.log(ne["lam_rs"] / num["lam_rs"]))}
    prof = {"screened": profile_table(best, R["meta"]["lam"]), "symmetric": profile_table(sym, R["meta"]["lam"])}
    return row, prof


def main():
    table, profiles, checks = [], {}, []
    for src in SOURCES:
        r = one(*src)
        if r is None or isinstance(r, dict):
            print("missing", src)
            continue
        row, prof = r
        table.append(row); profiles[src[0]] = prof
        print(f"{row['label']:>7}: lam r_s = {row['lam_rs']:.2f}  u r_s = {row['u_rs']}  dE = {row['dE']:+.4e}  "
              f"virial = {row['virial_residual']:+.1e} (rel {row['virial_rel']:+.1e})  lowest = {row['lowest_reduced'][0]:.4f}  "
              f"sym n_neg = {row['symmetric_n_negative']} (box {row['core_rho']}..{row['outer_rho']})  a_out = {row['a_out']:.1e}")
    for src in CHECKS:
        r = one(*src)
        if r is None:
            continue
        if isinstance(r, dict):                                   # no converged screened profile in that box
            checks.append(r)
            print(f"check {r['label']}: no converged screened profile")
            continue
        checks.append(r[0])
        print(f"check {r[0]['label']}: lam r_s = {r[0]['lam_rs']:.5f} dE = {r[0]['dE']:+.5e}")
    scans = {}
    for mode in ("tric", "crit", "tric_s48", "crit_s48", "tric_h0.1", "crit_h0.1", "u0.01"):
        f = OUT / f"symmetric_scan_{mode}.json"
        if not f.exists():
            continue
        rows = json.load(open(f))
        cr = crossings_from_scan(rows)
        sp = np.diff(cr).tolist()
        scans[mode] = {"outer": [r["outer_rho"] for r in rows], "n_negative": [r["n_negative"] for r in rows],
                       "lowest": [r["eigenvalues"][:6] for r in rows], "zero_crossings": cr, "spacings": sp,
                       "mean_spacing": float(np.mean(sp)) if sp else None,
                       "p_lattice": float(np.pi / np.mean(sp)) if sp else None,
                       "Sigma_out": [r["sigma_nodes"][-1] for r in rows]}
        print(f"scan {mode}: n_neg {scans[mode]['n_negative']}, crossings {np.round(cr, 3)}, spacing {np.round(sp, 3)}")
    for tag in ("", "_s48", "_h0.1"):
        t, c = scans.get("tric" + tag), scans.get("crit" + tag)
        if t and c and t["mean_spacing"] and c["mean_spacing"]:
            scale = P0 / c["p_lattice"]
            scans["p_t_estimate" + tag] = {"p_t_lattice": t["p_lattice"], "p_crit_lattice": c["p_lattice"],
                                           "continuum_p0": P0, "p_t_calibrated": t["p_lattice"] * scale,
                                           "efolds_per_mode_calibrated": float(np.pi / (t["p_lattice"] * scale))}
            print(f"p_t{tag}: lattice {t['p_lattice']:.4f}, calibrated by the critical scan {t['p_lattice']*scale:.4f}")
    dump({"table": table, "checks": checks, "p0_continuum": P0}, "step1_table.json")
    dump(profiles, "step1_profiles.json")
    dump(scans, "step1_scans.json")


if __name__ == "__main__":
    main()

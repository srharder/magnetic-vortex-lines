#!/usr/bin/env python3
"""Step 2 summary: alternate cores (fraction f alternate in channel m = 0) at alpha = 0.3, 0.4 on the trajectories
u/lambda = 1, 10, infinity (and the optional half-flux cores).  Reads alternate_*.json; writes step2_table.json and
step2_profiles.json.  Endpoint classification of each converged profile:
  'alternate zero-holonomy line' : a_out ~ 0 and Sigma_out within 0.02 of the lattice zero-holonomy alternate value;
  'trivial line'                 : a_out ~ 0 and Sigma_out ~ 0;
  otherwise 'other' (reported with a_out, Sigma_out)."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from ff_common import OUT, OLDOUT, profile_table, dump  # noqa: E402


def bound_states(rec, alternate=True, m=0, far=80.0, sites=24):
    """Infinite-volume bound states of channel m on a saddle profile: inertia of the well-conditioned operator
    T = -Delta + V (same as the line-momentum operator D T D of the lattice), with the profile continued at its outer
    value to a far Dirichlet wall at rho = far, and the node count of the zero-frequency solution (Sturm).  The lattice's
    own bisection on D T D cannot resolve E^2 below ~1e-19, so this is the bound-state test used here."""
    from scipy.linalg import eigh_tridiagonal
    rho = np.array(rec["rho"]); sig = np.array(rec["sigma_grid"]); gau = np.array(rec["a_grid"])
    h = rho[1] - rho[0]; dp = 2 * np.pi / sites
    V = (2 * np.sin(dp * (m - gau) / 2) / dp) ** 2 + sig
    n_ext = max(int(round((far - rho[-1]) / h)), 0)
    rho_e = np.r_[rho, rho[-1] + h * np.arange(1, n_ext + 1)]
    V_e = np.r_[V, np.full(n_ext, V[-1])]
    diag = 2 / h ** 2 + V_e
    expo = 2 * np.arcsinh(h * np.sqrt(max(V_e[0], 0.0)) / 2)
    diag[0] -= np.exp(expo if alternate else -expo) / h ** 2
    off = -np.ones(rho_e.size - 1) / h ** 2
    low = float(eigh_tridiagonal(diag, off, select="i", select_range=(0, 0), eigvals_only=True)[0])
    f = np.zeros(rho_e.size); f[0] = 1.0; f[1] = h ** 2 * diag[0]
    for i in range(1, rho_e.size - 1):
        f[i + 1] = h ** 2 * diag[i] * f[i] - f[i - 1]
        if abs(f[i + 1]) > 1e200:
            f[:i + 2] /= 1e200
    nodes = int(np.sum(np.sign(f[1:]) != np.sign(f[:-1])))
    return {"lowest_T": low, "zero_frequency_nodes": nodes, "nu0_core": float(np.sqrt(max(V[0], 0.0))),
            "nu0_min": float(np.sqrt(max(V.min(), 0.0))), "nu0_outer": float(np.sqrt(max(V[-1], 0.0)))}


def classify(rec, s_alt):
    n = rec["numbers"]
    a_out, s_out = n["a_out"], n["Sigma_out"]
    if abs(a_out) < 2e-3:
        if s_alt is not None and abs(s_out - s_alt) < 0.02:
            return "alternate zero-holonomy line"
        if abs(s_out) < 5e-3:
            return "trivial line"
    if abs(a_out - 1) < 2e-3:
        return "holonomy 1"
    return "other"


def main():
    rows, prof = [], {}
    for f in sorted(glob.glob(str(OUT / "alternate_*.json"))):
        R = json.load(open(f))
        m = R["meta"]
        base = {"case": m["case"], "alpha": m["alpha"], "f": m["f"], "alt_channels": m["alt_channels"], "u": m["u"],
                "core_sigma": m["core_sigma"], "core_sigma_continuum": m.get("core_sigma_continuum"),
                "nu0_core_lattice": m.get("nu0_core_lattice"), "ir_alt_sigma_lattice": m.get("ir_alt_sigma_lattice"),
                "ir_alt_sigma_continuum": m.get("ir_alt_sigma_continuum"), "nu0_ir_alt_lattice": m.get("nu0_ir_alt_lattice"),
                "core_lattice_roots": m.get("core_lattice_roots"), "core_gap_minimum": m.get("core_gap_minimum"),
                "newton_max_iter": m.get("newton_max_iter", 80), "file": f, "attempts": R["attempts"]}
        sad = []
        for rec in R["saddles"]:
            n = rec["numbers"]
            bs = {f"wall{w:g}": bound_states(rec, True, far=w) for w in (rec["rho"][-1] + 1e-9, 40.0, 80.0, 300.0)}
            bs_std = bound_states(rec, False, far=80.0)
            sad.append({"label": rec["label"], "converged": rec["converged"], "iterations": rec["iterations"],
                        "alternate_channel_bound_states": bs, "standard_channel0_far": bs_std,
                        "force_norm": rec["force_norm"], "a_out": n["a_out"], "Sigma_out": n["Sigma_out"],
                        "lam_r_at_half_alpha": n["lam_rs"], "action": rec["action"], "n_negative": rec["n_negative"],
                        "lowest": n["lowest"], "mu0": rec["mu0"], "matter_lowest": rec["matter_lowest"],
                        "endpoint": classify(rec, m.get("ir_alt_sigma_lattice")) if rec["converged"] else "not converged"})
            prof[f"{m['case']}:{rec['label']}"] = profile_table(rec)
        base["saddles"] = sad
        rows.append(base)
        print(m["case"], "core Sigma", m["core_sigma"], "nu0_core", m.get("nu0_core_lattice"), "Sigma_alt", m.get("ir_alt_sigma_lattice"))
        for a in R["attempts"]:
            if "error" in a:
                print("   ", a["label"], "->", a["error"][:90])
        for s_ in sad:
            print(f"    {s_['label']}: conv={s_['converged']} |F|={s_['force_norm']:.1e} a_out={s_['a_out']:.2e} Sigma_out={s_['Sigma_out']:.4f} "
                  f"lam_r={s_['lam_r_at_half_alpha']} n_neg={s_['n_negative']} lowest={np.round(s_['lowest'], 4)} "
                  f"mu0=[{s_['mu0']['mu0_min']:.3f},{s_['mu0']['mu0_max']:.3f}] -> {s_['endpoint']}; far-wall alternate lowest T "
                  f"{s_['alternate_channel_bound_states']['wall80']['lowest_T']:+.3e} (box {list(s_['alternate_channel_bound_states'].values())[0]['lowest_T']:+.3e})")
    # probe limit f -> 0: alternate flavors in channel 0 on the standard screened saddles (u = infinity, 2026-10-22)
    probe = {}
    for al in (0.3, 0.4):
        R = json.load(open(OLDOUT / f"saddle_alpha{al}.json"))
        rec = [x for x in R["screened"] if x["a_nodes"][-1] < 0.5][0]
        probe[str(al)] = {"source": str(OLDOUT / f"saddle_alpha{al}.json"), "core_sigma": R["meta"]["core_sigma"],
                          "alternate": {f"wall{w:g}": bound_states(rec, True, far=w) for w in (rec["rho"][-1] + 1e-9, 40.0, 80.0)},
                          "standard": bound_states(rec, False, far=80.0)}
        print("probe", al, probe[str(al)]["alternate"]["wall80"], probe[str(al)]["standard"])
    dump({"cases": rows, "probe_limit": probe}, "step2_table.json")
    dump(prof, "step2_profiles.json")


if __name__ == "__main__":
    main()

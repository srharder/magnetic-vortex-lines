#!/usr/bin/env python3
"""Saddles of the leading large-N_f gap equation of QED-GN+ with a Gross-Neveu profile <sigma> = c/r.

Half flux: n_+ flavors with the exceptional-channel condition s = +1, n_- with s = -1, f = n_-/N_f:
    (1 - f) G(1/2, c; +) + f G(1/2, c; -) = 0,
on the unitary domain (alternate flavors need |c| <= 1/2).  Zero holonomy: G(0, c) = 0.
For every root: log g / N_f, the second derivative V''(c*) along the homogeneous direction, the defect-field
dimensions of the lowest Kaluza-Klein channels, the neutral bilinears, the azimuthal current (must vanish), and the
endpoint rule (sea charge -theta/2pi per flavor -> n_+ - n_- = 0 mod 4).

Also tabulates V and G on c-grids (alpha = 0; alpha = 1/2 with s = +1, -1 and the standard exceptional channel).
Writes data/{saddles.json, tables_V_G.npz, table_V_G_alpha0.csv,
table_V_G_half.csv, saddle_curve.csv}.  Runtime about 4.5 min, single process (measured 2026-10-09).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qedgn_core as Q  # noqa: E402

REPO = HERE.parents[2]                      # repository root
OUT = REPO / "computations" / "qedgn_gn_cloud_20261009" / "data"
PI = np.pi


def Gf(c, f, Jc=None):
    """Mixed gap function; terms with zero weight are skipped (their branch may be outside the unitary domain)."""
    if Jc is None:
        Jc = Q.J_half(c)
    g = 0.0
    if f < 1:
        g += (1 - f) * Q.G_half(c, +1, Jc)
    if f > 0:
        g += f * Q.G_half(c, -1, Jc)
    return g


def domain(f, cmax=3.0):
    lo = -0.5 if f > 0 else -cmax
    hi = 0.5 if f < 1 else cmax
    return lo, hi


def roots_of(f, n_scan=1201, cmax=3.0):
    lo, hi = domain(f, cmax)
    cs = np.linspace(lo, hi, n_scan)
    cs = cs[np.abs(cs) > 1e-12]
    cs = np.sort(np.concatenate([cs, [-1e-12, 1e-12]]))
    vals = np.array([Gf(c, f) for c in cs])
    out = []
    if abs(f - 0.5) < 1e-14:
        out.append(0.0)
    for i in range(len(cs) - 1):
        a, b = cs[i], cs[i + 1]
        if a < 0 < b:
            continue                                  # G is continuous through 0 with G(0) = (1-2f)/2pi
        if np.sign(vals[i]) != np.sign(vals[i + 1]):
            out.append(brentq(lambda c: Gf(c, f), a, b, xtol=1e-15, rtol=1e-15, maxiter=200))
    return sorted(out), cs, vals


def V_mixed(c, f):
    """(1-f) V(1/2,c;+) + f V(1/2,c;-), raw scheme."""
    v = Q.V_std_raw(0.5, c)
    if c > 0 and f < 1:
        v += (1 - f) * Q.dF_switch(c)
    if c < 0 and f > 0:
        v += f * Q.dF_switch(-c)
    return v


def logg_mixed(c, f):
    return 2 * PI * (V_mixed(c, f) - Q.V00())


def d2V(c, f, h=1e-5):
    if abs(c) < 2 * h:      # c = 0 at f = 1/2: one-sided, G odd
        return (Gf(h, f) - Gf(-h, f)) / (2 * h)
    return (Gf(c + h, f) - Gf(c - h, f)) / (2 * h)


def spectrum(c, f):
    """Defect-field dimensions (N_f = infinity) and neutral bilinears at a half-flux saddle."""
    D_plus = 0.5 - c          # s = +1 flavors: signed mass mu = -c
    D_minus = 0.5 + c         # s = -1 flavors: mu = +c
    rec = {
        "Delta_exceptional_s=+1": D_plus if f < 1 else None,
        "Delta_exceptional_s=-1": D_minus if f > 0 else None,
        "quantization_s=+1": (("standard" if c < 0 else ("alternate" if c > 0 else "massless"))) if f < 1 else None,
        "quantization_s=-1": (("standard" if c > 0 else ("alternate" if c < 0 else "massless"))) if f > 0 else None,
        "Delta_kappa=+-1": 0.5 + np.sqrt(1 + c * c),
        "Delta_kappa=+-2": 0.5 + np.sqrt(4 + c * c),
        "Delta_kappa=+-3": 0.5 + np.sqrt(9 + c * c),
    }
    bil = {}
    if f < 1:
        bil["(+,+)"] = 2 * D_plus
    if 0 < f < 1:
        bil["(+,-) tilt"] = D_plus + D_minus
    if f > 0:
        bil["(-,-)"] = 2 * D_minus
    rec["neutral_bilinears"] = bil
    return rec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"conventions": "V per flavor per unit area of H^2 (free-energy density), log g/N_f = 2pi[V - V(0,0)]; "
                          "s=+1 <-> theta=+pi/2 at c=0; exceptional defect field Delta = 1/2 - s c; "
                          "sigma enters the action as sigma * O, O the singlet mass with <O> = +1/(4pi^2 r^2) at "
                          "L[+pi/2]."}
    V00 = Q.V00()
    res["V00_raw_scheme"] = V00
    res["two_pi_V00_raw"] = 2 * PI * V00

    # ---------------------------------------------------------------- tables of V and G
    c0 = np.round(np.linspace(-3, 3, 601), 10)
    G0 = np.array([Q.G0(c) for c in c0])
    V0 = np.array([2 * PI * (Q.V_std_raw(0.0, c) - V00) for c in c0])
    ch = c0.copy()
    Jh = np.array([Q.J_half(c) for c in ch])
    Gp = np.array([Q.G_half(c, +1, J) if c <= 0.5 else np.nan for c, J in zip(ch, Jh)])
    Gm = np.array([Q.G_half(c, -1, J) if c >= -0.5 else np.nan for c, J in zip(ch, Jh)])
    Gs = np.array([Q.G_half(c, 0, J) for c, J in zip(ch, Jh)])
    Vs = np.array([2 * PI * (Q.V_std_raw(0.5, c) - V00) for c in ch])
    sw = np.array([Q.dF_switch(abs(c)) if abs(c) <= 0.5 else np.nan for c in ch])
    Vp = np.where(ch <= 0, Vs, np.where(ch <= 0.5, Vs + 2 * PI * sw, np.nan))
    Vm = np.where(ch >= 0, Vs, np.where(ch >= -0.5, Vs + 2 * PI * sw, np.nan))
    np.savez(OUT / "tables_V_G.npz", c=c0, G_alpha0=G0, logg_alpha0=V0, G_half_splus=Gp, G_half_sminus=Gm,
             G_half_std=Gs, logg_half_splus=Vp, logg_half_sminus=Vm, logg_half_std=Vs, J_half=Jh)
    with open(OUT / "table_V_G_alpha0.csv", "w") as fh:
        fh.write("c,G(0;c),2pi[V(0,c)-V(0,0)]\n")
        for c, g, v in zip(c0, G0, V0):
            fh.write(f"{c:.4f},{g:.14e},{v:.14e}\n")
    with open(OUT / "table_V_G_half.csv", "w") as fh:
        fh.write("c,G(1/2,c;+),G(1/2,c;-),G_std(1/2,c),2pi[V(1/2,c;+)-V(0,0)],2pi[V(1/2,c;-)-V(0,0)],"
                 "2pi[V_std(1/2,c)-V(0,0)]\n")
        for row in zip(ch, Gp, Gm, Gs, Vp, Vm, Vs):
            fh.write(",".join(f"{x:.4f}" if i == 0 else ("nan" if not np.isfinite(x) else f"{x:.14e}")
                              for i, x in enumerate(row)) + "\n")

    # consistency: V from integrating G along c (alpha=1/2, s=+1 standard branch and alternate branch)
    from scipy.integrate import quad
    chk = []
    for c, s in [(-0.3, 1), (0.3, 1), (-1.0, 1), (0.45, 1)]:
        I = quad(lambda x: Q.G_half(x, s), 0, c, limit=200, epsabs=1e-13)[0]
        direct = Q.V_std_raw(0.5, c) + (Q.dF_switch(abs(c)) if s * c > 0 else 0.0) - Q.V_std_raw(0.5, 0.0)
        chk.append({"c": c, "s": s, "int_G": I, "closed_form": direct, "diff": I - direct})
    for c in [0.5, 1.5]:
        I = quad(Q.G0, 0, c, limit=200, epsabs=1e-13)[0]
        direct = Q.V_std_raw(0.0, c) - V00
        chk.append({"c": c, "alpha": 0, "int_G": I, "closed_form": direct, "diff": I - direct})
    res["V_vs_integrated_G"] = chk

    # ---------------------------------------------------------------- alpha = 0
    r0, cs0, v0 = roots_of_alpha0()
    res["alpha0"] = {
        "roots": r0,
        "G_sign_check": "G(0,c) has the sign of c on [-3,3]: min G(0,c)/c on the grid = %.6e" % np.min(v0),
        "logg_at_root": [logg0 for logg0 in [2 * PI * (Q.V_std_raw(0.0, r) - V00) for r in r0]],
        "defect_fields": {"Delta_j=+-1/2": 1.0, "Delta_j=+-3/2": 2.0},
    }

    # ---------------------------------------------------------------- half flux, f grid
    fgrid = np.round(np.linspace(0, 1, 101), 10)
    curve = []
    allroots = {}
    for f in fgrid:
        rts, cs, vals = roots_of(f)
        allroots[float(f)] = rts
        for r in rts:
            curve.append((float(f), r, logg_mixed(r, f), d2V(r, f)))
    res["half_flux_roots_per_f"] = {f"{k:.2f}": v for k, v in allroots.items()}
    res["half_flux_number_of_roots"] = sorted(set(len(v) for v in allroots.values()))
    with open(OUT / "saddle_curve.csv", "w") as fh:
        fh.write("f,c_star,logg_per_flavor,Vpp_at_root,Delta_exc_s+,Delta_exc_s-,Delta_kappa1\n")
        for f, r, lg, vpp in curve:
            fh.write(f"{f:.2f},{r:.14f},{lg:.14f},{vpp:.10f},{0.5 - r:.12f},{0.5 + r:.12f},"
                     f"{0.5 + np.sqrt(1 + r * r):.12f}\n")

    # current at the saddles (must vanish) and its alpha-derivative structure
    cur = []
    for f, r, lg, vpp in curve[::10]:
        if r != 0.0:
            cur.append({"f": f, "c_star": r, "C_J_std(1/2,c*)": Q.current(0.5, r),
                        "C_J_std(1/2-1e-3,c*)": Q.current(0.5 - 1e-3, r),
                        "C_J_std(1/2+1e-3,c*)": Q.current(0.5 + 1e-3, r)})
    res["current_check"] = cur

    # ---------------------------------------------------------------- special configurations
    special_cfg = {}
    for label, f in [("f=0 (s=+1 for all flavors; fate of L[+pi/2])", 0.0),
                     ("f=1/2 (mass-split line)", 0.5), ("f=1 (CT image, L[-pi/2])", 1.0)]:
        rts = allroots[float(f)] if float(f) in allroots else roots_of(f)[0]
        special_cfg[label] = [{"c_star": r, "logg_per_flavor": logg_mixed(r, f), "Vpp": d2V(r, f),
                               "spectrum": spectrum(r, f)} for r in rts]
    res["special"] = special_cfg

    integer = []
    for Nf in (2, 4):
        for n_minus in range(Nf + 1):
            n_plus = Nf - n_minus
            f = n_minus / Nf
            rts = roots_of(f)[0]
            q_sea = -(n_plus - n_minus) / 4
            for r in rts:
                integer.append({"N_f": Nf, "n_plus": n_plus, "n_minus": n_minus, "f": f, "c_star": r,
                                "logg_total": Nf * logg_mixed(r, f), "logg_per_flavor": logg_mixed(r, f),
                                "Vpp": d2V(r, f), "sea_charge": q_sea, "can_end": bool(abs(q_sea - round(q_sea)) < 1e-12),
                                "unbroken_flavor": f"S(U({n_plus}) x U({n_minus}))" if 0 < n_minus < Nf else f"SU({Nf})",
                                "spectrum": spectrum(r, f)})
    res["integer_configurations"] = integer

    # small-c structure at half flux and alpha = 0
    J0 = Q.J_half(0.0)
    res["small_c"] = {
        "J(0)": J0,
        "G_half_std_slope_coefficient": "G_std(1/2,c) = -sign(c)/(2pi) - (gamma/pi + J(0)) c + O(c^2)",
        "gamma_over_pi_plus_J0": np.euler_gamma / PI + J0,
        "Gprime_f=1/2_at_0": -(np.euler_gamma / PI + J0),
        "G0_over_c3_at_c=1e-3": Q.G0(1e-3) / 1e-9, "pi_log2": PI * np.log(2),
    }
    json.dump(res, open(OUT / "saddles.json", "w"), indent=1, default=float)
    print("alpha=0 roots:", r0)
    for k, v in special_cfg.items():
        for e in v:
            print(k, " c* = %.12f  log g/N_f = %.10f  V'' = %.6f" % (e["c_star"], e["logg_per_flavor"], e["Vpp"]))
    for e in integer:
        print("N_f=%d (n+,n-)=(%d,%d): c*=%+.10f log g=%.8f V''=%.5f can_end=%s" % (
            e["N_f"], e["n_plus"], e["n_minus"], e["c_star"], e["logg_total"], e["Vpp"], e["can_end"]))
    print("number of roots per f:", res["half_flux_number_of_roots"])
    print("V vs int G:", [round(x["diff"], 14) for x in chk])
    print("small c:", res["small_c"])


def roots_of_alpha0():
    cs = np.linspace(-3, 3, 1201)
    cs = cs[np.abs(cs) > 1e-12]
    ratio = np.array([Q.G0(c) / c for c in cs])      # G(0,c)/c = -h(c), positive iff no nonzero root
    roots = [0.0]
    for i in range(len(cs) - 1):
        if cs[i] * cs[i + 1] > 0 and np.sign(ratio[i]) != np.sign(ratio[i + 1]):
            roots.append(brentq(lambda c: Q.G0(c) / c, cs[i], cs[i + 1]))
    return roots, cs, ratio


if __name__ == "__main__":
    main()

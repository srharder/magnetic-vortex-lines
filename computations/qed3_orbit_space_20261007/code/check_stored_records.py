"""Re-derive the QED3 numbers of the paper that come from this folder, from the stored records in data/data/, without
recomputing any kernel.  It only reads files.

    python check_stored_records.py      # about 2 s

Each check compares a recomputed value with the quoted value (tolerance = last quoted digit); the last field names
where the paper prints it, or "not printed" for intermediate values.  Exit status 1 if any check fails.  The results
are written to data/check_stored_records.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]        # <repo>/computations/<folder>/code/<file>.py
TOPIC = REPO / "computations" / "qed3_orbit_space_20261007" / "code"
DATA = REPO / "computations" / "qed3_orbit_space_20261007" / "data" / "data"
OUT = REPO / "computations" / "qed3_orbit_space_20261007" / "data"
sys.path.insert(0, str(TOPIC / "new"))
import f1lib as L  # noqa: E402  (reads ell0_dense.npz, ell_half_M40.npz, Rhat.npy)

rec, failed = {}, []


def check(name, value, quoted, tol, where):
    value = float(value)
    ok = abs(value - quoted) <= tol
    rec[name] = dict(value=value, quoted=quoted, tol=tol, where=where, ok=bool(ok))
    if not ok:
        failed.append(name)
    print(f"[{'ok' if ok else 'FAIL'}] {name}: {value:.6g} (quoted {quoted}, {where})")


def jload(name):
    return json.loads((DATA / name).read_text())


# 1. order-one free energy on the current-free variety (sec. 5.3, fig. 11a), from the quadrature of f1lib.py
tot, (p0, pr, hm) = L.f1(1.0, 1.0, parts=True)
check("f1(L) - f1(balanced)", tot, 0.1092, 5e-5, "V_1(L[pi/2]) - V_1(balanced); not printed")
check("  zero circle momentum", p0, 0.0234, 5e-5, "not printed")
check("  principal series, ell != 0", pr, 0.0606, 5e-5, "not printed")
check("  harmonic one-forms", hm, 0.0252, 5e-5, "not printed")
check("  principal series, ell = 1", np.sum(L.WL * np.log1p(L.RL[0])), 0.0300, 5e-5, "not printed")
check("  harmonic one-forms, ell = 1", np.log1p(L.RHO[0]) / (4 * np.pi), 0.0219, 5e-5, "not printed")
check("Delta log g = 2 pi x f1", 2 * np.pi * tot, 0.686, 5e-4, "fig. 11a (top of the shading)")
g_bal, g_sym = L.grad(0.0, 0.0), L.grad(1.0, 1.0)
check("d f1/d s1^2 at the balanced split", g_bal[0], 0.1517, 5e-5, "not printed; enters 1 + 2.90/N_f")
check("d f1/d s2 at the balanced split", g_bal[1], -0.0363, 5e-5, "not printed; enters 1 - 0.91/N_f and 1 + 2.90/N_f")
check("d f1/d s1^2 at L[+-pi/2]", g_sym[0], 0.1311, 5e-5, "not printed; enters 1 - 2.61/N_f")
check("d f1/d s2 at L[+-pi/2]", g_sym[1], -0.0273, 5e-5, "not printed; enters 1 - 2.61/N_f")
check("N_f (1 - Delta_adj) at L[+-pi/2] = 8 pi (d1 + d2)", 8 * np.pi * (g_sym[0] + g_sym[1]), 2.61, 5e-3,
      "sec. 5.3 (1 - 2.61/N_f)")
check("N_f (Delta - 1) of the block adjoints at the balanced split = 8 pi d2", 8 * np.pi * g_bal[1], -0.91, 5e-3,
      "sec. 5.3 (1 - 0.91/N_f)")
check("N_f (Delta - 1) of the C-family direction at the balanced split = 8 pi (d1 + d2)", 8 * np.pi * (g_bal[0] + g_bal[1]),
      2.90, 5e-3, "sec. 5.3 (1 + 2.90/N_f)")
s2c = L.A0 * (1 - 1e-7)
check("f1 at the CT-family threshold", L.f1(0.0, s2c), -0.0112, 5e-5, "not printed")
gT = L.grad(0.0, s2c)
check("d f1/d s1^2 at the CT-family threshold", gT[0], 0.2122, 5e-5, "not printed")
check("d f1/d s2 at the CT-family threshold", gT[1], -0.0876, 5e-5, "not printed")
S = np.load(DATA / "f1_surface.npz")
check("f1_surface.npz: min d f1/d s1^2 on the stable region", np.nanmin(S["G1"]), 0.131, 5e-4, "not printed")
check("f1_surface.npz: min d f1/d s2 on the stable region and its boundary", min(np.nanmin(S["G2"]), S["boundary"][:, 4].min()),
      -0.088, 5e-4, "not printed")
check("f1_surface.npz: max d f1/d s2 on the stable region", np.nanmax(S["G2"]), -0.027, 5e-4, "not printed")

# 2. stable region at zero circle momentum (sec. 5.3, app. C.3)
env = jload("envelope.json")
check("K_std(0)", L.A0, 0.23596, 5e-6, "eq. (5.18)")
check("4/(pi^2 k_B(0))", L.B0, 1.13491, 5e-6, "eq. (5.18)")
check("boundary meets s2 = 1 at s1^2", (1 - L.A0) / L.B0, 0.67321, 5e-6, "sec. 5.3 (via |p - q| > 0.8205 N_f)")
check("majority-line threshold |p - q|/N_f", np.sqrt((1 - L.A0) / L.B0), 0.8205, 5e-5, "sec. 5.3 (|p - q| > 0.8205 N_f)")
check("dA/dnu^2 at nu = 0", env["dA_dnu2_0"], 1.447, 5e-4, "not printed")
check("dB/dnu^2 at nu = 0", env["dB_dnu2_0"], 0.580, 5e-4, "not printed")
check("envelope: minimum over nu at nu = 0 for every s1^2 (max deviation)", env["envelope_max_dev"], 0.0, 1e-12, "sec. 5.3 (minimum over p at p = 0)")
d0 = np.load(DATA / "ell0_dense.npz")
nu, K, kB = d0["nu"], d0["K_std"], d0["k_B"]
check("number of nu values in ell0_dense.npz", len(nu), 189, 0, "not printed")
check("largest nu in ell0_dense.npz", nu.max(), 30.0, 0, "not printed")
m = nu <= 0.6
fitK = [np.polyval(np.polyfit(nu[m] ** 2, K[m], deg), -0.25) for deg in (3, 4, 5)]
fitB = [np.polyval(np.polyfit(nu[m] ** 2, kB[m], deg), -0.25) for deg in (3, 4, 5)]
check("k_B continued to nu = i/2 (degree-5 fit, nu <= 0.6)", fitB[2], 0.318313, 5e-7, "not printed (1/pi = 0.318310)")
check("  spread of the degree 3-5 fits", max(fitB) - min(fitB), 0.0, 1e-5, "not printed")
check("K_std continued to nu = i/2 (degree-5 fit, nu <= 0.6)", fitK[2], 0.159165, 5e-7, "not printed (1/2pi = 0.159155)")

# 3. leading order on the split curve (sec. 5.3)
lo = jload("leading_order.json")
for a, q in [("0.05", 0.1905), ("0.1", 0.2072), ("0.2", 0.2371), ("0.3", 0.2603), ("0.4", 0.2749)]:
    check(f"log g/N_f on the split curve at alpha = {a}", lo["logg_split_per_Nf"][a], q, 5e-5, "not printed")
check("log g/N_f at alpha = 1e-4 against log(2)/4 = 0.173287", lo["logg_split_per_Nf"]["0.0001"], 0.17329, 5e-5, "sec. 5.3 (alpha_k -> 0: N_f/4 zero modes, log 2 each)")
check("log g/N_f at half flux", lo["logg_half_flux_per_Nf"][0], 0.2799, 5e-5, "eq. (5.15) (0.279856)")
check("constant-mode stiffness of the split line at alpha = 1/4", lo["dF_dalpha_split_0.25"], 0.125, 5e-4, "not printed")

# 5. the relevant holonomy operator at half flux (sec. 5.3)
im = jload("imag_ell0.json")
t15 = [x for x in im["T_family"] if abs(x[0] - 15.0) < 1e-9][0]
check("Delta_0 on the T-family at 15 degrees", t15[2], 0.886, 5e-4, "not printed")
D0 = np.load(DATA / "delta0_map.npz")["D0"]
check("smallest Delta_0 on the stable region", np.nanmin(D0), 0.505, 5e-4, "sec. 5.3 (dimensions between 1/2 and 1)")
check("largest Delta_0 on the stable region", np.nanmax(D0), 1.0, 1e-12, "sec. 5.3 (dimensions between 1/2 and 1)")

# 6. ell != 0 table (inputs of V_1; not printed)
H = np.load(DATA / "ell_half_M40.npz")
H30 = np.load(DATA / "ell_half_M30.npz")
summ = jload("f1_summary.json")
tab = {1: (0.36445, 0.20529, 3.173e-1, 0.08387, 0.41624, -0.04507, 2.328e-1),
       2: (0.77040, 0.13377, 3.015e-2, 0.04688, 0.79518, -0.01596, 2.734e-2),
       4: (1.56535, 0.07532, 2.315e-3, 0.02428, 1.57753, -0.00464, 2.250e-3),
       24: (9.42341, 0.01324, 1.974e-6, 0.00409, 9.42545, -0.00014, 1.972e-6)}
cnum = [float(np.mean(H["c_contact"][l - 1][H["nu"] <= 8])) for l in range(1, 25)]
for l, (c, Rh, rho, kbb, kb, mm, r0) in tab.items():
    i = l - 1
    check(f"ell != 0 table, ell = {l}: c_ell", cnum[i], c, 5e-5, "not printed")
    check(f"ell != 0 table, ell = {l}: Rhat_ell", L.RH[i], Rh, 5e-6, "not printed")
    check(f"ell != 0 table, ell = {l}: rho_ell / quoted", L.RHO[i] / rho, 1.0, 2e-3, "not printed")
    check(f"ell != 0 table, ell = {l}: K_bb(0)", H["K_bb"][i][0], kbb, 5e-6, "not printed")
    check(f"ell != 0 table, ell = {l}: k_B(0)", H["k_B"][i][0], kb, 5e-6, "not printed")
    check(f"ell != 0 table, ell = {l}: m_ell(0)", H["c_mix"][i][0], mm, 5e-6, "not printed")
    check(f"ell != 0 table, ell = {l}: r_ell(0) / quoted", H["r"][i][0] / r0, 1.0, 2e-3, "not printed")
check("c_ell -> pi ell/8 + d/ell, fitted d", summ["dfit"], -0.0133, 5e-5, "not printed")
sel = H["nu"] <= 15.0
def wdiff(key, lmax):
    return max(float(np.max(np.abs(H[key][l][sel] / H30[key][l][sel] - 1))) for l in range(lmax))


check("windows M = 30 and 40: relative change of K_bb, k_B (ell <= 12, nu <= 15)", max(wdiff("K_bb", 12), wdiff("k_B", 12)),
      1e-3, 5e-4, "not printed")
check("windows M = 30 and 40: relative change of r_ell (ell <= 12, nu <= 15)", wdiff("r", 12), 1e-3, 5e-4, "not printed")
check("windows M = 30 and 40: relative change of K_bb, k_B (ell <= 24)", max(wdiff("K_bb", 24), wdiff("k_B", 24)), 1.7e-3,
      1e-4, "not printed")
check("windows M = 30 and 40: relative change of r_ell (ell <= 24)", wdiff("r", 24), 3e-3, 1e-4, "not printed")
check("windows M = 30 and 40: change of the mixing m_ell", float(np.max(np.abs(H["c_mix"] - H30["c_mix"]))), 0.0, 0,
      "not printed")

# 7. critical points of V_1 (sec. 5.3)
cp = jload("critical_points.json")
pts = sorted({(round(s[1], 6), round(s[2], 6)) for N in ("4", "6", "8") for s in cp[N]})
check("critical points for N_f = 4, 6, 8: distinct (s1^2, s2)", len(pts), 2, 0, "sec. 5.3")
check("  they are the balanced split (0, 0) and L[+-pi/2] (1, 1)", float(pts == [(0.0, 0.0), (1.0, 1.0)]), 1.0, 0, "sec. 5.3")

# 8. lines protected by symmetry (sec. 5.3)
pc = [r_ for r_ in jload("protected_Cpi.json") if r_["kind"] == "pair"]
gam = [4 * np.pi * r_["curv"] / r_["C"] for r_ in pc]
check("pair lines: smallest gamma", min(gam), 0.87, 5e-3, "not printed")
check("pair lines: largest gamma (balanced split)", max(gam), 2.90, 5e-3, "sec. 5.3 (1 + 2.90/N_f)")
check("pair lines: largest P", max(r_["P"] for r_ in pc), 0.15, 5e-3, "not printed")
check("pair lines: largest P + Q", max(r_["P"] + r_["Q"] for r_ in pc), 0.23, 5e-3, "not printed")
check("pair lines: largest |theta*| (deg)", max(abs(np.degrees(r_["theta"])) for r_ in pc), 17.0, 0.5, "not printed")

# 9. the kernels at ell = 0 and the T-family, from ell0_dense.npz (app. C.3, sec. 5.3)
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
T4 = np.array([[0.0, 0.23596, 0.35711, 0.13491, 0.37087, -0.76404], [0.2, 0.24713, 0.36314, 0.13154, 0.37867, -0.58346], [0.4, 0.27907, 0.38096, 0.12213, 0.4012, -0.24749], [0.6, 0.32782, 0.40978, 0.10851, 0.43633, 0.03099], [1.0, 0.45673, 0.49559, 0.07729, 0.53402, 0.37047], [2.0, 0.83251, 0.81191, 0.02563, 0.85813, 0.82877], [6.0, 2.37793, 2.3538, 0.00119, 2.37912, 2.37793]])   # nu, K_std, k_B, D, K_eff(L[+-pi/2]), K_eff({pi/2, -pi/2}), as quoted
iq = [int(np.argmin(np.abs(nu - x))) for x in T4[:, 0]]
check("ell = 0 table: largest deviation of K_std, k_B, D from ell0_dense.npz",
      max(np.max(np.abs(d0[k][iq] - T4[:, j])) for j, k in ((1, "K_std"), (2, "k_B"), (3, "D"))), 0.0, 5e-6, "app. C.3 (K_std(0) = 0.23596, K_E(0) = 0.35711)")
check("ell = 0 table: largest deviation of K_std + D and K_std - 1/cosh(pi nu)",
      max(np.max(np.abs(d0["K_std"][iq] + d0["D"][iq] - T4[:, 4])),
          np.max(np.abs(d0["K_std"][iq] - 1 / np.cosh(np.pi * nu[iq]) - T4[:, 5]))), 0.0, 1e-5, "not printed")
T5 = [(0, 0.23596, None), (15, 0.16897, None), (25, 0.05735, None), (30, -0.01404, 0.0978), (45, -0.26404, 0.3827), (60, -0.51404, 0.4975), (75, -0.69705, 0.5559), (90, -0.76404, 0.5741)]   # theta (deg), min over nu of K_eff, edge nu_0 of the negative band, as quoted
spline = CubicSpline(nu[nu <= 4] ** 2, d0["K_std"][nu <= 4])
dmin, dnu0 = [], []
for th, mn, n0 in T5:
    s2 = np.sin(np.radians(th)) ** 2
    dmin.append(abs(np.min(d0["K_std"] - s2 / np.cosh(np.pi * nu)) - mn))
    if n0 is not None:
        dnu0.append(abs(brentq(lambda x: spline(x * x) - s2 / np.cosh(np.pi * x), 1e-6, 2.0) - n0))
check("T-family table: largest deviation of min K_eff on the T-family", max(dmin), 0.0, 5e-6, "not printed")
check("T-family table: largest deviation of nu_0", max(dnu0), 0.0, 5e-5, "app. C.3 (0.574 at 90 degrees)")
check("theta_c of the T-family (deg)", np.degrees(np.arcsin(np.sqrt(d0["K_std"][0]))), 29.06, 5e-3, "sec. 5.3 (29.06 degrees)")

OUT.joinpath("check_stored_records.json").write_text(json.dumps(rec, indent=1) + "\n")
print(f"{len(rec) - len(failed)} of {len(rec)} checks passed")
sys.exit(1 if failed else 0)

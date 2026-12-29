"""Analysis of the S2 runs: h -> 0 profile, asymptotics, size of the kinetic/quartic terms, exceptional channel.
Writes data/solver/S2_summary.json and fig_S2_profile.png."""
import os, sys, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "2"
import numpy as np
from scipy.integrate import solve_ivp

from pathlib import Path
REPO = Path(__file__).resolve().parents[4]   # repository root
DATA = str(REPO / "computations" / "hyqed_defect_rg_20261025" / "data")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bdg_radial as br
import saddle as sd
from adar_piflux.hyqed_paired import saddle_amplitude, gap_function, gap_derivative

OUT = os.path.join(DATA, "solver")
R = {t: json.load(open(os.path.join(OUT, f"S2_{t}.json"))) for t in ("base", "h07", "h05", "boxIR", "boxUV", "H125", "kc35")}
s0 = saddle_amplitude()
Kc = (gap_function(s0) + s0 * gap_derivative(s0)) / (2 * np.pi)          # continuum constant-mode kernel
A_exact = 1 / (4 * np.pi ** 2)
nodes = np.array(R["base"]["nodes"])
hs = np.array([R[t]["lattice"]["h"] for t in ("base", "h07", "h05")])
S = np.array([R[t]["Sigma_nodes"] for t in ("base", "h07", "h05")])
lin = np.polyfit(hs, S, 1)[-1]
quad = np.polyfit(hs, S, 2)[-1]
err_h = np.abs(quad - lin)


def node_diff(t):
    n = np.array(R[t]["nodes"]); s = np.array(R[t]["Sigma_nodes"])
    out = np.zeros_like(nodes)
    for i, x in enumerate(nodes):
        j = np.argmin(abs(n - x))
        out[i] = s[j] - R["base"]["Sigma_nodes"][i] if abs(n[j] - x) < 1e-6 else np.nan
    return out


err_box = np.nanmax(np.abs(np.vstack([node_diff("boxIR"), node_diff("boxUV")])), axis=0)
err_H = np.abs(node_diff("H125"))
err_tot = err_h + np.nan_to_num(err_box) + np.nan_to_num(err_H)
Mr = np.exp(nodes)
# crossover point Sigma = s0/2 on the extrapolated profile (fine interpolation on the base lattice shape)
k = np.argmax(lin < 0.5 * s0)
rho_half = float(np.interp(0.5 * s0, lin[[k, k - 1]], nodes[[k, k - 1]]))
# UV: (s0 - Sigma)/(M r) -> s0/K ; IR: Sigma M r -> A
uv = (s0 - lin) / Mr
ir = lin * Mr

# ------------------------------------------------------------------ size of kinetic and quartic terms (first order)
# delta c = -J^{-1} g_tree with J the base Galerkin Jacobian; coefficient of M/y^2 and (M/y^2)(lambda4/y^2)
base = R["base"]
lat = br.Lattice(base["field"]["rho_a"] - base["pad_in"], base["field"]["rho_b"] + base["pad_out"], base["lattice"]["h"])
fg = sd.FieldGrid(lat, base["field"]["rho_a"], base["field"]["rho_b"], base["field"]["H"])
J = np.load(os.path.join(OUT, "S2_base_jac.npy"))
m_base = np.interp(lat.rho, nodes, np.array(base["Sigma_nodes"]))
pk = sd.Problem(lat, br.P_LINE, 0.0, M=0.0, y2=1.0, lam4=0.0, field=fg)
pq = sd.Problem(lat, br.P_LINE, 0.0, M=0.0, y2=1.0, lam4=1.0, field=fg)
g_kin = fg.B.T @ pk.tree_site_gradient(m_base)
g_q = fg.B.T @ (pq.tree_site_gradient(m_base) - pk.tree_site_gradient(m_base))
u_kin = np.linalg.solve(J, -g_kin)          # delta Sigma at the nodes per unit (M/y^2)
u_q = np.linalg.solve(J, -g_q)              # per unit (M/y^2)(lambda4/y^2)
inner = nodes[1:-1]
window = (inner > -6) & (inner < 4)

# ------------------------------------------------------------------ exceptional channel phase at low energy (continuum flow)
prof_rho = nodes
prof_S = lin


def theta_flow(E, rho_end):
    def rhs(t, y):
        Sg = np.interp(t, prof_rho, prof_S, left=prof_S[0], right=prof_S[-1] * np.exp(-(t - prof_rho[-1])))
        return [-2 * Sg * np.cos(y[0]) + 2 * E * np.exp(t)]
    s = solve_ivp(rhs, [prof_rho[0], rho_end], [1.5 * np.pi], rtol=1e-11, atol=1e-13, method="DOP853",
                  dense_output=True, max_step=0.02)
    return s


low_E = []
for E in (1e-2, 3e-3, 1e-3, 3e-4):
    rho_end = np.log(30.0 / E)
    s = theta_flow(E, rho_end)
    rr = np.linspace(rho_end - 1.0, rho_end, 50)
    chi = s.sol(rr)[0] - 1.5 * np.pi - 2 * E * np.exp(rr)
    chi_inf = float(np.mean(np.mod(chi + np.pi, 2 * np.pi) - np.pi))
    low_E.append({"E_over_M": E, "chi_inf": chi_inf, "pred_minus4A_E_log": -4 * A_exact * E * np.log(1 / E),
                  "ratio": chi_inf / (-4 * A_exact * E * np.log(1 / E))})

summary = {
    "units": "M = 1 (M = DNT lambda = (m_phi^2 - m_c^2)/y^2), rho = log(M r)",
    "continuum_s0": s0, "continuum_K_const": Kc, "A_exact_1_over_4pi2": A_exact,
    "nodes": nodes.tolist(), "Sigma_h0_linear": lin.tolist(), "Sigma_h0_quadratic": quad.tolist(),
    "error_h_extrapolation": err_h.tolist(), "error_box": np.nan_to_num(err_box).tolist(),
    "error_field_basis": np.nan_to_num(err_H).tolist(), "error_total": err_tot.tolist(),
    "Sigma_base_h0.1": base["Sigma_nodes"], "Sigma_h0.05": R["h05"]["Sigma_nodes"],
    "rho_half": rho_half, "Mr_half": float(np.exp(rho_half)),
    "UV_ratio_(s0-Sigma)/(Mr)": uv.tolist(), "UV_ratio_prediction_s0/K": s0 / Kc,
    "IR_Sigma_Mr": ir.tolist(), "IR_amplitude_lattice_A=-R0/2": [R[t]["conformal"]["A_pred"] for t in ("base", "h07", "h05")],
    "convergence": {t: {"h": R[t]["lattice"]["h"], "box": [R[t]["lattice"]["rho_min"], R[t]["lattice"]["rho_max"]],
                        "field": R[t]["field"], "s_lat": R[t]["conformal"]["s_lat"],
                        "galerkin_residual": R[t]["galerkin_residual_max"],
                        "pointwise_residual": R[t]["pointwise_residual_max_inside"],
                        "max_diff_vs_base": float(np.nanmax(np.abs(node_diff(t)[(nodes > -7.5) & (nodes < 6.5)])))
                        if t != "base" else 0.0,
                        "theta_exceptional_far": R[t]["exceptional_zero_energy"]["theta_at_far_end"]}
                    for t in R},
    "kinetic_first_order": {"nodes": inner.tolist(), "dSigma_per_M_over_y2": u_kin.tolist(),
                            "dSigma_times_Mr_window_minmax": [float((u_kin * np.exp(inner))[window].min()),
                                                              float((u_kin * np.exp(inner))[window].max())]},
    "quartic_first_order": {"dSigma_per_(M/y2)(lam4/y2)": u_q.tolist(),
                            "dSigma_times_Mr_window_minmax": [float((u_q * np.exp(inner))[window].min()),
                                                              float((u_q * np.exp(inner))[window].max())]},
    "exceptional_low_energy_continuum_flow": low_E,
    "current_and_charge": "exactly zero (derived): saddle Hamiltonian block diagonal in the two Majorana sectors; "
                          "current and charge density are inter-sector bilinears",
}
json.dump(summary, open(os.path.join(OUT, "S2_summary.json"), "w"), indent=1)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(nodes, lin, "k-", label="h -> 0")
for t, st in (("base", "--"), ("h05", ":")):
    ax[0].plot(nodes, R[t]["Sigma_nodes"], st, label=f"h = {R[t]['lattice']['h']}")
ax[0].axhline(s0, color="gray", lw=0.5)
ax[0].set_xlabel("log(M r)"); ax[0].set_ylabel("Sigma"); ax[0].legend()
ax[1].semilogy(nodes, lin, "k-", label="Sigma")
ax[1].semilogy(nodes, A_exact / Mr, "r--", label="1/(4 pi^2 M r)")
ax[1].semilogy(nodes, np.abs(s0 - lin), "b-", label="s0 - Sigma")
ax[1].semilogy(nodes, s0 / Kc * Mr, "b--", label="(s0/K) M r")
ax[1].set_ylim(1e-6, 1); ax[1].set_xlabel("log(M r)"); ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_S2_profile.png"), dpi=130)
print(json.dumps({k: summary[k] for k in ("rho_half", "Mr_half", "UV_ratio_prediction_s0/K")}, indent=1))
print("UV ratio first nodes", np.round(uv[:6], 4), " IR Sigma*Mr last nodes", np.round(ir[-6:], 6))
print("kinetic dSigma*Mr window", summary["kinetic_first_order"]["dSigma_times_Mr_window_minmax"],
      " quartic", summary["quartic_first_order"]["dSigma_times_Mr_window_minmax"])
print("low E", [(d["E_over_M"], round(d["chi_inf"], 7), round(d["ratio"], 4)) for d in low_E])
print("max total error", float(np.max(err_tot[(nodes > -8) & (nodes < 7)])))

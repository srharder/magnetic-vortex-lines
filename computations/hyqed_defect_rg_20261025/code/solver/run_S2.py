"""S2: paired line L_e (P boundary condition) in the HY window with only the mass term, units M = 1.
Gap equation (conformal units):  R_f + C Sigma + 2 M r Sigma = 0,  rho = log(M r).
usage: python run_S2.py TAG h H rho_a rho_b pad_in pad_out [kc_fac] [jac.npy]
Writes data/solver/S2_<TAG>.json (and S2_<TAG>_jac.npy)."""
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "2"
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

from pathlib import Path
REPO = Path(__file__).resolve().parents[4]   # repository root
DATA = str(REPO / "computations" / "hyqed_defect_rg_20261025" / "data")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bdg_radial as br
import saddle as sd

OUT = os.path.join(DATA, "solver")
tag = sys.argv[1]
h, H, ra, rb, pin, pout = map(float, sys.argv[2:8])
kc_fac = float(sys.argv[8]) if len(sys.argv) > 8 else 0.5
jac_file = sys.argv[9] if len(sys.argv) > 9 else None
t0 = time.time()
A_EST = 1 / (4 * np.pi ** 2)


def conformal_data(h, kc_fac):
    lat = br.Lattice(-12, 12, h, kc_fac=kc_fac)
    C = br.vacuum_counterterm(lat)
    def f(s):
        g = br.site_gradient(lat, s * np.ones(lat.N), br.P_LINE)
        return br.center_value(lat, br.conformal_density(lat, g)) + C * s
    s_lat = brentq(f, 0.25, 0.36, xtol=1e-12)
    ds = 1e-4
    K1 = 0.5 * (f(s_lat + ds) - f(s_lat - ds)) / (2 * ds)
    # one-point function of the pair operator on the Andreev line at Sigma = 0 (fixed t = +1)
    g0 = br.site_gradient(lat, np.zeros(lat.N), br.LineSpec([(1.0, ('fixed', 1.0))]))
    R0 = br.center_value(lat, br.conformal_density(lat, g0))
    return C, s_lat, K1, R0


C, s_lat, K1, R0 = conformal_data(h, kc_fac)
print(f"C={C:.8f} s_lat={s_lat:.10f} K1={K1:.6f} R0={R0:.8f}  ({time.time()-t0:.1f}s)", flush=True)

lat = br.Lattice(ra - pin, rb + pout, h, kc_fac=kc_fac)
fg = sd.FieldGrid(lat, ra, rb, H)
x = lat.rho
# background: UV  s(1 - e^rho/K),  IR  A e^{-rho} with A = -R0/2 (Andreev one-point function)
A_bg = -R0 / 2
bg = s_lat / (1 + np.exp(x) / K1 + (s_lat / A_bg - 1 / K1) * np.exp(2 * x) / (1 + np.exp(x)))
prob = sd.Problem(lat, br.P_LINE, C, M=1.0, field=fg, background=bg)
J = None
if jac_file and os.path.exists(jac_file):
    J0 = np.load(jac_file)
    if J0.shape == (fg.n, fg.n):
        J = J0
sol = prob.newton(np.zeros(fg.n), J=J, tol=1e-10, maxit=40, verbose=True)
np.save(os.path.join(OUT, f"S2_{tag}_jac.npy"), sol["J"])
m = sol["m"]
gt = sol["gt"]
Rloc = prob.local_residual(m, gt)
Rf = br.conformal_density(lat, sol["gf"])

# ------------------------------------------------------------------ exceptional channel at zero energy
kl = np.zeros(lat.N - 1)
i0, i1, f = br.zero_energy_solution(lat, kl, m, bc='std')
rho_l, th = br.boundary_phase(lat, i0, f)


def ode_theta(rho_grid, prof_rho, prof_S, theta0, E=0.0):
    def rhs(t, y):
        S = np.interp(t, prof_rho, prof_S)
        return [-2 * S * np.cos(y[0]) + 2 * E * np.exp(t)]
    s = solve_ivp(rhs, [rho_grid[0], rho_grid[-1]], [theta0], t_eval=rho_grid, rtol=1e-11, atol=1e-13,
                  method="DOP853")
    return s.y[0]


th_grid = np.linspace(x[0] + 0.5, x[-1] - 0.5, 200)
# continuum flow started off the fixed point to show its attraction
th_ode_fp = ode_theta(th_grid, x, m, 1.5 * np.pi)
th_ode_off = ode_theta(th_grid, x, m, 1.5 * np.pi + 0.3)

# ------------------------------------------------------------------ record
nodes = fg.nodes
Sn = np.interp(nodes, x, m)
inside = (x > ra + 0.5) & (x < rb - 0.5)
rec = dict(tag=tag, lattice=lat.info(), field=dict(rho_a=ra, rho_b=rb, H=H, unknowns=fg.n),
           pad_in=pin, pad_out=pout, kc_fac=kc_fac,
           conformal=dict(C=C, s_lat=s_lat, K_P_const_mode=K1, R0_andreev_onepoint=R0, A_pred=-R0 / 2),
           newton_hist=sol["hist"], gradient_calls=sol["calls"],
           galerkin_residual_max=float(np.abs(sol["r"]).max()),
           pointwise_residual_max_inside=float(np.abs(Rloc[inside]).max()),
           pointwise_residual_cellmean_max=float(max(abs(Rloc[(x >= a0) & (x < a0 + H)].mean())
                                                    for a0 in np.arange(ra + 0.5, rb - 0.5, H))),
           nodes=nodes.tolist(), Sigma_nodes=Sn.tolist(), SigmaMr_nodes=(Sn * np.exp(nodes)).tolist(),
           UV_slope_nodes=((s_lat - Sn) / np.exp(nodes)).tolist(),
           exceptional_zero_energy=dict(rho=rho_l[::10].tolist(), theta=th[::10].tolist(),
                                        theta_at_far_end=float(th[-50:].mean()),
                                        max_dev_from_3pi2=float(np.abs(th - 1.5 * np.pi).max())),
           ode_theta=dict(rho=th_grid.tolist(), from_fixed_point=th_ode_fp.tolist(), from_offset=th_ode_off.tolist()),
           current_charge="identically zero: the two Majorana sectors decouple, current and charge are inter-sector bilinears",
           runtime_s=time.time() - t0)
json.dump(rec, open(os.path.join(OUT, f"S2_{tag}.json"), "w"), indent=1)
print("done", tag, f"{time.time()-t0:.1f}s", "galerkin", rec["galerkin_residual_max"], "pointwise",
      rec["pointwise_residual_max_inside"], flush=True)

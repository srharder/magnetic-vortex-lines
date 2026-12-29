import sys, json, time, numpy as np
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]        # <repo>/computations/qed3_orbit_space_20261007/code/new/<file>.py
TOPIC = REPO / "computations" / "qed3_orbit_space_20261007" / "code"
DATA = REPO / "computations" / "qed3_orbit_space_20261007" / "data" / "data"
sys.path.insert(0, str(TOPIC / 'new'))
t0 = time.time(); import f1lib as L; print("load", round(time.time()-t0), "s")
S1 = np.linspace(0, 1, 101); S2 = np.linspace(0, 1, 101)
F = np.full((101, 101), np.nan); G1 = np.full_like(F, np.nan); G2 = np.full_like(F, np.nan); ST = np.zeros_like(F, dtype=bool)
Gp = np.array([L.Gp(s) for s in S1]); Gh = np.array([L.Gh(s) for s in S1]); dGp = np.array([L.dGp(s) for s in S1]); dGh = np.array([L.dGh(s) for s in S1])
for i, a in enumerate(S1):
    for j, b in enumerate(S2):
        if b < a - 1e-12: continue
        X = 1 - b*L.A_ + a*L.B_
        ST[i, j] = np.all(X > 0)
        if np.all(X > 0):
            F[i, j] = L.F0(a, b) + Gp[i] + Gh[i]
            g1, g2 = L.dF0(a, b); G1[i, j] = g1 + dGp[i] + dGh[i]; G2[i, j] = g2
print("sign checks on the stable region: max dF/ds2 =", np.nanmax(G2), " min dF/ds1sq =", np.nanmin(G1))
# along the boundary s2 = A0 + B0 s1sq (approached from inside) and the top edge
bd = []
for a in np.linspace(0, (1-L.A0)/L.B0, 60):
    b = (L.A0 + L.B0*a)*(1 - 1e-7)
    g1, g2 = L.grad(a, b); bd.append([a, b, L.f1(a, b), g1, g2, g1 + L.B0*g2])
bd = np.array(bd)
top = np.array([[a, L.f1(a, 1.0)] for a in np.linspace((1-L.A0)/L.B0 + 1e-9, 1, 30)])
print("boundary: min d/ds1sq along boundary =", bd[:, 5].min(), "; f1 at (0,A0) =", bd[0, 2], " at corner =", bd[-1, 2], " top edge range", top[:, 1].min(), top[:, 1].max())
g1, g2 = L.grad(1.0, 1.0)
out = {"f1_sym": L.f1(1, 1), "parts_sym": list(L.f1(1, 1, parts=True)[1]), "f1_T_threshold": float(bd[0, 2]),
       "grad_balanced": list(L.grad(0, 0)), "grad_sym": [g1, g2], "sum_sym": g1 + g2, "gamma_adj_times_Nf": -8*np.pi*(g1 + g2),
       "grad_T_threshold": [float(bd[0, 3]), float(bd[0, 4])], "min_boundary_derivative": float(bd[:, 5].min()),
       "min_dF_ds1sq": float(np.nanmin(G1)), "max_dF_ds2": float(np.nanmax(G2)), "A0": L.A0, "B0": L.B0,
       "Cpi_family": [[s, L.f1(s, s)] for s in np.linspace(0, 1, 11)], "T_family": [[s, L.f1(0, s)] for s in np.linspace(0, L.A0*(1-1e-9), 11)]}
print(json.dumps({k: v for k, v in out.items() if k not in ("Cpi_family", "T_family")}, indent=0, default=float))
np.savez(DATA / "f1_surface.npz", S1=S1, S2=S2, F=F, G1=G1, G2=G2, stable=ST, boundary=bd, top=top)
json.dump(out, open(DATA / "f1_results.json", "w"), indent=1, default=float)

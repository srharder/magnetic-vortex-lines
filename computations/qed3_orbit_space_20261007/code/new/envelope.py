"""Stability region at ell = 0: K_eff(nu) = K_std - s2/cosh(pi nu) + s1sq/(pi^2 lam k_B) > 0 for all nu >= 0
<=> s2 < h(s1sq) = min_nu cosh(pi nu) [K_std(nu) + s1sq/(pi^2 lam k_B(nu))]."""
import json, numpy as np
from scipy.interpolate import CubicSpline
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]        # <repo>/computations/qed3_orbit_space_20261007/code/new/<file>.py
TOPIC = REPO / "computations" / "qed3_orbit_space_20261007" / "code"
DATA = REPO / "computations" / "qed3_orbit_space_20261007" / "data" / "data"
d = np.load(DATA / "ell0_dense.npz"); nu, K, kB = d["nu"], d["K_std"], d["k_B"]
lam = 0.25 + nu**2
sel = nu <= 3.0
A = np.cosh(np.pi*nu)*K; B = np.cosh(np.pi*nu)/(np.pi**2*lam*kB)
# smooth interpolation in nu^2 for a refined minimum
csA = CubicSpline(nu[sel]**2, A[sel]); csB = CubicSpline(nu[sel]**2, B[sel])
x = np.linspace(0, 9, 90001)
res = []
for s in np.linspace(0, 1, 101):
    v = csA(x) + s*csB(x); i = int(np.argmin(v))
    res.append((s, float(v[i]), float(np.sqrt(x[i])), float(A[0] + s*B[0])))
res = np.array(res)
print("max |h - h(nu=0)|:", np.max(np.abs(res[:,1]-res[:,3])), " nu at min (max over s):", res[:,2].max())
print("A(0), B(0):", A[0], B[0], " dA/dnu^2(0), dB/dnu^2(0):", float(csA(0, 1)), float(csB(0, 1)))
s_meet = (1 - A[0])/B[0]
print("boundary s2 = A0 + B0 s1sq meets s2 = 1 at s1sq =", s_meet, "; meets s2 = s1sq (C_pi family) at s1sq =", A[0]/(1-B[0]) if B[0] < 1 else None)
json.dump({"A0": A[0], "B0": B[0], "s1sq_meet_s2_1": s_meet, "envelope_max_dev": float(np.max(np.abs(res[:,1]-res[:,3]))),
           "dA_dnu2_0": float(csA(0, 1)), "dB_dnu2_0": float(csB(0, 1))}, open(DATA / "envelope.json", "w"), indent=1)

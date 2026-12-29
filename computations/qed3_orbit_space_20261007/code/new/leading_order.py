"""Leading-order potential on the three strata of the orbit space (fermionic QED3, holonomy e^{2 pi i alpha}).
Per flavor: C_std(a) = (1-4a^2) tan(pi a)/8, C_alt(a) = C_std(a) + (a-1/2) tan(pi a)  (0<a<1/2).
Defect entropy per flavor on the split stratum: log g / N_f = 2 pi [ V_std(a) + f dV(a) ],
V_std(a) = Int_0^a C_std,  dV(a) = Int_a^{1/2} (1/2-x) tan(pi x) dx."""
import json, numpy as np
from scipy.integrate import quad
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]        # <repo>/computations/qed3_orbit_space_20261007/code/new/<file>.py
TOPIC = REPO / "computations" / "qed3_orbit_space_20261007" / "code"
DATA = REPO / "computations" / "qed3_orbit_space_20261007" / "data" / "data"
C_std = lambda a: (1-4*a*a)*np.tan(np.pi*a)/8
C_alt = lambda a: C_std(a) + (a-0.5)*np.tan(np.pi*a)
V_std = lambda a: quad(C_std, 0, a, epsabs=1e-14, epsrel=1e-13)[0]
dV = lambda a: quad(lambda x: (0.5-x)*np.tan(np.pi*x), a, 0.5, epsabs=1e-14, epsrel=1e-13)[0]
out = {}
# saddle fraction from the current condition (1-f) C_std + f C_alt = 0
for a in (0.05, 0.1, 0.25, 0.4, 0.49):
    f = -C_std(a)/(C_alt(a)-C_std(a)); out[f"f_saddle_{a}"] = [f, (1+2*a)/4]
out["dV0_vs_log2_over_2pi"] = [dV(0.0), np.log(2)/(2*np.pi)]
out["logg_half_flux_per_Nf"] = [2*np.pi*V_std(0.5), np.log(2)/4 + 7*1.2020569031595942/(8*np.pi**2)]
lg = {}
for a in (1e-4, 0.01, 0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.45, 0.49, 0.4999):
    f = (1+2*a)/4; lg[a] = 2*np.pi*(V_std(a) + f*dV(a))
out["logg_split_per_Nf"] = lg
out["log2_over_4"] = np.log(2)/4
# curvature of the potential along the split curve: d^2/da^2 at fixed f (holonomy stiffness, constant mode) = (1-f) C_std' + f C_alt'
h = 1e-6
for a in (0.1, 0.25, 0.4):
    f = (1+2*a)/4
    d = ((1-f)*(C_std(a+h)-C_std(a-h)) + f*(C_alt(a+h)-C_alt(a-h)))/(2*h)
    out[f"dF_dalpha_split_{a}"] = d
json.dump(out, open(DATA / "leading_order.json","w"), indent=1, default=float)
for k,v in out.items(): print(k, v)

"""Dense nu tables of the half-flux ell = 0 kernels K_std(nu), k_B(nu) (September code, Gauss grid) and checks."""
import sys, json, time, numpy as np
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]        # <repo>/computations/qed3_orbit_space_20261007/code/new/<file>.py
TOPIC = REPO / "computations" / "qed3_orbit_space_20261007" / "code"
DATA = REPO / "computations" / "qed3_orbit_space_20261007" / "data" / "data"
sys.path.insert(0, str(TOPIC / 'old'))
from fermion_kernel import HolonomyKernel
from coexact_block import CoexactKernel
NU = np.unique(np.round(np.concatenate([np.arange(0, 1.0, 0.01), np.arange(1.0, 3.0, 0.05), np.arange(3.0, 10.0, 0.25), np.arange(10.0, 30.01, 1.0)]), 4))
t0 = time.time()
h = HolonomyKernel(0.5, NU).evaluate(); c = CoexactKernel(0.5, NU).evaluate()
Kstd = np.array([h[p]["K_all_standard"] for p in NU]); kB = np.array([c[p]["k_B"] for p in NU])
lam = 0.25 + NU**2
D = 1/(np.pi**2*lam*kB) - 1/np.cosh(np.pi*NU)
np.savez(DATA / "ell0_dense.npz", nu=NU, K_std=Kstd, k_B=kB, D=D)
print(f"{len(NU)} nu values in {time.time()-t0:.0f}s")
print("min K_std, k_B, D:", Kstd.min(), kB.min(), D.min(), " D at nu_max:", D[-1])
print("flat ratios K_std/(pi nu/8), k_B/(pi nu/8) at nu=5,10,20,30:", [(float(n), round(Kstd[i]/(np.pi*np.sqrt(lam[i])/8), 5), round(kB[i]/(np.pi*np.sqrt(lam[i])/8), 5)) for i, n in enumerate(NU) if n in (5.0, 10.0, 20.0, 30.0)])
print("K_std(0), k_B(0), D(0):", Kstd[0], kB[0], D[0])

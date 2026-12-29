"""Shared paths and the stored photon kernels of the balanced line {0,pi} of QED3 (half flux, leading order, per flavor)."""
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline

REPO = Path(__file__).resolve().parents[3]
COMP = REPO / "computations"
OUT = COMP / "kondo_photon_20261215" / "data"
ORBIT = COMP / "qed3_orbit_space_20261007" / "data" / "data"


# Holonomy kernel K_std(nu) and electric kernel k_B(nu) at circle momentum 0, with their flat-space growth beyond the table
def zero_momentum_kernels():
    d = np.load(ORBIT / "ell0_dense.npz")
    nu, k_std, k_b = d["nu"], d["K_std"], d["k_B"]
    keep = nu <= 20
    nu, k_std, k_b = nu[keep], k_std[keep], k_b[keep]
    flat = np.pi / 8 * np.sqrt(0.25 + nu**2)
    s1, s2 = CubicSpline(nu, k_std / flat), CubicSpline(nu, k_b / flat)

    def evaluate(x, spline):
        x = np.abs(np.asarray(x, float))
        return np.pi / 8 * np.sqrt(0.25 + x**2) * spline(np.minimum(x, 20.0))
    return (lambda x: evaluate(x, s1)), (lambda x: evaluate(x, s2))


# Write one result file
def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, indent=1, default=float) + "\n")

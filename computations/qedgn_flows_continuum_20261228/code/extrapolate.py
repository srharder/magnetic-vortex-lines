"""Extrapolate the flows of flows.py in h^2 on the grid h = 1/4 and compare with the stored profiles; writes ../data/flows_continuum.npz.
The condensate branch uses h = 1/8 and 1/16, the other flows h = 1/4 and 1/8."""
import os
import sys
import numpy as np
from scipy.interpolate import CubicSpline
import flows as f
DATA = os.path.join(f.HERE, "..", "data")
out = {}
for name, (stored, lam, _, _) in f.CASES.items():
    pair = (0.125, 0.0625) if name == "condensate_0.01" and "--quick" not in sys.argv else (0.25, 0.125)
    c, d = [np.load(os.path.join(DATA, "%s_h%g_K24.npz" % (name, h))) for h in pair]
    x, Y = c["x"], (4 * d["Y"][:, ::2] - c["Y"]) / 3
    old = np.load(os.path.join(f.OLD, "data", stored))
    shift = abs(CubicSpline(x, Y, axis=1)(old["x"]) - old["Y"]).max(1)
    print("%-16s" % name, "stored:", f.summary(old["x"], old["Y"], lam), "| new:", f.summary(x, Y, lam), "| largest change of a, Sigma, U:", shift.round(4),
          "| h step", abs(d["Y"][:, ::2] - c["Y"]).max().round(5))
    out[name + "_x"], out[name + "_Y"] = x, Y
np.savez_compressed(os.path.join(DATA, "flows_continuum.npz"), **out)

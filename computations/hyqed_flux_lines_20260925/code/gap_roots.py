#!/usr/bin/env python3
"""Gap function of the paired half-flux line (critical subtraction) and its roots for k alternate real channels per pair:
g_p(d) = g(d) + p cot(pi d),  p = k/4,  g(d) = d - int_0^inf dl l/sqrt(l^2+d^2) [coth(pi l) coth(pi sqrt(l^2+d^2)) - 1]."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

def g(d):
    f = lambda l: l / np.sqrt(l * l + d * d) * (1 / np.tanh(np.pi * l) / np.tanh(np.pi * np.sqrt(l * l + d * d)) - 1)
    val, err = quad(f, 0, 60, limit=400, epsabs=1e-13, epsrel=1e-13)
    return d - val

def gp(d, p):
    return g(d) + p / np.tan(np.pi * d)

for k in (0, 1, 2):
    p = k / 4
    xs = np.linspace(0.02, 0.49, 48); vals = [gp(x, p) for x in xs]
    roots = []
    for x0, x1, v0, v1 in zip(xs[:-1], xs[1:], vals[:-1], vals[1:]):
        if v0 * v1 < 0:
            roots.append(brentq(lambda x: gp(x, p), x0, x1, xtol=1e-14))
    print(f"k={k} (p={p}): sign changes on (0.02,0.49): {len(roots)}  roots {roots}   g_p(0.05)={gp(0.05,p):+.5f} g_p(0.49)={gp(0.49,p):+.5f}")
print("reference: d_0 = 0.3135855776965633, d_1 = 0.20844295060733584")

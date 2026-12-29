"""Step 3. Dimensions of the SO(2N)-singlet line operators carried by the photon on the Kondo line: zeros of the holonomy and
electric kernels at imaginary nu = i y, Delta = 1/2 + y (circle momentum 0, balanced kernels, which step 1 shows are those
of the paired line)."""
import sys
import numpy as np
from scipy.optimize import brentq
from scipy.special import gamma, hyp2f1
from common import COMP, save

sys.path.insert(0, str(COMP / "qed3_orbit_space_20261007" / "code" / "old"))
import ell_kernels as ek

U, SH, CH = ek.U, ek.SH, ek.CH
ch = ek.Channels()


# Legendre function P_{-1/2+y}(cosh u) on the grid
def legendre(y):
    return hyp2f1(0.5 - y, 0.5 + y, 1.0, -SH**2)


# Sum over channels with the 1/k^2, 1/k^4 tail fitted and added
def channel_sum(values):
    ks = np.arange(1, ek.K_MAX + 1)
    tail = ek.channel_tail(values[-12:], ks[-12:])
    return 2 * (np.sum(values) + tail)


bubble0 = 2 / (4 * np.pi)**2 / (SH * CH)**2
bubbles = [2 * ch.products(k, k)[0] for k in range(1, ek.K_MAX + 1)]
# The kappa = 0 potential is -(1/4 pi^2) [-log(1-w)], w = sech^2(u/2).  Its first three powers of w are transformed in closed
# form, int w^s P = 4 pi Gamma(s-1/2+y) Gamma(s-1/2-y) / Gamma(s)^2, which continues the kernel beyond y = 1/2.
WW = 1 / CH**2
log_rest = np.where(WW < 1e-3, WW**4 / 4 + WW**5 / 5, -np.log(np.maximum(np.tanh(U / 2)**2, 1e-300)) - WW - WW**2 / 2 - WW**3 / 3)
pot0 = -log_rest / (4 * np.pi**2)


# Closed-form part of the kappa = 0 electric kernel; (1/4 - y^2) cancels the pole of the first power at y = 1/2
def electric_closed(y):
    first = 4 * np.pi * gamma(1.5 - y) * gamma(1.5 + y)          # (1/4 - y^2) Gamma(1/2+y) Gamma(1/2-y) = Gamma(3/2+y) Gamma(3/2-y)
    higher = sum(4 * np.pi * gamma(s - 0.5 + y) * gamma(s - 0.5 - y) / gamma(s)**2 / s for s in (2, 3))
    return (first + (0.25 - y * y) * higher) / (4 * np.pi**2)


pots = [ek.tail_integral(-np.sinh(U) * b) for b in bubbles]


# Holonomy kernel at nu = i y
def holonomy(y):
    p = legendre(y) - 1
    f = lambda b: -2 * np.pi * ek.integrate(np.sinh(U) * b * p)
    return 1 / (2 * np.pi) + f(bubble0) + channel_sum(np.array([f(b) for b in bubbles]))


# Electric kernel at nu = i y
def electric(y):
    p = legendre(y)
    f = lambda pot: -(0.25 - y * y) * 2 * np.pi * ek.integrate(np.sinh(U) * pot * p)
    return electric_closed(y) + f(pot0) + channel_sum(np.array([f(q) for q in pots]))


ys = np.array([1e-3, 0.1, 0.2, 0.3, 0.4, 0.49, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.36, 1.4, 1.44])
hol, ele = np.array([holonomy(y) for y in ys]), np.array([electric(y) for y in ys])
for y, a, b in zip(ys, hol, ele):
    print(f"Delta={0.5 + y:.2f}  holonomy kernel {a:+.6f}   electric kernel {b:+.6f}")
zeros = {}
for name, vals, fun in (("holonomy", hol, holonomy), ("electric", ele, electric)):
    found = []
    for i in range(len(ys) - 1):
        if vals[i] * vals[i + 1] < 0:
            found.append(0.5 + brentq(fun, ys[i], ys[i + 1], xtol=1e-9))
    zeros[name] = found
print("zeros (Delta):", zeros)
save("step3_line_operators.json", dict(Delta=(0.5 + ys).tolist(), holonomy=hol.tolist(), electric=ele.tolist(), zeros=zeros))

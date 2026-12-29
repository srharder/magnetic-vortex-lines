"""Stage B1': eta of the singular channel on the pierced sphere with a tail correction: levels from the spline of
F(E) = 2 arg(u + i w)(pi; E) for |E| < 120, smooth cutoffs delta = 0.8, 0.4, 0.2 and quadratic Richardson.
Compared with the derived eta = 1 - th'/pi (0 < th' < 2 pi).  Uses F_point of stage_b_sphere.py (copied).
Output: ../data/stage_b_eta.json"""
import json, os
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data')


def rhs(th, y, E):
    u, w = y
    k = 0.25 / np.tan(th / 2)          # (1/2 - (1 - cos th)/4)/sin th
    return [k * u - E * w, -k * w + E * u]


def F_point(E, th0=1e-7):
    s = solve_ivp(rhs, [th0, np.pi], [th0 ** 0.5, E * th0 ** 1.5 / 2], args=(E,), method='DOP853', rtol=1e-11,
                  atol=1e-13, dense_output=True, max_step=0.01)
    u, w = s.sol(np.linspace(th0, np.pi, 6000))
    return 2 * np.unwrap(np.arctan2(w, u))[-1]


Eg = np.linspace(0, 120.5, 2411)
Fp = np.array([F_point(E) for E in Eg])
odd = float(abs(F_point(-7.3) + F_point(7.3)))
Fs = CubicSpline(np.concatenate([-Eg[:0:-1], Eg]), np.concatenate([-Fp[:0:-1], Fp]))
out = dict(F_odd_check=odd, F_minus_2piE={f'{E}': float(Fs(E) - 2 * np.pi * E) for E in (5, 20, 60, 120)}, cases=[])
Eall = np.concatenate([-Eg[:0:-1], Eg]); Fall = Fs(Eall)
for thp in (0.25 * np.pi, 0.5 * np.pi, np.pi, 1.5 * np.pi, 1.9 * np.pi):
    lv = []
    for n in range(-130, 131):
        d = Fall - (thp + 2 * np.pi * n)
        for i in np.where(d[:-1] * d[1:] < 0)[0]:
            lv.append(brentq(lambda E: Fs(E) - thp - 2 * np.pi * n, Eall[i], Eall[i + 1], xtol=1e-13))
    lv = np.array(sorted(lv))
    ds = (0.8, 0.4, 0.2)
    v = [float(np.sum(np.sign(lv) * np.exp(-d * np.abs(lv)))) for d in ds]
    rich = (8 * v[2] - 6 * v[1] + v[0]) / 3          # removes O(delta) and O(delta^2)
    out['cases'].append(dict(theta_prime=thp, eta_delta=v, eta_richardson=rich, eta_derived=1 - thp / np.pi))
    print(out['cases'][-1], flush=True)
json.dump(out, open(os.path.join(DATA, 'stage_b_eta.json'), 'w'), indent=1)

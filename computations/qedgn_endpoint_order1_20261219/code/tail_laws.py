"""Fits of the GNQED_3 matched curve with several tail laws, written independently of limits.py.

Only the layout of the tables is shared (tables.json: sum the azimuthal
sectors, 'core' for M < 2 and 'both' for M >= 2, subtract DD/2 and the signed counterterm).
The taper, the moments, the inner and angular limits and every fit are written again here.

Run:  python gn.py <folder with tables.npz>
"""
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

FOLDER = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / 'data/primary')
table = np.load(FOLDER + '/tables.npz')
cutoffs, shoulders = table['LS'], table['shoulders']
FIT_START = {0.0: 6.5, 0.15: 8.0, 0.30: 9.5, 0.50: 14.0}
SLOW_POWER = 0.909   # scalar zero 1.909 of the straight-line kernel, minus one


def taper(s, shoulder):
    """Taper W_x(s): one below the shoulder, zero above one, smooth between."""
    if s <= shoulder:
        return 1.0
    if s >= 1.0:
        return 0.0
    t = (s - shoulder) / (1.0 - shoulder)
    exponent = 1.0 / (1.0 - t) - 1.0 / t
    return 0.0 if exponent > 700 else 1.0 / (1.0 + np.exp(exponent))


def tail_integral(shoulder, power, with_log):
    """int_0^inf (1 - W_x(u^2)) u^(-1-k) [log u] du, the weight of a tail p^(-1-k) [log p]."""
    weight = (lambda u: np.log(u)) if with_log else (lambda u: 1.0)
    inner, _ = quad(lambda u: (1.0 - taper(u * u, shoulder)) * u ** (-1.0 - power) * weight(u),
                    np.sqrt(shoulder), 1.0, limit=200)
    return inner + (1.0 / power ** 2 if with_log else 1.0 / power)


def growing_log_offset(shoulder):
    """h_x = int_0^1 (W_x(u^2) - 1) du / u, the constant that goes with a growing log L."""
    value, _ = quad(lambda u: (taper(u * u, shoulder) - 1.0) / u, np.sqrt(shoulder), 1.0, limit=200)
    return value


def power_basis(power):
    """Basis function m_k(x) / L^k."""
    weights = {x: tail_integral(x, power, False) for x in FIT_START}
    return lambda x, c: weights[x] / c ** power


def log_power_basis(power):
    """Basis function (m_k(x) log L + n_k(x)) / L^k, the tail p^(-1-k) log p."""
    plain = {x: tail_integral(x, power, False) for x in FIT_START}
    logged = {x: tail_integral(x, power, True) for x in FIT_START}
    return lambda x, c: (plain[x] * np.log(c) + logged[x]) / c ** power


def growing_log_basis():
    """Basis function log L + h_x, a logarithm that does not decay."""
    offsets = {x: growing_log_offset(x) for x in FIT_START}
    return lambda x, c: np.log(c) + offsets[x]


def sector_sum(tag, loop, g, name='base', points=5, low_m='core'):
    """Sum over azimuthal sectors of one geometry: [trace, shoulder, L]."""
    low = table[':'.join([low_m, name, str(points), tag, loop, 'g%d' % g])][0:2]
    high = table[':'.join(['both', name, str(points), tag, loop, 'g%d' % g])][2:min(16, g + 1)]
    return np.concatenate([low, high]).sum(axis=0)


def matched(loop, g, tag='GN9', **options):
    """Matched curve D1 - DD/2 minus the signed counterterm (the empty sphere is zero)."""
    return (sector_sum(tag, loop, g, **options) - 0.5 * sector_sum('DD', loop, g, **options)
            - table['CT:' + tag])


def inner_curve(g, tag='GN9', **options):
    """Inner central curve X = R56 + 0.93169163435 (R56 - R48)."""
    r56, r48 = matched('R56', g, tag, **options), matched('R48', g, tag, **options)
    return r56 + 0.93169163435 * (r56 - r48)


def fit_rows(low=8.0, high=16.0):
    """Rows (shoulder index, L index) of a window, respecting each shoulder's first row."""
    return [(si, li) for si, x in enumerate(shoulders) for li, c in enumerate(cutoffs)
            if max(low, FIT_START[float(x)]) <= c <= high]


def angular_power(tag='GN9'):
    """Power p of the angular tail, trained on R36 at g = 12, 16, 20, trace A, 6.5 <= L <= 12."""
    rows = fit_rows(6.5, 12.0)
    a, b, c = [np.array([matched('R36', g, tag)[0][si, li] for si, li in rows]) for g in (12, 16, 20)]
    ratio = lambda p: (16.0 ** -p - 20.0 ** -p) / (12.0 ** -p - 16.0 ** -p)
    best = minimize_scalar(lambda p: np.sum((c - b - ratio(p) * (b - a)) ** 2), bounds=(0.5, 4.0),
                           method='bounded', options={'xatol': 1e-10})
    return best.x


def central_curve(trace, tag='GN9', power=None, **options):
    """Inner curve extrapolated in the angular ceiling from g = 24 and 28."""
    p = angular_power(tag) if power is None else power
    y24, y28 = inner_curve(24, tag, **options)[trace], inner_curve(28, tag, **options)[trace]
    return y28 + 28.0 ** -p / (24.0 ** -p - 28.0 ** -p) * (y28 - y24)


def fit(curve, rows, basis, fixed=None):
    """Least squares with a shared intercept; 'fixed' is a term subtracted with a known coefficient."""
    design = np.array([[1.0] + [f(float(shoulders[si]), cutoffs[li]) for f in basis] for si, li in rows])
    values = np.array([curve[si, li] for si, li in rows])
    if fixed is not None:
        values = values - np.array([fixed(float(shoulders[si]), cutoffs[li]) for si, li in rows])
    solution, *_ = np.linalg.lstsq(design, values, rcond=None)
    return solution, np.sqrt(np.mean((values - design @ solution) ** 2))


def prediction_error(curve, basis, train_high=14.0):
    """Train on 8 <= L <= train_high, return the RMS error on the later rows up to 16."""
    solution, _ = fit(curve, fit_rows(8.0, train_high), basis)
    later = [(si, li) for si, li in fit_rows(train_high + 0.25, 16.0)]
    design = np.array([[1.0] + [f(float(shoulders[si]), cutoffs[li]) for f in basis] for si, li in later])
    values = np.array([curve[si, li] for si, li in later])
    return np.sqrt(np.mean((values - design @ solution) ** 2))


M1, M3, MS = power_basis(1.0), power_basis(3.0), power_basis(SLOW_POWER)
B, H = log_power_basis(1.0), growing_log_basis()
LAWS = {'M1,M3 (planned)': [M1, M3], 'M1,B': [M1, B], 'Ms,B': [MS, B], 'Ms,M1': [MS, M1],
        'Ms,M1,B': [MS, M1, B], 'M1,B,M3': [M1, B, M3], 'M1,M2': [M1, power_basis(2.0)]}
WINDOWS = [(8.0, 16.0), (6.5, 12.0), (8.0, 14.0), (10.0, 16.0), (12.0, 16.0)]

if __name__ == '__main__':
    p = angular_power()
    print(f'angular power p = {p:.6f} (at the boundary if 4)')
    for trace, name in enumerate('AB'):
        curve = central_curve(trace)
        print(f'--- trace {name}: finite values, shoulder 0.50, L = 14, 15, 16: '
              + ', '.join(f'{curve[3, list(cutoffs).index(c)]:.8f}' for c in (14.0, 15.0, 16.0)))
        print('   law                    ' + '  '.join(f'{lo:g}-{hi:g}'.rjust(10) for lo, hi in WINDOWS)
              + '    rms(8-16)  predict(14->16)')
        for label, basis in LAWS.items():
            intercepts = [fit(curve, fit_rows(lo, hi), basis)[0][0] for lo, hi in WINDOWS]
            rms = fit(curve, fit_rows(), basis)[1]
            print(f'   {label:22s} ' + '  '.join(f'{v:+10.6f}' for v in intercepts)
                  + f'    {rms:.1e}    {prediction_error(curve, basis):.1e}')
        print('   a growing logarithm added to each law (its coefficient, 8-16 and 10-16):')
        for label in ('M1,M3 (planned)', 'M1,B', 'Ms,M1'):
            basis = [H] + LAWS[label]
            wide, late = fit(curve, fit_rows(), basis), fit(curve, fit_rows(10.0, 16.0), basis)
            print(f'   {label:22s} log coefficient {wide[0][1]:+.5f} / {late[0][1]:+.5f}'
                  f'   intercept {wide[0][0]:+.4f} / {late[0][0]:+.4f}   rms {wide[1]:.1e}')

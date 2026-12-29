#!/usr/bin/env python3
"""Numbers of the radial flows (screening radii, regulator and box checks, scaling identity), computed from the saved saddles.

Conventions (lambda = 1 unless stated): rho = log(lambda r); a = a_theta; Sigma = r^2 sigma;
f12 = e^{-2 rho} da/drho; flux per e-fold in units of pi: -2 da/drho = -2 r^2 f12;
Ampere law per flavor: -(1/lambda) d f12/dr = J_theta (orthonormal azimuthal component).
Energies are per unit line length and per flavor, in units of lambda.
"""
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[3] / 'computations' / 'uv_vortex_line_20261022' / 'data'


def load(name):
    return json.load(open(OUT / f'saddle_{name}.json'))


def nodes(rec):
    return np.array(rec['field_nodes']), np.array(rec['a_nodes']), np.array(rec['sigma_nodes'])


def crossing(rho, y, level):
    """First rho where y crosses level (linear interpolation)."""
    s = np.sign(y - level)
    i = np.where(s[:-1] * s[1:] <= 0)[0]
    if i.size == 0:
        return None
    i = i[0]
    return float(rho[i] + (level - y[i]) * (rho[i + 1] - rho[i]) / (y[i + 1] - y[i]))


def virial(R, rec):
    sym = R['symmetric']
    if sym is None:
        return dict(dE=rec.get('action_minus_symmetric'), E_maxwell=rec['action_maxwell'], symmetric_missing=True)
    dEm = rec['action_matter'] - sym['action_matter']
    EM = rec['action_maxwell']
    Eq = rec['action_quartic'] - sym['action_quartic']
    return dict(dE=rec['action_minus_symmetric'], dE_matter=dEm, E_maxwell=EM, dE_quartic=Eq,
                residual=dEm + 2 * (EM + Eq), rel_residual=(dEm + 2 * (EM + Eq)) / abs(dEm))


def profile_numbers(rec, lam=1.0, alpha=0.5):
    rho, a, S = nodes(rec)
    x = rho + np.log(lam)                     # log(lambda r)
    out = {}
    out['a_out'] = float(a[-1])
    out['n_negative'] = rec['n_negative']
    out['lowest_eigenvalues'] = [float(v) for v in rec['reduced_hessian'][:3]]
    target = alpha / 2 if a[-1] < alpha else (1 + alpha) / 2
    rs = crossing(x, a, target)
    out['lam_r_half'] = float(np.exp(rs)) if rs is not None else None
    # flux per e-fold in units of pi, on midpoints
    xm = 0.5 * (x[1:] + x[:-1]); da = np.diff(a) / np.diff(x)
    w = -2 * da * np.sign(alpha - a[-1]) if a[-1] != alpha else -2 * da
    k = int(np.argmax(w))
    out['flux_peak_value'] = float(w[k]); out['flux_peak_lam_r'] = float(np.exp(xm[k]))
    half = w >= w[k] / 2
    idx = np.where(half)[0]
    out['flux_fwhm_efolds'] = float(xm[idx[-1]] - xm[idx[0]])
    out['flux_total_over_pi'] = float(np.trapezoid(w, xm))
    # magnetic field and current (physical units, lambda scaling restored)
    B = np.exp(-2 * xm) * da * lam ** 2
    out['f12_core_over_lam2'] = float(np.exp(-2 * xm[0]) * da[0])
    Bn = np.interp(x, xm, B / lam ** 2)
    J = -np.exp(-x) * np.gradient(Bn, x)     # lambda r units: J/lambda^2
    r2J = -J * np.exp(2 * x)                  # -(lambda r)^2 J_theta/lambda^2 = -r^2 J_theta
    m = (x > -2) & (x < 10)
    kk = int(np.argmax(r2J[m]))
    out['current_peak_minus_r2J'] = float(r2J[m][kk]); out['current_peak_lam_r'] = float(np.exp(x[m][kk]))
    # UV coefficient c in 1/2 - a = c (lambda r)^2, local exponent
    for xr in (-3.0, -2.0, -1.0):
        j = int(np.argmin(abs(x - xr)))
        out[f'uv_coeff_at_{xr:+.0f}'] = float(abs(alpha - a[j]) / np.exp(2 * x[j]))
    j1, j2 = int(np.argmin(abs(x + 2.4))), int(np.argmin(abs(x + 1.6)))
    out['uv_local_exponent_rho-2'] = float(np.log(abs(alpha - a[j2]) / abs(alpha - a[j1])) / (x[j2] - x[j1]))
    # IR exponents of a (or 1 - a) and Sigma, fitted on 8 <= log(lambda r) <= 12
    dev = a if a[-1] < alpha else 1 - a
    mir = (x >= 8) & (x <= 12) & (dev > 0)
    out['ir_exponent_a'] = float(-np.polyfit(x[mir], np.log(dev[mir]), 1)[0])
    ms = (x >= 8) & (x <= 12) & (np.abs(S) > 0)
    out['ir_exponent_Sigma'] = float(-np.polyfit(x[ms], np.log(np.abs(S[ms])), 1)[0])
    out['Sigma_min'] = float(S.min()); out['Sigma_core'] = float(S[0])
    out['crossings_of_half'] = int(np.sum(np.diff(np.sign(a[1:] - 0.5)) != 0))
    out['a_max'] = float(a.max()); out['a_max_lam_r'] = float(np.exp(x[int(np.argmax(a))]))
    return out


res = {}
M = load('main_l1')
res['main'] = {**profile_numbers(M['screened'][0]), **virial(M, M['screened'][0])}
res['main_mirror'] = {**profile_numbers(M['screened'][1]), **virial(M, M['screened'][1])}
res['main']['symmetric_n_negative'] = M['symmetric']['n_negative']
res['main']['symmetric_eigenvalues'] = [float(v) for v in M['symmetric']['reduced_hessian'][:5]]
res['main']['Sigma_star_lattice'] = M['meta']['sigma_star_lattice']
for name in ['sites36', 'sites48', 'h0.1', 'box_outer18', 'box_core-2', 'box_pad8']:
    R = load(name)
    res[name] = {**profile_numbers(R['screened'][0]), **virial(R, R['screened'][0])}
# scaling check: lambda = e^2 with a box shifted by -2 in rho
R = load('scale_le2_shifted')
lam2 = R['meta']['lam']
res['scale_le2_shifted'] = {**profile_numbers(R['screened'][0], lam=lam2), **virial(R, R['screened'][0]), 'lam': lam2}
res['scale_le2_shifted']['dE_ratio_to_main'] = R['screened'][0]['action_minus_symmetric'] / M['screened'][0]['action_minus_symmetric']
rr, aa, _ = nodes(R['screened'][0]); r0, a0, _ = nodes(M['screened'][0])
xx = rr + np.log(lam2); mm = (xx > r0[0] + 0.5) & (xx < r0[-1] - 0.5)
res['scale_le2_shifted']['max_profile_difference'] = float(np.max(np.abs(aa[mm] - np.interp(xx[mm], r0, a0))))
# first excited screened saddle (n = 1), from the lambda = e^2 run
R = load('scale_le2')
lam2 = R['meta']['lam']
rec = [s for s in R['screened'] if s['n_negative'] == 1][0]
res['excited_n1'] = {**profile_numbers(rec, lam=lam2), **virial(R, rec), 'lam': lam2,
                     'dE_in_units_of_lambda': rec['action_minus_symmetric'] / lam2}
# second excited saddle (outer 14 box, not fully screened)
T = json.load(open(OUT / 'tower_seeded_outer14.json'))
res['tower_outer14_keys'] = list(T.keys()) if isinstance(T, dict) else str(type(T))
# finite quartic
for name in ['u_10lam', 'u_eq_lam', 'u_0.1lam']:
    R = load(name)
    res[name] = {**profile_numbers(R['screened'][0]), **virial(R, R['screened'][0]),
                 'u': R['meta']['u'], 'symmetric_n_negative': (R['symmetric'] or {}).get('n_negative')}
# generic holonomy
for name in ['alpha0.4', 'alpha0.3']:
    R = load(name)
    al = R['meta']['alpha']
    res[name] = {**profile_numbers(R['screened'][0], alpha=al), **virial(R, R['screened'][0]),
                 'alpha': al, 'core_sigma': R['meta']['core_sigma'], 'n_screened_found': len(R['screened'])}
# C-symmetric saddle in boxes of growing size
S = json.load(open(OUT / 'symmetric_box_scan.json'))
res['symmetric_box_scan'] = S
json.dump(res, open(OUT / 'note_numbers.json', 'w'), indent=1)
print(json.dumps(res, indent=1)[:200])

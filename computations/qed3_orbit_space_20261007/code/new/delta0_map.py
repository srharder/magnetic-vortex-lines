"""Dimension Delta0 = 1/2 + y0 of the current-changing holonomy operator on the stable region of the moment plane,
from the zero of K_eff(i y), and a summary of the C_pi-protected pair lines."""
import json, numpy as np, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]        # <repo>/computations/qed3_orbit_space_20261007/code/new/<file>.py
TOPIC = REPO / "computations" / "qed3_orbit_space_20261007" / "code"
DATA = REPO / "computations" / "qed3_orbit_space_20261007" / "data" / "data"
sys.path.insert(0, str(TOPIC / 'new'))
exec(open(TOPIC / 'new' / 'imag_ell0.py').read().split("out = {")[0])   # fits, Keff, y0 (fit (0.8, 4))
A0, B0 = 0.23596007274063982, 1.134914142902007
n = 121
S1 = np.linspace(0, 1, n); S2 = np.linspace(0, 1, n)
D0 = np.full((n, n), np.nan)
for i, a in enumerate(S1):
    for j, b in enumerate(S2):
        if b < a - 1e-12 or b >= A0 + B0*a: continue
        if b - a < 1e-9: D0[i, j] = 1.0; continue
        z = y0(a, b); D0[i, j] = np.nan if z is None else 0.5 + z
np.savez(DATA / 'delta0_map.npz', S1sq=S1, S2=S2, D0=D0)
print('Delta0 range on stable region:', np.nanmin(D0), np.nanmax(D0))
for a, b in [(0, 0.1), (0, 0.2), (0.2, 0.4), (0.5, 0.7), (0.7, 0.9), (0.9, 0.95)]:
    z = y0(a, b); print('  (s1^2, s2) =', (a, b), ' Delta0 =', None if z is None else round(0.5 + z, 4))
pr = [r for r in json.load(open(DATA / 'protected_Cpi.json')) if r['kind'] == 'pair']
PQ = sorted(set((round(r['P'], 2), round(r['Q'], 2)) for r in pr))
print('pair lines:', len(pr), ' max P+Q =', max(p + q for p, q in PQ))
for P in np.arange(0, 0.25, 0.02):
    qs = [q for p, q in PQ if abs(p - P) < 1e-6]
    if qs: print(f'  P={P:.2f}: Q in [{min(qs):.2f}, {max(qs):.2f}]  (count {len(qs)})')
c = [4*np.pi*r['curv']/r['C'] for r in pr]
print('coefficient of 1/N_f in the pair-angle dimension: min %.3f max %.3f' % (min(c), max(c)))

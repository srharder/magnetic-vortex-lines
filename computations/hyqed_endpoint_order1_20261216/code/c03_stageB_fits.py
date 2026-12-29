"""c03_stageB_fits.py -- Stage B: per-L totals and extrapolation L -> infinity for both sides.

Input: data/c02_tables_<prefix>_lg<lg>.json.  For side X (A: D1A, B: D1B), Richardson key and taper x0 it forms
   rel_p(L)  = sum_M w_M [D1X_p(M) - DD_p(M)/2],   p = a, b,  w_0 = 1, w_M = 2            (Coulomb block)
   shift(L)  = (1/2pi) int dw W(w^2/L^2) f(w)                                              (gauge rows, October split)
   C_p(L)    = rel_p(L) - c1(x0) L deltaI_X + shift(L)                                     (G_0 total, relative part)
   C_fb(L)   = the same with the M = 0 sector replaced by the full-block trace of c02        (rows inside the logarithm)
   G_p(L)    = rel_p(L) - c1 L deltaI_X                                                    (October "production", reading G)
and fits C(L) on a window [H/2, H] sampled every 0.25 with a + b/L + d/L^3 (the production rule) and with a + b L^-0.909 + d/L^3,
for each taper; the two tapers are averaged.  delta_q = intercept + reference part at L = infinity (reference values: 0.048515 A,
0.192188 B).  Output: data/c03_fits_<prefix>_lg<lg>.json and a printed summary.
Usage: python c03_stageB_fits.py <prefix> <lg> [H ...]
"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'hyqed_mirror_endpoint_20261009', 'code', 'common'))
import hyqed_determinant as hd

C1 = {0.3: 0.2440856861702993, 0.5: 0.2628432398381805}
DI = {'A': -0.38443681359408904, 'B': -0.6287189956281596}
REF_INF = {'A': 0.048515, 'B': 0.192188}
D1 = {'A': 'D1A', 'B': 'D1B'}
PC = 0.9090891


def fit(L, y, lo, hi, powers):
    """Unweighted least squares y = a + sum_k c_k L^-p_k on lo <= L <= hi; returns intercept and rms residual."""
    m = (L >= lo - 1e-9) & (L <= hi + 1e-9)
    A = np.stack([np.ones(m.sum())] + [L[m] ** (-p) for p in powers], axis=1)
    c, *_ = np.linalg.lstsq(A, y[m], rcond=None)
    return float(c[0]), float(np.sqrt(np.mean((A @ c - y[m]) ** 2)))


def side_tables(t, X):
    """Per key and taper: dict of arrays over L (rel_a, rel_b, shift, C_a, C_b, C_fb, G_a, G_b)."""
    L = np.array(t['L']); om = np.array(t['omega']); ow = np.array(t['weights'])
    d1, dd = t[D1[X]], t['DD']
    Ms = sorted(int(m) for m in d1 if int(m) >= 0 and m in dd)
    out = {}
    for key in t['keys']:
        f = np.log(om ** 2 * np.array(d1['0']['keff'][key])) - 0.5 * np.log(om ** 2 * np.array(dd['0']['keff'][key])) + 0.5 * math.log(6.0)
        for x0 in t['x0']:
            sx = str(x0)
            rel = {p: sum((1 if M == 0 else 2) * (np.array(d1[str(M)][p][key][sx]) - 0.5 * np.array(dd[str(M)][p][key][sx])) for M in Ms) for p in 'ab'}
            shift = np.array([0.5 / math.pi * np.sum(ow * hd.taper(om ** 2 / l ** 2, x0) * f) for l in L])
            ct = C1[x0] * L * DI[X]
            m0b = np.array(d1['0']['b'][key][sx]) - 0.5 * np.array(dd['0']['b'][key][sx])
            m0f = np.array(d1['0']['fullb'][key][sx]) - 0.5 * np.array(dd['0']['fullb'][key][sx])
            out[(key, x0)] = dict(rel_a=rel['a'], rel_b=rel['b'], shift=shift, G_a=rel['a'] - ct, G_b=rel['b'] - ct,
                                  C_a=rel['a'] - ct + shift, C_b=rel['b'] - ct + shift, C_fb=rel['b'] - m0b + m0f - ct, f=f)
    return L, Ms, out


def main():
    pre, lg = sys.argv[1], int(sys.argv[2])
    Hs = [float(h) for h in sys.argv[3:]] or [12.0, 16.0]
    t = json.load(open(os.path.join(HERE, '..', 'data', f'c02_tables_{pre}_lg{lg}.json')))
    k0, k1 = t['keys'][0], t['keys'][2] if len(t['keys']) > 2 else t['keys'][-1]
    res = dict(prefix=pre, lg=lg, sides={})
    for X in 'AB':
        if D1[X] not in t or '0' not in t[D1[X]]:
            continue
        L, Ms, tab = side_tables(t, X)
        res['sides'][X] = dict(L=L.tolist(), Ms=Ms, tables={f'{k}_{x0}': {q: v.tolist() for q, v in d.items()} for (k, x0), d in tab.items()}, fits={})
        print(f'\n=== side {X}  (lg = {lg}, M = 0..{Ms[-1]}) ===')
        print(f'integer-L totals, keys {k0} and {k1}, x0 = 0.3:   L  G_a({k0})  shift({k0})  C_a({k0}) | C_a({k1})  C_b({k1})  C_fb({k1})')
        for l in range(4, int(L.max()) + 1):
            i = int(np.argmin(np.abs(L - l))); a = tab[(k0, 0.3)]; r = tab[(k1, 0.3)]
            print(f'   {l:3d} {a["G_a"][i]:9.5f} {a["shift"][i]:9.5f} {a["C_a"][i]:9.5f} | {r["C_a"][i]:9.5f} {r["C_b"][i]:9.5f} {r["C_fb"][i]:9.5f}')
        for H in Hs:
            if H > L.max() + 1e-9:
                continue
            print(f'fits on [{H/2:g}, {H:g}]: key  quantity   1/L,1/L^3: x0=0.3  x0=0.5  mean -> delta | L^-0.909,1/L^3: mean -> delta | rms')
            for key in t['keys']:
                for q in ('C_a', 'C_b', 'C_fb', 'G_a'):
                    r1 = [fit(L, tab[(key, x0)][q], H / 2, H, (1, 3)) for x0 in t['x0']]
                    r2 = [fit(L, tab[(key, x0)][q], H / 2, H, (PC, 3)) for x0 in t['x0']]
                    m1 = np.mean([r[0] for r in r1]); m2 = np.mean([r[0] for r in r2])
                    res['sides'][X]['fits'][f'{key}_{q}_H{H:g}'] = dict(inv=[r[0] for r in r1], pc=[r[0] for r in r2], mean_inv=m1, mean_pc=m2,
                                                                        delta_inv=m1 + REF_INF[X], delta_pc=m2 + REF_INF[X], rms=[r[1] for r in r1])
                    print(f'   {key:5s} {q:5s} {r1[0][0]:9.5f} {r1[1][0]:9.5f} {m1:9.5f} -> {m1 + REF_INF[X]:8.5f} | {m2:9.5f} -> {m2 + REF_INF[X]:8.5f} | {r1[0][1]:.1e}')
    fn = os.path.join(HERE, '..', 'data', f'c03_fits_{pre}_lg{lg}.json')
    json.dump(res, open(fn, 'w')); print('wrote', fn)


if __name__ == '__main__':
    main()

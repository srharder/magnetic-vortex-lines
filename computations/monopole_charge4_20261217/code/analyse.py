"""O(N_f^0) term of the S=0 monopole of flux q_M in Higgs-Yukawa-QED from the SO(3) kernels (kernels.py):
   delta = delta_QED + delta_pair,
   delta_QED  = lim_L sum_{l>=1} (2l+1)/2 (1/pi) int dw W [log K^E_q/K^E_0 + log K^B_q/K^B_0]          (flat for L >= 36)
   delta_pair = pair_rel(inf) + ref(inf),  pair_rel: covariant relative part, extrapolated in 1/L (L <= 60);
                ref: sum_{l>=q}(2l+1)F(l(l+1)-q^2) - sum_{l>=0}(2l+1)F(l(l+1)), extrapolated in lnL/L, 1/L (L <= 200).
Same recipe as audit_repair/extrapolation/extrapolation_audit.py of hyqed_mirror_endpoint_20261009.
Usage: python analyse.py <kernels.json> <out.json> [q2q3_store.json]
"""
import os, sys, json, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, '..', '..', 'hyqed_mirror_endpoint_20261009', 'code', 'audit_repair', 'extrapolation')
sys.path.insert(0, os.path.join(HERE, '..', '..', 'hyqed_mirror_endpoint_20261009', 'code', 'common')); sys.path.insert(0, EX)
import hyqed_determinant as hd, refpart
from extrapolation_audit import qed_L, pairrel_L, mono_ref, fitform

def qed_part(store):
    rows = {x0: [qed_L(store, L, x0) for L in range(36, 61, 2)] for x0 in (0.3, 0.5)}
    vals = np.concatenate([rows[0.3][-4:], rows[0.5][-4:]])
    return float(np.mean(vals)), float(np.ptp(vals) / 2), {str(k): v for k, v in rows.items()}

def pairrel_part(store, q):
    Ls = np.arange(24, 61, 2); est = []; ser = {}
    for x0 in (0.3, 0.5):
        v = [pairrel_L(store, q, L, x0) for L in Ls]; ser[str(x0)] = v
        for Lmin in (24, 32, 40):
            est.append(fitform(Ls, v, '1/L', Lmin)[0]); est.append(fitform(Ls, v, '1/L+1/L2', Lmin)[0])
    est = np.array(est)
    return float(np.median(est)), float((est.max() - est.min()) / 2), ser

def ref_part(q):
    Ls = np.arange(40, 201, 8); est = []; ser = {}
    s = mono_ref(q, list(Ls), [0.3, 0.5])
    for ix, x0 in enumerate((0.3, 0.5)):
        ser[str(x0)] = s[ix].tolist()
        for Lmin in (48, 64, 96):
            est.append(fitform(Ls, s[ix], 'lnL/L+1/L', Lmin)[0]); est.append(fitform(Ls, s[ix], 'lnL/L+1/L+1/L2', Lmin)[0])
    est = np.array(est)
    return float(np.median(est)), float((est.max() - est.min()) / 2), ser

if __name__ == '__main__':
    K = json.load(open(sys.argv[1])); out = {}
    qs = sorted(set(int(k.split('_q')[1]) for k in K))
    for q in qs:
        r = {}
        if len(K.get('gauge_q%d' % q, {})) >= 60:
            r['qed'], r['qed_err'], r['qed_series'] = qed_part(K['gauge_q%d' % q])
        if len(K.get('pair_q%d' % q, {})) >= 61 - q:
            r['pair_rel'], r['pair_rel_err'], r['pair_rel_series'] = pairrel_part(K['pair_q%d' % q], q)
            r['ref'], r['ref_err'], r['ref_series'] = ref_part(q)
            r['pair'] = r['pair_rel'] + r['ref']
        if 'qed' in r and 'pair' in r:
            r['total'] = r['qed'] + r['pair']
        out['q%d' % q] = r
        print(q, {k: (round(v, 6) if isinstance(v, float) else '...') for k, v in r.items()})
    if len(sys.argv) > 3:      # check on the stored q_M = 3 pairing kernels of 9 October
        S = json.load(open(sys.argv[3])); p3 = S['pair_q3']
        r = {}
        r['pair_rel'], r['pair_rel_err'], _ = pairrel_part(p3, 3); r['ref'], r['ref_err'], _ = ref_part(3)
        r['pair'] = r['pair_rel'] + r['ref']; out['q3_stored_pair_check'] = r
        print('q3 stored', {k: round(v, 6) for k, v in r.items()})
    json.dump(out, open(sys.argv[2], 'w'), indent=1)

r"""
run_so3_validation.py  --  O(N^0) determinant engine: SO(3) monopole validation
================================================================================================
Verification script.  Calls only code/common/hyqed_determinant.py.

Part 1 (cheap, from the stored kernels data/so3_store_J360_L60.json: q_M = 1, J = 360 fermion shells,
        l <= 60, panel Gauss-Legendre in w; written by hd.run_so3_store):
  smooth-taper outer sums W((lam_l + w^2)/L^2), x0 = 0.3 and 0.5, compared with data/so3_validation_series.json:
    delta_QED(L)  = sum_{l>=1} (2l+1)/2 (1/pi) int dw W [log K^E_q/K^E_0 + log K^B_q/K^B_0],     lam_l = l(l+1)
    delta_GN(L)   = sum_{l>=0} (2l+1)/2 (1/pi) int dw W  log D_q/D_0                              (neutral GN kernel)
    delta_pair(L) = sum_{l>=1} (2l+1) (1/pi) int dw W(l(l+1)-1+w^2) log P_q,l
                    - sum_{l>=0} (2l+1) (1/pi) int dw W(l(l+1)+w^2) log D_0,l                   (charge-2 kernel)
  (The vacuum term of delta_pair is integrated on the w-nodes of the stored 'gn' kernels; this recipe is a
   reconstruction -- the script that produced so3_validation_series.json is not kept -- and is
   checked against the stored series.)
Part 2 (fresh kernels): hd.SO3Kernels(q_M = 1, J = 360, Lmax = 60, kind) re-evaluated at a few l on the stored
        w-nodes and compared with the stored log K values.
Part 3 (optional, --q2-lmax N): q_M = 2 QED gauge kernels for l <= N with hd.run_so3_store and the tapered
        delta_QED(L <= N), target -0.193411(5) (J = 360, l <= 60).

Usage (from the folder hyqed_mirror_endpoint_20261009):  python code/03_determinant_engine_and_validation/run_so3_validation.py [--fresh-ls 1 2 5 10] [--q2-lmax 0] [--workers 14]
"""
import os
import sys
import json
import math
import time
import argparse
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_v] = '1'   # single-threaded BLAS, as in the production runs (Side B LO
                                     # energies move by ~3e-7 with multithreaded BLAS because of the ill-conditioned Gram matrices)
HERE = Path(__file__).resolve().parent
PKG = HERE.parents[3]                      # repository root
TOPIC = HERE.parent                         # code/
OUT = PKG / 'computations' / 'hyqed_mirror_endpoint_20261009' / 'data'
sys.path.insert(0, str(TOPIC / 'common'))
import numpy as np
import hyqed_determinant as hd


def qed(store, L, x0, q=1):
    lam = lambda l: l * (l + 1)
    deg = lambda l: 0.5 * (2 * l + 1)
    return (hd.tapered_sum(store, lam, deg, L, 'logKE', hd.vac_KE, x0) +
            hd.tapered_sum(store, lam, deg, L, 'logKB', hd.vac_KB, x0))


def gn(store, L, x0):
    return hd.tapered_sum(store, lambda l: l * (l + 1), lambda l: 0.5 * (2 * l + 1), L, 'logK', hd.vac_D, x0)


def pair(store_p, store_gn, L, x0, q=1):
    vac = {l: dict(w=d['w'], wt=d['wt'], logK=np.log(hd.vac_D(int(l), np.asarray(d['w'])))) for l, d in store_gn.items()}
    return (hd.tapered_sum(store_p, lambda l: l * (l + 1) - q * q, lambda l: 2 * l + 1, L, 'logK', None, x0)
            - hd.tapered_sum(vac, lambda l: l * (l + 1), lambda l: 2 * l + 1, L, 'logK', None, x0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fresh-ls', type=int, nargs='*', default=[1, 2, 5, 10])
    ap.add_argument('--q2-lmax', type=int, default=0)
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--q2-chunk', type=int, nargs=3, default=None, help=argparse.SUPPRESS)   # internal: k nchunks lmax
    ap.add_argument('--q2-out', default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.q2_chunk is not None:      # worker mode: one chunk of l for the q_M = 2 gauge store (hd._so3_store_worker)
        k, n, lmax = a.q2_chunk
        ls = list(range(1, lmax + 1))[k::n]
        res = hd._so3_store_worker(dict(kind='gauge', qM=2, J=360, Lmax=lmax, ls=ls))
        json.dump({str(l): v for l, v in res.items()}, open(a.q2_out, 'w'))
        return
    t0 = time.time()
    S = json.load(open(OUT / 'so3_store_J360_L60.json'))
    ser = json.load(open(OUT / 'so3_validation_series.json'))
    out = {'part1': {}}
    for x0 in (0.3, 0.5):
        rows = {}
        for L in range(16, 61, 2):
            rows[L] = dict(qed=qed(S['gauge'], L, x0), gn=gn(S['gn'], L, x0), pair=pair(S['pair'], S['gn'], L, x0))
        st = {k: ser[f'{k}_x0={x0}'] for k in ('qed', 'gn', 'pair')}
        dev = {k: max(abs(rows[L][k] - st[k][str(L)]) for L in rows) for k in st}
        q36 = [rows[L]['qed'] for L in rows if L >= 36]
        g20 = [rows[L]['gn'] for L in rows if L >= 20]
        p44 = [rows[L]['pair'] for L in rows if L >= 44]
        out['part1'][x0] = dict(max_dev_vs_stored_series=dev, qed_L60=rows[60]['qed'], gn_L60=rows[60]['gn'], pair_L60=rows[60]['pair'],
                                qed_range_L36_60=[min(q36), max(q36)], gn_range_L20_60=[min(g20), max(g20)],
                                pair_range_L44_60=[min(p44), max(p44)])
    allq = out['part1'][0.3]['qed_range_L36_60'] + out['part1'][0.5]['qed_range_L36_60']
    allp = out['part1'][0.3]['pair_range_L44_60'] + out['part1'][0.5]['pair_range_L44_60']
    allg = out['part1'][0.3]['gn_range_L20_60'] + out['part1'][0.5]['gn_range_L20_60']
    out['summary'] = dict(delta_QED_band=[min(allq), max(allq)], delta_QED_mid=0.5 * (min(allq) + max(allq)),
                          delta_GN_band=[min(allg), max(allg)], delta_pair_band=[min(allp), max(allp)],
                          DBWK_form=0.5 * (min(allq) + max(allq)) + 2 * 0.5 * (min(allg) + max(allg)),
                          HYQED_charge2=0.5 * (min(allq) + max(allq)) + 0.5 * (min(allp) + max(allp)))
    out['t_part1_s'] = time.time() - t0
    # ---- part 2: fresh SO(3) kernels at a few l
    if a.fresh_ls:
        t1 = time.time()
        p2 = {}
        for kind, keys in (('gauge', [('tau', 'tau'), ('E', 'E'), ('B', 'B')]), ('pair', [('P', 'P')]), ('gn', [('D', 'D')])):
            kq = hd.SO3Kernels(1, 360, 60, kind)
            for l in a.fresh_ls:
                d = S[kind][str(l)]
                w = np.asarray(d['w'])
                _, K = kq.kernel(l, w, keys=keys, alpha=hd.ALPHA_EXACT)
                if kind == 'gauge':
                    devE = float(np.max(np.abs(np.log(np.real(K[('tau', 'tau')] + K[('E', 'E')])) - np.asarray(d['logKE']))))
                    devB = float(np.max(np.abs(np.log(np.real(K[('B', 'B')])) - np.asarray(d['logKB']))))
                    p2[f'{kind}_l{l}'] = max(devE, devB)
                else:
                    kk = keys[0]
                    p2[f'{kind}_l{l}'] = float(np.max(np.abs(np.log(np.real(K[kk])) - np.asarray(d['logK']))))
        out['part2_max_abs_dlogK_fresh_vs_store'] = p2
        out['t_part2_s'] = time.time() - t1
    # ---- part 3: q_M = 2 QED (optional)
    if a.q2_lmax:
        t2 = time.time()
        # same chunking as hd.run_so3_store, but with subprocesses instead of a ProcessPoolExecutor
        # (multiprocessing named pipes are not available in every sandbox)
        import subprocess, tempfile
        tmp = tempfile.mkdtemp(prefix='so3q2_')
        nwk = max(1, min(a.workers, a.q2_lmax))
        procs = [subprocess.Popen([sys.executable, __file__, '--q2-chunk', str(k), str(nwk), str(a.q2_lmax),
                                   '--q2-out', os.path.join(tmp, f'c{k}.json')]) for k in range(nwk)]
        assert [p.wait() for p in procs] == [0] * nwk
        st2 = {}
        for k in range(nwk):
            st2.update(json.load(open(os.path.join(tmp, f'c{k}.json'))))
        r = {}
        for x0 in (0.3, 0.5):
            r[x0] = {L: qed(st2, L, x0, q=2) for L in range(max(10, a.q2_lmax - 12), a.q2_lmax + 1, 2)}
        out['part3_q2'] = dict(J=360, lmax=a.q2_lmax, delta_QED_taper=r, target=-0.193411)
        out['t_part3_s'] = time.time() - t2
    out['wall_s'] = time.time() - t0
    print(json.dumps(out, indent=1, default=float))
    s = out['summary']
    print('delta_QED(q=1) band L>=36: [%.7f, %.7f]  (target -0.038144(5))' % tuple(s['delta_QED_band']))
    print('delta_pair(q=1) band L>=44: [%.5f, %.5f]  (target 0.0613(4));  QED+pair = %.4f (target 0.0232(5))'
          % (s['delta_pair_band'][0], s['delta_pair_band'][1], s['HYQED_charge2']))


if __name__ == '__main__':
    main()

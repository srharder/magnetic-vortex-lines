"""SO(3) kernels of S=0 monopoles of flux q_M in Higgs-Yukawa-QED (gauge and charge-two pairing), J = 360, l <= 60.

Same engine and settings as the q_M = 1, 2, 3 values of 9 October 2026 (hyqed_mirror_endpoint_20261009,
code/common/hyqed_determinant.py, SO3Kernels; audit_repair/extrapolation/so3_worker.py).
Usage: python kernels.py <out.json> <qM> [<qM> ...]
"""
import os, sys, json, time
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[v] = '1'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'hyqed_mirror_endpoint_20261009', 'code', 'common'))
import hyqed_determinant as hd
from concurrent.futures import ProcessPoolExecutor

LMAX, J = 60, 360

def job(t):
    kind, q, ls = t
    return kind, q, hd._so3_store_worker(dict(kind=kind, qM=q, J=J, Lmax=LMAX, ls=ls))

if __name__ == '__main__':
    out = sys.argv[1]; qs = [int(a) for a in sys.argv[2:]]
    res = json.load(open(out)) if os.path.exists(out) else {}
    tasks = []
    for q in qs:
        for kind, l0 in (('gauge', 1), ('pair', q)):
            key = '%s_q%d' % (kind, q); res.setdefault(key, {})
            todo = [l for l in range(l0, LMAX + 1) if str(l) not in res[key]]
            tasks += [(kind, q, todo[i::4]) for i in range(4) if todo[i::4]]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=2) as ex:
        for kind, q, r in ex.map(job, tasks):
            for l, v in r.items():
                res['%s_q%d' % (kind, q)][str(l)] = v
            json.dump(res, open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)
            print(kind, q, len(r), round(time.time() - t0, 1), flush=True)
    print('ALLDONE', round(time.time() - t0, 1), flush=True)

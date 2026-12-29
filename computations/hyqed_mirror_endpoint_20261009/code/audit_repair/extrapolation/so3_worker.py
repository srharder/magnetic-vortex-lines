
import os, sys, json, time
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[v]='1'
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'common'))
import numpy as np
import hyqed_determinant as hd
tasks = json.load(open(sys.argv[1])); out_fn = sys.argv[2]
res = json.load(open(out_fn)) if os.path.exists(out_fn) else {}
t0=time.time()
for t in tasks:
    key = '%s_q%d' % (t['kind'], t['qM'])
    res.setdefault(key, {})
    todo = [l for l in t['ls'] if str(l) not in res[key]]
    for l in todo:
        r = hd._so3_store_worker(dict(kind=t['kind'], qM=t['qM'], J=360, Lmax=t['Lmax'], ls=[l]))
        for ll, v in r.items():
            res[key][str(ll)] = v
        json.dump(res, open(out_fn + '.tmp', 'w')); os.replace(out_fn + '.tmp', out_fn)
        print(key, l, round(time.time()-t0,1), flush=True)
print('ALLDONE', time.time()-t0, flush=True)

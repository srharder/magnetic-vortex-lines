"""Rerun the SO(3) kernels of hyqed_mirror_endpoint_20261009 at the shell cutoffs J=300, 420.
Usage: python shells.py WORKERS. Writes one file per channel, J_Q_kind.json, next to this script,
in the format of monopole_charge4_20261217/code/kernels.py (24 files; 42 min with 16 workers).
"""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[var]='1'
import json, time, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
here=Path(__file__).resolve().parent
sys.path.append(str(here.parents[1]/'hyqed_mirror_endpoint_20261009/code/common'))
import hyqed_determinant as hd

# Save each channel as soon as its last partial wave is complete.
def channel(job):
    J,q,k=job
    start=time.monotonic()
    lo={'gauge':1,'gn':0,'pair':q}[k]
    data=hd._so3_store_worker(dict(kind=k,qM=q,J=J,Lmax=60,ls=list(range(lo,61))))
    path=here/f'{J}_{q}_{k}.json'
    path.write_text(json.dumps(data,allow_nan=False))
    return path.name,round(time.monotonic()-start,2)

if __name__=='__main__':
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:
        jobs=[pool.submit(channel,(J,q,k)) for J in (420,300)
              for k in ('gauge','pair','gn') for q in range(1,5)]
        for f in as_completed(jobs):
            print(*f.result(),round(time.monotonic()-start,2),flush=True)

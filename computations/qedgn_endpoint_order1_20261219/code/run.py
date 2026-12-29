"""Production driver for one many-core node. Keep only integrated sector curves and numerical checks.
Each independent worker computes both fermion legs and the reference on exactly the same grid."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import time,sys,json,hashlib
import numpy as np
from gn import grid,S,vacuum
from fast import accumulate,restore,modes
from traces import curves
from monopole import gridw
here=Path(__file__).resolve().parent

# Settings for the primary and one-input grid variations.
def settings(name):
    upper=name in ('E360','E400')
    E=280 if name in ('base','quadrature','basis','saddle','angular','smoke') else int(name[1:])
    orders=[6,8] if name=='quadrature' else [5]
    lg=36 if name=='angular' else 28
    v=np.array([16.,20.,24.,30.,36.,42.,48.,56.,64.,72.])
    v=v[:10 if upper else 5 if name=='angular' else 8]
    if name=='smoke':
        E,lg,v=24,3,np.array([3.,3.5,4.,4.5,5.])
    return E,lg,v,orders,upper

# Hash the exact basis, polar quadrature, angular truncation, profile and filling for each run.
def identifiers(basis,t,w,tag,om,wt,pad,E):
    y=json.dumps(S[tag],sort_keys=True).encode()
    h=hashlib.sha256
    k=h(b''.join(a.tobytes() for a in (t,w)))
    for f,l,terms in basis:
        k.update((f+str(l)).encode())
        for v,d in terms:
            k.update(d.tobytes())
    s=h(y+str((pad+E,len(t))).encode())
    return dict(profile=h(y).hexdigest(),basis=k.hexdigest(),grid=h(om.tobytes()+wt.tobytes()).hexdigest(),
                spectrum_inputs=s.hexdigest(),fill=h(str((S[tag]['jfill'],S[tag]['fill'])).encode()).hexdigest())

# Save per-geometry traces atomically. The empty-sphere relative matrix is the identity by construction.
def one(task):
    name,primary,other,M=task
    start=time.time()
    E,lg,v,orders,upper=settings(name)
    # All energy tests of an inner sequence use the same comparison basis and polar grid.
    ceiling=400 if upper else 320
    pad=(36 if name=='basis' else 20)+(ceiling-E)
    ng=(5*ceiling+160 if name=='basis' else 4*ceiling+132)
    if name=='smoke':
        pad,ng=20,200
    t,w=grid(E,lg,ng)
    basis,V=modes(M,lg,t,w)
    grids=[gridw(n) for n in orders]
    om=np.concatenate([grid[0] for grid in grids])
    ms=range(-E-4,E+5)
    # The tiny tolerance keeps integer vacuum energies at the stipulated inclusive endpoint.
    def loop(tag):
        return accumulate(tag,M,E+1.e-8,basis,V,t,v,om,ms,pad)
    t0=time.time()
    base=loop('11')
    print('vacuum',name,M,time.time()-t0,flush=True)
    tags=[primary]
    if name=='base' and other!=primary:
        tags.append(other)
    if name=='smoke':
        tags.append('DD')
    for tag in tags:
        current=loop(tag)
        for H,B in zip(current,base):
            H-=B
        offset=0
        for n,(freq,wt) in zip(orders,grids):
            end=offset+len(freq)
            # Restore only one positive-frequency grid at a time.
            blocks=[current[0][:,:,offset:end],*current[1:]]
            P=vacuum(basis,freq)
            X=restore(blocks,freq,basis,V)
            X+=P
            offset=end
            gs=[12,16,20,24,28] if name=='base' else [36] if name=='angular' else [20,24,28]
            if name=='smoke':
                gs=[3]
            rows=curves(tag,M,lg,basis,v,freq,wt,X,P,gs,all_single=name=='base',upper=upper)
            meta=dict(name=name,tag=tag,M=M,n=n,pad=pad,ng=len(t),lg=lg,v=v.tolist(),E=E,
                      seconds=time.time()-start,**identifiers(basis,t,w,tag,freq,wt,pad,E))
            output=here/('curves_%s_%s_M%02d_n%d.npz'%(name,tag,M,n))
            with output.with_suffix('.tmp').open('wb') as f:
                np.savez_compressed(f,meta=json.dumps(meta),**rows)
            output.with_suffix('.tmp').replace(output)
            print(output.name,len(rows),meta['seconds'],flush=True)
            del X,rows
        del current
    return M,time.time()-start

# A single command can run disjoint subsets of M on multiple nodes by selecting start and end.
if __name__=='__main__':
    name,primary,other=sys.argv[1:4]
    lo,hi,cores=map(int,sys.argv[4:7])
    tasks=[(name,primary,other,m) for m in range(lo,hi)]
    with ProcessPoolExecutor(max_workers=cores) as pool:
        times=list(pool.map(one,tasks))
    print(json.dumps(times),flush=True)

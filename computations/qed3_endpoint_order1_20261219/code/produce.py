"""Production driver for one many-core node. Writes its output to the current directory.
The parent builds each shared spectrum once. Workers retain only tapered
sector traces, small inspection entries and minimum eigenvalue checks.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import argparse, json, time
from pathlib import Path
from multiprocessing import get_context
from axial import np, hd, DATA, modes, grid, harmonics
from fast import fast_loop
from traces import omega_grid, table

# Store a sector atomically so completed work survives a restart.
def checkpoint(path,**data):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as out:
        np.savez_compressed(out,**data)
    tmp.replace(path)

# Compute one signed sector and every configuration at the identical cutoff.
def worker(m):
    start=time.monotonic()
    out=Path(f'sector_{m:02d}.npz')
    b=harmonics(m,max(gs),theta,wtheta,False)
    om,wt=omega_grid(args.order)
    ref=hd.vacuum_exact_matrix(b[0],om)/2
    vc,stats=fast_loop(states['11'],m,b,om,lam,args.emax)
    base=ref-vc
    del vc
    result={}
    for key,S in states.items():
        if key=='11':
            continue
        raw,count=fast_loop(S,m,b,om,lam,args.emax)
        raw+=base
        Y,tags,diag=table(m,b[1],raw,ref.diagonal(axis1=1,axis2=2).real,om,wt,lam,gs,args.mode=='angular')
        result[key]=Y
        result[key+'_diag']=diag
        result[key+'_counts']=count
        result[key+'_inspect']=raw[:,[0,11,35],:2,:2]
        del raw
        checkpoint(out,M=m,tags=tags,complete=False,**result)
    checkpoint(out,M=m,tags=tags,complete=True,seconds=time.monotonic()-start,
               vac_count=stats,**result)
    return m,time.monotonic()-start

# Set the grid explicitly for each variation.
def parameters(mode):
    base=[16,20,24,30,36,42,48,56]
    return {'primary':([12,16,20,24,28],base),
            'angular':([36],base[:5]),
            'control':([24,28],base[2:]),
            'upper':([24,28],base[2:]+[64,72]),
            'smoke':([4,6],[3,4,5,6,7])}[mode]

# Build read-only data before fork so workers share the eigenvectors.
def main():
    global states,theta,wtheta,gs,lam,args
    p=argparse.ArgumentParser()
    p.add_argument('--angle',type=int,nargs='+',default=[90,0])
    p.add_argument('--P',type=int,default=14)
    p.add_argument('--order',type=int,default=5)
    p.add_argument('--mode',default='primary')
    p.add_argument('--extra',type=int,default=48)
    p.add_argument('--emax',type=int,default=280)
    p.add_argument('--basis-top',type=int,default=0)
    p.add_argument('--nth',type=int,default=0)
    p.add_argument('--workers',type=int,default=16)
    p.add_argument('--sector',type=int,nargs='+')
    args=p.parse_args()
    begin=time.monotonic()
    gs,lam=parameters(args.mode)
    top=args.basis_top or args.emax
    assert top>=args.emax
    if not args.nth:
        args.nth=2*top+100
    path=Path('saddles.json')
    if not path.exists():
        path=DATA/'saddles.json'
    spec=json.loads(path.read_text())
    theta,wtheta=grid(args.nth)
    states={'11':modes('11',None,theta,top)}
    for a in args.angle:
        z=spec[f'C{a}_P{args.P}']
        for geo in ('D1','DD'):
            states[geo+'_'+str(a)]=modes(geo,z,theta,top,args.extra)
    if top>args.emax:
        for state in states.values():
            for m,rows in list(state.items()):
                clipped=[]
                for group,weight,(E,occ,u) in rows:
                    keep=abs(E)<=args.emax+1.e-10
                    if keep.any():
                        clipped.append((group,weight,(E[keep],occ[keep],u[keep])))
                if clipped:
                    state[m]=clipped
                else:
                    del state[m]
    counts={k:sum(len(row[2][0]) for rows in state.values() for row in rows) for k,state in states.items()}
    ms=args.sector or list(range(min(16,max(gs)+1)))
    meta=dict(**vars(args),M=ms,gs=gs,lam=lam,counts=counts,build=time.monotonic()-begin,
              layout='[tag=(g,vmax,is_R),trace=(A,B),x=(0,.15,.30,.50),L=4:.25:16], real, M>0 folded, relative to 11',
              diag='max|arg|, logdet_error, min_density, min_schur, M0_imag')
    Path('metadata.json').write_text(json.dumps(meta,indent=1)+'\n')
    print('spectra',counts,meta['build'],flush=True)
    with get_context('fork').Pool(args.workers) as pool:
        for m,elapsed in pool.imap_unordered(worker,ms):
            print('sector',m,elapsed,flush=True)
    meta['seconds']=time.monotonic()-begin
    Path('metadata.json').write_text(json.dumps(meta,indent=1)+'\n')

if __name__=='__main__':
    main()

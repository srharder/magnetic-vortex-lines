#!/usr/bin/env python3
"""Withheld angular-profile directions and finite-dimensional static Hessian."""
import argparse,json,time
from pathlib import Path
import sys
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'src'))
import numpy as np
from adar_piflux.hyqed_endpoint import EndpointFunctional


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',default=str(REPO/'computations/hyqed_jacobi_endpoint_20260918/data/hyqed_endpoint_20260909/extrapolated_high.json'))
    p.add_argument('--cutoffs',nargs=3,type=float,default=[16,24,32])
    p.add_argument('--degree',type=int,default=12)
    p.add_argument('--hessian',action='store_true')
    p.add_argument('--refine',action='store_true')
    p.add_argument('--output',default=str(REPO/'computations/hyqed_jacobi_endpoint_20260918/data/hyqed_endpoint_20260909/diagnostic.json'))
    args=p.parse_args();started=time.time()
    source=json.loads(Path(args.source).read_text())
    source=source['rows'][-1] if 'rows' in source else source.get('refined',source)
    old=np.array(source['coefficients']);od=len(old)//2;k=min(od,args.degree)
    c=np.zeros(2*args.degree);c[:k]=old[:k];c[args.degree:args.degree+k]=old[od:od+k]
    L=np.array(args.cutoffs)
    weights=np.linalg.solve(np.stack([np.ones(3),np.log(L)/L,1/L]),[1,0,0])
    fs=[EndpointFunctional(cutoff=cut,degree=args.degree) for cut in L]
    def fun(c):
        results=[f.evaluate(c) for f in fs]
        return float(weights@np.array([r[0] for r in results])),weights@np.array([r[1] for r in results])
    e,g=fun(c)
    out=dict(source=args.source,source_degree=od,degree=args.degree,cutoffs=L.tolist(),weights=weights.tolist(),
             energy=e,gradient=g.tolist(),gradient_max=float(max(abs(g))),coefficients=c.tolist())
    print('withheld evaluation',e,'max gradient',max(abs(g)),flush=True)
    if args.hessian:
        step=2e-4;h=np.empty((len(c),len(c)))
        for j in range(len(c)):
            dc=np.eye(len(c))[j]*step
            h[:,j]=(fun(c+dc)[1]-fun(c-dc)[1])/(2*step)
            if j%4==0:print('hessian column',j,flush=True)
        out['hessian_asymmetry']=float(np.max(abs(h-h.T)))
        h=(h+h.T)/2
        out['hessian_eigenvalues']=np.linalg.eigvalsh(h).tolist()
        out['hessian']=h.tolist()
        if args.refine and np.linalg.eigvalsh(h)[0]>0:
            dc=-np.linalg.solve(h,g)
            refined=c+dc
            re,rg=fun(refined)
            out['refined']=dict(energy=re,gradient=rg.tolist(),gradient_max=float(max(abs(rg))),
                                coefficients=refined.tolist(),step_norm=float(np.linalg.norm(dc)))
            print('Newton refinement',re,'max gradient',max(abs(rg)),flush=True)
    out['seconds']=time.time()-started
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(out,indent=2)+'\n')
    print('saved',path,flush=True)


if __name__=='__main__':
    main()

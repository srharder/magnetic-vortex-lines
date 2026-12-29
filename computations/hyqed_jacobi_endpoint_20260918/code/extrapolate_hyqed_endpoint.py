#!/usr/bin/env python3
"""Optimize a continuum-extrapolated functional, then validate at other cutoffs.

The three-cutoff combination cancels log(Lambda)/Lambda and 1/Lambda terms.
It is an extrapolation, not a new fitted local counterterm. The same weights
are applied to the energy and every gradient component.
"""
import argparse,json,time
from pathlib import Path
import sys
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'src'))
import numpy as np
from scipy.optimize import minimize
from adar_piflux.hyqed_endpoint import EndpointFunctional


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cutoffs',nargs=3,type=float,default=[8,12,16])
    p.add_argument('--degrees',nargs='+',type=int,default=[3,5,8])
    p.add_argument('--initial')
    p.add_argument('--output',default=str(REPO/'computations/hyqed_jacobi_endpoint_20260918/data/hyqed_endpoint_20260909/extrapolated.json'))
    args=p.parse_args()
    L=np.array(args.cutoffs)
    weights=np.linalg.solve(np.stack([np.ones(3),np.log(L)/L,1/L]),[1,0,0])
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    rows=[];old=None
    if args.initial:
        old=json.loads(Path(args.initial).read_text())['rows'][-1]
    print('extrapolation weights',weights,flush=True)
    for degree in args.degrees:
        start=time.time();count=0
        fs=[EndpointFunctional(cutoff=cut,degree=degree) for cut in L]
        c=np.zeros(2*degree)
        if old:
            oc=np.asarray(old['coefficients']);od=len(oc)//2;k=min(od,degree)
            c[:k]=oc[:k];c[degree:degree+k]=oc[od:od+k]
        def objective(c):
            nonlocal count
            result=[f.evaluate(c) for f in fs]
            e=float(weights@np.array([r[0] for r in result]))
            g=weights@np.array([r[1] for r in result])
            count+=1
            if count%20==0:
                print(json.dumps(dict(degree=degree,calls=count,energy=e,gradient_max=float(np.max(abs(g))))),flush=True)
            return e,g
        result=minimize(objective,c,jac=True,method='BFGS',options={'gtol':8e-7,'maxiter':150})
        e,g=objective(result.x)
        row=dict(degree=degree,cutoffs=L.tolist(),weights=weights.tolist(),energy=e,
                 gradient=g.tolist(),gradient_max=float(np.max(abs(g))),coefficients=result.x.tolist(),
                 calls=count,seconds=time.time()-start,success=bool(result.success),message=str(result.message),
                 regulated=[f.evaluate(result.x,details=True) for f in fs])
        rows.append(row);old=row
        path.write_text(json.dumps(dict(description='same-functional continuum extrapolation; per N',rows=rows),indent=2)+'\n')
        print(json.dumps({k:row[k] for k in ['degree','energy','gradient_max','seconds','message']}),flush=True)


if __name__=='__main__':
    main()

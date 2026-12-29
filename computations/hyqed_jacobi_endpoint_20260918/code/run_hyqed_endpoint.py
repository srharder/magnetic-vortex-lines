#!/usr/bin/env python3
"""Local reproducible angular-profile and cutoff ladder for the HYQED endpoint."""
import argparse
import json
from pathlib import Path
import sys
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'src'))
import time

import numpy as np
from scipy.optimize import minimize
from adar_piflux.hyqed_endpoint import EndpointFunctional


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cutoffs',type=float,nargs='+',default=[4,6,8,12])
    p.add_argument('--degrees',type=int,nargs='+',default=[3,5,8])
    p.add_argument('--output',default=str(REPO/'computations/hyqed_jacobi_endpoint_20260918/data/hyqed_endpoint_20260909/ladder.json'))
    p.add_argument('--maxiter',type=int,default=160)
    p.add_argument('--initial')
    args=p.parse_args()
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    rows=[];previous=None
    if args.initial:
        initial=json.loads(Path(args.initial).read_text())
        previous=initial['rows'][-1]
    for degree in args.degrees:
        for cutoff in args.cutoffs:
            started=time.time()
            f=EndpointFunctional(cutoff=cutoff,degree=degree)
            coefficients=np.zeros(2*degree)
            if previous is not None:
                old=np.asarray(previous['coefficients']);od=len(old)//2;k=min(od,degree)
                coefficients[:k]=old[:k];coefficients[degree:degree+k]=old[od:od+k]
            result=minimize(f.evaluate,coefficients,jac=True,method='BFGS',
                            options={'gtol':2e-7,'maxiter':args.maxiter})
            row=f.evaluate(result.x,details=True)
            row.update(success=bool(result.success),message=str(result.message),iterations=int(result.nit),
                       calls=f.calls,seconds=time.time()-started,
                       gradient_max=float(np.max(np.abs(row['gradient']))))
            rows.append(row);previous=row
            path.write_text(json.dumps({'description':'conditional one-puncture sector; per N', 'rows':rows},indent=2)+'\n')
            print(json.dumps({k:row[k] for k in ['cutoff','degree','energy','gradient_max','iterations','seconds','message']}),flush=True)


if __name__=='__main__':
    main()

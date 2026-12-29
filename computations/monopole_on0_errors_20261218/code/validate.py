"""Test signs and normalization of the angular recurrence, then compare
direct kernels against the independent SO(3) sector quadrature."""
from recouple import wigner,kernels,base
import json
import numpy as np
from sympy import Rational
from sympy.physics.wigner import wigner_3j

# Check diagonal and spin-flip vertices near both triangle boundaries and in the bulk.
def test_symbols():
    errs=[]
    for Q in range(1,5):
        q=Q/2
        for l in (Q,24,95):
            a=q-.5+np.array([0,1,l,2*l+1,240,640])
            for m,n in [(0,-q-.5),(0,-q+.5),(-Q,q-.5),(-Q,q+.5),(-1,-q+.5),(1,-q-.5)]:
                f=wigner(a,l,m,n)
                for j,t in enumerate(a):
                    last=int(t+l-max(abs(t-l),abs(m+n)))
                    for i in {0,last//2,last}:
                        if i<0:
                            continue
                        args=map(Rational,(t+l-i,l,t,-m-n,m,n))
                        errs.append(abs(f[i,j]-float(wigner_3j(*args))))
    return dict(n=len(errs),max_abs=max(errs))

# Compare each channel at fixed positive frequencies and the first charged wave.
def compare():
    spot=json.loads((base/'data/spot.json').read_text())
    w=np.array(spot['omega'])
    diffs={}
    for Q in range(1,5):
        x=spot[f'{Q}_{Q}']['120']
        values=kernels(Q,Q,w,120)
        diffs[Q]={k:float(max(abs(v/x[k]-1))) for k,v in values.items()}
    return diffs

if __name__=='__main__':
    result=dict(symbols=test_symbols(),relative=compare())
    print(result)
    (base/'data/validation.json').write_text(json.dumps(result,indent=1)+'\n')

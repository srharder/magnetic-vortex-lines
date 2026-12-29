"""Joint fit using F_multiplicative = (1 - Lambda d/dLambda) F_primitive.
The logarithm allows for a mass variation vanishing quadratically at a puncture.
"""
import numpy as np
import sys,json
from pathlib import Path

def joint(L,E,degree=3,logs=True):
    x=1/np.array(L,dtype=float)
    terms=[np.r_[x**k,(k+1)*x**k] for k in range(degree+1)]
    if logs:
        terms.append(np.r_[x*np.log(x),x*(2*np.log(x)+1)])
    design=np.array(terms).T
    data=np.concatenate(E)
    beta=np.linalg.lstsq(design,data,rcond=None)[0]
    return beta[0],np.max(abs(design@beta-data))

def summarize(rec):
    a=rec['result']
    E=np.asarray(a['E'])
    L=a['L']
    sol,r=joint(L,E)
    grad,rg=joint(L,a['G'])
    Q=np.polynomial.polynomial.polyfit(1/np.asarray(L),a['charge'],2)[0]
    return dict(value=sol,max_residual=r,gauss_and_gap=max(abs(grad)),charge=Q,
                no_log=joint(L,E,logs=False)[0],skip_first=joint(L[1:],E[:,1:])[0],
                quadratic=joint(L,E,degree=2)[0],primitive=a['estimates'][0]['value'],
                multiplicative=next(it['value'] for it in a['estimates'] if it['reg']==1))
if __name__=='__main__':
    out={}
    for path in sorted(Path(sys.argv[1]).glob('*.json')):
        rec=json.loads(path.read_text())
        if 'settings' in rec and 'result' in rec:
            out[path.stem]=summarize(rec)
    print(json.dumps(out,indent=2,default=float))

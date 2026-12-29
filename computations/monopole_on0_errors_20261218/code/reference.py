"""Check the covariant vacuum add-back via angular zeta and tapered sums.
Reads logP0_l and the quadrature of hyqed_mirror_endpoint_20261009 without modifying them.
"""
import json, sys
from pathlib import Path
import numpy as np
import mpmath as mp
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base.parent/'hyqed_mirror_endpoint_20261009/code/audit_repair/extrapolation'))
from extrapolation_audit import mono_ref,fitform

# Expand the subtracted square root in Hurwitz zeta functions (see README).
def angular(Q,n):
    with mp.workdps(40):
        a=Q+mp.mpf('0.5')
        return float(mp.fsum(mp.binomial(.5,k)*(-Q*Q)**k*mp.zeta(2*k-2,a) for k in range(n)))

# Vary quadrature, window and curvature in the regulated trace difference.
def check(Q):
    L=np.arange(96,257,8)
    z=angular(Q,240)
    trials=[]
    seq={}
    for ng in (32,48):
        for x,v in zip((.3,.5),mono_ref(Q,L,(.3,.5),ng=ng)):
            seq[f'{ng}_{x}']=v.tolist()
            for lower in (96,128,160):
                for form in ('lnL/L+1/L','lnL/L+1/L+1/L2'):
                    c=fitform(L,v,form,lower)
                    trials.append(dict(ng=ng,x=x,lower=lower,form=form,limit=c[0],diff=c[0]-z))
    return dict(L=L.tolist(),angular=z,angular160=angular(Q,160),series=seq,fits=trials)

if __name__=='__main__':
    out={}
    for Q in range(1,5):
        a=out[Q]=check(Q)
        print(Q,a['angular'],[round(t['diff']*1e6,2) for t in a['fits']],flush=True)
        (base/'data/reference.json').write_text(json.dumps(out,indent=1)+'\n')

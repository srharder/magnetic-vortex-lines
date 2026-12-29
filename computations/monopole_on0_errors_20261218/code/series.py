"""Reduce the stored SO(3) kernels of hyqed_mirror_endpoint_20261009 and monopole_charge4_20261217,
and the shell runs of shells.py, to cutoff sequences. Use analytic vacuum logs and a combined
transverse integrand. Cross-check against the separate transverse sums of hyqed_mirror_endpoint_20261009
at the end of the range.
"""
import json, sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[1]
october=base.parent/'hyqed_mirror_endpoint_20261009'
sys.path[:0]=[str(october/'code/common'),str(october/'code/audit_repair/extrapolation')]
import hyqed_determinant as hd
import refpart
from extrapolation_audit import qed_L,pairrel_L

# Normalize data from different filenames, skipping the incomplete gauge kernels at Q=3.
def channels(raw):
    old=json.loads((october/'data/so3_store_J360_L60.json').read_text())
    for k in ('gauge','pair','gn'):
        yield 360,1,k,old[k]
    x=json.loads((october/'data/audit_repair/so3_monopole_pair_gauge_q2q3.json').read_text())
    yield 360,3,'pair',x['pair_q3']
    dec=json.loads((base.parent/'monopole_charge4_20261217/data/so3_kernels_q2_q4.json').read_text())
    for Q in (2,4):
        for k in ('gauge','pair'):
            yield 360,Q,k,dec[f'{k}_q{Q}']
    if raw:
        for J in (300,420):
            for Q in range(1,5):
                for k in ('gauge','pair','gn'):
                    yield J,Q,k,json.loads((Path(raw)/f'{J}_{Q}_{k}.json').read_text())

# Construct integrand for each angular momentum before applying the outer taper.
def reduce_store(S,Q,k,L):
    lo={'gauge':1,'gn':0,'pair':Q}[k]
    assert sorted(map(int,S))==list(range(lo,61))
    terms=[]
    for l in range(lo,61):
        d=S[str(l)]
        w,wt=np.array(d['w']),np.array(d['wt'])
        lam=l*(l+1)-(Q**2 if k=='pair' else 0)
        assert w[-1]**2+lam>=max(L)**2
        if k=='gauge':
            f=(np.array(d['logKE'])+d['logKB']-np.log(hd.vac_KE(l,w)*hd.vac_KB(l,w)))/2
        else:
            f=d['logK']-refpart.logP0_l(refpart.leff(lam),w)
            if k=='gn':
                f/=2
        terms.append((lam+w*w,(2*l+1)*wt*f/np.pi))
    u,v=map(np.concatenate,zip(*terms))
    result={}
    for x in (.3,.5):
        vals=[float(hd.taper(u/t**2,x)@v) for t in L]
        if k=='gauge':
            assert abs(qed_L(S,60,x)-vals[-1])<1e-9
        elif k=='pair':
            assert abs(pairrel_L(S,Q,60,x)-vals[-1])<1e-9
        result[str(x)]=vals
    return result

if __name__=='__main__':
    L=list(range(16,61,2))
    data=dict(L=L)
    audit=json.loads((october/'data/so3_validation_series.json').read_text())
    for J,Q,k,S in channels(sys.argv[1] if len(sys.argv)>1 else None):
        v=data[f'{J}_{Q}_{k}']=reduce_store(S,Q,k,L)
        if J==360 and Q==1 and k!='pair':
            for x,y in v.items():
                orig=audit[('qed' if k=='gauge' else 'gn')+'_x0='+x]
                assert max(abs(orig[str(t)]-z) for t,z in zip(L,y))<1e-9
        print(J,Q,k,*[round(z,8) for y in v.values() for z in y[::5]])
    f='series.json' if len(sys.argv)>1 else 'stored.json'
    (base/'data'/f).write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')

"""Score the frozen R36 angular steps before fitting angular powers.

Usage: python code/c29_angular_score.py r4rich|r4all|r5 [angular_steps.csv]
Use --check to test the identities and the pinned forecast with r3q.
Each point compares the upper and lower field cutoff on identical kernels.
"""
import hashlib
import io
import subprocess
import sys
import numpy as np
import pandas as pd
from c17_production import DATA
from c03_stageB_fits import DI

BLOB=('0ebad741f9c778bcfc6a838cf4b60c9599651859:'
      'computations/hyqed_endpoint_benchmarks_20261216/data/angular_steps.csv')
SHA='60e8563f873b5f8f510079251efc2a3d5e6c0c0ca8eee702b4fafedc0158158a'
RATIO=DI['A']/(DI['B']-DI['A'])
IDX=['from_lg','to_lg','x0','L','field']


# The forecast was frozen at 21:55:25 UTC on Dec 16 (a Git blob of the original repository). Do not fit a scale to it.
def forecast(file=None):
    raw=Path(file).read_bytes() if file else subprocess.check_output(['git','show',BLOB],cwd=DATA)
    if hashlib.sha256(raw).hexdigest()!=SHA:
        raise ValueError('Angular forecast checksum mismatch')
    t=pd.read_csv(io.BytesIO(raw))
    assert len(t)==4704 and not t.duplicated(IDX).any()
    return t[np.isfinite(t.to_lg)][IDX+['central']]


# The gap and common term are independent coordinates for the two endpoint traces.
def fields(t):
    labels=['lg','key','x0','L']
    rows=t[t.side=='B-A'].set_index(labels).sort_index()
    assert rows.index.is_unique
    y=rows[['D1A','D1B']].copy()
    y['gap']=rows.full_b_ref
    if 'DD' in rows:
        y['DD']=rows.DD
        y['half_DD']=y.DD/2
        for s in 'AB':
            side=t[t.side==s].set_index(labels).sort_index()
            assert rows.index.equals(side.index)
            y[s]=side.full_b_ref
        np.testing.assert_allclose(y.B-y.A,y.gap,atol=2e-13,rtol=0)
        y['common']=y.A-RATIO*y.gap
    return y


# Use all quarter steps and retain the sign of the upper-minus-lower step.
def differences(y,pairs):
    out=[]
    for lo,hi in pairs:
        q=(y.xs(hi,level='lg')-y.xs(lo,level='lg')).reset_index()
        assert np.isfinite(q.select_dtypes('number')).all().all()
        z=q.melt(id_vars=['key','x0','L'],var_name='field',value_name='observed')
        z['from_lg']=lo
        z['to_lg']=hi
        out.append(z)
    return pd.concat(out,ignore_index=True)


# Check the step sign and the common projection independently from D1 and DD.
def check(pred):
    y=fields(pd.read_csv(DATA/'c26_r3q.csv'))
    d=differences(y,[(12,16),(16,20)])
    for q,col in ((d,'observed'),(pred,'central')):
        p=q.pivot(index=IDX[:-1],columns='field',values=col)
        for key,rhs in [('gap',p.D1B-p.D1A),('A',p.D1A-p.DD/2),('B',p.D1B-p.DD/2),
                        ('common',p.A-RATIO*p.gap)]:
            np.testing.assert_allclose(p[key],rhs,atol=2e-10,rtol=0)
    assert len(d)==len(pred)==3136
    print('Verified the finite-cutoff predictions and the r3q projection identities.')


# Separate D1-only results from the four-geometry comparison. Never score infinity.
def main():
    stage=sys.argv[1]
    pred=forecast(*sys.argv[2:])
    if stage=='--check':
        check(pred)
        return
    assert stage in ('r4rich','r4all','r5')
    y=fields(pd.read_csv(DATA/f'c26_{stage}.csv'))
    steps=differences(y,[(20,24),(24,28)])
    q=steps[steps.key=='R36'].merge(pred,on=IDX,how='left',validate='one_to_one')
    assert q.central.notna().all()
    q['error']=q.observed-q.central
    stats=q[q.L>=6].groupby(['from_lg','to_lg','field']).agg(
        n=('error','size'),mean=('error','mean'),rms=('error',lambda a:np.mean(a**2)**.5),
        max_abs=('error',lambda a:abs(a).max()))
    assert len(q)==2*len(y.columns)*4*(41 if stage=='r5' else 49)
    steps.to_csv(DATA/f'c29_{stage}_steps.csv',index=False,float_format='%.15g')
    q.to_csv(DATA/f'c29_{stage}_score.csv',index=False,float_format='%.15g')
    stats.to_csv(DATA/f'c29_{stage}_summary.csv',float_format='%.15g')
    taper=q[q.L>=6].groupby(['from_lg','to_lg','field','x0']).agg(
        n=('error','size'),mean=('error','mean'),rms=('error',lambda a:np.mean(a**2)**.5),
        max_abs=('error',lambda a:abs(a).max()))
    taper.to_csv(DATA/f'c29_{stage}_by_taper.csv',float_format='%.15g')
    print(stats.to_string())


if __name__=='__main__':
    main()

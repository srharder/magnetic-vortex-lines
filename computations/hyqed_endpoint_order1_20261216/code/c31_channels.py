"""Recombine c26 sector integrals for angular tests and the split-(b) check.

Run python code/c31_channels.py STAGE after c26. Columns M0, M1, M2,
Mge2 and Mge3 are integrated relative traces before the counterterm.
M>0 includes both signs of M. The cumulative columns overlap individual
ones. Either M0+M1+Mge2 or M0+M1+M2+Mge3 is the complete relative trace.
"""
import sys
import numpy as np
import pandas as pd
from c17_production import DATA

IDX=['lg','key','x0','L']


# Preserve signs of the three independent combinations at fixed cutoffs.
def combined(parts):
    names=[f'M{i}' for i in range(17) if f'M{i}' in parts]
    geom={}
    for conf,g in parts.groupby('conf'):
        a=g.set_index(IDX).sort_index()[names+['split0']]
        assert a.index.is_unique
        a['Mge2']=a[names[2:]].sum(axis=1)
        a['Mge3']=a[names[3:]].sum(axis=1)
        geom[conf]=a[['M0','M1','M2','Mge2','Mge3','split0']]
    out={'B-A':geom['D1B']-geom['D1A']}
    if 'DD' in geom:
        for s in 'AB':
            out[s]=geom['D1'+s]-.5*geom['DD']
    return out


# Check both decompositions point by point and retain the original counterterm.
def assemble(t,parts):
    result=[]
    for side,comp in combined(parts).items():
        whole=t[t.side==side].set_index(IDX).sort_index()
        assert whole.index.equals(comp.index)
        np.testing.assert_allclose(comp.M2+comp.Mge3,comp.Mge2,rtol=0,atol=1e-13)
        full=comp.M0+comp.M1+comp.Mge2-whole.ct
        np.testing.assert_allclose(full,whole.full_b,rtol=0,atol=2e-12)
        comp['ct']=whole.ct
        comp['ref']=whole.ref
        comp['full_b_ref']=whole.full_b_ref
        comp['split_b_ref']=comp.split0+comp.M1+comp.Mge2-whole.ct+whole.ref
        result.append(comp.assign(side=side).reset_index())
    return pd.concat(result,ignore_index=True)


# Compare with the separately assembled Schur correction for the r3q pilot.
def check(t):
    ref=pd.read_csv(DATA/'c17_totals_r3q_lg20.csv')
    ref=ref[ref.key=='R36'].set_index(IDX+['side']).sort_index()
    obs=t[(t.lg==20)&(t.side!='B-A')&t.x0.isin([.3,.5])].set_index(IDX+['side']).sort_index()
    assert ref.index.equals(obs.index)
    diff=abs(obs.split_b_ref-ref.split_b-ref.ref).max()
    print('Maximum discrepancy in the c17 split (b) comparison',diff)
    assert diff<1e-10


if __name__=='__main__':
    stage=sys.argv[1]
    parts=pd.read_csv(DATA/f'c26_parts_{stage}.csv.gz')
    totals=pd.read_csv(DATA/f'c26_{stage}.csv')
    channels=assemble(totals,parts)
    if stage=='r3q':
        check(channels)
    channels.to_csv(DATA/f'c31_{stage}.csv.gz',index=False,float_format='%.16g',
                    compression={'method':'gzip','mtime':0})

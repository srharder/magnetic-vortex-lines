"""Score the frozen r3q predictions on the untouched single-Lambda r4 data.

Run after c17_production.py RAW r4 20 28 --singles and before any new fits.
Usage: python code/c24_score.py r4 [path/to/forecast_r4.csv]
The r4s option only scores L<=12 in the reduced check (a separate output).
The default forecast was read from a pinned Git blob of the original repository, which
is not part of this one. An explicit file must match the same published checksum.
--check validates the forecast and the score arithmetic without writing data.
"""
from pathlib import Path
import hashlib
import io
import subprocess
import sys
import numpy as np
import pandas as pd

DATA=Path(__file__).resolve().parents[1]/'data'
BLOB=('26e20bd1ad2b39b383c1b6a321197acf1cfae5cc:'
      'computations/hyqed_endpoint_benchmarks_20261216/data/forecast_r4.csv')
SHA='8db35ff468bb35277684c8080a0e3bda6d6bf4871c988857c840bb2730d27d7b'
INDEX=['side','x0','L','Lambda_b']
TARGETS=[42,48,56]
COMMON=[16,20,24,30,36]


# Use the exact bytes frozen on 2026-12-16 at 21:25:44 UTC.
def forecast(file=None):
    raw=(Path(file).read_bytes() if file else
         subprocess.check_output(['git','show',BLOB],cwd=DATA))
    if hashlib.sha256(raw).hexdigest()!=SHA:
        raise ValueError('Forecast checksum mismatch')
    d=pd.read_csv(io.BytesIO(raw)).set_index(INDEX).sort_index()
    expected=pd.MultiIndex.from_product([['A','B'],[.3,.5],range(6,17,2),TARGETS],names=INDEX)
    assert d.index.equals(expected)
    assert (d.spread>0).all()
    ref=d.index.get_level_values('side').map({'A':.048515,'B':.192188})
    np.testing.assert_allclose(d.full_b_ref-d.full_b,ref,atol=2e-14,rtol=0)
    return d


# Accept only a complete separate grid of single-cutoff totals.
def measurements(run,lg):
    part='' if run=='r3q' else 'singles_'
    four=DATA/'c26_r4fullsingle.csv'
    if run=='r4' and four.exists():
        q=pd.read_csv(four)
        t=q[(q.lg==lg)&(q.side!='B-A')&q.x0.isin([.3,.5])].copy()
        t['D1']=np.where(t.side=='A',t.D1A,t.D1B)
        t['run']=run
    else:
        t=pd.read_csv(DATA/f'c17_totals_{part}{run}_lg{lg}.csv')
    assert (t.run==run).all() and (t.lg==lg).all()
    if part:
        assert t.key.str.startswith('S').all()
    t=t[t.key.str.startswith('S')].copy()
    t['Lambda_b']=t.key.str[1:].astype(int)
    z=t.set_index(INDEX).sort_index()
    assert z.index.is_unique
    np.testing.assert_allclose(z.full_b,z.D1-z.DD*.5-z.ct,atol=2e-12,rtol=0)
    return z[['full_b_ref','full_b','D1','DD','ct']]


# Score the absolute predictions. Do not remove any measured offset.
def scores(predicted,observed):
    d=predicted.rename(columns={'full_b_ref':'pred_ref','full_b':'pred_relative'}).copy()
    y=observed.loc[d.index]
    d['observed_ref']=y.full_b_ref
    d['error']=d.observed_ref-d.pred_ref
    np.testing.assert_allclose(d.error,y.full_b-d.pred_relative,atol=3e-14,rtol=0)
    d['ratio']=d.error.abs()/d.spread
    d['within_spread']=d.ratio<=1
    assert np.isfinite(d).all().all()
    stats=d.groupby(['side','Lambda_b']).agg(
        n=('error','size'),mean=('error','mean'),
        rms=('error',lambda e:np.sqrt(np.mean(e**2))),
        max_abs=('error',lambda e:abs(e).max()),
        max_ratio=('ratio','max'),within=('within_spread','sum'))
    return d,stats


# Report the energy and angular changes separately for all common L and tapers.
def difference(new,old,lam):
    a=new[new.index.get_level_values('Lambda_b').isin(lam)]
    b=old.loc[a.index]
    delta=a-b
    assert np.isfinite(delta).all().all()
    # c17 uses the stored October c1 while c26 integrates the taper.
    # Keep this known small difference instead of assuming exact cancellation.
    assert abs(delta.ct).max()<1.e-11
    np.testing.assert_allclose(delta.full_b,delta.D1-.5*delta.DD-delta.ct,atol=5e-12,rtol=0)
    return delta


# Check the sign and scale by a known displacement of twice each model spread.
def check(pred):
    test=pred.copy()
    for name in ('full_b','full_b_ref'):
        test[name]+=2*pred.spread
    d,g=scores(pred,test)
    np.testing.assert_allclose(d.error,2*pred.spread,atol=2e-15,rtol=0)
    assert g.n.sum()==72 and g.within.sum()==0
    a=measurements('r3q',20)
    assert (difference(a,a,COMMON)==0).all().all()
    print('Verified 72 frozen predictions, known displacement and zero common-grid difference.')


# The reduced and full grids are independent targets. Only r4 spans all 72.
def main():
    run=sys.argv[1]
    pred=forecast(*sys.argv[2:])
    if run=='--check':
        check(pred)
        return
    assert run in ('r4','r4s')
    if run=='r4s':
        pred=pred[pred.index.get_level_values('L')<=12]
    raw=measurements(run,20)
    point,stats=scores(pred,raw)
    assert len(point)==(72 if run=='r4' else 48)
    results={'point':point,'stats':stats,
             'minus_r3q':difference(raw,measurements('r3q',20),COMMON)}
    results['by_taper']=point.groupby(['side','Lambda_b','x0']).agg(
        n=('error','size'),mean=('error','mean'),rms=('error',lambda e: np.sqrt(np.mean(e**2))),
        max_abs=('error',lambda e:abs(e).max()))
    if run=='r4':
        results['lg28_minus_20']=difference(measurements(run,28),raw,COMMON+TARGETS)
    for name,table in results.items():
        table.to_csv(DATA/f'c24_{run}_{name}.csv',float_format='%.15g')
    print(stats.to_string())


if __name__=='__main__':
    main()

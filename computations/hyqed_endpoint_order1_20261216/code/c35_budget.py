"""Fixed outer regressions and signed changes for the registered endpoint analysis.

Use --gap on the D1 grid, then rerun without --gap after DD arrives.
Use --r5 for the held-out angular and grid checks. --refined reads a CSV
in the c26 format with R48 and R56 at both upper angular cutoffs.
A numerical budget by itself cannot certify the independent checks.
"""
import argparse
import numpy as np
import pandas as pd
from c32_shapes import DATA,MOMENTS,SHAPES
from c34_curves import TOL,curves
from c03_stageB_fits import PC

START={0.:6.5,.15:8.,.3:9.5,.5:14.}
INNER=['R56','R48','joint','f1.50545','f5.11958','f5.68271']
ANGULAR=[*SHAPES,'anchor24','sector']


# Intersect the common window with the four fixed shoulder thresholds.
def select(y,lo=8,hi=16,drop=None):
    x,L=(y.index.get_level_values(k) for k in ('x0','L'))
    group=y[(L>=lo)&(L<=hi)&(L>=x.map(START))&(x!=drop)]
    expect=[(a,l) for a,s in START.items() if a!=drop for l in np.arange(max(s,lo),hi+.1,.25)]
    assert list(group.index)==expect
    return group


# Retain coefficients, residual norms and constant weights, without statistical errors.
def outer(series,lo=8,hi=16,drop=None,form='base'):
    q=select(series,lo,hi,drop)
    x,L=(q.index.get_level_values(k).to_numpy() for k in ('x0','L'))
    y=q.to_numpy()
    m=MOMENTS.loc[x]
    columns={'intercept':L**0}
    if form!='core':
        columns['b1']=m.m1.to_numpy()/L
    if form in ('core','nearby'):
        columns['b_core']=m.m_core.to_numpy()/L**PC
    columns['b3']=m.m3.to_numpy()/L**3
    if form=='log':
        columns['logL']=np.log(L)
    design=np.column_stack(list(columns.values()))
    coeffs,_,rank,_=np.linalg.lstsq(design,y,rcond=None)
    assert rank==len(columns)
    d=y-design@coeffs
    return dict(zip(columns,coeffs),n=len(y),rms=np.mean(d*d)**.5,max_abs=max(abs(d)),
                leverage=sum(abs(np.linalg.pinv(design)[0])))


# Use the same set of primary rows for validation as for the final fit.
def diagnostic(tests,side):
    rows=[]
    for name,table in tests.items():
        hi=14 if name in ('r5_grid','angular_r5') else 16
        y=select(table[side],hi=hi)
        key='r5_grid' if name=='r5_grid' else name.split('_')[0]
        a,b=TOL[key]
        rms=np.mean(y**2)**.5
        mx=abs(y).max()
        rows.append(dict(side=side,check=name,n=len(y),mean=y.mean(),rms=rms,max_abs=mx,
                         pass_rows=rms<=a and (b is None or mx<=b)))
    return rows


# Refit every choice coherently and keep sensitivity-only forms separate.
def fit_variants(ys,tests,side):
    series=ys['central'][side]
    table={k:outer(v[side]) for k,v in ys.items()}
    for a,b in [(6.5,12),(8,14),(10,16)]:
        table[f'window_{a}_{b}']=outer(series,a,b)
    for x in START:
        table[f'drop_{x}']=outer(series,drop=x)
    for form in ('core','log','nearby'):
        table[form]=outer(series,form=form)
    q=pd.DataFrame.from_dict(table,orient='index')
    q['shift']=q.intercept-q.at['central','intercept']
    # The grid and angular validation comparisons are signed differences
    # on 8 to 14, so their shifts must be applied to that shorter window.
    for k in ('r5_grid','angular_r5'):
        if k in tests:
            y=tests[k][side]
            z=outer(y,hi=14)
            baseline=series.loc[y.index]
            shifted=outer(baseline+y,hi=14)
            change=shifted['intercept']-q.loc['window_8_14','intercept']
            np.testing.assert_allclose(change,z['intercept'],atol=1e-12,rtol=0)
            q.loc[k]=dict(shifted,shift=change)
    return q.rename_axis('variation').assign(side=side)


# Report explicit comparisons, leaving an absent numerical check open.
def budget(q,checks,side):
    delta=abs(q['shift'])
    center=q.at['central','intercept']
    ix=list(q.index)
    windows=[x for x in ix if x.startswith('window_')]
    drops=[x for x in ix if x.startswith('drop_')]
    angular=ANGULAR+(['angular_r5'] if 'angular_r5' in ix else [])
    grid=[x for x in ('r5_grid','refined') if x in ix]
    err_grid=max([0.]+list(delta.loc[grid]))
    ref=.00006 if side=='gap' else .00003
    inn=delta.loc[INNER].max()
    ang=delta.loc[angular].max()
    win=delta.loc[windows].max()
    omit=delta.loc[drops].max()
    out=max(win,omit,delta.core,.0012)
    total=inn+ang+out+delta.split+err_grid+ref
    crit=dict(primary=(q.at['central','rms'],.001),windows=(win,.004),omit=(omit,.003),
              core=(delta.core,.003),inner=(inn,.005),angular=(ang,.005),split=(delta.split,.004),
              grid=(err_grid,.003))
    failed=[k for k,(v,b) in crit.items() if v>b]+[d['check'] for d in checks if not d['pass_rows']]
    missing=[k for k in ('angular_r5','r5_grid','refined') if k not in ix]
    envelope=q.loc[['central',*INNER,*angular,*windows,*drops,'core','split'],'intercept']
    return dict(side=side,central=center,inner=inn,angular=ang,outer=out,trace=delta.split,
                grid=err_grid,reference=ref,partial_sum=total,
                lower=envelope.min()-err_grid-ref,upper=envelope.max()+err_grid+ref,
                failed=','.join(failed),missing=','.join(missing))


# Only call after the forecast comparisons exist for this dataset.
def run(gap,r5,refined):
    stage='r4rich' if gap else 'r4all'
    singles='r4single' if gap else 'r4fullsingle'
    for k in ['c27_predictions' if gap else 'c24_r4_point','c29_'+stage+'_score']:
        assert (DATA/(k+'.csv')).is_file(), 'Score frozen forecasts first'
    t=pd.read_csv(DATA/f'c26_{stage}.csv')
    sectors=pd.read_csv(DATA/f'c31_{stage}.csv.gz')
    single=pd.read_csv(DATA/f'c26_{singles}.csv')
    high=pd.read_csv(DATA/'c26_r5.csv') if r5 else None
    if r5 and gap:
        high=high[high.side=='B-A']
    new=pd.read_csv(refined) if refined else None
    if gap and refined:
        new=new[new.side=='B-A']
    fits,ys,tests,bend=curves(t,sectors,single,high,new)
    shapes=pd.DataFrame([dict(channel=k,form=f,**v) for k,a in fits.items() for f,v in a.items()])
    comparisons=[]
    intercepts=[]
    results=[]
    for side in ys['central']:
        rows=diagnostic(tests,side)
        q=fit_variants(ys,tests,side)
        comparisons.extend(rows)
        intercepts.append(q.reset_index())
        results.append(budget(q,rows,side))
    tables=dict(shapes=shapes,checks=pd.DataFrame(comparisons),bend=bend,
                fits=pd.concat(intercepts,ignore_index=True),budget=pd.DataFrame(results))
    for label,series in [('curves',ys),('residuals',tests)]:
        tables[label]=pd.concat(series,names=['variation']).reset_index()
    for k,df in tables.items():
        df.to_csv(DATA/f'c35_{stage}_{k}.csv',index=False,float_format='%.15g')
    print(tables['budget'].to_string(index=False))
    print('Independent fit, kernel and bend checks require separate verification.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gap',action='store_true')
    p.add_argument('--r5',action='store_true')
    p.add_argument('--refined')
    run(**vars(p.parse_args()))

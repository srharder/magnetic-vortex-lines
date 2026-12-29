"""Estimate finite parts and deterministic sensitivities from saved series.
Only compare to published values after the extrapolation.
"""
import json,sys
import numpy as np
from pathlib import Path
folder=Path(__file__).resolve().parents[1]/'data'

# Load a checked-in JSON series.
def load(name):
    return json.loads((folder/name).read_text())

# Fit the intercept and save the maximum residual on each window.
def fit(L,v,form,low,high):
    mask=(L>=low)&(L<=high)
    X=np.stack([(low/L[mask])**int(p) for p in '0'+form],axis=1)
    y=np.asarray(v)[mask]
    c=np.linalg.lstsq(X,y,rcond=None)[0]
    return dict(form=form,low=low,high=high,value=c[0],residual=max(abs(y-X@c)))

# Benchmark the asymptotic power on a geometric triple of actual cutoffs.
def slope(L,v):
    a,b,c=[v[list(L).index(l)] for l in (20,40,80)]
    return float(np.log2(abs((a-b)/(b-c))))

# Separate fit, shell, quadrature and sector-engine dependence.
def component(Q,k,other):
    direct=[load(f'direct_{id}_{Q}.json') for id in ('640_96_12','480_96_12','640_96_10','240_60_8')]
    L=np.array(direct[0]['L'])
    primary='13' if k=='pair' else '3'
    forms=[primary,'1','12'] if k=='pair' else [primary,'1','2']
    trials=[]
    powers={}
    for x,v in direct[0][k].items():
        powers[x]=slope(L,v)
        for lo,hi in [(32,60),(32,80),(32,96),(48,80),(48,96),(64,96)]:
            for f in forms:
                trials.append(dict(x=x,**fit(L,v,f,lo,hi)))
    center=np.mean([t['value'] for t in trials if t['low']==32 and t['high']==96 and t['form']==primary])
    shifts={}
    sets={tag:(d['L'],d[k]) for tag,d in zip(('J480','ng10','J240'),direct[1:])}
    for J in (300,360,420):
        key=f'{J}_{Q}_{k}'
        if key in other:
            sets[f'sector{J}']=(other['L'],other[key])
    for tag,(levels,curves) in sets.items():
        levels=np.array(levels)
        assert np.all(levels==L[:len(levels)])
        shifts[tag]=max(max(abs(np.array(v)-direct[0][k][x][:len(v)])[levels>=32]) for x,v in curves.items())
    budget=dict(fits=max(abs(t['value']-center) for t in trials),
                shells=max(shifts['J480'],shifts['J240']),quadrature=shifts['ng10'],
                sector=max([v for key,v in shifts.items() if key.startswith('sector')]+[0.]))
    ref=0.
    if k=='pair':
        r=load('reference.json')[str(Q)]
        ref=r['angular']
        budget['reference']=max(abs(t['diff']) for t in r['fits'])
    return dict(value=center+ref,error=sum(budget.values()),budget=budget,shifts=shifts,
                powers=powers,reference=ref,trials=trials)

# Sum absolute shifts without assuming independence or a probability model.
def add(*parts):
    return {k:sum(p[k] for p in parts) for k in ('value','error')}

# Compare with the cited papers, with monopole_charge4_20261217 and with the printed table 5.
def compare(Q,other):
    i=Q-1
    G,P,D=[component(Q,k,other) for k in ('gauge','pair','gn')]
    H=add(G,P)
    Z=add(G,D,D)
    qed=[-.038138,-.19340,-.42109,-.70482][i]
    neutral=[.102846,.18663,.26528,.3426][i]
    early=[-.0383,-.194,-.422,-.706][i]
    printed=[.0243,-.0321,-.1343,-.2708][i]
    differences=dict(dupuisG=G['value']-qed,
                     dupuisZ=Z['value']-neutral,dyer=G['value']-early,
                     paper=H['value']-printed,singleReal=G['value']+D['value']-neutral)
    return dict(G=G,P=P,D=D,H=H,Z=Z,differences=differences)

if __name__=='__main__':
    other=load('series.json' if (folder/'series.json').exists() else 'stored.json')
    out={}
    for Q in range(1,5):
        d=out[Q]=compare(Q,other)
        for k in 'GPDHZ':
            v=d[k]
            print(Q,k,'%.9f ±%.2f micro'%(v['value'],1e6*v['error']),
                  ' '.join('%s=%.2f'%(tag,z*1e6) for tag,z in v.get('budget',{}).items()),
                  *['%.2f'%z for z in v.get('powers',{}).values()])
        print(' '.join('%s=%.1f'%(tag,z*1e6) for tag,z in d['differences'].items()))
    (folder/'results.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')

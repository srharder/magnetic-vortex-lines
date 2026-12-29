"""Angular sensitivity of R36 and the residual at high L against the reference [4,10] fit.

Usage: python code/c28_angular.py [r3q|r4rich]
Angular steps are sensitivities only. At l_g=12, high L samples encounter
the truncated basis and are deliberately retained as diagnostics. Only
measure the high-L bend on grids reaching the nominal outer field scale.
"""
import sys
import numpy as np
import pandas as pd
from c17_production import DATA
from c03_stageB_fits import PC


# Inspect the whole quarter grid from its first point to the first threshold crossing.
def sensitivity(t):
    details=[]
    for key,g in t.groupby(['side','key','x0']):
        p=g.pivot(index='L',columns='lg',values='full_b_ref').sort_index()
        assert len(p)==49 and np.isfinite(p).all().all()
        for lo,hi in zip(p.columns,p.columns[1:]):
            delta=p[hi]-p[lo]
            failed=delta[delta.abs()>.001]
            first=failed.index.min() if len(failed) else np.nan
            last=first-.25 if len(failed) else 16.
            details.append([*key,lo,hi,last,first,*(delta.loc[i] for i in (8,12,12.5,12.75,14,16))])
    return pd.DataFrame(details,columns=['side','key','x0','low','high','last_contiguous','first_miss',
        'change8','change12','change12_50','change12_75','change14','change16'])


# Fit only on L=4,4.25,...,10 and quote the measured minus predicted difference.
def bend(t):
    details=[]
    for group,g in t[(t.side=='B-A')&(t.lg>=16)].groupby(['lg','key','x0']):
        y=g.set_index('L').full_b_ref.sort_index()
        xx=y.index.to_numpy()
        assert np.array_equal(xx,np.arange(4,16.1,.25))
        X=np.stack([xx**0,1/xx],axis=1)
        mask=xx<=10
        b=np.linalg.lstsq(X[mask],y[mask].to_numpy(),rcond=None)[0]
        d=y-X@b
        details.append([*group,*b,*(d.loc[i] for i in (12,14,16)),y.loc[16]])
    return pd.DataFrame(details,columns=['lg','key','x0','const','inv','res12','res14','res16','B_minus_A_16'])


# Implement the prospective rule fixed before r4.
# Both tapers have equal numbers of observations and a single shared intercept.
def prospective(t):
    moments=pd.read_csv(DATA/'c25_moments.csv').set_index('x0')
    sel=t[(t.side=='B-A')&(t.lg>=16)&t.x0.isin([.3,.5])]
    rows=[]
    for (lg,key),g in sel.groupby(['lg','key']):
        y=g.full_b_ref.to_numpy()
        L=g.L.to_numpy()
        preds=[]
        cols={}
        for power,label in [(1.,'m1'),(PC,'m_core')]:
            basis=g.x0.map(moments[label]).to_numpy()/L**power
            design=np.column_stack([np.ones(len(g)),basis])
            for lo,hi in [(6,12),(8,16)]:
                idx=(L>=lo)&(L<=hi)
                assert idx.sum()==2*(1+4*(hi-lo))
                b=np.linalg.lstsq(design[idx],y[idx],rcond=None)[0]
                cols[f'{label}_intercept_{hi}']=b[0]
                if hi==12:
                    preds.append(design@b)
                    cols[f'{label}_rms']=np.mean((preds[-1][idx]-y[idx])**2)**.5
        err=y-np.mean(preds,axis=0)
        for x in (.3,.5):
            row=dict(lg=lg,key=key,x0=x,**cols)
            for h in (14,16):
                idx=(g.x0.to_numpy()==x)&(L>h-2)&(L<=h)
                assert idx.sum()==8
                row[f'e{h}']=np.mean(err[idx])
            rows.append(row)
    return pd.DataFrame(rows)


if __name__=='__main__':
    run=sys.argv[1] if len(sys.argv)>1 else 'r3q'
    assert run in ('r3q','r4rich')
    t=pd.read_csv(DATA/f'c26_{run}.csv')
    for name,f in [('angular',sensitivity),('bend',bend),('prospective',prospective)]:
        f(t).to_csv(DATA/f'c28_{name}_{run}.csv',index=False,float_format='%.14g')

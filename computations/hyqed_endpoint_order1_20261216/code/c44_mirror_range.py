"""Conditional mirror projections on matched r4 variations, never certified limits.

Keep the additional fermion level at the fixed saddle and preserve matched
subtractions in the difference. The box of leading and reference offsets
is propagated at all corners. Missing high-v grid and 1/N effects are
excluded. The paper quotes the rows 'conditional' with the variation 'central'.
"""
from itertools import product
import numpy as np
import pandas as pd
from c35_budget import INNER,ANGULAR,DATA


# Build each corner using the directly propagated G in the numerator.
def bars(j,eps,group,variation,a,b,g,ra,rb):
    np.testing.assert_allclose(b-a,g,atol=1e-10,rtol=0)
    for u,v,w in [(0.,0.,0.)]+list(product((-1.,1.),repeat=3)):
        lo=.24376+a+eps+u*ra+w*6e-12
        hi=.92330+b+v*rb
        signed=.92330-.24376+g-eps+v*rb-u*ra-w*6e-12
        np.testing.assert_allclose(hi-lo,signed,atol=1.e-10,rtol=0)
        yield dict(group=group,variation=variation,j=j,cornerA=u,cornerB=v,cornerE=w,
                   A_level=lo,B=hi,B_minus_A_level=signed,absolute_gap=abs(signed),
                   percent=200*abs(signed)/(hi+lo))


# Keep exactly the intercept choices from c35 and verify the envelope.
def run():
    levels=pd.read_csv(DATA/'c20_levels.csv')
    levels=levels[levels.basis_size==300]
    allfits=pd.read_csv(DATA/'c35_r4all_fits.csv')
    q=allfits.pivot(index='variation',columns='side',values='intercept')
    keep=['central',*INNER,*ANGULAR,'angular_r5','core','split']
    keep+=[v for v in q.index if v.startswith(('window_','drop_'))]
    y=q.loc[keep]
    stats=pd.read_csv(DATA/'c35_r4all_budget.csv').set_index('side')
    for name in stats.index:
        row=stats.loc[name]
        r=row.reference+row.grid
        np.testing.assert_allclose([y[name].min()-r,y[name].max()+r],
                                   [row.lower,row.upper],atol=2.e-13,rtol=0)
    out=[]
    for j in (0,1):
        eps=levels[levels.jprime.abs()==j].lowest_nonzero_abs.mean()
        out.extend(bars(j,eps,'leading','no_determinant',0.,0.,0.,.0002,.0003))
        for v,r in y.iterrows():
            out.extend(bars(j,eps,'conditional',v,r.A,r.B,r.gap,
                            .00023+stats.at['A','grid'],.00033+stats.at['B','grid']))
    z=pd.DataFrame(out)
    z.to_csv(DATA/'c44_mirror.csv',index=False,float_format='%.15g')
    summaries=[]
    for (group,j),t in z.groupby(['group','j']):
        mask=(t.cornerA==0)&t.variation.isin(['no_determinant','central'])
        for name in ('A_level','B','B_minus_A_level','absolute_gap','percent'):
            summaries.append(dict(group=group,j=j,quantity=name,central=t.loc[mask,name].item(),
                                  lower=t[name].min(),upper=t[name].max()))
    s=pd.DataFrame(summaries)
    s.to_csv(DATA/'c44_summary.csv',index=False,float_format='%.15g')
    print(s[s.quantity!='B_minus_A_level'].round(6).to_string(index=False))


if __name__=='__main__':
    run()

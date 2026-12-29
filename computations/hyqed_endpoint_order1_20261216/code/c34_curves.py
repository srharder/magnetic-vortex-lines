"""Propagate fixed inner and angular variations through matched endpoint curves.

The protocol is the analysis plan fixed in advance. No outer fit enters the shape
training. This file constructs the curves and row residuals for c35. Rows
are indexed by (x0,L), columns by observable, with matching subtractions.
"""
import numpy as np
import pandas as pd
from c32_shapes import DATA,SHAPES,RATIO,train,predict
from c33_joint import audit
from c28_angular import prospective

F=.931692
POWERS={'M0':2.75,'M1':1.,'Mge2':2.}
IDX=['x0','L']
TOL={'ratio':(.001,None),'joint':(.002,None),'heldout56':(.0005,.002),
     'angular':(.0003,.001),'r5_grid':(.001,None)}


# Preserve the direct D1 difference even when both endpoints are present.
def matrix(t,name='full_b_ref'):
    y=t.pivot(index=['lg',*IDX],columns='side',values=name).rename(columns={'B-A':'gap'})
    assert np.isfinite(y).all().all()
    if 'A' in y:
        np.testing.assert_allclose(y.B-y.A,y.gap,rtol=0,atol=1e-9)
    return y


# Only the angular increments need a projection into the common channel.
def extrapolate(y,fit,form='central',anchor=28,stop=np.inf):
    y1=y.xs(anchor,level='lg')
    diff=y1-y.xs(anchor-4,level='lg')
    if 'A' in y:
        diff['common']=diff.A-RATIO*diff.gap
    step=predict(diff,fit,form,anchor,stop,anchor-4,anchor)[y.columns]
    assert np.isfinite(step).all().all()
    if np.isfinite(stop):
        return y.xs(stop,level='lg')-y1-step
    return y1+step


# Richardson combination applied at fixed g and fixed angular sector.
def corrected(t,name='full_b_ref',factor=F):
    a,b=(matrix(t[t.key==key],name) for key in ('R48','R56'))
    assert a.index.equals(b.index)
    return b+factor*(b-a)


# Sector stress test for the distinct responses of the gauge and phase modes.
def sector_variant(channels):
    y=corrected(channels).xs(28,level='lg').copy()
    for name,p in POWERS.items():
        part=corrected(channels,name)
        y+=(part.xs(28,level='lg')-part.xs(24,level='lg'))/((28/24)**p-1)
    return y


# Add the new angular comparison and the signed r5-minus-r4 grid shift.
def r5_errors(t5,r36,fit):
    y=matrix(t5[t5.key=='R36'])
    a=y.xs(28,level='lg')
    b=r36.xs(28,level='lg').loc[a.index]
    return {'angular_r5':extrapolate(y,fit,stop=40),'r5_grid':a-b}


# Carry through exactly the same two finite inner estimates in the bend test.
def bend_checks(raw,limits):
    frames=[]
    for key,grid in raw.items():
        for g in (20,24,28,np.inf):
            a=grid.xs(g,level='lg') if np.isfinite(g) else limits[key]
            frames.append(a.gap.rename('full_b_ref').reset_index().assign(lg=g,key=key,side='B-A'))
    # pandas grouping may drop infinite keys when use_inf_as_na is set.
    z=prospective(pd.concat(frames,ignore_index=True))
    assert len(z)==24
    return z


# No extrapolation uses a held-out upper angular step for estimating a shape.
def curves(t,channels,single,t5=None,refined=None):
    fit=train(t)
    raw={key:matrix(t[t.key==key]) for key in ('R36','R48','R56')}
    a,b,c=(raw[k] for k in ('R36','R48','R56'))
    x=corrected(t)
    j=audit(single).reset_index()
    joint=matrix(j,'joint')
    held=matrix(j,'heldout56')
    step=c-b-(b-a)/6.23928
    tests={}
    for g in (24,28):
        for name,y in [('ratio',step),('joint',joint-x.loc[joint.index]),('heldout56',held)]:
            tests[f'{name}_{g}']=y.xs(g,level='lg')
    for name in ('R36','R56'):
        tests['angular_'+name]=extrapolate(raw[name],fit,anchor=24,stop=28)
    if t5 is not None:
        tests.update(r5_errors(t5,a,fit))
    result={'central':extrapolate(x,fit),'joint':extrapolate(joint,fit),
            'anchor24':extrapolate(x,fit,anchor=24),'sector':sector_variant(channels),
            'split':extrapolate(corrected(channels,'split_b_ref'),fit)}
    for key,y in raw.items():
        result[key]=extrapolate(y,fit)
    for f in (1.50545,5.11958,5.68271):
        result[f'f{f}']=extrapolate(c+f*(c-b),fit)
    for form in SHAPES:
        result[form]=extrapolate(x,fit,form)
    if refined is not None:
        result['refined']=extrapolate(corrected(refined),fit)
    for y in [*result.values(),*tests.values()]:
        assert np.isfinite(y).all().all() and y.index.is_unique
        if 'A' in y:
            np.testing.assert_allclose(y.B-y.A,y.gap,rtol=0,atol=1e-9)
    return fit,result,tests,bend_checks(raw,result)

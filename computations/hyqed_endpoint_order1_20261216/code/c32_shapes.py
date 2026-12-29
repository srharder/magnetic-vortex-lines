"""Independent angular response for the registered analysis.

The definitions follow the analysis rules fixed before the r4 data were examined.
No code of the independent check is imported. Evaluate integrals by their hypergeometric
primitive after the change of variable z=1/g. The fit is unweighted in
logarithms of the two finite-step ratios.
"""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import hyp1f1
from c29_angular_score import DATA,fields,RATIO

MOMENTS=pd.read_csv(DATA/'c25_moments.csv').set_index('x0')
SHAPES=('linear','square','pure','shift')


# Integrate the response from one angular edge to another, including infinity.
def moment(g0,g1,u,p,b,n,offset=0.):
    def primitive(g):
        if np.isinf(g):
            return 0.
        z=1/(g+offset)
        return z**p/p*hyp1f1(p/n,1+p/n,b*(z*u)**n)
    return primitive(g0)-primitive(g1)


# All four shoulders enter the shape fits, including those suppressed later
# when selecting shell-safe rows in the outer regression.
def coordinate(index):
    return index.get_level_values('L').to_numpy()*index.get_level_values('x0').map(MOMENTS.I_W).to_numpy()


# Fit one channel, with its own p and drift or offset. Never use g>20 here.
def fit_channel(q):
    L=q.index.get_level_values('L')
    use=q[(L>=6)&(L<=12)]
    assert len(use)==4*25 and np.isfinite(use).all().all()
    a=(use[16]-use[12]).to_numpy()
    b=(use[20]-use[16]).to_numpy()
    if np.any(a*b<=0):
        raise ValueError('Angular training step changes sign')
    target=np.log(a/b)
    u=coordinate(use.index)
    result={}
    for form in SHAPES:
        n=2 if form=='square' else 1
        def unpack(pars):
            if form=='shift':
                return (2.,0.,1,pars[0])
            return (pars[0],pars[1] if len(pars)>1 else 0.,n,0.)
        def error(pars):
            pars=unpack(pars)
            return np.log(moment(12,16,u,*pars)/moment(16,20,u,*pars))-target
        if form=='shift':
            init,bounds=[3.],([-10.],[100.])
        elif form=='pure':
            init,bounds=[1.],([.01],[6.])
        else:
            init,bounds=[1.,0.],([.15,-2.],[4.,3.])
        fit=least_squares(error,init,bounds=bounds,xtol=1e-13,ftol=1e-13,gtol=1e-13)
        assert fit.success
        p,drift,n,offset=unpack(fit.x)
        result[form]=dict(p=p,b=drift,n=n,offset=offset,rms=np.mean(fit.fun**2)**.5,
                          boundary=bool(fit.active_mask.any()))
    return result


# R36 alone trains every response, irrespective of which inner variant follows.
def train(t):
    base=t[(t.key=='R36') & t.lg.isin([12,16,20])]
    y=fields(base).droplevel('key')
    fits={}
    for col in ('half_DD','gap','common'):
        if col in y:
            fits[col]=fit_channel(y[col].unstack('lg'))
    return fits


# Average the two response ratios, retaining both individual alternatives.
def factor(index,shapes,form,lo,hi,anchor0,anchor1):
    u=coordinate(index)
    ratios=[]
    for f in (('linear','square') if form=='central' else (form,)):
        spec=shapes[f]
        pars=tuple(spec[k] for k in ('p','b','n','offset'))
        ratios.append(moment(lo,hi,u,*pars)/moment(anchor0,anchor1,u,*pars))
    return np.mean(ratios,axis=0)


# Recombine the projected increments before comparing endpoint observables.
def predict(steps,fits,form,lo,hi,anchor0,anchor1):
    result=pd.DataFrame(index=steps.index)
    for col in fits:
        if col in steps:
            result[col]=steps[col]*factor(steps.index,fits[col],form,lo,hi,anchor0,anchor1)
    if 'common' in result:
        result['A']=result.common+RATIO*result.gap
        result['B']=result.A+result.gap
    if 'half_DD' in result:
        result['DD']=2*result.half_DD
        result['D1A']=result.A+result.half_DD
        result['D1B']=result.B+result.half_DD
    return result


# Verify quadrature, channel reconstruction and drift definitions on r3q only.
def pilot():
    from scipy.integrate import quad
    from c29_angular_score import forecast
    for n in [1,2]:
        for g in (28,np.inf):
            v=quad(lambda u:u**-2.34*np.exp(.5*(10/u)**n),24,g,epsabs=1e-13)[0]
            np.testing.assert_allclose(moment(24,g,10,1.34,.5,n),v,atol=1e-12,rtol=0)
    q=pd.read_csv(DATA/'c26_r3q.csv')
    f=train(q)
    y=fields(q).droplevel('key')
    steps=y.xs(20,level='lg')-y.xs(16,level='lg')
    table=forecast()
    for lo,hi in ((20,24),(24,28)):
        estimate=predict(steps,f,'central',lo,hi,16,20)
        z=table[table.from_lg==lo].pivot(index=['x0','L'],columns='field',values='central')
        assert z.index.equals(estimate.index)
        err=abs(estimate-z).max()
        print(lo,hi,'max errors',err.round(11).to_dict())
        assert err.max()<1e-6
    print({c:[round(v[k]['p'],5) for k in ('linear','square','pure')] for c,v in f.items()})


if __name__=='__main__':
    pilot()

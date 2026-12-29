"""Extrapolate the stored QED3 tables: inner cutoff, angular ceiling, then outer cutoff L.
The fit laws and tolerances were fixed before the tables were computed. Only the matched
difference is fitted, and a failed test is kept in the output.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import roots_legendre
from functools import lru_cache
from spectra import hd,DATA

L=np.arange(4.,16.01,.25)
X0=np.array([0.,.15,.30,.50])
MIN=np.array([6.5,8.,9.5,14.])
V=np.array([16.,20.,24.,30.,36.,42.,48.,56.,64.,72.])
T=.005
CENTRAL=.93169163435
LAWS=['v4','v5','v2.5','v2log','v1log','v0.5']

# Verify the input bytes and matched cancellation; keep both traces throughout.
def load(label,angle):
    path=DATA/(label+'.npz')
    meta=json.loads((DATA/(label+'.json')).read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['package_sha256']
    with np.load(path) as z:
        i=list(z['angles']).index(angle)
        geos=list(z['geos'])
        y=z['matched'][i]
        assert np.allclose(y,z['totals'][geos.index('D1_'+str(angle))]-
                           .5*z['totals'][geos.index('DD_'+str(angle))],rtol=0,atol=1.e-11,equal_nan=True)
        assert np.array_equal(z['L'],L) and np.array_equal(z['shoulders'],X0)
        return {(int(g),int(v)):row for (g,v,is_r),row in zip(z['tags'],y) if is_r}

# Grid masks are set separately for the four shoulders.
def mask(lo=8.,hi=16.,exclude=None):
    choose=(L>=np.maximum(lo,MIN[:,None]))&(L<=hi)
    if exclude is not None:
        choose[exclude]=False
    return choose

# Evaluate the positive tail moment, including the analytic region above unity.
@lru_cache(None)
def moment(k):
    x,w=roots_legendre(320)
    t=(x+1)/2
    return np.array([1/k+w@((1-hd.taper(t*t,x0))*t**(-1-k))/2 for x0 in X0])

# Return the shared intercept projector and full three-column design.
@lru_cache(None)
def matrices(lo=8.,hi=16.,exclude=None,k=1.,j=3.):
    idx=mask(lo,hi,exclude)
    X=np.stack([np.ones(idx.shape),moment(k)[:,None]/L**k,moment(j)[:,None]/L**j],axis=-1)
    return X,np.linalg.pinv(X[idx]),idx

# One fitted constant per trace, same masks for A and B.
def intercept(Y,*args,**kw):
    _,P,index=matrices(*args,**kw)
    return Y[:,index]@P[0]

# Residual summaries retain the signed mean for each trace.
def score(Y,choose=None):
    z=Y[:,mask() if choose is None else choose]
    return dict(mean=z.mean(axis=1),rms=np.sqrt((z*z).mean(axis=1)),maximum=abs(z).max(axis=1))

# Score the primary outer fit and held-out interval; keep every sensitivity check.
def outer(Y):
    fit=intercept(Y)
    forecast={}
    for end in (14.,16.):
        X,P,idx=matrices(8.,end)
        coeff=Y[:,idx]@P.T
        Z=Y-np.einsum('xld,ad->axl',X,coeff)
        forecast[str(end)]=score(Z,idx if end==16 else mask(14.25,16.))
    tests={name:intercept(Y,*args)-fit for name,args in {
        'low':(6.5,12.),'train':(8.,14.),'high':(10.,16.),
        'slow':(8.,16.,None,.75),'fast':(8.,16.,None,1.25),'linear_quadratic':(8.,16.,None,1.,2.)
        }.items()}
    tests.update({f'omit{x}':intercept(Y,8.,16.,i)-fit for i,x in enumerate(X0)})
    bins=np.stack([Y[:,:,(L>l)&(L<=l+1)].mean(axis=2) for l in (14.,15.)])
    return dict(fit=fit,scores=forecast,tests=tests,
                sensitivity=max(np.max(abs(z)) for z in tests.values()),
                last_bins=bins,plateau=bool(abs(bins[1]-bins[0]).max()<=.35*T))

# Predict changes between angular cutoffs for the power selected on R36.
def factor(a,b,c,p):
    return (b**-p-c**-p)/(a**-p-b**-p)

# Apply a common angular extrapolation to both trace prescriptions.
def extend(Y,p,a=24,b=28):
    return Y[b]+factor(a,b,np.inf,p)*(Y[b]-Y[a])

# Compute X at every available g without estimating any parameters.
def central(S):
    return {g:S[g,56]+CENTRAL*(S[g,56]-S[g,48]) for g,v in S if v==56 and (g,48) in S}

# Fit a pooled power on the prescribed primary trace and training masks only.
def angular(S,X):
    R={g:z for (g,v),z in S.items() if v==36}
    choose=mask(6.5,12)
    x=(R[16]-R[12])[0,choose]
    y=(R[20]-R[16])[0,choose]
    loss=lambda p:np.sum((y-factor(12.,16.,20.,p)*x)**2)
    p=2. if not np.any(x) else minimize_scalar(loss,bounds=(.5,4.),method='bounded',options={'xatol':1e-10}).x
    p=min([p,.5,4.],key=loss)
    edge=(p<.500001 or p>3.999999 or x@y<0)
    base=intercept(extend(X,p))
    tests={}
    shifts=[]
    for q in sorted({.5,1.,2.,4.,p,max(.5,p-.5),min(4.,p+.5)}):
        err=lambda A:(A[28]-A[24])-factor(20.,24.,28.,q)*(A[24]-A[20])
        h=(R[36]-R[28])-factor(24.,28.,36.,q)*(R[28]-R[24])
        metrics=[score(err(R)),score(err(X)),score(h,mask(8.,14.))]
        passed=all(max(s['rms'])<=.05*T and max(s['maximum'])<=.2*T for s in metrics)
        shift=intercept(extend(X,q))-base
        tests[str(q)]=dict(forecast=metrics,passed=passed,shift=shift,held=intercept(h,8.,14.))
        if passed or edge:
            shifts.append(shift)
    anchor=intercept(extend(X,p,20,24))-base
    shifts.extend([anchor,tests[str(p)]['held']])
    return dict(p=p,edge=bool(edge),tests=tests,passed=tests[str(p)]['passed'],
                anchor=anchor,sensitivity=float(np.max(abs(np.asarray(shifts)))),
                last_steps=[intercept(X[b]-X[a]) for a,b in ((16,20),(20,24),(24,28))],
                correction=base-intercept(X[28]))

# Calculate the response of each unweighted five-scale kernel intercept.
def hvals():
    f=np.array([V**-4,V**-5,V**-2.5,V**-2*np.log(V),V**-1*np.log(V),V**-.5])
    out={}
    for i in range(4,len(V)):
        v=V[i-4:i+1]
        weights=np.linalg.pinv(np.vander(max(v)/v,4,increasing=True))[0]
        out[int(V[i])]=f[:,i-4:i+1]@weights
    return out

# Forecast an inner increment on both traces and both angular ceilings.
def inner(S,p,base,upper=None):
    h=hvals()
    scorebook={}
    retained=[]
    shifts={}
    for i,name in enumerate(LAWS):
        errors={}
        if upper is None:
            for g in (24,28):
                ratio=(h[56][i]-h[48][i])/(h[48][i]-h[36][i])
                errors[str(g)]=score(S[g,56]-S[g,48]-ratio*(S[g,48]-S[g,36]))
        else:
            for g in (24,28):
                for v in (64,72):
                    ratio=(h[v][i]-h[56][i])/(h[56][i]-h[48][i])
                    errors[f'{g}_{v}']=score(upper[g,v]-upper[g,56]-ratio*(upper[g,56]-upper[g,48]))
        for tag,e in errors.items():
            g=int(tag.split('_')[0])
            src=S if upper is None else upper
            e['relative_limit']=.40*score(src[g,56]-src[g,48])['rms']+1.e-5
            e['relative_pass']=bool(np.all(e['rms']<=e['relative_limit']))
        scorebook[name]=errors
        if all(e['relative_pass'] and max(e['rms'])<=.04*T and max(e['maximum'])<=.16*T for e in errors.values()):
            retained.append(name)
            a,b,U=(48,56,S) if upper is None else (64,72,upper)
            ratio=-h[b][i]/(h[b][i]-h[a][i])
            Z={g:U[g,b]+ratio*(U[g,b]-U[g,a]) for g in (24,28)}
            shifts[name]=intercept(extend(Z,p))-base
    extrap=lambda U,v:intercept(extend({g:U[g,v] for g in (24,28)},p))
    if upper is None:
        shifts['R56']=extrap(S,56)-base
        ratio=-h[48][0]/(h[48][0]-h[42][0])
        shifts['X48']=extrap(S,48)+ratio*(extrap(S,48)-extrap(S,42))-base
    else:
        shifts['R72']=extrap(upper,72)-base
        vv=[48,56,64,72]
        mat=np.array([[1.,h[v][0],h[v][4]] for v in vv])
        shifts['two_terms']=np.linalg.pinv(mat)[0]@np.array([extrap(upper,v) for v in vv])-base
    sens=float(np.max(abs(np.array(list(shifts.values())))))
    out=dict(retained=retained,forecasts=scorebook,shifts=shifts,sensitivity=sens,
             passed=bool(retained) and (upper is not None or 'v4' in retained) and sens<=.4*T)
    if upper is not None:
        out['last']=extrap(upper,72)-extrap(upper,64)
        out['rms']={g:[score(upper[g,b]-upper[g,a])['rms'] for a,b in ((56,64),(64,72))] for g in (24,28)}
        out['passed'] &= bool(np.max(abs(out['last']))<=.15*T and
                             all(np.all(b<=1.2*a+.01*T) for a,b in out['rms'].values()))
    return out

# Compare successive one-at-a-time grid variations after the whole projection.
def grid_shifts(angle,p,base):
    diff={}
    for label in ('e252','e320','gl6','gl8','res','p10'):
        diff[label]=intercept(extend(central(load(label,angle)),p))-base
    edge=[diff['e252'],diff['e320']]
    if (DATA/'c280.npz').exists() and (DATA/'c252.npz').exists():
        diff['c252']=intercept(extend(central(load('c252',angle)),p))-base
        diff['c280']=intercept(extend(central(load('c280',angle)),p))-base
        edge.extend([diff['c252'],diff['e320']-diff['c280']])
    return dict(shifts=diff,energy=np.max(abs(np.array(edge))),
                frequency=np.max(abs(np.array([diff['gl6'],diff['gl8']-diff['gl6']]))),
                spectrum=max(abs(diff['res'])),saddle=max(abs(diff['p10'])))

# Record every failed gate even if an extension later passes.
def analyze(angle,upper=False):
    S=load('pri',angle)
    S.update(load('ang',angle))
    X=central(S)
    ang=angular(S,X)
    p=ang['p']
    z=extend(X,p)
    out=outer(z)
    fit=out['fit']
    inn=inner(S,p,fit)
    grid=grid_shifts(angle,p,fit)
    result=dict(angle=angle,angular=ang,outer=out,inner=inn,grid=grid,
                R={v:intercept(extend({g:S[g,v] for g in (24,28)},p)) for v in (36,42,48,56)},
                X={g:intercept(X[g]) for g in (16,20,24,28)},
                last_L={str(l):z[:,:,L==l][:,:,0] for l in (14,15,16)})
    if upper:
        high=load('u360',angle)
        check=load('u400',angle)
        inn=inner(S,p,fit,high)
        result['upper']=inn
        R72=lambda B:intercept(extend({g:B[g,72] for g in (24,28)},p))
        grid['upper_shift']=R72(check)-R72(high)
        grid['energy']=max(grid['energy'],max(abs(grid['upper_shift'])))
        result['upper_R']={v:intercept(extend({g:high[g,v] for g in (24,28)},p)) for v in (48,56,64,72)}
    budget=dict(inner=inn['sensitivity'],angular=ang['sensitivity'],outer=max(.0005,out['sensitivity']),
                trace=abs(fit[0]-fit[1]),**{k:grid[k] for k in ('energy','frequency','spectrum','saddle')})
    gates=dict(inner=inn['passed'],angular=ang['passed'] and budget['angular']<=.35*T,
               outer=max(out['scores']['16.0']['rms'])<=.1*T and max(out['scores']['14.0']['rms'])<=.2*T
                    and budget['outer']<=.35*T,plateau=out['plateau'],trace=budget['trace']<=.35*T,
               **{k:budget[k]<=.2*T for k in ('energy','frequency','spectrum','saddle')})
    result.update(budget=budget,total=sum(budget.values()),gates=gates)
    return result

# A synthetic common power with exactly specified intercept must be recovered.
def test():
    X,P,ix=matrices()
    assert ix.sum()==102
    print('rows',ix.sum(),'absolute projection weight',abs(P[0]).sum())
    a=np.array([.13,-.04])
    z=np.stack([X@np.array([f,.1,-.12]) for f in a])
    law={g:z+.5*g**-1.5 for g in (12,16,20,24,28,36)}
    ang=angular({(g,36):r for g,r in law.items()},law)
    assert abs(ang['p']-1.5)<1e-5
    assert abs(intercept(extend(law,1.5))-a).max()<1.e-10
    h=hvals()
    print('synthetic p',ang['p'],'factor',-h[56][0]/(h[56][0]-h[48][0]))
    S={(g,v):z+g**-1.5+.004*h[v][0] for g in law for v in h}
    assert inner(S,1.5,a)['passed']
    assert inner(S,1.5,a,S)['passed']
    # Absolute RMS alone would retain this incorrect d forecast.
    bad={(g,v):z+g**-1.5+(5.e-5 if v==56 else 0.) for g in law for v in h}
    rejected=inner(bad,1.5,a)
    assert not rejected['passed'] and not rejected['retained']
    print('synthetic checks passed')

# Fit both lines and write data/fit90.json and data/fit0.json.
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--test',action='store_true')
    p.add_argument('--upper',action='store_true')
    p.add_argument('--angles',nargs='+',type=int,default=[90,0])
    args=p.parse_args()
    if args.test:
        return test()
    for a in args.angles:
        z=analyze(a,args.upper)
        name=f'fit{a}'+('_upper' if args.upper else '')
        (DATA/(name+'.json')).write_text(json.dumps(z,indent=1,allow_nan=False,default=lambda x:x.tolist())+'\n')
        print(a,z['outer']['fit'],z['angular']['p'],z['inner']['retained'],z['budget'],z['gates'])

if __name__=='__main__':
    main()

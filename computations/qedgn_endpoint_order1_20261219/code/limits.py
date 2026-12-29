"""Extrapolate the assembled GNQED3 tables. The fit laws and tolerances were fixed before the tables were computed."""
import json,sys
from pathlib import Path
from functools import lru_cache
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
import numpy as np
from gn import hy,ROOT,S
from traces import LS,SHOULDERS
from straight import intercept
from uniform import moment as taper_moment
from outer_ope import tests as ope_tests

# Support of the four shoulders in any specified training interval.
def mask(lo=8.,hi=16.,drop=None):
    return (LS>=lo)&(LS<=hi)&(LS>=np.array([6.5,8,9.5,14])[:,None])&(SHOULDERS[:,None]!=drop)

# Integral moment of the omitted UV tail for one power. k=0 gives the signed log offset.
@lru_cache(None)
def moment(x,k):
    tail=quad(lambda u:(1-hy.taper(u*u,x))/u**(1+k),max(.0001,np.sqrt(x)),1.,epsabs=1.e-12)[0]
    return tail+1/k if k else -tail

# Construct the fixed outer linear intercept, keeping all shoulder contributions together.
def design(powers=(1.,3.)):
    return np.stack([np.ones((4,len(LS)))]+[np.array([moment(x,k) for x in SHOULDERS])[:,None]/LS**k for k in powers],axis=-1)

# Outer projection supports matched differences as well as individual diagnostics.
def outer(y,lo=8,hi=16,drop=None,powers=(1.,3.)):
    keep=mask(lo,hi,drop)
    Z=design(powers)
    coeff=np.linalg.pinv(Z[keep])@y[keep]
    return coeff[0],y-Z@coeff

# Signed bias, RMS and maximum over a common grid.
def score(y,keep=None):
    if keep is None:
        keep=mask()
    q=np.array(y)[...,keep]
    return dict(mean=float(q.mean()),rms=float(np.sqrt((q*q).mean())),maximum=float(abs(q).max()))

# Sum the signed pairs after checking every required azimuthal label.
def series(root,default='core'):
    source=Path(root)
    meta=json.loads((source/'tables.json').read_text())
    if meta['failures']:
        raise ValueError(('flagged trace data',meta['failures'][:2]))
    A=np.load(source/'tables.npz')
    primary,other=meta['primary'],meta['control']
    # The vacuum is identically zero and the absolute counterterm is subtracted only once.
    @lru_cache(None)
    def raw(name,n,tag,loop,g,scheme):
        w=[]
        for part,sl in [(scheme,slice(0,2)),('both',slice(2,min(16,g+1)))]:
            key=':'.join([part,name,str(n),tag,loop,'g'+str(g)])
            w.append(A[key][sl])
        values=np.concatenate(w)
        assert np.isfinite(values).all()
        return values.sum(0)
    # Form the matched subtraction separately for each complete grid point.
    def Y(g,loop='X',scheme=default,name='base',n=5,tag=primary):
        if loop=='X':
            a=Y(g,'R56',scheme,name,n,tag)
            return a+.93169163435*(a-Y(g,'R48',scheme,name,n,tag))
        if g==36:
            name='angular'
        return raw(name,n,tag,loop,g,scheme)-.5*raw(name,n,'DD',loop,g,scheme)-A['CT:'+tag]
    return Y,primary,other

# Ratios of angular increments for the held-out or remaining tail.
def ratio(a,b,c,p):
    return (b**(-p)-c**(-p))/(a**(-p)-b**(-p))

# Train the power on trace A without using the held-out angular data.
def training(Y):
    take=mask(6.5,12)
    a,b,c=[Y(g,'R36')[0][take] for g in (12,16,20)]
    p=2. if np.all(a==b) and np.all(b==c) else minimize_scalar(
        lambda u:np.sum((c-b-ratio(12,16,20,u)*(b-a))**2),bounds=(.5,4),method='bounded',
        options={'xatol':1.e-10}).x
    return p,np.dot(c-b,b-a)<0 or p<.50001 or p>3.99999

# Predict both traces with the preassigned power and selected alternatives.
def angular(Y):
    p,full=training(Y)
    # All test exponents use identical measured increments on both trace prescriptions.
    def tests(u):
        res={}
        for code in ('R36','X'):
            f,h,k=[Y(g,code) for g in (20,24,28)]
            err=(k-h)-ratio(20,24,28,u)*(h-f)
            res[code]=[score(x) for x in err]
            if code=='R36':
                err2=Y(36,code)-k-ratio(24,28,36,u)*(k-h)
                res['hold']=[dict(**score(x,mask(8,14)),project=outer(x,8,14)[0]) for x in err2]
        return res
    testset=sorted(set([.5,1.,2.,4.,p,max(.5,p-.5),min(4.,p+.5)]))
    return p,full,{str(u):tests(u) for u in testset}

# Each matched curve is extrapolated with the same angular exponent.
def angular_limit(Y,p,*args,anchor=28,**kwargs):
    a=Y(anchor-4,*args,**kwargs)
    b=Y(anchor,*args,**kwargs)
    return b+ratio(anchor-4,anchor,np.inf,p)*(b-a)

# Exact response of the cubic kernel intercept for each inner candidate.
def inner_factors():
    v=np.array([16.,20.,24.,30.,36.,42.,48.,56.,64.,72.])
    fs={'4':v**-4,'5':v**-5,'2.5':v**-2.5,'log2':np.log(v)/v**2,
        'log1':np.log(v)/v,'0.5':v**-.5}
    return {k:{int(v[i]):intercept(v[i-4:i+1])@x[i-4:i+1] for i in range(4,len(v))} for k,x in fs.items()}

# Keep the two geometrical controls and both traces separate when testing each law.
def inner(Y,p,upper=False):
    out={}
    keys=[36,42,48,56]+([64,72] if upper else [])
    for power,h in inner_factors().items():
        checks=[]
        for g in [24,28]:
            data={i:Y(g,'R%d'%i,name=('E360' if upper else 'base')) for i in keys}
            first=(data[56]-data[48])-(h[56]-h[48])/(h[48]-h[36])*(data[48]-data[36])
            errors=[first] if not upper else [data[i]-data[56]-(h[i]-h[56])/(h[56]-h[48])*(data[56]-data[48]) for i in (64,72)]
            for step,error in zip(([64,72] if upper else [56]),errors):
                for trace,(r,d) in enumerate(zip(error,data[56]-data[48])):
                    bound=.4*score(d)['rms']+1.e-5
                    checks.append(dict(**score(r),max_relative_rms=bound,step=step,trace='AB'[trace],g=g))
        a,b=(64,72) if upper else (48,56)
        A,B=[angular_limit(Y,p,'R%d'%i,name=('E360' if upper else 'base')) for i in (a,b)]
        change=B-h[b]/(h[b]-h[a])*(B-A)-angular_limit(Y,p)
        out[power]=dict(checks=checks,retained=all(j['rms']<=min(.0004,j['max_relative_rms']) and j['maximum']<=.0016 for j in checks),
                        shifts=[outer(z)[0] for z in change])
    return out

# Inspect held-out outer rows, endpoint bins and all window and shape shifts.
def outer_checks(y):
    center,res=outer(y)
    shifts=[]
    for kw in ([dict(lo=6.5,hi=12),dict(hi=14),dict(lo=10)]+[dict(drop=x) for x in SHOULDERS]+
               [dict(powers=k) for k in ((.75,3.),(1.25,3.),(1.,2.))]):
        shifts.append(outer(y,**kw)[0]-center)
    err=outer(y,8,14)[1]
    return dict(center=center,residual=score(res),prediction=score(err,mask(14.25,16)),
                changes=shifts,bins=list(y[:,LS>15].mean(1)-y[:,(LS>14)&(LS<=15)].mean(1)))

# Project the cloud-scaling diagnostic for both resolutions without moving the central result.
def response(tag):
    rec=json.loads((ROOT/'data'/S[tag]['source']).read_text())
    if 'fractional' in S[tag]:
        slopes=np.vstack([rec['0.001'],rec['0.002']])[:,0]
    else:
        r=rec['result']
        slopes=np.r_[r['0.001'],r['0.002']]
    Z=np.log(LS)+np.array([moment(x,0.) for x in SHOULDERS])[:,None]
    return -48/np.pi**2*Z*slopes[3],float(48/np.pi**2*max(abs(slopes))*abs(outer(Z)[0]))

# Extrapolate the tables in a folder and write limits.json next to them.
def analyze(root,upper=False,uncorrected=False):
    Y,tag,control=series(root,'raw' if uncorrected else 'core')
    p,full,test=angular(Y)
    A=angular_limit(Y,p)
    R=angular_limit(Y,p,scheme='core' if uncorrected else 'raw')
    changes={}
    for name,opts in [('E252',dict(name='E252')),('E320',dict(name='E320')),('GL6',dict(name='quadrature',n=6)),
                      ('GL8',dict(name='quadrature',n=8)),('spectrum',dict(name='basis')),('saddle',dict(tag=control))]:
        changes[name]=[outer(x)[0] for x in angular_limit(Y,p,**opts)-A]
    y0,d0=response(tag)
    y1,d1=response(control)
    changes['subtracted_saddle']=[outer(x)[0] for x in angular_limit(Y,p,tag=control)-A-y1+y0]
    changes['core' if uncorrected else 'raw']=[outer(x)[0] for x in R-A]
    changes['anchor24']=[outer(x)[0] for x in angular_limit(Y,p,anchor=24)-A]
    changes['R56']=[outer(x)[0] for x in angular_limit(Y,p,'R56')-A]
    h=inner_factors()['4']
    q,r=angular_limit(Y,p,'R42'),angular_limit(Y,p,'R48')
    changes['X48']=[outer(x)[0] for x in r-h[48]/(h[48]-h[42])*(r-q)-A]
    for u in test:
        changes['angular'+u]=[outer(x)[0] for x in angular_limit(Y,float(u))-A]
    out=dict(primary=tag,control=control,angular_power=p,angular_all=bool(full),angular=test,changes=changes,
             inner=inner(Y,p),trace_shift=outer(A[0]-A[1])[0],outer=[outer_checks(x) for x in A],
             saddle=[d0,d1],finite={str(g):[z[:,16::8].tolist() for z in Y(g)] for g in (20,24,28)})
    out['ope']=[ope_tests(y,mask,score,moment) for y in A]
    for row,alt in zip(out['outer'],out['ope']):
        assert abs(row['center']-alt['primary']['center'])<1.e-10
    cap=abs(S[tag]['I256']-S[tag]['I128'])
    # Project the full shoulder-dependent change. A per-row bound alone can miss amplification.
    cap_rows=3/np.pi**2*cap*np.array([taper_moment(x) for x in SHOULDERS])[:,None]*LS
    out['cap_pointwise_bound']=float(3/np.pi**2*16*cap)
    out['cap']=float(abs(outer(cap_rows)[0]))
    if upper:
        out['upper']=inner(Y,p,True)
        for x in (64,72):
            B=angular_limit(Y,p,'R'+str(x),name='E360')
            changes['upper'+str(x)]=[outer(y)[0] for y in B-A]
        changes['last_upper']=list(np.subtract(changes['upper72'],changes['upper64']))
        h=inner_factors()
        keys=(48,56,64,72)
        H=np.array([[1.,h['4'][k],h['log1'][k]] for k in keys])
        model=np.tensordot(np.linalg.pinv(H)[0],[angular_limit(Y,p,'R%d'%k,name='E360') for k in keys],axes=1)
        changes['upper_model']=[outer(y)[0] for y in model-A]
        out['upper_rms']=True
        for g in (24,28):
            base,middle,high=[Y(g,'R%d'%i,name='E360') for i in (56,64,72)]
            for u,v in zip(high-middle,middle-base):
                if score(u)['rms']>1.2*score(v)['rms']+.0001:
                    out['upper_rms']=False
        changes['E400']=[outer(y)[0] for y in angular_limit(Y,p,'R72',name='E400')-B]
    (Path(root)/('raw_limits.json' if uncorrected else 'limits.json')).write_text(json.dumps(out,indent=2,default=float)+'\n')
    print('power',p,'response',d0,'centers',[v['center'] for v in out['outer']])
if __name__=='__main__':
    analyze(sys.argv[1],'--upper' in sys.argv,'--raw' in sys.argv)

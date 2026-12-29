"""Solve the projected saddle, save iterates, and compare two regulated energies."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import time, json, argparse
from pathlib import Path
import numpy as np
from scipy.optimize import root
from sphere import Problem
from extrapolate import joint
from concurrent.futures import ThreadPoolExecutor

def fit(L,values,deg=2):
    return np.polynomial.polynomial.polyfit(1/np.asarray(L),values,deg)[0]

def solve(kind,c,q,P,f,L,pool,log,seed=None,extra=12):
    p=Problem(kind,c,q,P,L,f,scale=5.1,extra=extra,pool=pool)
    x=np.zeros(p.n)
    if seed is not None:
        n=p.n//P
        b=np.asarray(seed).reshape(n,-1)
        x.reshape(n,P)[:,:b.shape[1]]=b
    if kind=='bulk' or kind=='line': return x
    def eq(v):
        E,Q,G,u=p.run(v)
        g=joint(L,G)[0] if c else fit(L,G[0])
        log.append(dict(y=v.tolist(),energy=float(joint(L,E)[0] if c else fit(L,E[0])),res=float(np.max(np.abs(g)))))
        if len(log)%4==0: save()
        return g
    r=root(eq,x,method='hybr',options=dict(eps=1.e-10,xtol=2.e-6))
    print(kind,P,c,'solve',len(log),r.success,log[-1]['res'],round(time.time()-start,2),flush=True)
    return r.x

def save():
    rec['elapsed_s']=time.time()-start
    path.write_text(json.dumps(rec,indent=1,default=float))

def measure(kind,c,q,P,f,L,pool,x,extra,scale):
    p=Problem(kind,c,q,P,L,f,scale=scale,extra=extra,pool=pool)
    E,Q,G,u=p.run(x)
    C=2*np.sqrt(np.pi)*(np.r_[1,x]@p.ct@np.r_[1,x])
    res=dict(L=L,E=E.tolist(),charge=Q.tolist(),G=G.tolist(),levels=u,
             ct_integral=float(C),y=x.tolist(),estimates=[])
    for i in range(2):
        for skip,deg in [(0,2),(1,2),(0,3)]:
            if len(L)-skip<=deg:continue
            g=fit(L[skip:],G[i,skip:],deg)
            res['estimates'].append(dict(reg=i,min=L[skip],deg=deg,
                value=float(fit(L[skip:],E[i,skip:],deg)),grad=g.tolist(),
                neutral=float(fit(L[skip:],Q[skip:],deg))))
    return res

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('kind')
    parser.add_argument('c',type=float)
    parser.add_argument('q',type=float)
    parser.add_argument('P',type=int)
    parser.add_argument('tag')
    parser.add_argument('--f',type=float,default=0)
    parser.add_argument('--jobs',type=int,default=1)
    parser.add_argument('--solve',type=int,nargs='+',default=[8,10,12,14,16])
    parser.add_argument('--measure',type=int,nargs='+',default=[12,16,20,24,28,32])
    parser.add_argument('--extra',type=int,default=18)
    parser.add_argument('--scale',type=float,default=5.3)
    parser.add_argument('--seed')
    a=parser.parse_args()
    pool=ThreadPoolExecutor(max_workers=a.jobs) if a.jobs>1 else None
    start=time.time()
    path=Path(a.tag+'.json')
    rec=dict(settings=vars(a),iterations=[])
    x=solve(a.kind,a.c,a.q,a.P,a.f,a.solve,pool,rec['iterations'],
            None if not a.seed else json.load(open(a.seed))['result']['y'])
    rec['solution']=x.tolist()
    save()
    r=measure(a.kind,a.c,a.q,a.P,a.f,a.measure,pool,x,a.extra,a.scale)
    rec['result']=r
    if a.c and a.kind in ('end','def'):
        from extrapolate import joint
        # Retain the saddle, but test the next two Legendre moments in each field.
        v=np.pad(x.reshape(3,-1),((0,0),(0,2))).ravel()
        test=Problem(a.kind,a.c,a.q,a.P+2,a.solve,a.f,scale=5.1,pool=pool)
        G=test.run(v)[2]
        rec['extra_moments']=joint(a.solve,G)[0].reshape(3,-1)[:,-2:].tolist()
    save()
    print(a.tag,'fits',[(round(i['value'],7),round(max(abs(g) for g in i['grad']),6)) for i in r['estimates']], 'time',round(rec['elapsed_s'],2))

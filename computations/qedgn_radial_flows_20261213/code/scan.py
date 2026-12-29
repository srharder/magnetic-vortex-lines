"""Batch radial flows. Write one compressed checkpoint per case beside the script."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[v]='1'
from modes import *
import sys,time,traceback
from concurrent.futures import ProcessPoolExecutor

def cases():
    for lam in [.01,1.,100.]:
        for q in [0.,1.]:
            for kind in ['screen','cloud','mix','split','turn','one','quarter','broken']:
                yield kind,lam,q,.5,0.,0
    yield 'cloud',1.,10.,.5,0.,0
    for frac in [.125,.25,.375,.5,.625,.75]:
        for alpha in [.2,.35,.5,.65,.8]:
            for kind in ['ct','free']:
                yield kind,1.,0.,alpha,frac,0
    for kind in ['screen','cloud','mix','split','turn','one','quarter','broken','probe']:
        yield kind,1.,0.,.5,0.,1
    for frac in [.125,.25,.375,.5,.625,.75]:
        for kind in ['ct','free']:
            yield kind,1.,0.,.35,frac,1
    for M in [.1,.01,.001]:
        yield 'tail',1.,0.,.5,M,0
    yield 'probe',1.,0.,.5,0.,0

def build(case):
    kind,lam,q,alpha,k,fine=case
    ph=[(1.,1.)]
    M=0
    if kind in ['cloud','probe','tail']:ph=[(.5,1.)]
    if kind=='tail': M=k
    if kind=='mix':ph=[(.75,1.)]
    if kind=='split': ph=[(1.,.5),(0.,.5)]
    if kind in ['turn','quarter','broken','one']:
        p={'one':.01,'quarter':.25,'turn':.5,'broken':.25}[kind]
        ph=[(.5,1-p),(-.5,p)]
    if kind in ['ct','free']:ph=[(1.,1-k),(0.,k)]
    left=-8-max(0,np.log(lam))
    right=20+max(0,-np.log(lam))
    if kind=='probe':alpha=.49
    g=Fine(ph,alpha,lam,q,M,left,right,h=[.25,.2][fine],K=[4,7][fine],pad=[8,10][fine],high=8,sub=1+fine)
    Y=np.zeros((3,g.n)); Y[0]=alpha
    ids=[0,1,2]
    r=g.r
    if kind in ['screen','ct']:
        ids=[0]
        Y[0]+=(np.clip(2*k-.5,0,1)-alpha)*lam*r/(22+lam*r)
    if kind in ['cloud','split','one','quarter','tail','probe']:
        if kind!='probe':ids=[1]
        c={'one':-.310,'quarter':-.2084}.get(kind,-.3136)
        Y[1]=c/(1+(25 if kind=='split' else 1)/r)
        if kind!='split':Y[1]-=.14/(1+q)*np.exp(-.18*(g.x-2)**2)
        if kind=='tail':Y[1]/=1+12.4*M*r
        if kind=='probe':Y[0]=.5-.01/(1+r/20)
    if kind=='turn':
        ids=[0]
        Y[0]=.5/(1+lam*r/70)
    if kind in ['mix','broken','free']:
        target=.225 if kind=='mix' else (.23 if kind=='broken' else .5)
        Y[0]+=(target-alpha)*lam*r/(30+lam*r)
        Y[1]=-.27/(1+(25 if kind=='free' else 2)/r)
        if kind!='free':
            Y[1]-=.1*np.exp(-.18*(g.x-2)**2)/(1+q)
            Y[2]=.096/(1+60/lam/r)
    Y[:,0]=[alpha,0,0]
    return g,Y,ids

def run(case):
    t=time.time()
    kind,lam,q,alpha,k,fine=case
    tag='_'.join(map(str,case))
    try:
        g,Y,ids=build(case)
        T,h,J=g.newton(Y,ids,tol=2e-7,maxit=32)
        if h[-1]>2e-7:
            T,h2,J=g.newton(T,ids,tol=2e-7,maxit=24)
            h+=h2
        src=g.source(T)
        error=np.max(abs(g.residual(T,src)))
        path=pathlib.Path(__file__).resolve().parent/(tag+'.npz')
        rec=dict(x=g.x,Y=T,phase=g.phases_at(T),src=src,hist=h,error=error,
                 params=[lam,q,alpha,k,fine],ph=g.phases)
        np.savez_compressed(path,**rec)
        if error<1e-5 and kind in ['ct','screen','one','quarter','mix','broken','free','cloud','split','turn']:
            sectors={'ct':[1,2],'screen':[1,2],'one':[0,2],'quarter':[0,2],
                     'split':[0,2],'turn':[1,2],'cloud':[0,2]}
            rec['eig']=curvature(g,T,sectors.get(kind,[0,1,2]),cut=4.)
            np.savez_compressed(path,**rec)
        print(tag,round(time.time()-t,2),error,T[:,-1],rec.get('eig',[None])[0],flush=True)
    except Exception:
        print(tag,traceback.format_exc(),flush=True)

if __name__=='__main__':
    tasks=list(cases())
    if len(sys.argv)>2: tasks=[tasks[int(s)] for s in sys.argv[2:]]
    with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:
        list(pool.map(run,tasks))

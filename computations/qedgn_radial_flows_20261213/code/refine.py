"""Continue converged or approximate coarse profiles to K=12. Save each result."""
from scan import *
from pathlib import Path
from scipy.interpolate import CubicSpline
def refine(path):
    start=time.time()
    z=np.load(path)
    lam,q,a,k,fine=z['params']
    kind=path.stem.split('_')[0]
    case=(kind,lam,q,a,k,0)
    g,Y,ids=build(case)
    new=Fine(g.phases,a,lam,q,g.M,g.x[0],max(g.x[-1],z['x'][-1]),h=.25,K=12,pad=9,high=8,sub=2)
    T=CubicSpline(z['x'],z['Y'],axis=1)(new.x)
    T,h,J=new.newton(T,ids,tol=2e-7,maxit=30)
    if h[-1]>2e-7:
        T,h2,J=new.newton(T,ids,tol=2e-7,maxit=30)
        h+=h2
    src=new.source(T)
    err=np.max(abs(new.residual(T,src)))
    file=Path(__file__).resolve().parent/('hi_'+path.name)
    rec=dict(x=new.x,Y=T,phase=new.phases_at(T),src=src,hist=h,error=err,
             params=[lam,q,a,k,2],ph=new.phases)
    np.savez_compressed(file,**rec)
    print(path.stem,round(time.time()-start,2),err,T[:,-1],flush=True)
if __name__=='__main__':
    from pathlib import Path
    with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:
        list(pool.map(refine,map(Path,sys.argv[2:])))

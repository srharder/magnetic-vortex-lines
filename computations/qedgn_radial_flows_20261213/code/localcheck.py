"""Short independent field check without numerical curvature, for comparison to the batch."""
from scan import *
from pathlib import Path

def fields(case):
    g,Y,ids=build(case)
    T,h,J=g.newton(Y,ids,tol=2e-7,maxit=35)
    err=max(abs(g.residual(T)).ravel())
    kind,lam,q,a,k,fine=case
    tag='_'.join(map(str,case))
    np.savez_compressed(Path(__file__).resolve().parent/(tag+'.npz'),x=g.x,Y=T,
        phase=g.phases_at(T),src=g.source(T),hist=h,error=err,params=[lam,q,a,k,fine],ph=g.phases)
    print(tag,err,T[:,-1],flush=True)
if __name__=='__main__':
    pool=ProcessPoolExecutor(max_workers=int(sys.argv[1]))
    selected=[case for case in cases() if case[-1]==0 and case[0] in sys.argv[2:]]
    list(pool.map(fields,selected))

"""Finite-box radial curvature and continuation from infinitesimal seeds."""
from improved import *
import json,pathlib

def curvature(g,Y,ids,cut=2.,full=False,eps=1e-4):
    # Fix both ends of the interval for variations of the two matter variables.
    # Leave the inner voltage free. Keep the electric IR cutoff outside support.
    fn=Grid.jac if full else type(g).jac
    J=(fn(g,Y,ids,eps)+fn(g,Y,ids,-eps))*0.5
    n=g.n
    take=np.where((g.x>g.x[0]+.001)&(g.x<g.x[-1]-cut))[0]
    kk=np.concatenate([i*n+take for i,j in enumerate(ids) if j!=2])
    phase=J[np.ix_(kk,kk)]
    if 2 in ids:
        ee=ids.index(2)*n+np.arange(n-1)
        phase-=J[np.ix_(kk,ee)]@solve(J[np.ix_(ee,ee)],J[np.ix_(ee,kk)])
    u=g.x[kk%n]
    A=phase*np.exp((u[None,:]-u[:,None])/2)
    return np.linalg.eigvalsh((A+A.T)/2)[:3]

def release(g,field,sign):
    Y=np.zeros((3,g.n))
    Y[0]=.5
    # Perturb a single symmetry-breaking direction. Damped descent with an
    # implicit bare kinetic term spreads the perturbation to the core.
    Y[field]+=sign*.002/(1+20/g.r)
    Y[field,0]=[.5,0][field]
    zero=np.zeros_like(Y)
    bare=np.zeros((g.n,g.n))
    for i in range(g.n):
        p=zero.copy()
        p[field,i]=1
        bare[:,i]=g.residual(p,zero)[field]-g.residual(zero,zero)[field]
    P=bare+np.eye(g.n)*8.0
    P[-1,-1]=1
    for i in range(350):
        R=g.residual(Y)[field]
        Y[field]-=solve(P,R)
        if sign*(Y[field,np.argmin(abs(g.x-4))]-[.5,0][field])>.105 and i>55: break
    T,h,_=g.newton(Y,[field])
    return T,h,i
if __name__=='__main__':
    out=[]
    for field,ph in [(1,[(1,.5),(0,.5)]),(0,[(.5,.5),(-.5,.5)])]:
        g=Fine(ph,h=.25,xmax=20,K=3,high=8)
        init=np.zeros((3,g.n)); init[0]=.5
        for sign in [-1,1]:
            T,h,i=release(g,field,sign)
            row=dict(field=field,sign=sign,steps=i+1,residual=h[-1],end=T[:,-1].tolist(),theta=(g.phases_at(T)[:,-1]/pi).tolist())
            if sign<0:
                row['before']=curvature(g,init,[field]).tolist()
                row['after']=curvature(g,T,[0,1,2]).tolist()
            print(row,flush=True)
            out.append(row)
    json.dump(out,open(pathlib.Path(__file__).resolve().parents[1]/'data'/'modes.json','w'),indent=2)

"""Refine sphere.py saddles and measure the mass scaling derivative before any O(1) totals.
The projected equations follow scan.py. Checkpoints and final records are local to the upload."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import sys,time,gc,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from scipy.optimize import root
from gn import *
from extrapolate import joint

# Use the existing sphere.py variational space and the joint logarithmic intercept.
def solve(P,L,pool,z,correction=None):
    problem=sphere.Problem('end',z['c'],-.5,P,L,scale=5.1,extra=20,pool=pool)
    init=np.zeros((3,P))
    init[:,:z['P']]=np.reshape(z['coeff'],(3,-1))
    history=[]
    # The projected mass, magnetic and charge equations are solved simultaneously.
    def gradient(y):
        E,Q,G,low=problem.run(y)
        if correction is not None:
            G-=correction
        g=joint(L,G)[0]
        history.append(float(max(abs(g))))
        if len(history)%10==1:
            print(len(history),history[-1],flush=True)
            Path('current.json').write_text(json.dumps(dict(y=y.tolist(),history=history)))
        return g
    sol=root(gradient,init.ravel(),method='hybr',options=dict(eps=1.e-10,xtol=2.e-6))
    final=gradient(sol.x)
    if max(abs(final))>1.e-6:
        raise ArithmeticError(max(abs(final)))
    return dict(solution=sol.x.tolist(),success=bool(sol.success),residual=max(abs(final)),
                steps=history,settings=dict(P=P,solve=L,c=z['c'],kind='end',q=-.5))

# Only the contracted Hamiltonian is needed to recompute five spectra per angular channel.
def energy(item):
    j,z,L,scales=item
    n=max(8,int(np.ceil(5.3*max(L)-abs(j)))+22)
    values=[]
    for c in scales:
        y=dict(z)
        y['c']*=c
        a,b,u=np.reshape(z['coeff'],(3,-1))
        y['coeff']=np.r_[a,c*b,u]
        e,o,_,_=diagonalize(y,j,n)
        from scipy.special import erfc
        r=e[:,None]/L
        e0=e@(o-(e<0))-.5*abs(e)@erfc(abs(r))
        values.append([e0+.5*L*np.exp(-r*r).sum(axis=0)/np.sqrt(pi),e0])
    return np.array(values)

# Use the analytic cap integral, independently checked by direct quadrature in export.py.
def measure(record,pool,L):
    P=record['settings']['P']
    z=dict(S['D1'],coeff=record['solution'],P=P)
    a,b,u=np.reshape(z['coeff'],(3,-1))
    j=np.arange(P)
    I=2*pi*(2*z['c']*b[0]+sum(b*b/(2*j+1))-sum(2*j[1:]*b[1:]*b[:-1]/(4*j[1:]**2-1)))
    U=4*pi*(sum(u)**2+sum(u**2/(2*j+3)))
    scales=np.array([1.,.998,1.002,.999,1.001])
    L=np.array(L)
    n=int(np.ceil(max(L)*5.3))+3
    args=[(j+.5,z,L,scales) for j in range(-n,n+1)]
    E=sum(pool.map(energy,args))
    for i,c in enumerate(scales):
        E[i]-=.5*(sphere.free(L,.5,c*z['c'],0.)+sphere.free(L,0,0,0))
        E[i,0]+=L*(I*c*c-U)/(4*pi**1.5)
    result=dict(L=L.tolist(),E=E[0].tolist(),scaled=E.tolist(),F=joint(L,E[0])[0],I=I,U=U)
    for i,h in [(1,.002),(3,.001)]:
        d=(E[i+1]-E[i])/(2*h)
        result[str(h)]=[joint(L,d)[0],joint(L[1:],d[:,1:])[0],joint(L,d,degree=2)[0]]
    return result

# A short local smoke run checks the entire path before a larger upload is submitted.
if __name__=='__main__':
    P=int(sys.argv[1])
    start=time.time()
    low=P<=10
    with ThreadPoolExecutor(max_workers=1 if low else 14) as pool:
        rec=solve(P,[12,16,20,24] if low else [16,22,28,34],pool,S['D1'])
        file=Path('pure%d.json'%P)
        file.write_text(json.dumps(rec))
        gc.collect()
        rec['result']=measure(rec,pool,[12,16,20,24,28,32] if low else [18,24,30,36,42,48])
        rec['seconds']=time.time()-start
        file.write_text(json.dumps(rec,indent=2)+'\n')
        print(rec['result']['F'],rec['result']['0.001'],rec['seconds'],flush=True)

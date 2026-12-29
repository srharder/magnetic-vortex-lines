"""Small regression tests for the cutoff, neutral filling and both boundary powers.
Use one or two threads. No fits or production scans here.
"""
from scan import Problem, ThreadPoolExecutor, np
from scipy.special import erfc
from check import density
import json

def bulk_difference(q,m,L):
    # Gross-Neveu singlet. The chiral levels at nonzero flux are half occupied.
    def kernel(u):
        return u*erfc(u/L)-L/np.sqrt(np.pi)*np.exp(-(u/L)**2)
    n=np.arange(1.,200.)
    l=n+abs(q)/2
    r=np.sqrt(l*l-(q/2)**2+m*m)
    return (2*n@kernel(n)-2*l@kernel(r)
            -abs(q)/2*(kernel(abs(m))-abs(m))+L*m*m/np.sqrt(np.pi))

def run():
    L=[6.,9.,12.]
    out={}
    for q in (0,-1,-2):
        p=Problem('bulk',0,q,1,L)
        errs=[]
        for m in (0.,-.23,.4):
            E,Q,G,_=p.run([m])
            exact=np.array([bulk_difference(q,m,l) for l in L])
            errs.append(float(np.max(np.abs(E[0]-exact))))
        out['uniform_mass_q'+str(q)]=errs
        assert max(errs)<1.e-5,errs
    with ThreadPoolExecutor(2) as pool:
        for kind,q,c,f in [('end',-.5,-.3135855777,0.),('def',-1.,-.3135855777,0.),
                           ('end',-.5,-.3076843935,.02)]:
            p=Problem(kind,c,q,2,L,f)
            vec=np.linspace(-.05,.05,p.n)
            E,Q,G,_=p.run(vec)
            p.pool=pool
            b=p.run(vec)
            err=max(float(np.max(abs(i-j))) for i,j in zip([E,Q,G],b[:3]))
            assert err<1.e-10,err
            d=1.e-4
            check=[]
            for step in np.eye(p.n)*d:
                check.append((p.run(vec+step,False)[0]-p.run(vec-step,False)[0])/(2*d))
            diff=float(np.max(abs(G-np.moveaxis(check,0,-1))))
            assert diff<1.e-5,diff
            out[kind+str(f)]={'threaded':err,'gradient':diff}
    return out

if __name__=='__main__':
    print(json.dumps(run(),indent=2))

"""Once-pierced QED3 sphere, eq:methods-Dend, q_CM=alpha.
Adapted from ../qedgn_endpoints_20261213/code/sphere.py (balanced sector) and
../qed3_endpoint_families_20261216/code/families.py. The gauge patch has q=-alpha.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import sys
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.special import erfc
from scipy.optimize import root
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE.parent/'qedgn_endpoints_20261213/code'))
import sphere
from extrapolate import joint

# Replace the exceptional standard tower in the through-line subtraction.
def reference(L,alpha,f):
    k = .5-alpha
    E = np.arange(int(7*max(L)))[:,None]+.5+np.array([k,-k])
    z = E[:,:,None]/L
    signed = np.array([-f,f])
    bare = signed@np.sum(-E[:,:,None]*erfc(z),axis=0)
    extra = signed@np.sum(np.exp(-z*z),axis=0)*L/np.sqrt(np.pi)
    return (sphere.free(L,0.,0.,0.)+sphere.free(L,alpha,0.,0.)
            +np.array([bare+extra,bare]))/2

# Build the north wall with signed index -(1/2-alpha) for the alternate channel.
def matrix(item):
    args,weight,occ = item
    j,c,q,P,kind,n,alt,phase = args
    k = j+q
    a,l = (-k,-np.pi) if alt else sphere.wall(k,0.,False,0.)
    b,r = sphere.wall(j,0.,False,0.)
    al = min(0.,2*a)
    y,w = sphere.roots_jacobi(2*n+40,0.,al)
    theta = (1+y)*np.pi/2
    w = w*(np.pi/2)/(1+y)**al
    u = sphere.jac(theta,a,b+1,n)
    v = sphere.jac(theta,a+1,b,n)
    beta = l+(r-l)*theta/np.pi
    A,M,V = sphere.profiles(theta,c,q,P,kind)
    K = -A
    K[0] += j+.5+q
    X = K*np.cos(beta)
    X[0] -= a*np.cos(theta/2)**2+b*np.sin(theta/2)**2
    X /= np.sin(theta)
    Z = -K*np.sin(beta)/np.sin(theta)
    V[0] += (r-l)/(2*np.pi)
    H = np.empty((len(A),2*n,2*n))
    H[:,:n,:n] = ((Z-V)[:,None,:]*w*u)@u.T
    H[:,n:,n:] = ((-Z-V)[:,None,:]*w*v)@v.T
    H[:,:n,n:] = (X[:,None,:]*w*u)@v.T
    i = np.arange(n)
    H[0,i,n+i] += np.sqrt((i+a+.5)*(i+b+.5))
    H[:,n:,:n] = H[:,:n,n:].transpose(0,2,1)
    return j,weight,occ,H

# Keep the balanced sector's zero electric potential and half-filled zero mode.
class Endpoint(sphere.Problem):
    # Change the magnetic charge, weights and references for generic alpha.
    def __init__(self,alpha,P,L,pool,scale,extra):
        super().__init__('balanced',0.,-.5,P,L,scale=scale,extra=extra,pool=pool)
        f = (.5+alpha)/2
        self.ref = reference(self.L,alpha,f)
        items = []
        for args,wt,occ in self.items:
            j = args[0]
            alt = bool(occ)
            weight = (f if alt else 1-f) if j==.5 else 1.
            items.append(((j,0.,-alpha,P,'balanced',args[5],alt,0.),weight,occ))
        self.items = items

    # The two workers share the small matrices.
    def build(self):
        self.channels = list(self.pool.map(matrix,self.items))

# Use a quadratic gradient fit and vary the energy fit as in Appendix D.2.
def solve(alpha,P,pool):
    L = [8,10,12,14,16]
    pr = Endpoint(alpha,P,L,pool,5.1,18)
    grad = lambda y: np.polynomial.polynomial.polyfit(1/pr.L,pr.run(y)[2][0],2)[0]
    sol = root(grad,np.zeros(P),options=dict(eps=1e-10,xtol=2e-6))
    assert np.max(abs(sol.fun))<1e-6
    del grad,pr
    L = [12,16,20,24,28,32]
    pr = Endpoint(alpha,P,L,pool,5.3,24)
    E,Q,G,levels = pr.run(sol.x)
    return dict(alpha=alpha,P=P,L=L,y=sol.x.tolist(),E=E.tolist(),
                residual=max(abs(sol.fun)),charge=Q.tolist(),
                levels=[r for r in levels if r[0]==.5],
                cubic=joint(L,E,logs=False)[0],quad=joint(L,E,degree=2,logs=False)[0],
                skip=joint(L[1:],E[:,1:],logs=False)[0],
                gradient=max(abs(joint(L,G,logs=False)[0])))

if __name__=='__main__':
    rows = []
    with ThreadPoolExecutor(1) as pool:
        for alpha,P in [(.5,4),(.25,7),(.3,4),(.3,6),(.3,7),(.3,10),(.3,14),(.3,18)]:
            row = solve(alpha,P,pool)
            print(alpha,P,row['cubic'],row['quad'],row['gradient'],row['levels'],flush=True)
            if alpha==.5:
                assert abs(row['cubic']-.085032)<1e-6
            rows.append(row)
            (BASE/'data/endpoint.json').write_text(json.dumps(rows,indent=2,default=float)+'\n')

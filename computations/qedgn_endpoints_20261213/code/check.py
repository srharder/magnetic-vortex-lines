"""Independent checks of the sphere code. Run from the code directory.
The low-level check uses an independent staggered lattice.
"""
import json, sys
from pathlib import Path
from math import pi
import numpy as np
from scipy.optimize import brentq
from scipy.special import digamma, zeta
from scipy.integrate import quad, simpson
from scipy.linalg import eigh_tridiagonal
from sphere import profiles

def density(c,f=0.,N=4000):
    k=np.arange(1.,N+1.)
    a=np.hypot(k,c)
    v=abs(c)
    if not v: return (.5-f)/pi
    tail=(c*c-1/6)/(N+.5)
    return c/pi*(digamma(v)+.5/v+np.log(2*pi)+
        2*np.sum(digamma(a)+.5/a-np.log(k))+tail+f*pi/np.tan(pi*v))

def bulk(n):
    # analytic continuation of -2 sum_{l=q+1} l sqrt(l^2-q^2)
    q=n/2
    coeff=1.
    val=-2*(-((1+q)**3-1.5*(1+q)**2+.5*(1+q))/3)+q*q*(-q-.5)
    for j in range(1,35):
        coeff*=1-1.5/j
        if j>1:val-=2*coeff*q**(2*j)*zeta(2*j-2,1+q)
    return val

def lattice(rec,j,alt,h,L):
    # Real interleaved (staggered) lattice in log tan(theta/2), with the cloud on the diagonal.
    a=rec['settings']
    c,q,P,kind=a['c'],a['q'],a['P'],a['kind']
    y=np.r_[1.,rec['result']['y']]
    rho=np.linspace(-L,L,2*int(round(L*2/h))+1)
    theta=2*np.arctan(np.exp(rho))
    s=1/np.cosh(rho)
    A,M,U=[y@mat for mat in profiles(theta,c,q,P,kind)]
    k=j-A
    signs=(-1.)**np.arange(len(s))
    d=signs*M-s*U
    e=signs[:-1]/h+(k[:-1]+k[1:])/4
    first,last=0,len(s)
    for side,idx in [(-1,0),(1,-1)]:
        z=j-.5-(q if side==1 else 0)
        m=c if side==-1 or kind=='def' else 0.
        if not m:
            if z*side>0:
                if side==-1:first=1
                else:last-=1
                continue
            t=(1 if not alt else -1) if z==0 else 0.
        else:
            # At the outer wall v/u follows from the two indicial equations.
            nu=np.hypot(z,m)*(-1 if alt and z==0 else 1)
            t=(z+side*nu)/m
            # v is stored half a step farther out at both ghost sites.
            t*=np.exp(-nu*h/2)
        d[idx]+=side*(1/h+side*z/2)*t
    d/=s
    e/=np.sqrt(s[:-1]*s[1:])
    return eigh_tridiagonal(d[first:last],e[first:last-1],eigvals_only=True,
                 select='v',select_range=(-3.5,3.5),lapack_driver='stebz',tol=1.e-10)

def checks(folder):
    def read(n):
        return json.loads((folder/(n+'.json')).read_text())
    result={'zeta':[bulk(1),bulk(2)],'H2':[]}
    for f in (0.,.01,.02):
        c=brentq(density,-.45,-.1,args=(f,))
        result['H2'].append([f,c,2*pi*quad(density,0,c,args=(f,))[0]])
    if (folder/'line0.json').exists():
        line=[read('line'+str(i)) for i in range(9)]
        C=np.array([r['settings']['c'] for r in line])
        Y=np.array([[item['grad'][0]*2/pi for item in rec['result']['estimates']] for rec in line])
        D=np.array([density(c) for c in C])
        result.update(G_hyperbolic=D.tolist(),G_sphere=Y.tolist(),C=C.tolist(),
                      integrated=(2*pi*simpson(Y,x=C,axis=0)).tolist())
    result['lattice']={}
    for recfile in sorted(folder.glob('*.json')):
        rec=json.loads(recfile.read_text())
        if 'settings' not in rec or rec['settings']['kind'] not in ('end','def'):continue
        data=[]
        for row in rec['result']['levels']:
            j,w=row[:2]
            if not (-1.5<=j<=.5):continue
            alt=w<.1
            err=[]
            for h in [.04,.02,.01]:
                E=lattice(rec,j,alt,h,20. if alt else 12.)
                err.append(max(float(min(abs(E-v))) for v in row[2:6] if abs(v)<3.4))
            data.append([j,w,*err])
        result['lattice'][recfile.stem]=data
    return result

if __name__=='__main__':
    print(json.dumps(checks(Path(sys.argv[1])),indent=2))

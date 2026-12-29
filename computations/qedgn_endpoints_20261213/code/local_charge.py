"""Evaluate the charge density directly at interior angles at fixed cutoff.
This diagnostic does not solve the saddle or extrapolate the cutoff.
"""
from scan import np, Problem, Path, json
from sphere import wall,jac,profiles,pi
from scipy.linalg import eigh
from scipy.special import erfc
import sys

def check(rec,L=16.):
    a=rec['settings']
    c,q,P,f,kind=a['c'],a['q'],a['P'],a['f'],a['kind']
    x=np.r_[1.,rec['result']['y']]
    deg=np.arange(15,180,15)
    theta=deg*pi/180.
    s=np.sin(theta)
    _,_,U=profiles(theta,c,q,P,kind)
    local=np.zeros((2,len(s)))
    p=Problem(kind,c,q,P,[L],f=f)
    p.build()
    for item,ch in zip(p.items,p.channels):
        (j,_,_,_,_,n,alt,phase),wt,occ=item
        H=ch[-1]
        E,Y=eigh((x@H.reshape(len(x),-1)).reshape(2*n,2*n),driver='evd')
        left=wall(j-.5,c,alt,phase)[0]
        right=wall(j-.5-q,c if kind=='def' else 0.,alt,phase)[0]
        # The spin rotation drops out of the density.
        U2=jac(theta,left,right+1,n).T@Y[:n]
        V2=jac(theta,left+1,right,n).T@Y[n:]
        z=abs(E)/L
        weights=erfc(z)
        b=np.exp(-z*z)/np.sqrt(pi)
        shift=.5*(np.sign(E)-np.sign(np.arange(2*n)-n+.5))
        shift[n]+=occ
        # Second row is the fixed-cutoff combination 2 F_primitive - F_multiplicative.
        charge=shift-.5*np.sign(E)*np.array([weights,weights+2*z*b])
        local+=wt*(charge@(U2*U2+V2*V2).T)
    local/=2*pi*s
    local+=np.array([[1.],[2.]])*L*(x@U)/(2*pi*np.sqrt(pi))
    return dict(degrees=deg.tolist(),cutoff=L,primitive=local[0].tolist(),
                improved=local[1].tolist(),max_middle=float(max(abs(local[1,2:-2]))))

if __name__=='__main__':
    out={}
    for arg in sys.argv[1:]:
        file=Path(arg)
        out[file.stem]=check(json.loads(file.read_text()))
    print(json.dumps(out,indent=2))

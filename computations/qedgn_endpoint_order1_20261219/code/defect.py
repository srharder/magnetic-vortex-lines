"""Analytic continuation of M=0 DD on the cylinder, looking for singlet defect states."""
from gn import *
from fast import modes,accumulate,restore,FIELDS
from core import coefficient
from straight import intercept
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline

# Evaluate only non-integer imaginary frequencies, away from exact free vacuum poles.
def continued(E,lg,scales):
    om=np.arange(.0025,2.60,.005)*1j
    v=np.array(scales,float)
    t,w=grid(E,lg)
    basis,V=modes(0,lg,t,w)
    vals=[]
    for tag in ('DD','11'):
        X=accumulate(tag,0,E,basis,V,t,v,om,range(-int(E)-4,int(E)+5),18)
        vals.append(restore(X,om,basis,V))
    B=vals[0]-vals[1]
    C=coefficient('DD',0,lg,FIELDS)[1:,1:]
    B-=C*(np.log(v)/v)[:,None,None,None]
    return om.imag,[(f,l) for f,l,r in basis],vacuum(basis,om),B

# The scalar and the photon are separate by C_pi. Multiplying tau by i makes the photon pencil real.
def zeros(d,labels,K,g):
    ret={}
    for kind in ('sigma','photon'):
        idx=[i for i,(f,l) in enumerate(labels) if l<=g and (f=='gn')==(kind=='sigma')]
        H=K[:,idx][:,:,idx]
        Q=np.array([1j if labels[j][0]=='tau' else 1. for j in idx])
        A=H*Q*Q[:,None]
        err=np.max(abs(A-A.swapaxes(1,2)))
        assert err<1.e-7 and np.max(abs(A.imag))<1.e-7,(err,np.max(abs(A.imag)))
        eig=np.linalg.eigvalsh(A.real)
        states=[]
        for j in range(eig.shape[1]):
            y=eig[:,j]
            for k in np.where(y[:-1]*y[1:]<0)[0]:
                if max(abs(y[k]),abs(y[k+1]))>.05:
                    continue
                z=brentq(CubicSpline(d,y),d[k],d[k+1])
                states.append(float(z))
        ret[kind]=sorted(states)
    return ret

# Compare multiple angular truncations and loop windows on the same modes.
def main():
    fine=len(sys.argv)>1
    v=[8.,10.,12.,16.,20.,24.] if fine else [5.,6.,8.,10.,12.,16.]
    d,labels,P,B=continued(120.25 if fine else 80.25,14 if fine else 10,v)
    rows=[]
    for i in (5,6):
        H=P+np.tensordot(intercept(v[i-5:i]),B[i-5:i],axes=1)
        for g in ((8,10,12,14) if fine else (4,6,8,10)):
            row=dict(g=g,v=v[i-1],**zeros(d,labels,H,g))
            print(row,flush=True)
            rows.append(row)
    (ROOT/'data'/('defect_fine.json' if fine else 'defect.json')).write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':
    main()

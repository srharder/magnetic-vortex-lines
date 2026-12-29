"""Pointwise mass bilinear on C90 D1 and DD. No determinant data are read.
Contract sphere.py profiles before forming the large Galerkin matrix.
Use the same signed energy cutoff on each wall and subtract before fitting.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre,erfc
from scipy.linalg import eigh
from multiprocessing import Pool
from spectra import sp,DATA
pi=np.pi
T=np.arange(1,33)*.005
C=1/(4*pi*pi)

# Interpolate the two regularity angles in the real Jacobi frame.
def spin(m,t):
    a,l=sp.wall(m,0.,False,-pi/2)
    b,r=sp.wall(m+.5,0.,False,-pi/2)
    return a,b,l+(r-l)*t/pi,(r-l)/(2*pi)

# Equivalent to sphere.matrices with only the specified QED profile retained.
def operator(m,n,spec):
    x,w=roots_legendre(2*n+40)
    t=(1+x)*pi/2
    w*=pi/2
    a,b,beta,offset=spin(m,t)
    u,v=sp.jac(t,a,b+1,n),sp.jac(t,a+1,b,n)
    A,_,U=sp.profiles(t,0.,-.5,spec['P'],'end')
    coeff=np.r_[1.,spec['a'],spec['mu']]
    K=m+.5-coeff@A
    Z=-K*np.sin(beta)/np.sin(t)
    X=(K*np.cos(beta)-a*np.cos(t/2)**2-b*np.sin(t/2)**2)/np.sin(t)
    V=offset+coeff@U
    H=np.zeros((2*n,2*n))
    H[:n,:n]=(u*(w*(Z-V)))@u.T
    H[n:,n:]=(v*(w*(-Z-V)))@v.T
    H[n:,:n]=(v*(w*X))@u.T
    i=np.arange(n)
    H[n+i,i]+=np.sqrt((i+a+.5)*(i+b+.5))
    return H

# Gaussian, primitive and derivative-improved primitive regulators.
def density(E,occup,mass,lam):
    z=abs(E[:,None])/lam
    g=np.exp(-z*z)
    e=erfc(z)
    factor=np.stack([g,e,e+2/np.sqrt(pi)*z*g])
    return (factor.transpose(0,2,1)*(occup-.5))@mass/(2*pi*np.sin(T))

# Sum the signed spectral projector at each distance. Only the D1 particle group is shifted.
def sector(arg):
    m,emax,extra,lam,spec=arg
    n=max(12,emax-abs(m)+extra)
    E,V=eigh(operator(m,n,spec),driver='evd',check_finite=False)
    occ=(np.arange(2*n)<n).astype(float)
    if m==0:
        occ[n]=.25
    a,b,beta,_=spin(m,T)
    u=V[:n].T@sp.jac(T,a,b+1,n)
    v=V[n:].T@sp.jac(T,a+1,b,n)
    mass=(u*u-v*v)*np.cos(beta)+2*u*v*np.sin(beta)
    return m,density(E,occ,mass,lam),E[n],float(np.max(abs(mass)))

# Nonexceptional DD channels occur in chiral pairs with identical mass densities.
def straight(lam,emax,extra,angle):
    k=np.arange(emax+extra)+.5
    # The occupied and empty partners contribute identical signed mass terms.
    mass=-np.sin(2*k[:,None]*T)*np.sin(np.radians(angle))/pi
    return 2*density(k,np.zeros_like(k),mass,lam)

# Save partial sums in order of |m| so the angular tail can be checked.
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--emax',type=int,default=180)
    p.add_argument('--extra',type=int,default=32)
    p.add_argument('--mmax',type=int,default=48)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--P',type=int,default=14)
    p.add_argument('--prefix',default='pole')
    a=p.parse_args()
    begin=time.monotonic()
    path=Path('saddles.json')
    if not path.exists():
        path=DATA/'saddles.json'
    spec=json.loads(path.read_text())[f'C90_P{a.P}']
    lam=np.array([10,12,16,20,24,28,32,36,40,48,56,64,72,80,88,96,104,112,120,128,144,160])
    lam=lam[lam<=a.emax/5]
    dd=straight(lam,a.emax,a.extra,90)
    zero=.5*(straight(lam,a.emax,a.extra,0)+straight(lam,a.emax,a.extra,180))
    total=np.zeros_like(dd)
    diffs=[]
    ms=[0]+[i for j in range(1,a.mmax+1) for i in (j,-j)]
    jobs=[(m,a.emax,a.extra,lam,spec) for m in ms]
    with Pool(a.workers) as pool:
        for m,d,e,norm in pool.imap(sector,jobs):
            total+=d
            diffs.append([m,abs(d).max()])
            if m==0:
                print('central',e,flush=True)
            if m<0 and (m%8==0 or -m==a.mmax):
                np.savez_compressed(a.prefix+'.npz',theta=T,lam=lam,D1=total,DD=dd,
                      balanced=zero,tail=np.array(diffs),P=a.P,E=a.emax,extra=a.extra,elapsed=time.monotonic()-begin)
    print('last',lam[-1],(total-dd)[0,-1,::6],diffs[-2:],time.monotonic()-begin,flush=True)

if __name__=='__main__':
    main()

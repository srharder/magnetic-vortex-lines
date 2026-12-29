"""One two-component flavor in the sphere.py frame. The bubble adapts
hyqed_determinant.bubble_multi to a real singlet and fixed fractional filling.
Uses the original modules read-only or staged copies beside this script."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.special import roots_legendre
from export import ROOT, SOURCE, profiles
sys.path.extend([str(SOURCE/'code'),str(ROOT.parent/'hyqed_mirror_endpoint_20261009/code/common')])
import sphere
import hyqed_determinant as hy
path=ROOT/'data/saddles.json'
S=json.loads((path if path.exists() else Path(__file__).with_name('saddles.json')).read_text())
pi=np.pi

# Construct only the contracted Hamiltonian, with the same two indicial rotations as sphere.py.
def diagonalize(z,j,n):
    k=j-z['A0']
    a,left=sphere.wall(k,z['c'],False,-pi/2)
    b,right=sphere.wall(k-z['q'],z['c'] if z['kind']=='line' else 0.,False,-pi/2)
    i=np.arange(n)
    coupling=np.sqrt((i+a+.5)*(i+b+.5))
    if z['kind']=='line' or z['kind']=='bulk' and z['q']==0:
        val=np.r_[-coupling[::-1],coupling]
        ident=np.eye(n)
        U=np.block([[ident[::-1],ident],[-ident[::-1],ident]])/np.sqrt(2)
    else:
        x,w=roots_legendre(2*n+40)
        t=(1+x)*pi/2
        w*=pi/2
        u=sphere.jac(t,a,b+1,n)
        v=sphere.jac(t,a+1,b,n)
        beta=left+(right-left)*t/pi
        A,m,mu=profiles(z,t)
        X=((j-A)*np.cos(beta)-a*np.cos(t/2)**2-b*np.sin(t/2)**2)/np.sin(t)+m*np.sin(beta)
        Z=m*np.cos(beta)-(j-A)*np.sin(beta)/np.sin(t)
        mu+=(right-left)/(2*pi)
        C=(u*(w*X))@v.T+np.diag(coupling)
        H=np.block([[(u*(w*(Z-mu)))@u.T,C],[C.T,(v*(w*(-Z-mu)))@v.T]])
        val,U=eigh(H,driver='evd',check_finite=False)
    occ=np.r_[np.ones(n),np.zeros(n)]
    if j==z['jfill'] or z['kind']=='bulk' and z['q']<j<0:
        occ[n]=z['fill']
    return val,occ,U,(a,b,left,right)

# Return real spinors with the sin(theta) measure absorbed. Use an energy cutoff on each leg.
def channel(tag,m,t,emax,pad=14):
    z=S[tag]
    j=m+.5
    n=max(6,int(np.ceil(emax-abs(j)))+pad)
    val,occ,U,(a,b,left,right)=diagonalize(z,j,n)
    keep=abs(val)<=emax
    if not keep.any():
        return None
    U=U[:,keep].T
    u=U[:,:n]@sphere.jac(t,a,b+1,n)
    v=U[:,n:]@sphere.jac(t,a+1,b,n)
    beta=(left+(right-left)*t/pi)/2
    c,s=np.cos(beta),np.sin(beta)
    return val[keep],occ[keep],np.stack([c*u+s*v,c*v-s*u],axis=1)

# Use GL in theta with a quadratic map, making fractional powers integrable to high order.
def grid(emax,lg,ng=None):
    x,w=roots_legendre(ng or int(4*emax+2*lg+60))
    return pi*(.5+x/(1+x*x)),w*pi*(1-x*x)/(1+x*x)**2

# In the real spinor frame the theta vertex has the opposite sign to the Nambu solver's.
def vertices(M,lg,t,w,fields):
    basis=hy.fluct_basis(M,lg,t,fields)
    matrices=[]
    for f,l,terms in basis:
        V=sum(((-1 if v is hy.V_TH else 1)*v[::2,::2])[:,:,None]*(w*y) for v,y in terms)
        matrices.append(V)
    return basis,np.array(matrices)

# Per-flavor analytic reference, with no Nambu doubling for the photon or singlet.
def vacuum(basis,om):
    K=hy.vacuum_exact_matrix(basis,om)
    K[:,[f!='gn' for f,l,r in basis],:]*=.5
    return K

# Evaluate <b|V|a> for all fields and return only different-filling transitions.
def transitions(A,B,V):
    ea,na,ua=A
    eb,nb,ub=B
    b,a=np.where(nb[:,None]!=na)
    D=eb[b]-ea[a]
    if np.min(abs(D),initial=1.)<1.e-9:
        raise ValueError('Degenerate level has unequal fillings')
    G=np.empty((len(a),len(V)),complex)
    for i,X in enumerate(V):
        use_i=not X.real.any()
        T=X.imag if use_i else X.real
        assert use_i or not X.imag.any()
        Y=np.einsum('stx,atx->asx',T,ua)
        G[:,i]=(1j if use_i else 1)*(ub.reshape(len(eb),-1)@Y.reshape(len(ea),-1).T)[b,a]
    return G,D,nb[b]-na[a],.5*(eb[b]**2+ea[a]**2)

# Sum the particle-hole transitions with each Gaussian inside the loop and no equal-level term.
def bubble(tag,M,om,lam,lg,emax,t,V,basis,pad=14):
    eta=np.array([-1 if f=='tau' else 1 for f,l,r in basis])
    out=np.zeros((len(lam),len(om),len(V),len(V)),complex)
    end=int(np.ceil(emax))+3
    cache={}
    for m in range(-end,end+1):
        for j in [m,m+M]:
            if j not in cache:
                cache[j]=channel(tag,j,t,emax,pad)
        A,B=cache[m],cache[m+M]
        del cache[min(m,m+M)]
        if A is None or B is None:
            continue
        G,D,dn,F=transitions(A,B,V)
        T=(G.conj()*eta).T
        for k,L in enumerate(lam):
            weight=dn*np.exp(-F/L**2)
            for iw,w in enumerate(om):
                out[k,iw]+=(T*(weight/(D-1j*w)))@G
    return out

# Public interface, returning the basis labels, calibrated matrix and exact vacuum on identical grids.
def kernel(tag,M,omega,Lambdas,lg,emax,fields=('tau','E','B','gn'),pad=14,ng=None):
    t,w=grid(emax,lg,ng)
    om,lam=np.atleast_1d(omega),np.atleast_1d(Lambdas)
    basis,V=vertices(M,lg,t,w,fields)
    labels=[(f,l) for f,l,r in basis]
    ref=vacuum(basis,om)
    args=M,om,lam,lg,emax,t,V,basis,pad
    if tag=='11':
        return labels,np.broadcast_to(ref,(len(lam),*ref.shape)).copy(),ref
    return labels,ref+(bubble(tag,*args)-bubble('11',*args)),ref

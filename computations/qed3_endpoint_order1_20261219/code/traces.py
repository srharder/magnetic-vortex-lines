"""Full Coulomb logarithms and tapered sector tables for QED3."""
from axial import np, hd, rich, roots_legendre

# Task 57 panel mesh, quadratic mapping on the first interval, positive frequencies.
def omega_grid(order):
    u,w=roots_legendre(order)
    edges=np.r_[0.,.08,.35,np.arange(1.,18.)]
    frac=(1+u)/2
    pts=[]
    weights=[]
    for a,b in zip(edges,edges[1:]):
        pts.extend(a+(b-a)*(frac if a else frac**2))
        weights.extend(w*(b-a)*(.5 if a else frac))
    return np.array(pts),np.array(weights)

# The principal logarithm requires the full complex matrix, including i times mixing.
def diagonal_log(K):
    ev,V=np.linalg.eig(K)
    ang=float(abs(np.angle(ev)).max())
    d=((V*np.log(ev)[:,None,:])*np.linalg.inv(V).transpose(0,2,1)).sum(axis=2)
    diff=float(abs(d.real.sum(axis=1)-np.linalg.slogdet(K)[1]).max())
    if not np.isfinite(d).all() or ang>=np.pi-1e-9 or diff>1e-7:
        raise ValueError(('matrix logarithm',ang,diff))
    return d,ang,diff

# Report positivity of the Hermitian parts on the Gaussian and shifted contours.
def schur(K):
    n=K.shape[-1]//2
    A=K[:,:n,:n]
    S=K[:,n:,n:]-K[:,n:,:n]@np.linalg.solve(A,K[:,:n,n:])
    return [float(np.linalg.eigvalsh((x+x.conj().transpose(0,2,1))/2).min()) for x in (A,S)]

# Form both trace prescriptions before tapering. The empty-sphere entry is zero.
def logs(K,ref):
    positive=schur(K)
    norm=ref**-.5
    A,a,ea=diagonal_log(norm[:,:,None]*K*norm[:,None,:])
    B,b,eb=diagonal_log(K)
    return np.array([A,B-np.log(ref)]),[max(a,b),max(ea,eb),*positive]

# Each M>0 includes its conjugate partner. M=0 has unit multiplicity.
def integrate(M,ell,om,wt,ds,Lmax=16):
    L=np.arange(4.,Lmax+.01,.25)
    x0=[0.,.15,.30,.50]
    out=np.zeros((len(ds),len(x0),len(L)),complex)
    active=ell<Lmax
    q2=ell[active]*(ell[active]+1)+om[:,None]**2
    weighted=ds[:,:,active]*wt[None,:,None]*(2 if M else 1)/(2*np.pi)
    for i,x in enumerate(x0):
        W=hd.taper(q2[None]/L[:,None,None]**2,x)
        out[:,i]=weighted.reshape(len(ds),-1)@W.reshape(len(L),-1).T
    return out.real,float(abs(out.imag).max()) if M==0 else 0.

# Tabulate every singleton and every five-point kernel intercept requested.
def table(M,names,K,ref,om,wt,lam,gs,only36=False):
    entries=[]
    tags=[]
    diagnostics=[]
    for n in range(len(lam)):
        for key in (['S'] if n<4 else ['S','R']):
            if only36 and (key!='R' or lam[n]!=36):
                continue
            z=K[n] if key=='S' else rich(K[n-4:n+1],lam[n-4:n+1])
            for g in gs:
                if abs(M)>g:
                    continue
                take=np.array([l<=g for f,l in names])
                ell=np.array([l for f,l in names])[take]
                h=z[:,take][:,:,take]
                d,diag=logs(h,ref[:,take])
                y,im=integrate(M,ell,om,wt,d,min(16,g))
                row=np.full((2,4,49),np.nan)
                row[:,:,:y.shape[-1]]=y
                entries.append(row)
                diagnostics.append(diag+[im])
                tags.append([g,lam[n],int(key=='R')])
    return np.array(entries),np.array(tags),np.array(diagnostics)

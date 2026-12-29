"""Fixed-filling QED photon on the pierced sphere, one two-component flavor.
Adapts fluct_basis, monopole_block_modes and vacuum_exact_matrix from
hyqed_determinant.py. The difference of occupations keeps signed energies.
"""
import numpy as np
from scipy.special import roots_legendre
from spectra import hd, channel, DATA
import json

# Common theta quadrature for dtheta-normalized spinors.
def grid(nth):
    x,w=roots_legendre(nth)
    return (x+1)*np.pi/2,w*np.pi/2

# Smooth harmonics with the i sigma_2 d_theta frame of sphere.py.
def harmonics(M,g,t,w,full=True):
    fields=('tau','E','B') if full else ('tau','B')
    b=hd.fluct_basis(M,g,t,fields=fields)
    if not full:
        b=[r for r in b if r[1]]
    names=[(f,l) for f,l,_ in b]
    phases=np.array([-1j if f!='B' else 1 for f,l in names])
    op=np.zeros((len(b),2,2,len(t)))
    for k,(f,l,terms) in enumerate(b):
        for V,v in terms:
            vertex=V[::2,::2]*(-1 if V is hd.V_TH else 1)
            part=vertex[:,:,None]*(v*w/phases[k])
            assert abs(part.imag).max()<1e-12
            op[k]+=part.real
    return b,names,phases,op

# Rotate the analytic particle block by sigma_1, which reverses sigma_2.
def smooth(m,q,t,emax,fill=.5):
    modes=hd.monopole_block_modes(q,m,0,int(emax)+2,np.cos(t))
    modes=[v for v in modes if abs(v['E'])<=emax+1.e-10]
    if not modes:
        return None
    E=np.array([v['E'] for v in modes])
    U=np.stack([v['comps'][::-1] for v in modes])*np.sqrt(np.sin(t))
    return E,np.where(E==0,fill,(E<0)*1.),U

# Cache one spectrum per channel, duplicating only the exceptional channel.
def modes(geo,spec,t,emax,extra=28,fill=.5):
    store={}
    cap=int(emax)+3
    for m in range(-cap,cap+1):
        if geo in ('11','Q1','Q2'):
            row=smooth(m,0 if geo=='11' else int(geo[1]),t,emax,fill)
            if row is not None:
                store[m]=[(None,1.,row)]
        else:
            n=max(8,int(np.ceil(emax-abs(m+.5)))+extra)
            for k,(phase,wt,fraction) in enumerate(spec['phases'] if m==0 else [(0.,1.,0.)]):
                row=channel(spec,geo,m,n,phase,fraction,t,emax)
                if len(row[0]):
                    store.setdefault(m,[]).append((k if m==0 else None,wt,row))
    return store

# A loop has a single flavor even when both legs are in the exceptional channel.
def pairs(store,M):
    for m,rows in store.items():
        for k,wt,row in rows:
            for h,v,col in store.get(m+M,[]):
                if k is not None and h is not None and k!=h:
                    continue
                yield (wt if k is not None else v),row,col

# Keep only transitions with nonzero occupation difference, including positive-positive.
def vertices(A,B,op):
    a,na,Ua=A
    b,nb,Ub=B
    ib,ia=np.nonzero(nb[:,None]!=na[None,:])
    if not len(ia):
        return None
    G=np.empty((len(ia),len(op)))
    flat=Ub.reshape(len(b),-1)
    for k,O in enumerate(op):
        Y=Ua[:,0,None,:]*O[None,:,0,:]+Ua[:,1,None,:]*O[None,:,1,:]
        G[:,k]=(flat@Y.reshape(len(a),-1).T)[ib,ia]
    return b[ib]-a[ia],nb[ib]-na[ia],a[ia]**2+b[ib]**2,G

# Direct Gaussian bubble for pilots and the reference implementation for production.
def loop(store,M,basis,omega,Lams):
    b,names,phase,op=basis
    om=np.asarray(omega)
    lam=np.asarray(Lams)
    i,j=np.triu_indices(len(b))
    value=np.zeros((len(lam),len(om),len(i)),complex)
    maxerr=0.
    if ('E',max(1,abs(M))) in names:
        it=np.array([names.index(('tau',l)) for f,l in names if f=='E'])
        ie=np.array([k for k,(f,l) in enumerate(names) if f=='E'])
        r=np.array([np.sqrt(l*(l+1)) for f,l in names if f=='E'])
    else:
        ie=[]
    for wt,A,B in pairs(store,M):
        batch=vertices(A,B,op)
        if batch is None:
            continue
        de,dn,esq,G=batch
        if len(ie):
            maxerr=max(maxerr,np.max(abs(G[:,ie]*r-G[:,it]*de[:,None])))
        for start in range(0,len(de),2048):
            z=slice(start,start+2048)
            C=G[z][:,i]*G[z][:,j]
            reg=np.exp(-.5*esq[z][None,:]/lam[:,None]**2)
            den=wt*dn[z][None,:]/(de[z][None,:]-1j*om[:,None])
            value+=((reg[:,None,:]*den[None]).reshape(-1,len(C))@C).reshape(value.shape)
    out=np.zeros((*value.shape[:2],len(b),len(b)),complex)
    out[:,:,i,j]=out[:,:,j,i]=value
    eta=np.array([-1. if f=='tau' else 1. for f,l in names])
    return out*(eta*phase.conj())[:,None]*phase[None,:],maxerr

# One-flavor matched subtraction. Task 57's photon reference counts two Nambu blocks.
def kernels(stores,M,g,t,w,omega,Lams,full=True):
    basis=harmonics(M,g,t,w,full)
    vac=hd.vacuum_exact_matrix(basis[0],omega)/2
    k0,err=loop(stores['11'],M,basis,omega,Lams)
    results={'11':(np.broadcast_to(vac,k0.shape),err)}
    for geo,store in stores.items():
        if geo=='11':
            continue
        k,err=loop(store,M,basis,omega,Lams)
        results[geo]=(vac[None]+k-k0,err)
    return basis[1],results

# Polynomial intercept at the kernel level, before taking any logarithm.
def rich(K,Lams,degree=3):
    x=max(Lams)/np.asarray(Lams,dtype=float)
    weights=np.linalg.pinv(np.vander(x,degree+1,increasing=True))[0]
    return np.tensordot(weights,K,axes=1)

# The constant time harmonic at zero frequency is separately constrained.
def orbit(names,omega):
    R=[]
    for i,(f,l) in enumerate(names):
        if f!='tau' or (l==0 and omega==0):
            continue
        v=np.zeros(len(names),complex)
        v[i]=-1j*omega
        if l:
            v[names.index(('E',l))]=np.sqrt(l*(l+1))
        R.append(v/np.linalg.norm(v))
    return np.array(R).T

# Report the unprojected Ward residual together with the physically reduced determinant.
def diagnostics(K,names,omega):
    R=orbit(names,omega)
    keep=[i for i,(f,l) in enumerate(names) if f!='E' and l]
    Kc=K[np.ix_(keep,keep)]
    sign,ld=np.linalg.slogdet(Kc)
    return dict(ward=np.linalg.norm(K@R)/np.linalg.norm(K),
                left=np.linalg.norm(R.conj().T@K)/np.linalg.norm(K),
                rank=int(np.linalg.matrix_rank(R)),sign=[sign.real,sign.imag],logabs=ld)

# Produce explicitly indexed values for the independent codes.
def pilots():
    spec=json.loads((DATA/'saddles.json').read_text())
    ws=[0.,.5,.7,2.,8.]
    lam=[3.,4.,5.]
    results={}
    for nth,extra in [(144,28),(200,40)]:
        t,w=grid(nth)
        st={'11':modes('11',None,t,24.25)}
        for a in (90,0):
            for geo in ('D1','DD'):
                st[geo+str(a)]=modes(geo,spec[f'C{a}_P14'],t,24.25,extra)
        for M in (0,1,-1):
            names,ks=kernels(st,M,3,t,w,ws,lam)
            row=dict(names=names,omega=ws,Lams=lam,nth=nth,extra=extra,emax=24.25)
            for geo,(K,err) in ks.items():
                ix=[(names.index((f,l)),names.index((g,h))) for f,l,g,h in
                    [('tau',1,'tau',1),('B',1,'B',1),('tau',1,'B',2),('tau',2,'B',1)]]
                entries=K[:,:,tuple(i for i,j in ix),tuple(j for i,j in ix)]
                row[geo]=dict(real=entries.real.tolist(),imag=entries.imag.tolist(),comm=err,
                    stats=[diagnostics(z,names,o) for z,o in zip(rich(K,lam,2),ws)])
                if M==0 and nth==144:
                    print(geo,err,entries[-1,2],row[geo]['stats'][2]['ward'],flush=True)
                if nth==200:
                    prev=results[f'144_{M}'][geo]
                    row[geo]['grid_diff']=float(abs(entries-prev['real']-1j*np.array(prev['imag'])).max())
            results[f'{nth}_{M}']=row
            (DATA/'pilots.json').write_text(json.dumps(results,indent=1)+'\n')

if __name__=='__main__':
    pilots()

"""Scalar-only axial monopole control. Keep all m, fold only the external azimuthal sum."""
from gn import *
from straight import intercept

# The axial sum is diagonal in l after summing all fermionic sectors.
# Accumulate squared matrix elements on their exact energy shells to reuse all frequencies.
def shells(tag,emax,lg):
    t,w=grid(emax,lg)
    basis,V=vertices(0,lg,t,w,('gn',))
    n=int(emax)+2
    q=abs(S[tag]['q'])/2
    sumsq=np.zeros((lg+1,n*n))
    worst=0.
    for m in range(-n-1,n+1):
        A=channel(tag,m,t,emax,pad=16)
        if A is None:
            continue
        g,d,dn,h=transitions(A,A,V)
        ia,ib=np.where(A[1][:,None]!=A[1])
        levels=np.sqrt(A[0]**2+q*q)-q
        shell=np.rint(levels).astype(int)
        worst=max(worst,np.max(abs(shell-levels)))
        ix=n*shell[ia]+shell[ib]
        for j in range(lg+1):
            sumsq[j]+=np.bincount(ix,weights=abs(dn)*abs(g[:,j])**2,minlength=n*n)
    e=np.sqrt(np.arange(n)*(np.arange(n)+2*q))
    gap=np.add.outer(e,e).ravel()
    r2=.5*np.add.outer(e*e,e*e).ravel()
    mask=(sumsq.max(0)>1.e-23)&(gap>0)
    return gap[mask],r2[mask],sumsq[:,mask],worst

# Evaluate both orientations with the denominator used by gn.bubble after summing shells.
def sums(tag,E,lg,v,om):
    gap,r2,W,err=shells(tag,E,lg)
    weights=-gap[:,None]/(gap[:,None]**2+om**2)
    return np.array([(W*np.exp(-r2/g**2))@weights for g in v]),err

# Positive-frequency panels including the quadratic first panel.
def gridw(n):
    x,w=roots_legendre(n)
    x,w=(x+1)/2,w/2
    edges=np.r_[0,.08,.35,1:18]
    a,h=edges[:-1,None],np.diff(edges)[:,None]
    om,wt=a+h*x,h*w
    om[0],wt[0]=.08*x*x,.16*x*w
    return om.ravel(),wt.ravel()/(2*pi)

# Keep the full angular degeneracy and vary both outer and inner cutoff.
def run(E=100.25):
    lg=15
    v=np.array([6.,8.,10.,12.,16.,20.,24.,30.,36.,42.,48.,56.])
    v=v[v<=E/4.9]
    om,wt=gridw(6)
    basis=hy.fluct_basis(0,lg,np.array([1.]),('gn',))
    ref=np.diagonal(vacuum(basis,om),axis1=1,axis2=2).T.real
    base,err=sums('11',E,lg,v,om)
    rows=[]
    l=np.arange(lg+1)[:,None]
    for tag in ('Q1','Q2'):
        vals,error=sums(tag,E,lg,v,om)
        for i in range(5,len(v)+1):
            h=np.tensordot(intercept(v[i-5:i]),vals[i-5:i]-base[i-5:i],axes=1)
            term=np.log1p(h/ref)*(2*l+1)*wt
            for x in (.3,.5):
                row=dict(tag=tag,v=v[i-1],E=E,x=x,level_error=max(err,error))
                for L in (4,6,8,10,12,14,16):
                    row[str(L)]=(hy.taper((l*(l+1)+om**2)/L**2,x)*term).sum()
                rows.append(row)
        print(rows[-1],flush=True)
        (ROOT/'data'/('monopole_%d.json'%E)).write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':
    run(float(sys.argv[1]) if len(sys.argv)>1 else 100.25)

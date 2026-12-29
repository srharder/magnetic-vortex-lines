"""Coupled leading-large-Nf response of the rank-one paired HYQED family.

The alternate coefficient line is (cos(alpha),0,0,sin(alpha)).  The
functions return alpha=0 kernels; all entries with one coexact index
are multiplied by cos(2 alpha).  The imaginary mixing must be retained.
"""
import numpy as np
from scipy.special import roots_legendre
from adar_piflux.hyqed_pairing import spinor_coefficients,vacuum_bubble,vacuum_kernel
from adar_piflux.hyqed_gauge import spinor_norm_difference
from adar_piflux.hyqed_flavor_split_unpaired import photon_vacuum_bubble,photon_vacuum_kernels
from adar_piflux.hyqed_flavor_split_paired import signed_spinor,saddle
from adar_piflux.hyqed_unpaired_full_stability import vector_harmonics

I=np.eye(2);X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1.,-1.]);k=np.kron
VERTICES=[k(X,I)/np.sqrt(2),k(Y,I)/np.sqrt(2),1j*k(Z,X),1j*k(Z,Y),1j*k(Z,Z)]
PLUS=(I+X)/2;MINUS=(I-X)/2
BASE=[k(I,X),k(X,I),-1j*k(I,Z)]
REVERSE=[-BASE[0],BASE[1],BASE[2]]
DELTA=[k(PLUS,X),-k(PLUS,I)];DELTA_R=[-DELTA[0],DELTA[1]]
MIXED=[k(MINUS,X),-k(MINUS,I),k(PLUS,X),-k(PLUS,I)]
MIXED_R=[-MIXED[0],MIXED[1],-MIXED[2],MIXED[3]]

def tensor(left,right):
    return np.array([[[[-np.trace(a@p@b@q)/(4*np.pi) for q in right] for p in left]
                     for b in VERTICES] for a in VERTICES])
T_LEFT=tensor(DELTA,REVERSE);T_RIGHT=tensor(BASE,DELTA_R)
T_MIX=tensor(MIXED,MIXED_R);T_STD=tensor(BASE,REVERSE)

def bubbles(r,d,max_l,order=256,tail=24.):
    mmax=int(np.ceil(tail/r))+max_l+3
    ns=np.arange(mmax+1);mass=np.hypot(ns,d)
    ap,bp,dp=signed_spinor(d,np.array([r]));am,bm,dm=signed_spinor(-d,np.array([r]))
    ap,bp,dp,am,bm,dm=[float(t[0]) for t in [ap,bp,dp,am,bm,dm]]
    a,b=spinor_coefficients(mass,r,order=order);D=spinor_norm_difference(mass,r,order=order)
    a[0],b[0],D[0]=ap,bp,dp
    cc=d/mass*b;ee=ns/mass*b
    ar=np.r_[a[:0:-1],a];cr=np.r_[cc[:0:-1],cc];er=np.r_[-ee[:0:-1],ee]
    out=np.zeros((max_l+1,5,5),complex)
    for L in range(max_l+1):
        if L==0:
            deg=np.r_[1.,np.full(mmax,2.)]
            h=deg@(D+2*ee*ee)/np.pi;eta=deg@(D+2*b*b)/np.pi
            fr=2*(deg@(D+2*cc*cc))/np.pi;ht=2*h;ath=2*(deg@D)/np.pi
            ac=2*(deg@(a*cc));diff_ce=diff_ea=0.
        else:
            aa=ar[L:]@ar[:-L];cprod=cr[L:]@cr[:-L];eprod=er[L:]@er[:-L]
            h=(aa-cprod+eprod)/np.pi;eta=(aa+cprod+eprod)/np.pi
            fr=2*(aa+cprod-eprod)/np.pi;ht=2*h;ath=2*(aa-cprod-eprod)/np.pi
            ac=ar[L:]@cr[:-L]+cr[L:]@ar[:-L]
            diff_ce=er[L:]@cr[:-L]-cr[L:]@er[:-L]
            diff_ea=er[L:]@ar[:-L]-ar[L:]@er[:-L]
        out[L]=np.diag([h,eta,-fr,ht,ath])
        out[L,1,2]=np.sqrt(2)*ac/np.pi;out[L,2,1]=-out[L,1,2]
        out[L,1,4]=-1j*np.sqrt(2)*diff_ce/np.pi;out[L,4,1]=-out[L,1,4]
        out[L,2,4]=out[L,4,2]=2j*diff_ea/np.pi
        if L==0:
            v=np.array([ap,bp,am,bm]);vstd=np.array([ap,bp,0.])
            out[L]+=np.einsum('abij,i,j->ab',T_MIX,v,v)-np.einsum('abij,i,j->ab',T_STD,vstd,vstd)
        else:
            delta=np.array([am-ap,bm+bp])
            vm=np.array([a[L],cc[L],-ee[L]]);vp=np.array([a[L],cc[L],ee[L]])
            out[L]+=np.einsum('abij,i,j->ab',T_LEFT,delta,vm)+np.einsum('abij,i,j->ab',T_RIGHT,vp,delta)
    return out

def calculate(max_l=16,smin=.003,smax=36.,radial_order=200,spinor_order=320,tail=26.,nu=(0.,.3,1.,3.)):
    nu=np.asarray(nu);d=saddle(.25)
    q,w=roots_legendre(radial_order);width=np.log(smax/smin)
    r=smin*np.exp((q+1)*width/2);w=w*width*r/2
    raw=np.array([bubbles(s,d,max_l,spinor_order,tail) for s in r])
    result = dict(d=d,r=r,weights=w,bubbles=raw,smin=smin,smax=smax,
                  radial_order=radial_order,spinor_order=spinor_order,tail=tail)
    result.update(transform(result, nu))
    return result


def exact_axisymmetric_mixing(d, nu):
    """Exact odd photon response, including its complete infrared tail."""
    return -d/np.tan(np.pi*d)/(2*np.pi*np.sqrt(.25+np.asarray(nu)**2))


def transform(data, nu):
    """Transform cached Wick tensors; no new fermion sums are needed."""
    d=float(data['d']);r=data['r'];w=data['weights'];raw=data['bubbles']
    smin=float(data['smin']);nu=np.atleast_1d(nu);max_l=raw.shape[1]-1
    p,u,t=vector_harmonics(r,nu);lam=.25+nu**2
    pv=photon_vacuum_kernels(nu,max_l)
    kernels=[];harmonic=[];diag=[];direct=[];constant=[];raw_mixing=[]
    for L in range(max_l+1):
        vv=vacuum_bubble(r,L);av=photon_vacuum_bubble(r,L)
        def scalar_transform(values,ref,base):
            integrand=-2*np.pi*np.sinh(r)[:,None]*(values-ref)[:,None]*p
            return base+w@integrand+integrand[0]*smin
        kh=scalar_transform(raw[:,L,0,0],vv,vacuum_kernel(nu,L))
        ke=scalar_transform(raw[:,L,1,1],vv,vacuum_kernel(nu,L))
        ka=scalar_transform(raw[:,L,4,4],av,pv[L])
        kea_direct=scalar_transform(raw[:,L,1,4],0.,0.)
        direct.append(np.column_stack((ka,kea_direct)))
        constant.append([L/8+w@(-2*np.pi*np.sinh(r)*(raw[:,L,j,j]-vv))
                         -2*np.pi*smin*np.sinh(r[0])*(raw[0,L,j,j]-vv[0])
                         for j in (0,1)])
        kea=kea_direct.copy()
        if L:
            # Local Ward identities at the gap root.  Computing the two
            # finite mixed-current transforms avoids amplified UV errors
            # in the small A_theta entry at large angular momentum.
            ie=2*np.pi*(np.sinh(r)*raw[:,L,1,2])[:,None]*(u*np.sqrt(lam))
            kec=w@ie+ie[0]*smin
            even_ea=(2*np.sqrt(2)*d*ke+np.sqrt(lam)*kec)/L
            kea=1j*even_ea
            gv=L*np.exp(-L*r)/(16*np.pi)*(L/np.sinh(r)+np.cosh(r)/np.sinh(r)**2)
            ia=2*np.pi*(np.sinh(r)*(raw[:,L,4,2]/1j-gv))[:,None]*(u*np.sqrt(lam))
            angular_long=-L/np.sqrt(lam)*pv[L]+w@ia+ia[0]*smin
            ka=(2*np.sqrt(2)*d*even_ea-np.sqrt(lam)*angular_long)/L
        kae=-kea
        df=-raw[:,L,2,2]-av;dh=raw[:,L,3,3]-2*vv
        ib=2*np.pi*(dh[:,None]*t+(dh-df)[:,None]*u)
        kb=vacuum_kernel(nu,L)+w@ib+ib[0]*smin
        ih=-2*np.pi*np.tanh(r/2)*(dh-df)
        harmonic.append(L/8+w@ih+ih[0]*smin)
        K=np.zeros((len(nu),3,3),complex)
        K[:,0,0]=ke;K[:,1,1]=ka;K[:,2,2]=kb;K[:,0,1]=kea;K[:,1,0]=kae
        for i,j in [(0,1),(1,4)]:
            K[:,i,2]=-2*np.pi*(w*np.sinh(r)*raw[:,L,j,3])@(u*np.sqrt(lam))
            K[:,2,i]=2*np.pi*(w*np.sinh(r)*raw[:,L,3,j])@(u*np.sqrt(lam))
        # Rephase eta so the even scalar block is real symmetric.
        U=np.diag([1j,1,1]);K=np.einsum('ab,nbc,cd->nad',U.conj().T,K,U)
        if L == 0:
            raw_mixing=K[:,1,2].imag.copy()
            K[:,1,2]=K[:,2,1]=1j*exact_axisymmetric_mixing(d,nu)
        kernels.append(K);diag.append(kh)
    return dict(nu=nu,kernel=np.array(kernels),amplitude=np.array(diag),
                harmonic=np.array(harmonic),constant_scalar=np.array(constant),
                direct_scalar=np.array(direct),raw_axisymmetric_mixing=raw_mixing)

def uniform_angular_bounds(smin=.0015,radial_order=240,spinor_order=448,smax=48.,tail=30.):
    """Cauchy bounds versus the half-integer conformal-vacuum sequence.

    For every L>=1: K_h(0,L),K_eta(0,L)>=L/8-C_scalar and
    c_L>=L/8-C_harmonic.  Here 0 means Casimir lambda=0, not nu=0.
    Symmetric interpolation of the half-integer sequence cancels the
    first-order UV shift.  Omitting that interpolation is not a valid
    comparison with the conformal vacuum.
    """
    d=saddle(.25);q,w=roots_legendre(radial_order)
    width=np.log(smax/smin);r=smin*np.exp((q+1)*width/2);w=w*width*r/2
    integrands=[]
    for distance in r:
        ns=np.arange(int(np.ceil(tail/distance))+3);mass=np.hypot(ns,d)
        ap,bp,_=signed_spinor(d,np.array([distance]))
        am,bm,_=signed_spinor(-d,np.array([distance]))
        ap,bp,am,bm=[x[0] for x in (ap,bp,am,bm)]
        a,b=spinor_coefficients(mass,distance,spinor_order);a[0]=ap;b[0]=bp
        ah,bh=spinor_coefficients(ns+.5,distance,spinor_order)
        av=np.r_[ah[0],(ah[1:]+ah[:-1])/2]
        ev=np.r_[0.,(bh[1:]+bh[:-1])/2]
        grad_a=2*np.sum(np.diff(ah)**2)
        grad_e=4*bh[0]**2+2*np.sum(np.diff(bh)**2)
        norm=lambda x:np.sqrt(2*np.dot(x,x))
        da=norm(a[1:]-av[1:]);e=ns/mass*b
        de=norm(e[1:]-ev[1:])
        error_e=de*(norm(e[1:])+norm(ev[1:]))+.25*grad_e
        norm_c_squared=bp*bp+2*np.sum((d/mass[1:]*b[1:])**2)
        error_a=(da*(norm(a[1:])+norm(av[1:]))
                 +2*(abs(ap-av[0])*av[1]+ap*da)+.25*grad_a)
        alternate=.5*(abs(am-ap)+abs(bm+bp)*d/mass[1])*a[1]
        integrands.append([
            2*np.sinh(distance)*(error_a+norm_c_squared+error_e+alternate),
            8*np.tanh(distance/2)*(norm_c_squared+error_e)
            +4*np.tanh(distance/2)*abs(bm+bp)*d/mass[1]*a[1]])
    integrands=np.asarray(integrands)
    values=w@integrands+smin*integrands[0]
    return dict(smin=smin,scalar=float(values[0]),harmonic=float(values[1]),
                last_integrands=integrands[-1].tolist())

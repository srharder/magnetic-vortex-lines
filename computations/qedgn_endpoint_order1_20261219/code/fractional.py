"""Test one fractional term per field at a fixed low degree. Use the same two regulators.
Only this process temporarily replaces the profile constructor in the imported leading solver."""
from refine import *
from leading import check
from scipy.special import poch
from numpy.polynomial.legendre import legvander

BASE=sphere.profiles
DS,DG=1.909,2.115

# Analytic Legendre coefficients of t^nu for t=sin^2(theta/2).
def expansion(P,nu):
    j=np.arange(P+1)
    return (2*j+1)*poch(-nu,j)/poch(nu+1,j+1)

# At P polynomial terms, use differences from their projections to improve conditioning.
def changes(P):
    a=expansion(P,(DG-2)/2)
    b=expansion(P,(DS-2)/2)
    u=expansion(P+1,(DG-1)/2)[1:]
    return a,b,u

# Each extra term is regular at the south pole. The temporal subtraction fixes mu(0)=0.
def trial(theta,c,q,N,kind):
    A,M,U=BASE(theta,c,q,N,kind)
    P=N-1
    a,b,u=changes(P)
    s,r,x=np.sin(theta),np.sin(theta/2),np.cos(theta)
    v=legvander(x,P).T
    A[N]=s*s*(r**(DG-2)-a[:-1]@v[:-1])/a[-1]
    M[2*N]=s*r*(r**(DS-2)-b[:-1]@v[:-1])/b[-1]
    U[3*N]=(r**(DG-1)-u[:-1]@(v[1:]-1))/u[-1]
    return A,M,U

# Convert the conditioned coordinates back to ordinary coefficients plus three powers.
def unproject(rec):
    P=rec['settings']['P']-1
    Y=np.reshape(rec['solution'],(3,P+1))
    basis=np.array(changes(P))
    extra=Y[:,-1]/basis[:,-1]
    coef=Y[:,:-1]-extra[:,None]*basis[:,:-1]
    z=dict(S['D1'],P=P,coeff=coef.ravel().tolist(),fractional=extra.tolist(),dimensions=[DS,DG])
    for n in (64,128,256):
        x,w=roots_legendre(n)
        t=(x+1)*pi/2
        a,m,u=profiles(z,t)
        A,M,U=trial(t,z['c'],z['q'],P+1,'end')
        y=np.r_[1.,rec['solution']]
        assert np.max(abs(np.array([a-y@A,m*np.sin(t)-y@M,u-y@U])))<1.e-11
        z['I'+str(n)]=pi**2*(w*np.sin(t))@(m*m-(z['c']/(2*np.sin(t/2)))**2)
        z['U'+str(n)]=pi**2*(w*np.sin(t))@(u*u)
    return z

# Keep the response diagnostic independent of the equations being solved.
def run(P,correct=0,wide=0):
    tag=('cap%d_'%correct if correct else '')+'trial%d'%P
    if wide:
        tag='w'+str(wide)+'_'+tag
    z=dict(S['D1'],P=P,coeff=np.reshape(S['D1']['coeff'],(3,10))[:,:P].ravel().tolist())
    sphere.profiles=trial
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            L=[[12,16,20,24],[16,22,28,34],[20,26,32,38]][wide]
            correction=None
            if correct:
                from cap import reference
                correction=reference(P+1,L,z['c'],correct)
            rec=solve(P+1,L,pool,z,correction)
    finally:
        sphere.profiles=BASE
    S[tag]=unproject(rec)
    target=ROOT/'data'/(tag+'.json')
    rec['saddle']=S[tag]
    print('trial',P,rec['residual'],S[tag]['fractional'],S[tag]['I256'],flush=True)
    target.write_text(json.dumps(rec,indent=2)+'\n')
    L=(12,16,20,24,28,32)
    rec['result']=check(tag,L)
    for h in [.001,.002]:
        m,p=[check(tag,L,mass=1+s*h) for s in (-1,1)]
        d=(np.array(p['E'])-m['E'])/(2*h)
        slopes=[joint(L,d)[0],joint(L[1:],d[:,1:])[0],joint(L,d,degree=2)[0]]
        rec['result'][str(h)]=slopes
        print(P,h,rec['result']['F'],slopes,flush=True)
        target.write_text(json.dumps(rec,indent=2)+'\n')
if __name__=='__main__':
    run(*map(int,sys.argv[1:]))

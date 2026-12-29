"""Cross-check DD at nonzero cloud by differentiating the leading sea energy in a smooth scalar direction."""
from gn import *
from scipy.special import erfc
from straight import intercept
from core import adjust
from extrapolate import joint

# The test direction is dSigma=sin(theta)^2. No domain or filling changes.
def sea(h=.002):
    c=S['DD']['c']
    L=np.array([8.,10.,12.,14.,16.,18.,20.])
    P=int(5.4*max(L))
    total=np.zeros((2,len(L)))
    for m in range(-P,P+1):
        a=np.hypot(m,c)
        n=max(10,P-abs(m)+12)
        x,w=roots_legendre(2*n+40)
        t=(1+x)*pi/2
        w*=pi/2*np.sin(t)**2
        u=sphere.jac(t,a,a+1,n)
        v=sphere.jac(t,a+1,a,n)
        B=(u*(w*c/a))@v.T
        X=np.block([[(u*(w*m/a))@u.T,B],[B.T,-(v*(w*m/a))@v.T]])
        D=np.diag(np.arange(n)+a+.5)
        H=np.block([[0*D,D],[D,0*D]])
        for shift,weight in [(-h,1.),(0.,-2.),(h,1.)]:
            e=abs(eigh(H+shift*X,eigvals_only=True,check_finite=False))
            z=e[:,None]/L
            point=-.5*e@erfc(z)
            total+=weight*np.array([point+.5*L*np.exp(-z*z).sum(0)/np.sqrt(pi),point])
    total/=h*h
    total[0]+=L*(32*pi/15)/(2*pi**1.5)
    return dict(h=h,F=joint(L,total)[0],skip=joint(L[1:],total[:,1:])[0],raw=total.tolist(),L=L.tolist())

# The Legendre expansion is (2/3)(1-P_2). No photon admixture survives C_pi.
def run():
    v=np.array([6.,8.,10.,12.,16.,20.,24.])
    b,K,_=kernel('DD',0,0.,v,2,120.25,fields=('gn',))
    X=adjust(K,'DD',0,v,2,('gn',))
    q=(2/3)*np.sqrt(4*pi)*np.array([1,0,-1/np.sqrt(5)])
    rows=[(intercept(v[i-5:i])@(q@X[i-5:i,0]@q)).real for i in (5,6,7)]
    out=dict(series=rows,sea=[sea(.004),sea(.002)])
    print(rows,[r['F'] for r in out['sea']])
    (ROOT/'data/cloud.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    run()

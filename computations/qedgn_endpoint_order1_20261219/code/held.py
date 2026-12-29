"""Independently validate fractional profiles on multiple sea windows, preserving the off-root response."""
from gn import *
from leading import check
from cap import local
from check import density
from extrapolate import joint

# t=x^4 resolves the fractional monomials without subtracting two divergent cap masses.
def integrals(z,n):
    y,w=roots_legendre(n)
    x=(1+y)/2
    t=x**4
    m=4*pi*2*x**3*w
    a,b,u=np.reshape(z['coeff'],(3,-1))
    ds,dg=z['dimensions']
    _,fb,fu=z['fractional']
    b=np.polynomial.legendre.legval(1-2*t,b)+fb*t**((ds-2)/2)
    u=np.polynomial.legendre.legval(1-2*t,np.r_[-np.sum(u),u])+fu*t**((dg-1)/2)
    return m@(z['c']*b+t*b*b),m@(u*u)

# Project the regulated and continuum DD first derivatives against a fixed matching function.
def correction(z,L,scale):
    c=z['c']*scale
    theta,w,G=local(L,c,860)
    x=np.sin(theta/2)
    s=np.sin(theta)
    # Stable evaluation of scale*(Sigma_D1 - Sigma_DD) near theta=0.
    a,b,u=np.reshape(z['coeff'],(3,-1))
    H=x*np.polynomial.legendre.legval(np.cos(theta),b)
    H+=z['fractional'][1]*x**(z['dimensions'][0]-1)
    H-=z['c']*x/(2*np.cos(theta/2)*(1+np.cos(theta/2)))
    probe=np.array([H*scale*np.cos(theta/2)**(2*k) for k in (2,4)])
    return (G-density(c)/s)@(probe*w).T

# Check the mass-deformed result at three resolutions of the equal-pole contact term.
def evaluate(key,step):
    r=json.loads((ROOT/'data'/(key+'.json')).read_text())
    z=r['saddle']
    for n in (64,128,256):
        z['I'+str(n)],z['U'+str(n)]=integrals(z,n)
    S[key]=z
    L=tuple(step*i for i in range(3,9))
    out=dict(key=key,L=L,saddle=z)
    energies={}
    for scale in (1.,1.001,.999,1.002,.998):
        base=np.array(check(key,Ls=L,mass=scale)['E'])
        corr=correction(z,L,scale)
        energies[scale]=np.concatenate([base[:,:,None],base[:,:,None]-corr],axis=-1)
    out['sums']={str(k):v.tolist() for k,v in energies.items()}
    out['F']=joint(L,energies[1.])[0].tolist()
    for h in (.001,.002):
        d=(energies[1+h]-energies[1-h])/(2*h)
        out[str(h)]=np.array([joint(L,d)[0],joint(L[1:],d[:,1:])[0],joint(L,d,degree=2)[0]]).tolist()
    print(key,step,out['F'],out['0.001'],flush=True)
    file=ROOT/'data'/('held_'+key+'_'+str(step)+'.json')
    file.write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':
    for step in map(int,sys.argv[2:]):
        evaluate(sys.argv[1],step)

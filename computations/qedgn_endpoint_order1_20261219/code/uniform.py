"""Test the outer and inner subtractions with independently integrated uniform-mass bubbles."""
from gn import *
from scipy.integrate import quad
from scipy.special import erfc

# Integrate Feynman parameters for the parity-even, parity-odd and scalar amplitudes at |m|=1.
def massive(p):
    u=1/p
    I0=quad(lambda x: 1/np.sqrt(u*u+x*(1-x)),0,1,epsabs=1e-12,epsrel=1e-12)[0]
    I1=quad(lambda x: x*(1-x)/np.sqrt(u*u+x*(1-x)),0,1,epsabs=1e-12,epsrel=1e-12)[0]
    A=8*I1/pi
    B=4*u*I0/pi
    C=(4*u+(1+4*u*u)*I0)/pi
    return np.log((A*A+B*B)*C),np.log(A*A*C)

# Evaluate the static zero-momentum pair Gaussian in units of the fermion mass.
def gaussian(b):
    r=quad(lambda x: np.exp(-(x/b)**2),0,1)[0]
    q=quad(lambda x: np.exp(-(x/b)**2)/x**2,1,np.inf,epsabs=1e-13)[0]
    return [(r+q-2)*b/(2*pi),(r-q)*b/(4*pi)]

# Taper moment in the physical momentum, not its square.
def moment(x):
    return quad(lambda u:hy.taper(u*u,x),0.,1.,epsabs=1.e-13,epsrel=1.e-13)[0]

# Print rescaled leading and subleading coefficients without fitting.
def run():
    out=dict(expected=[12,-96/pi,-4,-1/(2*np.sqrt(pi)),1/(4*np.sqrt(pi))],
             grid=[],moments={str(x):moment(x) for x in (0,.15,.3,.5)})
    for p in (32,64,128,256,512):
        val,bad=massive(p)
        out['grid'].append([p,p*p*val,p*(p*p*val-12),p*p*bad,*gaussian(p)])
    print(out)
    (ROOT/'data/uniform.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    run()

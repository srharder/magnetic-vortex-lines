"""Recompute the Wilson endpoint and rank-two bilinear in the Nambu convention of eq:app-nambu."""
from pathlib import Path
import json
import sympy as sp
import numpy as np

I=sp.I
tau=[sp.Matrix([[0,1],[1,0]]),sp.Matrix([[0,-I],[I,0]]),sp.diag(1,-1)]
eye=sp.eye(2)
z=sp.symbols('zeta',real=True)

# Use Nambu index first and a two-component Dirac index second.
def product(a,b):
    return sp.kronecker_product(a,b)

# Evaluate the angular shell by averaging along three axes after the Clifford reduction.
def shells():
    kinetic=product(eye,tau[2])
    plus=product(eye,eye)
    minus=product(tau[2],eye)
    gauge=[product(-I*tau[2],g) for g in tau]
    fields=[product(tau[j],eye) for j in range(2)]
    # For external momentum along z, expand S(p+k) through first order in p and mass.
    def project(n,op):
        kslash=product(eye,n)
        s=-I*kslash
        ds=-s*op*s
        proj=op.inv()
        # S^{-1}=S0^{-1}-V S0 V D. The shell measure contributes 1/(2π²).
        photon=sp.zeros(4)
        for j in range(3):
            for k in range(3):
                weight=int(j==k)-z*sp.trace(tau[j]*n)*sp.trace(tau[k]*n)/4
                photon-=8*weight*gauge[j]*ds*gauge[k]
        scalar=-4*sum((v*ds*v for v in fields),sp.zeros(4))
        return sp.Matrix([sp.trace(proj*x)/4 for x in (photon,scalar)])
    # Check the spherical average on both axes and cube diagonals.
    def average(directions):
        return [sum((project(n,op) for n in directions),sp.zeros(2,1))/len(directions)
                for op in [I*kinetic,plus,minus]]
    axes=average(tau)
    corners=average([(tau[2]+a*tau[0]+b*tau[1])/sp.sqrt(3) for a in (-1,1) for b in (-1,1)])
    for u,v in zip(axes,corners):
        assert sp.simplify(u-v)==sp.zeros(2,1)
    return [sp.simplify(x) for x in axes]

# Differentiate the regulated finite segment with respect to the endpoint-ball log radius.
def slope(r,zeta,n):
    t,w=np.polynomial.legendre.leggauss(n)
    theta=(t+1)*np.pi/2
    c,s=np.cos(theta),np.sin(theta)
    f=1-2*r*c+r*r
    # K is the Pauli trace projected on the free propagator. J is the integrated photon.
    K=np.array([c+r*(1-2*c*c),s*(1-2*r*c)])
    J=np.array([(np.arctan2(1-r*c,r*s)+np.pi/2-theta)/s,np.zeros_like(s)])
    J+=zeta*(np.array([(r*c-1)*r/f,r*r*s/f])-np.array([c,s]))
    return float(np.pi/2*w@(s*np.sum(K*J,axis=0)/f**1.5))

# Assemble the expressions in units 1/(π² N_f), and check the longitudinal cancellation.
def compute():
    inv,mb,mu=shells()
    fermion=-inv
    theta=sp.symbols('theta',positive=True)
    mixed=8*sp.integrate(sp.cos(theta)*(sp.pi-theta)-z*sp.sin(theta),(theta,0,sp.pi))
    v,L,a=sp.symbols('v L a',positive=True)
    energy=-8*(1+z)*sp.integrate((L-v)/v**2,(v,a,L))
    line=sp.expand_log(energy,force=True).expand().coeff(sp.log(L))
    total=sp.simplify(sum(fermion)+mixed+line)
    masses=[sp.simplify(sum(inv-m)) for m in (mb,mu)]
    assert all(sp.diff(x,z)==0 for x in [total,*masses])
    assert total==sp.Rational(56,3) and masses==[-sp.Rational(32,3),-sp.Rational(80,3)]
    tested=[dict(radius=r,order=n,both_over_8=[slope(r,c,n) for c in [0,.5,1]])
            for r in [1e-2,1e-4,1e-6,1e-8] for n in [32,64]]
    assert max(abs(np.array(tested[-1]['both_over_8'])-[2,1,0]))<1e-7
    return dict(fermion=list(map(str,fermion)),mixed=str(mixed),line=str(line),
                correlator=str(total),endpoint_per_Nf=str(-total/2),
                kinetic=list(map(str,inv)),mass_plus=list(map(str,mb)),mass_minus=list(map(str,mu)),
                bilinear_per_Nf=list(map(str,masses)),formal_N1=[1-float(total)/(4*np.pi**2),
                2+float(masses[0])/(2*np.pi**2)],mixed_cutoff=tested)

if __name__=='__main__':
    out=compute()
    path=Path(__file__).resolve().parents[1]/'data/diagrams.json'
    path.write_text(json.dumps(out,indent=2)+'\n')
    print({k:v for k,v in out.items() if k!='mixed_cutoff'})
    print(out['mixed_cutoff'][-1])

"""Unpaired sphere spectra and leading-energy gate for QED3.
Uses sphere.py of qedgn_endpoints_20261213, the saddles of qed3_endpoint_families_20261216
and the harmonic routines of hyqed_mirror_endpoint_20261009. No paired solver or Nambu multiplicity.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import eigh
from scipy.special import erfc, roots_legendre
BASE = Path(__file__).resolve().parent
DATA = BASE.parent / 'data'
SRC = BASE.parents[1]
for part in ('qedgn_endpoints_20261213/code', 'hyqed_mirror_endpoint_20261009/code/common'):
    sys.path.append(str(SRC / part))
import sphere as sp
import hyqed_determinant as hd

# Represent the exceptional channel only once when the boundary angles coincide.
def saddle(angle, order):
    path = SRC / f'qed3_endpoint_families_20261216/data/C{angle}_P{order}.json'
    src = json.loads(path.read_text())
    phases = src['phases'] if angle != 90 else [[-np.pi/2,1.,.25]]
    return dict(source=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                angle=angle, P=order, q=-.5, A0=.5, A_pi=0., a=src['y'][:order],
                mu=src['y'][order:], mu0=0., phases=phases, source_F=src['joint'],
                DD=dict(A=.5, mu=0., phases=[[p,w,0.] for p,w,_ in phases]))

# One half-integral j=m+1/2 in the real frame of eq:methods-sphere.
def channel(spec, geo, m, n, phase, fill, theta=None, emax=np.inf):
    j = m + .5
    q = spec['q'] if geo=='D1' else 0.
    if geo=='D1':
        h = sp.matrices((j,0.,q,spec['P'],'end',n,False,phase))
        mat = (np.r_[1.,spec['a'],spec['mu']] @ h.reshape(len(h),-1)).reshape(2*n,2*n)
        if theta is None:
            energies = eigh(mat, eigvals_only=True,check_finite=False)
        else:
            energies, vectors = eigh(mat, driver='evd',check_finite=False)
    else:
        levels = np.arange(n) + abs(m) + .5
        energies = np.r_[-levels[::-1],levels]
    occ = (np.arange(2*n)<n).astype(float)
    occ[n] = fill if geo=='D1' and m==0 else 0.
    if theta is None:
        return energies,occ
    keep = np.flatnonzero(abs(energies)<=emax)
    a,left = sp.wall(m,0.,False,phase)
    b,right = sp.wall(m-q,0.,False,phase)
    beta = .5*(left+(right-left)*theta/np.pi)
    u,v = sp.jac(theta,a,b+1,n), sp.jac(theta,a+1,b,n)
    if geo=='D1':
        u,v = vectors[:n,keep].T@u, vectors[n:,keep].T@v
    else:
        idx = np.where(keep<n,n-1-keep,keep-n)
        u,v = u[idx]/np.sqrt(2), v[idx]*np.sign(energies[keep,None])/np.sqrt(2)
    co,si = np.cos(beta),np.sin(beta)
    return energies[keep],occ[keep],np.stack([co*u+si*v,co*v-si*u],axis=1)

# The primitive and its (1-Lambda d_Lambda) companion in eq:app-sphere-E.
def energy(E, occ, L):
    z = abs(E[:,None])/L
    mult = -.5*abs(E)@erfc(z)
    prim = mult + .5*L/np.sqrt(np.pi)*np.sum(np.exp(-z*z),axis=0)
    return np.array([prim,mult])+E@(occ-(E<0))

# Use analytic DD and 11 towers, and an independent moment quadrature for mu^2.
def leading(spec, L=np.arange(12.,33.,4.)):
    top = int(np.ceil(5.3*max(L)))
    end = np.zeros((2,len(L)))
    central = []
    for m in range(-top-4,top+4):
        n=max(8,int(np.ceil(5.3*max(L)-abs(m+.5)))+24)
        for phase,wt,fill in spec['phases'] if m==0 else [(0.,1.,0.)]:
            E,occ = channel(spec,'D1',m,n,phase,fill)
            end += wt*energy(E,occ,L)
            if m==0:
                central.append([float(x) for x in E[n-1:n+2]])
    x,w = roots_legendre(80)
    mu = np.polynomial.legendre.legval(x,[-sum(spec['mu']),*spec['mu']])
    end[0] -= L*(w@mu**2)/(2*np.sqrt(np.pi))
    for offset in (.5,1.):
        levels = np.arange(7*max(L))+offset
        z = levels[:,None]/L
        mult = -(2*levels**2)@erfc(z)
        prim = mult + L/np.sqrt(np.pi)*((2*levels)@np.exp(-z*z))
        end -= .5*np.array([prim,mult])
    x = 1/L
    design = np.array([np.r_[x**k,(1+k)*x**k] for k in range(4)]).T
    fit = np.linalg.lstsq(design,end.ravel(),rcond=None)[0]
    withlog = np.column_stack([design,np.r_[x*np.log(x),x*(2*np.log(x)+1)]])
    return dict(L=L.tolist(), energy=end.tolist(), F=fit[0],
                Flog=np.linalg.lstsq(withlog,end.ravel(),rcond=None)[0][0],
                source_diff=fit[0]-spec['source_F'], levels=central)

# Check both quoted rows before any fluctuation computation.
def export():
    out={}
    for angle in (90,0):
        for p in (7,10,14):
            name=f'C{angle}_P{p}'
            spec = saddle(angle,p)
            r=leading(spec)
            out[name]=dict(**spec,**r)
            print(name,'F %.10f source diff %.2g  E* %.10f'%(r['F'],r['source_diff'],r['levels'][-1][1]),flush=True)
            (DATA/'saddles.json').write_text(json.dumps(out,indent=1)+'\n')
    for name,record in out.items():
        assert abs(record['source_diff'])<1e-6, name
        target = .1345 if record['angle']==90 else .0849
        assert abs(record['F']-target)<(.0004 if name=='C0_P14' else .0001),name

if __name__=='__main__':
    export()

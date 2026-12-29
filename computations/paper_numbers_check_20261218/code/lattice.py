"""Repeat the calculation of ../qed_boundary_conditions_20260924/code/endpoint_saddle.py and
endpoint_final.py for alpha=0.3. The chemical potential vanishes by spectral symmetry. In
eq:methods-Dend subtract half of each reference with no electric counterterm.
"""
import sys
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE.parent/'qed_boundary_conditions_20260924/code'))
from endpoint_final import Sphere, Saddle, spectra, regulated_energy

# Fit six smooth gauge coefficients on the original coarse log lattice.
def profile(a,blocks):
    sph = Sphere(L=10.,h=.04)
    sd = Saddle(sph,blocks,Lam=12.,alpha=a,P=6,punct=())
    weight = np.sqrt(np.r_[sph.Om_u,sph.Om_v]*sph.h)
    R = np.linalg.qr(np.vstack([sd.BA_u,sd.BA_v])*weight[:,None])[1]
    # Use the orthonormal coordinates of endpoint_saddle.py.
    def gradient(y):
        x = np.r_[np.linalg.solve(R,y),np.zeros(sd.nM)]
        return np.linalg.solve(R.T,sd.delta(x)[1][:sd.nA])
    fit = least_squares(gradient,np.zeros(sd.nA),diff_step=1e-4,
                        xtol=1e-9,ftol=1e-12,gtol=1e-9,max_nfev=6)
    return np.linalg.solve(R,fit.x),np.linalg.norm(fit.fun)

# Freeze the physical filling once, then vary the regulator at fixed profile.
def measure(a,blocks,x,L,h):
    sph = Sphere(L=L,h=h)
    sd = Saddle(sph,blocks,Lam=8.,alpha=a,P=6,punct=())
    cuts = np.array([6.,8.,12.,16.,24.,32.,48.])
    cols = []
    for kind in ['endpoint','line','vacuum']:
        fields = sd.profiles(np.r_[x,np.zeros(sd.nM)]) if kind=='endpoint' else [None]*4
        spec = spectra(sph,a,blocks,*fields,150,kind)
        frozen = regulated_energy(spec,8.)[3] if kind=='endpoint' else None
        cols.append([regulated_energy(spec,l,fill=kind=='endpoint',frozen=frozen)[0] for l in cuts])
    delta = np.array(cols[0])-.5*(np.array(cols[1])+np.array(cols[2]))
    fits = [np.polynomial.polynomial.polyfit(1/cuts[i:],delta[i:],degree)[0]
            for i,degree in [(1,2),(0,3),(2,2)]]
    return dict(L=L,h=h,cutoffs=cuts.tolist(),energy=delta.tolist(),fits=fits)

if __name__=='__main__':
    a = .3
    blocks = [(0.,.6),(np.pi,.4)]
    x,resid = profile(a,blocks)
    result = dict(alpha=a,profile=x.tolist(),residual=resid,rows=[])
    print(result,flush=True)
    for L,h in [(12.,.02),(12.,.01),(14.,.01)]:
        result['rows'].append(measure(a,blocks,x,L,h))
        print(result['rows'][-1],flush=True)
        (BASE/'data/lattice.json').write_text(json.dumps(result,indent=2)+'\n')

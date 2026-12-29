"""Continue the QED3 holonomy bubble to p=i y, Delta=1/2+y (eq:qed-Keff).
Adapted from ../qed3_orbit_space_20261007/code/old/fermion_kernel.py and
../kondo_photon_20261215/code/step3_line_operators.py.
The constant mode is y=1/2. All values include the circle integral per flavor.
"""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.special import hyp2f1, zeta, ellipk
from scipy.optimize import brentq
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE.parent/'qed3_orbit_space_20261007/code/old'))
import fermion_kernel as fk

# Pair modes on opposite sides of the exceptional angular momentum.
def compute(alpha, nodes, cutoff, umax):
    fk.NODES = nodes
    fk.SEGMENTS = [x for x in fk.SEGMENTS if x < umax] + [umax]
    fk.U, fk.W = fk.gauss_grid()
    d, f = .5-alpha, (.5+alpha)/2
    const = fk.dF_dalpha_std(alpha)
    central = fk.a2_minus_b2(d)
    if d:
        const += f*fk.dF_dalpha_alt_exceptional(alpha)
        central = (1-f)*central + f*fk.a2_minus_b2(d,'alternate')
    pairs = np.array([fk.a2_minus_b2(k-d)+fk.a2_minus_b2(k+d)
                      for k in range(1,cutoff+1)])
    # Add the tail of the symmetric sum via a linear fit to even inverse powers.
    powers = np.array([2,4,6])
    design = np.arange(cutoff-9.,cutoff+1)[:,None]**(-powers)
    weights = zeta(powers,cutoff+1) @ np.linalg.pinv(design)
    integrand = -4*np.pi*fk.W*np.sinh(fk.U)*(central+pairs.sum(0)+weights@pairs[-10:])
    # The first alternate pole is Delta=2-2*d. No continuation past it is used.
    def kernel(y):
        z = -np.sinh(fk.U/2)**2
        transform = 2/np.pi*ellipk(z) if y==0 else hyp2f1(.5-y,.5+y,1.,z)
        return const+integrand@(transform-1)
    grid = np.linspace(.5,.87,38)
    values = [kernel(y) for y in grid]
    assert np.all(np.diff(values)<0)
    zero = .5+brentq(kernel,.5,.87,xtol=1e-12)
    return dict(alpha=alpha,nodes=nodes,cutoff=cutoff,umax=umax,K0=kernel(0),
                constant=const,delta=zero,bracket=[values[0],values[-1]])

if __name__ == '__main__':
    rows = []
    for a in [.5,.3]:
        for resolution in [(32,20,60),(40,26,120),(48,32,160)]:
            rows.append(compute(a,*resolution))
            print(rows[-1],flush=True)
    assert abs(rows[2]['K0']-.235960072741)<2e-8
    assert abs(rows[-1]['K0']-2*np.pi*.03729210196856231)<2e-7
    (BASE/'data/holonomy.json').write_text(json.dumps(rows,indent=2)+'\n')

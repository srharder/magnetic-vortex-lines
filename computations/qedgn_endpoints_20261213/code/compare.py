"""Compare the through-line response with the independent half-flux table
qedgn_potentials_20261213/data/r1_half_flux_branches.csv (pass its path)."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
table=np.genfromtxt(sys.argv[1],delimiter=',',names=True)
sel=(table['c']>=-.35)&(table['c']<=0.)
data=json.loads(Path('../data/A_checks.json').read_text())
c=np.asarray(data['C'])
def interpolate(key):
    return CubicSpline(table['c'][sel],table[key][sel])(c)
v=interpolate('V_half_splus')
g=interpolate('G_half_splus')
diff=2*np.pi*(v[-1]-v[0])
print(json.dumps(dict(source=Path(sys.argv[1]).name,C=c.tolist(),G=g.tolist(),
    max_dG=np.max(abs(g[:,None]-np.array(data['G_sphere'])),axis=0).tolist(),
    two_pi_delta_V=diff,integral_errors=(data['integrated']-diff).tolist()),indent=2))

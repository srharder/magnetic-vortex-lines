"""Separate radial and angular continuum fits for the first entry of eq:app-rs."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
BASE = Path(__file__).resolve().parents[1]
SRC = BASE/'data/regulator_checks.csv'   # lam_rs = lam_r_half of ../uv_vortex_line_20261022/data/note_numbers.json
FIG8 = BASE.parent/'sqed_phase_diagram_20261218/data/thresholds.csv'

# Fit independent angular and radial artifacts to four legacy lattices.
def fit(n,h,r,p,q):
    design = np.column_stack([np.ones_like(h),(24/n)**p,(h/.2)**q])
    coeff = np.linalg.lstsq(design,r,rcond=None)[0]
    return dict(angular_power=p,radial_power=q,limit=coeff[0],
                max_residual=max(abs(design@coeff-r)),coeff=coeff.tolist())

if __name__=='__main__':
    with SRC.open() as f:
        rows = {r['case']:r for r in csv.DictReader(f)}
    old = [rows[k] for k in ['main_l1','sites36','sites48','h0.1']]
    n,h,r = np.array([[float(row[k].strip('$')) for k in ['N_phi','h','lam_rs']]
                      for row in old]).T
    ratio = (r[1]-r[0])/(r[2]-r[1])
    power = brentq(lambda p:(1-(2/3)**p)/((2/3)**p-.5**p)-ratio,.2,6.)
    fits = [fit(n,h,r,p,q) for p in [2.,power,1.] for q in [2.,1.]]
    angular = [r[j]+(r[j]-r[i])/((n[j]/n[i])**2-1)
               for i,j in [(0,1),(0,2),(1,2)]]
    # The fixed-aspect radii at lambda/lambda_4=0 of the figure 8 computation, rounded to two decimals.
    joint_r = np.array([109.42,111.96,113.28])
    with FIG8.open() as f:
        series = {r['n']:float(r['rs']) for r in csv.DictReader(f) if r['tag']=='series' and r['ratio']=='0'}
    assert all(abs(series[n]-x)<.005 for n,x in zip(['48','96','192'],joint_r))
    joint_h = np.array([.10,.05,.025])
    weights = np.linalg.solve(np.vstack([np.ones(3),joint_h,joint_h**2]),[1,0,0])
    joint = dict(h=joint_h.tolist(),r=joint_r.tolist(),limit=weights@joint_r,
                 rounding=.005*sum(abs(weights)),weights=weights.tolist())
    result = dict(rows=old,fits=fits,angular_at_h02=angular,joint=joint,
                  radial_at_n24=[r[3]+(r[3]-r[0])/(2**q-1) for q in [2,1]],
                  box_shifts={k:float(v['lam_rs'])-r[0] for k,v in rows.items() if k.startswith('box')})
    (BASE/'data/radius.json').write_text(json.dumps(result,indent=2)+'\n')
    for row in fits:
        print(*(round(row[k],6) for k in ['angular_power','radial_power','limit','max_residual']))
    print(angular,result['radial_at_n24'],result['box_shifts'])

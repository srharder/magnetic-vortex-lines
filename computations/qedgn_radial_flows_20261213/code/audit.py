"""Check the saved profile dimensions, residual thresholds, levels and figure data."""
import csv
from pathlib import Path
from collections import Counter
import numpy as np
base=Path(__file__).resolve().parents[1]
data=base/'data'
rows=list(csv.DictReader(open(data/'flows.csv')))
accepted=[r for r in rows if r['status']=='ok']
assert len(set(r['tag'] for r in rows))==len(rows)
for r in accepted:
    z=np.load(data/'profiles'/(r['tag']+'.npz'))
    x=z['x']
    assert np.all(np.diff(x)>0)
    assert z['Y'].shape==z['src'].shape==(3,len(x))
    assert z['phase'].shape==(len(z['ph']),len(x))
    assert np.isfinite(np.vstack([z['Y'],z['src'],z['phase']])).all()
    assert z['error']<1e-5
    assert abs(z['Y'][0,0]-float(r['alpha']))<1e-5
    if r['kind'] in ('split','turn'):assert float(r['level_drift'])<1e-7
print('counts',Counter((r['fine'],r['status']) for r in rows))
print('max residual',max(float(r['res']) for r in accepted))
print('max balanced level change per flavor',max(float(r['level_drift']) for r in accepted if r['kind'] in ('split','turn')))

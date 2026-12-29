"""Check the occupation ordering before quoting saddle energies.
All spectra below use the branch reference of sphere.evaluate.
"""
import json,sys
import numpy as np
from sphere import profiles
from pathlib import Path

def test(rec):
    rows=rec['result']['levels']
    occ=[r for r in rows if r[-1]>0]
    occupied=[r[3] for r in rows]+[r[4] for r in occ]
    empty=[r[4] if r[-1]<1 else r[5] for r in rows]
    hi=max(occupied)
    lo=min(empty)
    assert lo-hi>=-1.e-6,(hi,lo)
    target=abs(rec['settings']['q'])/2
    if rec['settings']['kind']=='end': target-=rec['settings']['f']/2
    number=sum(r[1]*r[-1] for r in rows)
    assert abs(number-target)<1.e-10
    # {H,sigma_1}/2 = (j-A)/sin(theta) - mu*sigma_1 bounds the unlisted channels.
    theta=np.linspace(1.e-6,np.pi-1.e-6,20001)
    a=rec['settings']
    x=np.r_[1.,rec['result']['y']]
    A,M,U=[x@mat for mat in profiles(theta,a['c'],a['q'],a['P'],a['kind'])]
    assert max(abs(A))<3.5
    bound=float(min((3.5-abs(A))/np.sin(theta)-abs(U)))
    assert bound>hi
    return dict(outer_bound_sampled=bound,occupied=[[r[0],r[1],r[4],r[-1]] for r in occ],number=number,
       top=hi,bottom=lo,next_above=min(u for u in empty+[r[5] for r in rows] if u>hi+1.e-6),
       closest_negative=max(r[3] for r in rows))

if __name__=='__main__':
    result={}
    for file in sorted(Path(sys.argv[1]).glob('*.json')):
        rec=json.loads(file.read_text())
        if 'settings' not in rec or rec['settings']['kind'] not in ('end','def'): continue
        result[file.stem]=test(rec)
    print(json.dumps(result,indent=2))

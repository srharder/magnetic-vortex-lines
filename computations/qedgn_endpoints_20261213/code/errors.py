"""Summarize numerical changes of the cloud results. These are sensitivity tests,
not confidence intervals. Keep cutoff choices separate from profile truncation.
"""
import json
from pathlib import Path
base=Path(__file__).resolve().parents[1]/'data'

def read(name):
    return json.loads((base/name).read_text())

def changes(tag):
    rows=read('B_fits.json')
    poles=read('B_poles.json')
    best=tag+'7'
    r=rows[best]
    value=r['value']
    shifts={key:r[key]-value for key in ('skip_first','quadratic','primitive','multiplicative','no_log')}
    shifts['fixed_log']=poles[best]['delta']
    shifts['smaller_basis']=rows[tag+'4']['value']-value
    if tag=='pure':shifts['higher_resolution']=rows['fine']['value']-value
    data=read('B/'+best+'.json')
    shifts['solver_to_final']=data['last_iteration']['energy']-value
    return dict(value=value,shifts=shifts,
                spread_log=max(abs(shift) for name,shift in shifts.items()
                               if name not in ('primitive','multiplicative','no_log')),
                spread_all=max(map(abs,shifts.values())))

if __name__=='__main__':
    print(json.dumps({name:changes(name) for name in ['pure','f01','f02','def1P','def2P']},indent=2))

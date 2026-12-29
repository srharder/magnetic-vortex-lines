"""Copy complete small records from a run directory of batch.py, dropping the repeated Newton history.
Usage from code: python curate.py A|B|C /path/to/run_directory
"""
import sys,json
from pathlib import Path
import numpy as np
from check import checks
from extrapolate import summarize

def write(path,rec):
    path.write_text(json.dumps(rec,indent=2,default=float)+'\n')

def extract(stage,folder):
    data=Path(__file__).resolve().parents[1]/'data'
    out=data/stage
    out.mkdir(exist_ok=True)
    results={}
    for file in sorted(folder.glob('*.json')):
        if stage=='C' and not file.stem.endswith('10'): continue
        rec=json.loads(file.read_text())
        if 'settings' not in rec:continue
        assert 'result' in rec
        history=rec.pop('iterations')
        rec['last_iteration']=history[-1] if history else None
        rec['evaluations']=len(history)
        rec['run_id']=folder.name
        assert np.isfinite(rec['result']['E']).all()
        assert rec['result']['L']==[12,16,20,24,28,32]
        if history: assert history[-1]['res']<1.e-5, (file.name,history[-1]['res'])
        write(out/file.name,rec)
        r=summarize(rec)
        if 'extra_moments' in rec:r['next_gauss']=max(abs(x) for x in rec['extra_moments'][2])
        results[file.stem]=r
        print(file.stem,'%.7f %.7f %.7f g %.2g Q %.2g test %.2g'%
             (r['value'],r['primitive'],r['multiplicative'],r['gauss_and_gap'],r['charge'],r.get('next_gauss',0.)))
    assert len(results)==dict(A=15,B=11,C=5)[stage]
    write(data/(stage+'_fits.json'),results)
    verify=checks(out)
    write(data/(stage+'_checks.json'),verify)
    if stage=='A':
        print('integrals',verify['integrated'])
        print('max G errors',np.max(abs(np.array(verify['G_sphere'])-np.array(verify['G_hyperbolic'])[:,None]),axis=0))
    print('lattice discrepancy',max(row[-1] for rows in verify['lattice'].values() for row in rows))

if __name__=='__main__':
    extract(sys.argv[1],Path(sys.argv[2]))

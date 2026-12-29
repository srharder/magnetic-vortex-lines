"""Check returned sector files and package per-sector contributions and totals.
No limits or model fitting are performed here. Stored 11 contributions vanish
because the two log prescriptions use the analytic 11 as the common reference.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np

# Checksum of a packed table, which limits.py verifies before it uses the table.
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# Check tag coverage and reconstruct matched tables at every common cutoff.
def collect(folder,dest,label):
    path=folder/'metadata.json'
    meta=json.loads(path.read_text())
    assert 'seconds' in meta and meta['M'][0]==0
    geos=[k for k in meta['counts'] if k!='11']
    with np.load(folder/'sector_00.npz') as z:
        tags=z['tags']
    sec=np.zeros((len(geos),len(meta['M']),len(tags),2,4,49))
    diag=np.full(sec.shape[:3]+(5,),np.nan)
    inc=np.zeros((len(meta['M']),len(tags)),bool)
    for j,m in enumerate(meta['M']):
        p=folder/f'sector_{m:02d}.npz'
        with np.load(p) as z:
            assert bool(z['complete']) and int(z['M'])==m
            ix=np.where(tags[:,0]>=m)[0]
            assert np.array_equal(z['tags'],tags[ix])
            inc[j,ix]=True
            for h,geo in enumerate(geos):
                sec[h,j,ix]=z[geo]
                diag[h,j,ix]=z[geo+'_diag']
    for i,(g,v,r) in enumerate(tags):
        support=min(16,g)
        if meta['mode']!='smoke':
            assert set(np.arange(support)).issubset(np.asarray(meta['M'])[inc[:,i]])
        assert np.isfinite(sec[:,:,i,:,:,:1+4*(support-4)]).all()
    summ=sec.sum(axis=1)
    diff=np.stack([summ[geos.index('D1_'+str(a))]-.5*summ[geos.index('DD_'+str(a))]
                   for a in meta['angle']])
    target=dest/(label+'.npz')
    np.savez_compressed(target,sector=sec,totals=summ,matched=diff,diagnostics=diag,
                        geos=geos,M=meta['M'],tags=tags,angles=meta['angle'],
                        L=np.arange(4.,16.01,.25),shoulders=[0.,.15,.30,.50],
                        vacuum=np.zeros_like(summ[0]),counterterm=np.zeros_like(summ[0]))
    meta.update(package_sha256=sha(target),
                diag_max=np.nanmax(diag,axis=(0,1,2)).tolist(),
                diag_min=np.nanmin(diag,axis=(0,1,2)).tolist())
    (dest/(label+'.json')).write_text(json.dumps(meta,indent=1)+'\n')
    print(label,meta['seconds'],sec.shape,meta['diag_min'][2:4],meta['diag_max'][4],sha(target))

# Regenerate one package from the output directory of produce.py.
def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('label')
    p.add_argument('--dest',type=Path,default=Path(__file__).resolve().parents[1]/'data')
    a=p.parse_args()
    collect(a.folder.resolve(),a.dest,a.label)

if __name__=='__main__':
    main()

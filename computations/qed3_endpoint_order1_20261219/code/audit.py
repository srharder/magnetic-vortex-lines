"""Reconstruct the stored tables from sector contributions and audit all Gaussian contours."""
from pathlib import Path
import hashlib
import json
import numpy as np
from spectra import DATA

# Validate the metadata and recover the exact nonzero sectors in each requested cutoff.
def check(label):
    fn=DATA/(label+'.npz')
    meta=json.loads((DATA/(label+'.json')).read_text())
    assert hashlib.sha256(fn.read_bytes()).hexdigest()==meta['package_sha256']
    with np.load(fn) as z:
        src=z['sector']
        assert np.array_equal(np.arange(16),z['M'])
        assert not z['counterterm'].any() and not z['vacuum'].any()
        y=z['matched']
        observed=[]
        for a in z['angles']:
            j,k=(list(z['geos']).index(f'{g}_{a}') for g in ('D1','DD'))
            observed.append((src[j]-.5*src[k]).sum(axis=0))
        err=float(np.nanmax(abs(np.array(observed)-y)))
        d=z['diagnostics']
        lo,hi=np.nanmin(d,axis=(0,1,2)),np.nanmax(d,axis=(0,1,2))
        q=np.asarray(meta['lam'])
        for i,(g,last,is_R) in enumerate(z['tags']):
            if is_R:
                assert last in q[4:]
            else:
                assert last in q
            assert np.isfinite(y[:,i,:,:,z['L']<=min(g,16)]).all()
        return dict(error=err,angle_max=hi[0],log_abs_error=hi[1],density_min=lo[2],
                    schur_min=lo[3],imag_max=hi[4],tags=len(z['tags']),checksum=meta['package_sha256'],
                    passed=bool(err<1.e-9 and hi[0]<np.pi and hi[1]<1.e-7
                                and min(lo[2:4])>0 and hi[4]<1.e-8))

# Record a diagnostic for every available run. Missing required runs remain visible.
def main():
    labels='pri ang e252 e320 gl6 gl8 res p10 c252 c280 u360 u400'.split()
    checks={}
    for label in labels:
        if (DATA/(label+'.npz')).exists():
            row=check(label)
            checks[label]=row
            print(label,row['passed'],row['error'],row['schur_min'],row['angle_max'])
    (DATA/'audit.json').write_text(json.dumps(checks,indent=1)+'\n')

if __name__=='__main__':
    main()

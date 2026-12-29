"""Audit eq:app-sphere-P, the paired-line cutoff shift and eq:hyqed-endpoints."""
import json
import numpy as np
from pathlib import Path
BASE = Path(__file__).resolve().parents[1]
COMP = BASE.parent
HY = COMP/'hyqed_mirror_endpoint_20261009/data'
JA = COMP/'hyqed_jacobi_endpoint_20260918/data/hyqed_endpoint_20260909'

# Fit both regulator prescriptions using the derivative relation between them.
def intercept(r,order):
    x = 1/np.array(r['L'])
    mat = np.column_stack([np.r_[x**k,(1+k)*x**k] for k in range(order+1)])
    return np.linalg.lstsq(mat,np.ravel(r['E']),rcond=None)[0][0]

# Reconstruct all 32 entries, in the order of eq:app-sphere-P.
def families():
    paper = [[1345,1158,981,877,850,842,831,796],[1345,1158,981,875,849,840,829,792],
             [1345,1158,981,875,848,839,828,790],[1345,1158,981,875,848,839,827,788]]
    out = []
    for P,printed in zip([4,7,10,14],paper):
        for name,val in zip(['C90','C70','C45','C20','C0','T10','T15','T25'],printed):
            path = COMP/'qed3_endpoint_families_20261216/data'/f'{name}_P{P}.json'
            r = json.loads(path.read_text())
            quad,cubic = [intercept(r,k) for k in (2,3)]
            assert abs(cubic-r['joint'])<1e-10
            out.append(dict(case=path.stem,printed=val/1e4,quad=quad,cubic=cubic,
                            primitive=r['primitive'],shift=cubic-quad))
    return out

# For the paired profile cancel 1/L and log(L)/L in the Jacobi sequence.
def jacobi():
    raw = json.loads((JA/'final_fixed_profile.json').read_text())
    energies = {r['cutoff']:r['energy'] for r in raw}
    out = []
    for r in json.loads((JA/'final_fixed_profile_fits.json').read_text()):
        L = np.array(r['cutoffs'])
        fit = np.linalg.lstsq(np.column_stack([np.ones_like(L),np.log(L)/L,1/L]),
                              [energies[l] for l in L],rcond=None)[0][0]
        assert abs(fit-r['energy'])<1e-9
        out.append(dict(cuts=L.tolist(),per_N=fit))
    return out

# The mirror inputs are per N_f. Convert to per N only for the printed coefficient.
def paired():
    r = json.loads((HY/'hyqed_final_profile.json').read_text())
    scan = r['energy_raw_per_Lambda(scan settings 32,192)']
    fs = {}
    for L in [16,24,32]:
        fs[L] = np.dot(r['improvement_weights'],[scan[str(float(L*i))] for i in [.25,.5,1]])
    assert abs(fs[32]-r['energy_improved']['Lambda=32,nb_max=192'])<1e-9
    p6 = r['P6_Lambda16']['energy_improved_16']
    # Enlarged-profile energies of side A (copied from the stored check of hyqed_mirror_endpoint_20261009).
    lo = json.loads((BASE/'data/enlarged_profile.json').read_text())
    # Compare the same expanded profile at two cutoffs to detect short-distance instability.
    ext = lo['newton_ext']['A']
    check = lo['L32_check']['A']
    variants = dict(optimized24=2*ext['F_new'],expanded32=2*check['F32_new'],
                    expanded16=2*check['F16_new'])
    expanded = {}
    for q in [1.,1.5,2.]:
        variants[f'power_{q}'] = 2*(fs[32]+(fs[32]-fs[24])/((32/24)**q-1))
        expanded[q] = variants['expanded32']+(variants['expanded32']-variants['optimized24'])/((32/24)**q-1)
    return dict(P6_L16=p6,P8=fs,shift=fs[32]-p6,per_N=2*fs[32],variants=variants,
                expanded_power_limits=expanded,
                jacobi=jacobi())

if __name__=='__main__':
    rows = families()
    for name in ['quad','cubic','primitive']:
        print(name,[r['case'] for r in rows if round(r[name],4)!=r['printed']])
    print('max change',max(abs(r['shift']) for r in rows))
    result = paired()
    print(result)
    (BASE/'data/cutoffs.json').write_text(json.dumps(dict(qed=rows,paired=result),indent=2)+'\n')

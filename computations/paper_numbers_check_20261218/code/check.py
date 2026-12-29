"""Check rounded paper claims and expose numerical sensitivities from the saved runs."""
import json
from pathlib import Path
import numpy as np
BASE = Path(__file__).resolve().parents[1]

# Load only the curated outputs made by the companion scripts.
def read(key):
    return json.loads((BASE/'data'/f'{key}.json').read_text())

# Compare the same three fits after dropping the least resolved cutoff.
def lattice_test(r):
    L = np.array(r['cutoffs'])
    E = np.array(r['energy'])
    fits = [np.polynomial.polynomial.polyfit(1/L[i:-1],E[i:-1],order)[0]
            for i,order in [(1,2),(0,3),(2,2)]]
    return dict(L=r['L'],h=r['h'],full=r['fits'],omit48=fits)

# Regression checks of the printed values against the stored outputs.
def check():
    roots = read('holonomy')
    assert round(roots[2]['delta'],3)==1.307 and round(roots[-1]['delta'],3)==1.205
    assert abs(roots[2]['K0']-.235960072741)<2e-9
    paired = read('paired')
    assert round(paired[-1]['photon'],4)==.1558
    assert round(paired[-1]['amplitude'],4)==.1278
    endpoint = [r for r in read('endpoint') if r['alpha']==.3]
    assert round(next(r for r in endpoint if r['P']==6)['cubic'],4)==.0451
    assert round(next(r for r in endpoint if r['P']==18)['cubic'],4)==.0449
    assert all(np.diff([r['cubic'] for r in endpoint])<0)
    lattice = [lattice_test(r) for r in read('lattice')['rows']]
    assert len(lattice)==3 and round(lattice[1]['full'][0],4)==.0451
    c = read('cutoffs')
    assert len(c['qed'])==32
    for key in ['quad','cubic','primitive']:
        assert all(round(r[key],4)==r['printed'] for r in c['qed'])
    hy = c['paired']
    assert round(hy['shift'],6)==.000014 and round(hy['per_N'],5)==.24376
    variants = hy['variants']
    high = [variants[k] for k in ['optimized24','expanded32']]
    deviations = [abs(v-hy['per_N']) for v in hy['expanded_power_limits'].values()]
    assert min(deviations) > .00020
    radius = read('radius')
    assert round(radius['fits'][0]['limit'])==109 and round(radius['joint']['limit'])==115
    data = read('halon')
    gs = [r['g'] for r in data['raw'] if r['n']==13 and r['h']==1 and 'g' in r]
    assert [round(x,3) for x in gs[-2:]]==[1.325,1.324]
    fits = [r for r in data['fits'] if r['key']=='g' and r['subleading']]
    main = next(r for r in fits if r['lo']==4 and r['hi']==13 and 'cap' not in r
                and r['power'] not in (.3,.375))
    assert round(main['limit'],2)==1.46
    return dict(root_spread=np.ptp([r['delta'] for r in roots[3:]]),
                photon_change=abs(paired[-1]['photon']-paired[-2]['photon']),
                lattice=lattice,hy_high_span=np.ptp(high),
                hy_expanded_min_shift=min(deviations),hy_expanded_max_shift=max(deviations),
                hy_twice_distance=2*max(abs(v-hy['per_N']) for v in high),
                hy_low_distance=abs(variants['expanded16']-hy['per_N']),
                g_fit_shift=max(abs(r['limit']-main['limit']) for r in fits),
                g_bond_change=gs[-2]-gs[-1])

if __name__=='__main__':
    results = check()
    print(results)
    (BASE/'data/check.json').write_text(json.dumps(results,indent=2)+'\n')

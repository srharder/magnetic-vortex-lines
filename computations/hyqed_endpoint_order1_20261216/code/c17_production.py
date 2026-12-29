"""Generate complete G0 tables from r4 or r3 (D1B from r3q only).

Usage: python code/c17_production.py RAW r3q 20
       python code/c17_production.py RAW r4 20 [24 28] [--singles]
       python code/c17_production.py RAW r4s 20 [--singles]
Use --singles first for the held-out predictions. It omits every Richardson fit.
RAW contains the linked run folders r2, r3, r3q, r4. Each angular cutoff
has a separate cache under RAW/../checks/sectors, or use EP_CACHE.
Output in data/ contains one record per geometry, taper, set and L, with
an explicit reference, counterterm, and summed endpoints for independent fits.
"""
from pathlib import Path
import csv
import json
import os
import pickle
import sys
import time
import numpy as np
import c02_stageB_tables as c2
import c03_stageB_fits as c3

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data'
LS = np.arange(4, 16.01, .25)
MS = tuple(range(17))
GEOM = ('DD', 'D1A', 'D1B')


# Each raw sector has a unique permitted run, including the vacuum.
def source(raw, run, conf, m):
    if run in ('r5','r6','r7'):
        return raw / run / f'k_{run}_{conf}_M{m}.pkl'
    if run=='r4s':
        # Retain the tiny M=13 side B contribution at L=12. DD M=13 was
        # already in the original r4 DDf file and has zero taper weight.
        src='r4' if conf in ('D1A','D1B') or (conf=='DD' and m==13) else 'r4s'
        return raw / src / f'k_{src}_{conf}_M{m}.pkl'
    if run not in ('r3q','r4'):
        raise ValueError(run)
    src = 'r3' if run == 'r3q' and conf != 'D1B' else run
    return raw / src / f'k_{src}_{conf}_M{m}.pkl'


# Read an original local kernel and check its metadata before assembly.
def load(path, conf, m, grid=None):
    with path.open('rb') as stream:
        r = pickle.load(stream)[0]
    if 'upper' in r:
        from runs.packed import unpack
        r=unpack(r)
    if path.name.startswith('k_r6_'):
        from runs.project import SETS
        assert tuple(r['projected_sets'])==SETS
        assert list(r['input_cutoffs'])==[24,30,36,42,48,56]
        assert list(r['Lams'])==[48,56] and r['emax']==320 and r['nth']==1600
    if path.name.startswith('k_r7_'):
        assert list(r['Lams'])==[30,36,42,48,56,64,72,80,88]
        assert r['emax']==320 and r['nth']==1600 and len(r['omegas'])==95
        assert r['lmax']==(32 if conf=='vac' else 28)
        assert 'projected_sets' not in r
    assert (r['conf'], r['M']) == (conf, m), path
    if grid is not None:
        for key in ('Lams', 'omegas', 'weights', 'emax', 'nth'):
            np.testing.assert_array_equal(r[key], grid[key], err_msg=str(path))
    return r


# Store partial results with an atomic rename so that large grids can resume.
def save(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


# Compute one sector at a time. The r3 A and DD tables predate the B repair.
def compute(raw, run, lg, cache, singles=False):
    if run in ('r4','r4s'):
        sets = {**c2.RICH_SETS['r4'], **c2.RICH_SETS['r4all']}
    else:
        assert lg == 20
        sets = {**c2.RICH_SETS['r3all'], 'R36': c2.RICH_SETS['r3']['R36']}
    if singles:
        sets={k:v for k,v in sets.items() if k.startswith('S')}
        assert all(len(v[0])==1 and v[1]==0 for v in sets.values())
    c2.RICH.clear()
    c2.RICH.update(sets)
    c2.wa.RICH.update(sets)
    cache.mkdir(exist_ok=True, parents=True)
    v = load(source(raw,run,'vac',0),'vac',0)
    grid = {k:v[k] for k in ('Lams','omegas','weights','emax','nth')}
    vr = c2.wa.VacRef([v,load(source(raw,run,'vac',1),'vac',1,grid)])
    del v
    om,ow = (np.asarray(grid[k]) for k in ('omegas','weights'))
    assert len(om)==len(ow)==95
    table = dict(prefix=run, lg=lg, L=LS.tolist(), x0=list(c2.X0S), keys=list(sets),
                 omega=om.tolist(), weights=ow.tolist())
    start = time.monotonic()
    for conf in GEOM:
        table[conf]={}
        for m in MS:
            path = source(raw,run,conf,m)
            key = f'{run}_{lg}_{conf}_{m}'
            target = cache / (key+'.json')
            st=path.stat()
            ident = [st.st_size,st.st_mtime_ns,list(sets),len(LS)]
            if target.exists():
                saved=json.loads(target.read_text())
                assert saved['id']==ident, target
                result=saved['sector']
            else:
                r = load(path,conf,m,grid)
                result = c2.sector(r,vr,conf,lg,LS,om,ow)
                del r
                save(target,dict(id=ident,sector=result))
                print(key,round(time.monotonic()-start,1),'s',flush=True)
            table[conf][str(m)]=result
    return table


# Include the M=0 gauge rows in the same logarithm as the Coulomb block.
def geometry(table,conf,key,taper):
    parts=table[conf]
    assert set(parts) >= {str(m) for m in MS}
    result=np.zeros(len(LS))
    for m in MS:
        p='fullb' if m==0 else 'b'
        result+=(1 if m==0 else 2)*np.array(parts[str(m)][p][key][str(taper)][:len(LS)])
    return result


# Check the summation by grouping the geometries separately, then retain both tapers.
def rows(t):
    assert np.array_equal(LS,t['L'])
    pairs={x:c3.side_tables(t,x) for x in 'AB'}
    for key in t['keys']:
        for taper in t['x0']:
            sums={c:geometry(t,c,key,taper) for c in GEOM}
            for side,(L,ms,tab) in pairs.items():
                assert tuple(ms)==MS
                q=tab[key,taper]
                ct=c3.C1[taper]*c3.DI[side]*L
                v=sums['D1'+side]-.5*sums['DD']-ct
                np.testing.assert_allclose(v,q['C_fb'],rtol=0,atol=5e-12)
                for i,l in enumerate(L):
                    yield [t['prefix'],t['lg'],side,key,taper,l,sums['D1'+side][i],
                           sums['DD'][i],ct[i],v[i],c3.REF_INF[side],v[i]+c3.REF_INF[side],
                           q['C_b'][i],q['C_a'][i],q['shift'][i]]


# Fail on non-finite values before replacing a table.
def write_csv(path,header,records):
    tmp=path.with_suffix('.partial')
    with tmp.open('w',newline='') as file:
        out=csv.writer(file,lineterminator='\n')
        out.writerow(header.split())
        for row in records:
            assert len(row)==len(header.split())
            assert all(isinstance(x,str) or np.isfinite(x) for x in row)
            out.writerow(row)
    tmp.replace(path)


# Reuse only the A and DD portions of the historical r2 table.
def r2_differences(t):
    old=json.loads((DATA/'c02_tables_r2_lg20_r2all.json').read_text())
    assert np.array_equal(old['L'][:len(LS)],LS)
    for key in sorted(set(old['keys']) & set(t['keys'])):
        for taper in t['x0']:
            for conf in ('D1A','DD'):
                x=geometry(old,conf,key,taper)
                y=geometry(t,conf,key,taper)
                for l,a,b in zip(LS,x,y):
                    yield [conf,key,taper,l,a,b,b-a]


# Save the most adverse stability diagnostics for each group.
def diagnostics(t):
    for conf in GEOM:
        for key in t['keys']:
            vals=[t[conf][str(m)]['diag'][key] for m in MS]
            yield [conf,key,min(x['mineig'] for x in vals),
                   max(x['offdiagP'] for x in vals),max(x['herm'] for x in vals)]


# The absence of any sector or a non-finite entry is a hard error.
def main():
    global LS,MS
    raw=Path(sys.argv[1]).resolve()
    cache=Path(os.environ.get('EP_CACHE',str(raw.parents[1]/'checks'/'sectors')))
    run=sys.argv[2]
    singles=sys.argv[-1]=='--singles'
    angular=sys.argv[3:-1] if singles else sys.argv[3:]
    if singles:
        cache=cache/'singles'
    if run=='r4s':
        assert angular==['20']
        LS=np.arange(4,12.01,.25)
        MS=tuple(range(14))
    for lg in map(int,angular):
        table=compute(raw,run,lg,cache,singles)
        save(cache/f'{run}_lg{lg}.json',table)
        suffix=('singles_' if singles else '')+f'{run}_lg{lg}.csv'
        write_csv(DATA/('c17_totals_'+suffix),
                  'run lg side key x0 L D1 DD ct full_b ref full_b_ref split_b split_a shift',rows(table))
        write_csv(DATA/('c17_check_'+suffix),
                  'conf key min_real_eigenvalue max_reference_offdiag max_hermiticity_defect',diagnostics(table))
        if run=='r3q' and not singles:
            write_csv(DATA/'c17_r2_overlap.csv','conf key x0 L r2 r3 r3_minus_r2',r2_differences(table))


if __name__=='__main__':
    main()

"""Produce full (b) tables on four tapers from r3q, or D1-only B-A from r4.

Use python code/c26_four_tapers.py RAW r3q for R36 at l_g=12,16,20.
Use r4single with both r4 vacuum outputs and all r4 D1 kernels available.
Score the D1-only differences before running r4rich. Neither requires DD.
Use r4fullsingle for all eight single-cutoff totals once DD is ready.
For r7single and r7, wait for the forecast lock. The former emits
the raw cutoff totals, the latter rolling cubic kernel sets. R56 is
regenerated at the same numerical grid as the projected r6 R56.
Use r4all with DD for all pieces at five angular cutoffs. Use r5 for R36
through angular cutoff 40 and outer cutoff 14. The field cutoff applies to each kernel before any matrix logarithm. Retain
Higgs-only sectors just above l_g when they exist. An angularly truncated
trace is included for diagnostics even where L exceeds the retained basis.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import c17_production as prod
from c17_production import c2, c3, DATA, LS, MS
from c25_moments import constants, TAPERS

KEYS={'r3q':['R36'],'r4single':['S16','S20','S24','S30','S36','S42','S48','S56'],
      'r4rich':['R36','R48','R56'],'r4all':['R36','R48','R56'],'r5':['R36']}
KEYS['r4fullsingle']=KEYS['r4single']
KEYS['r6']=['R48','R56']
GRIDS={'r6':[24,28],'r3q':[12,16,20],'r4single':[20,24,28],'r4fullsingle':[20,24,28],'r4rich':[12,16,20,24,28],
       'r4all':[12,16,20,24,28],'r5':[12,16,20,24,28,32,36,40]}


# Each successive cubic replaces the lowest cutoff with the next one.
R7_GRID=(30,36,42,48,56,64,72,80,88)
R7_SETS={'r7':{f'R{v}':(list(R7_GRID[i:i+5]),3) for i,v in enumerate(R7_GRID[4:])},
         'r7single':{f'S{v}':([v],0) for v in R7_GRID}}
for label,settings in R7_SETS.items():
    GRIDS[label]=[24,28]
    KEYS[label]=list(settings)


# Apply one common vacuum and frequency grid to every angular cutoff in the run.
def vacuum(raw,run):
    v=prod.load(prod.source(raw,run,'vac',0),'vac',0)
    grid={k:v[k] for k in ('Lams','omegas','weights','emax','nth')}
    w=prod.load(prod.source(raw,run,'vac',1),'vac',1,grid)
    return c2.wa.VacRef([v,w]),grid


# Include a sector if any retained row remains after the field cutoff.
def active(r,lg):
    return any(l<=lg+(.5 if f in ('s','t') else 0.)+1e-9 and f!='E'
               for f,l in r['labels'])


# Add all azimuthal contributions using the same gauge and Coulomb trace as c17.
def geometry(raw,run,conf,lg,vr,grid,keys,pieces):
    om,ow=(np.asarray(grid[k]) for k in ('omegas','weights'))
    values={(k,x):np.zeros(len(LS)) for k in keys for x in TAPERS}
    detail={(k,x):np.zeros((len(LS),len(MS)+1)) for k in keys for x in TAPERS}
    for m in MS:
        r=prod.load(prod.source(raw,run,conf,m),conf,m,grid)
        if not active(r,lg):
            continue
        part=c2.sector(r,vr,conf,lg,LS,om,ow)
        del r
        field='fullb' if m==0 else 'b'
        for (k,x),v in values.items():
            assert part['diag'][k]['mineig']>0
            add=(1 if m==0 else 2)*np.array(part[field][k][str(x)])
            v+=add
            detail[k,x][:,m]=add
            if m==0:
                # Split (b) replaces the gauge rows by the Schur term.
                # The DD constant -log 6 appears with weight -1/2 in the total.
                f=np.log(om**2*np.array(part['keff'][k]))
                if conf=='DD':
                    f-=np.log(6.)
                wt=c2.hd.taper(om[None,:]**2/LS[:,None]**2,x)
                detail[k,x][:,-1]=np.array(part['b'][k][str(x)])+wt@(f*ow)/(2*np.pi)
    for (k,x),a in detail.items():
        np.testing.assert_allclose(a[:,:-1].sum(axis=1),values[k,x],atol=1.e-13,rtol=0)
        piece=pd.DataFrame(a,columns=[f'M{m}' for m in MS]+['split0'])
        pieces.append(piece.assign(conf=conf,lg=lg,key=k,x0=x,L=LS))
    print(run,lg,conf,'done',flush=True)
    return values


# No DD or empty-sphere term enters B minus A. Keep the regulated vacuum
# in both assembled D1 kernels and add the reference difference only once.
def totals(geom,lg,keys,c1):
    out=[]
    for key in keys:
        for x in TAPERS:
            a,b=(geom['D1'+s][key,x] for s in 'AB')
            dd=geom['DD'][key,x] if 'DD' in geom else None
            sides=['A','B','B-A'] if dd is not None else ['B-A']
            for side in sides:
                if side=='B-A':
                    term=b-a
                    norm=c3.DI['B']-c3.DI['A']
                    ref=c3.REF_INF['B']-c3.REF_INF['A']
                else:
                    term=geom['D1'+side][key,x]-.5*dd
                    norm=c3.DI[side]
                    ref=c3.REF_INF[side]
                ct=c1[x]*norm*LS
                rel=term-ct
                for i,l in enumerate(LS):
                    out.append([lg,key,x,l,side,a[i],b[i],dd[i] if dd is not None else np.nan,
                                ct[i],rel[i],ref,rel[i]+ref])
    cols='lg key x0 L side D1A D1B DD ct full_b ref full_b_ref'.split()
    t=pd.DataFrame(out,columns=cols)
    if 'DD' not in geom:
        return t.drop(columns='DD')
    pv=t.pivot(index=['lg','key','x0','L'],columns='side',values='full_b_ref')
    np.testing.assert_allclose(pv.B-pv.A,pv['B-A'],atol=3e-14,rtol=0)
    return t


# Reproduce the previously published R36 columns before exporting the new tapers.
def verify_r3q(t):
    cols=['side','x0','L']
    old=pd.read_csv(DATA/'c17_totals_r3q_lg20.csv')
    old=old[old.key=='R36'].set_index(cols).sort_index()
    new=t[(t.lg==20)&(t.side!='B-A')&t.x0.isin([.3,.5])].set_index(cols).sort_index()
    assert new.index.equals(old.index)
    error=abs(old.full_b_ref-new.full_b_ref).max()
    print('worst c17 discrepancy',error)
    assert error<1e-10


# Isolate the single-cutoff predictions from the subsequent Richardson fits.
def main():
    global LS,MS
    raw=Path(sys.argv[1]).resolve()
    stage=sys.argv[2]
    run=stage if stage in ('r3q','r5','r6') else 'r4'
    if stage in R7_SETS:
        run='r7'
    if stage=='r5':
        LS=np.arange(4.,14.01,.25)
        MS=tuple(range(16))
    c1=constants()
    keys=KEYS[stage]
    sets={k:v for group in ('r4','r4all') for k,v in c2.RICH_SETS[group].items() if k in keys}
    if stage in R7_SETS:
        sets=R7_SETS[stage]
    if stage=='r6':
        # The r6 job saved the cubic intercepts before vacuum subtraction.
        sets={k:([int(k[1:])],0) for k in keys}
    if stage in ('r4single','r4fullsingle','r7single'):
        assert all(len(v[0])==1 for v in sets.values())
    c2.X0S=TAPERS
    c2.RICH.clear()
    c2.RICH.update(sets)
    c2.wa.RICH.update(sets)
    vr,grid=vacuum(raw,run)
    frames=[]
    # When the DD data arrive, reuse the exact D1 traces already released
    # for the blind difference comparison. Verify B-A again after merging.
    paired='r4single' if stage=='r4fullsingle' else 'r4rich'
    early=DATA/f'c26_{paired}.csv'
    sectors=DATA/f'c26_parts_{paired}.csv.gz'
    reuse=stage in ('r4all','r4fullsingle') and early.is_file() and sectors.is_file()
    prior=pd.read_csv(early) if reuse else None
    pieces=[] if prior is None else [pd.read_csv(sectors)]
    for lg in GRIDS[stage]:
        geoms={}
        confs=['D1A','DD','D1B'] if stage in ('r3q','r4all','r4fullsingle','r5','r6','r7','r7single') else ['D1A','D1B']
        for conf in confs:
            if prior is not None and conf!='DD':
                geoms[conf]={}
                for k in keys:
                    for x in TAPERS:
                        rows=prior[(prior.lg==lg)&(prior.key==k)&(prior.x0==x)].sort_values('L')
                        np.testing.assert_array_equal(rows.L,LS)
                        geoms[conf][k,x]=rows[conf].to_numpy()
            else:
                geoms[conf]=geometry(raw,run,conf,lg,vr,grid,keys,pieces)
        frames.append(totals(geoms,lg,keys,c1))
    t=pd.concat(frames,ignore_index=True)
    if run=='r3q':
        verify_r3q(t)
    if prior is not None:
        idx=['lg','key','x0','L']
        d=t[t.side=='B-A'].set_index(idx).sort_index()
        old=prior.set_index(idx).sort_index()
        assert d.index.equals(old.index)
        np.testing.assert_allclose(d.full_b_ref,old.full_b_ref,rtol=0,atol=1e-13)
    assert np.isfinite(t.select_dtypes('number')).all().all()
    parts=pd.concat(pieces,ignore_index=True)
    idx=['lg','key','x0','L']
    assert not parts.duplicated(idx+['conf']).any()
    np.testing.assert_equal(np.isfinite(parts.select_dtypes('number')).all().all(),True)
    for conf,g in parts.groupby('conf'):
        total=g.set_index(idx).sort_index()[[f'M{m}' for m in MS]].sum(axis=1)
        whole=t[t.side=='B-A'].set_index(idx).sort_index()[conf]
        assert total.index.equals(whole.index)
        np.testing.assert_allclose(total,whole,atol=2.e-12,rtol=0)
    parts.to_csv(DATA/f'c26_parts_{stage}.csv.gz',index=False,float_format='%.16g',
                 compression={'method':'gzip','mtime':0})
    t.to_csv(DATA/f'c26_{stage}.csv',index=False,float_format='%.16g')


if __name__=='__main__':
    main()

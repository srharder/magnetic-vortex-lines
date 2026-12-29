"""Join the sector files of run.py into data/primary/tables.npz and tables.json. No fit is made here."""
import json,sys
from pathlib import Path
import numpy as np
from gn import S
from traces import LS,SHOULDERS
from uniform import moment

# Table keys are scheme, grid, quadrature order, tag, loop estimator and angular ceiling.
def assemble(folder,dest,primary='GN9',control='GN6'):
    tables,checks,meta,failures={},{},{},[]
    for file in sorted(folder.glob('curves_*.npz')):
        with np.load(file) as data:
            info=json.loads(str(data['meta']))
            token=':'.join(str(info[k]) for k in ('name','n','M','tag'))
            assert token not in meta,token
            meta[token]={k:info[k] for k in ('name','tag','M','n','pad','ng','lg','v','E')}
            size=14 if info['name']=='angular' else 16
            for k in data.files:
                if k=='meta' or k.endswith('_test'):
                    continue
                if k.endswith('_failure'):
                    failures.append([token,k,str(data[k])])
                    continue
                scheme,loop,g=k.split('_')
                key=':'.join([scheme,info['name'],str(info['n']),info['tag'],loop,g])
                table=tables.setdefault(key,np.full((size,2,4,49),np.nan))
                check=checks.setdefault(key,np.full((size,3),np.nan))
                table[info['M']]=data[k].real
                check[info['M']]=data[k+'_test']
                if not np.isfinite(data[k]).all() or min(data[k+'_test'][:2])<=0 or data[k+'_test'][2]>=1.e-8:
                    failures.append([token,k,data[k+'_test'].tolist()])
    # The core subtraction vanishes for M>=2, so those sectors are stored once, under 'both'.
    for k,table in tables.items():
        parts=k.split(':')
        az=np.arange(len(table))
        needed=(az<min(len(table),int(parts[-1][1:])+1))&((az>=2) if parts[0]=='both' else (az<2))
        if not np.isfinite(table[needed]).all():
            failures.append([k,'missing M',np.flatnonzero(needed&np.isnan(table[:,0,0,0])).tolist()])
    ct={tag:3/np.pi**2*S[tag]['I256']*np.array([moment(x) for x in SHOULDERS])[:,None]*LS for tag in (primary,control)}
    dest.mkdir(exist_ok=True,parents=True)
    manifest=dict(primary=primary,control=control,failures=failures,meta=meta)
    (dest/'tables.json').write_text(json.dumps(manifest,indent=1)+'\n')
    np.savez_compressed(dest/'tables.npz',LS=LS,shoulders=SHOULDERS,**tables,
                        **{'test:'+k:a for k,a in checks.items()},**{'CT:'+k:a for k,a in ct.items()})
    print(len(meta),'sector files,',len(failures),'flags')

if __name__=='__main__':
    assemble(Path(sys.argv[1]),Path(sys.argv[2]))

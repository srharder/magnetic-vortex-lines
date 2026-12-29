"""Prepare the two specified nested fractional profiles and their raw response rows."""
from gn import *
from pathlib import Path
import hashlib

# Do not use the cap-improved energies to substitute for the raw cloud response.
def convert(P,wide):
    name=f'w{wide}_cap2_trial{P}'
    paths=[ROOT/'data'/f'held_{name}_{step}.json' for step in (6,8)]
    rows=[json.loads(p.read_text()) for p in paths]
    z=rows[0]['saddle']
    assert z==rows[1]['saddle']
    assert z['dimensions']==[1.909,2.115] and z['c']==S['D1']['c'] and z['fill']==.25
    assert max(abs(z['I64']-z['I128']),abs(z['I128']-z['I256']))<1.e-10
    c=48/np.pi**2*3.4629371
    peaks=[]
    for rec in rows:
        raw=np.vstack([rec['0.001'],rec['0.002']])
        peaks.append(c*abs(raw).max(axis=0))
    tag='GN%d'%P
    z['source']=paths[0].name
    z['sha256']=hashlib.sha256(paths[0].read_bytes()).hexdigest()
    S[tag]=z
    e=diagonalize(z,.5,120)
    assert 0<e[0][120]<1 and e[1][120]==.25
    print(tag,z['I256'],e[0][120],peaks)
    return dict(tag=tag,source=z['source'],profile_hash=z['sha256'],F=rows[0]['F'],primary=peaks[0].tolist(),
                holdout=peaks[1].tolist(),epsilon=e[0][120])
if __name__=='__main__':
    pair=[convert(P,int(sys.argv[1])) for P in (6,9)]
    (ROOT/'data/selection.json').write_text(json.dumps(pair,indent=2)+'\n')
    (ROOT/'data/saddles.json').write_text(json.dumps(S,indent=2)+'\n')

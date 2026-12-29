"""Test the L<=96 extrapolation by predicting L=120, then refitting
the separately generated J=800 series with the longer range."""
from results import load,fit,folder
import json
import numpy as np

# Use the original two taper fits to predict one unseen point per taper.
def test(Q,k):
    low=load(f'direct_640_96_12_{Q}.json')
    high=load(f'direct_800_120_12_{Q}.json')
    form='13' if k=='pair' else '3'
    levels=np.array(low['L'])
    selected=levels>=32
    u=32/levels[selected]
    X=np.stack([u**int(p) for p in '0'+form],axis=1)
    out={}
    for x,v in low[k].items():
        c=np.linalg.lstsq(X,np.array(v)[selected],rcond=None)[0]
        predicted=sum(z*(32/120)**int(p) for z,p in zip(c,'0'+form))
        actual=high[k][x][-1]
        high_fit=fit(np.array(high['L']),high[k][x],form,48,120)
        out[x]=dict(predicted=predicted,actual=actual,miss=actual-predicted,
                    shift=high_fit['value']-c[0])
    return out

if __name__=='__main__':
    results={Q:{k:test(Q,k) for k in ('gauge','pair','gn')} for Q in range(1,5)}
    for k in results[1]:
        print(k,*[max(abs(d[k][x][tag]) for d in results.values() for x in d[k]) for tag in ('miss','shift')])
    (folder/'holdout.json').write_text(json.dumps(results,indent=1)+'\n')

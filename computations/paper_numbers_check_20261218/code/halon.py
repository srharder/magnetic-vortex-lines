"""Reconstruct Appendix E from stored ED and DMRG spectra and overlaps.
Adapted from ../halon_fuzzy_sphere_20260928/code/ed_table.py. The ED records and the DMRG
records at N_orb=12, 13 are read from ../halon_fuzzy_sphere_20260928/data; the DMRG records at
N_orb=10, 11 and 14-18 from data/dmrg of this folder.
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
BASE = Path(__file__).resolve().parents[1]
SRC = BASE.parent/'halon_fuzzy_sphere_20260928/data'
DMRG = [SRC/'dmrg',BASE/'data/dmrg']
OBS = ['g','end','pm','z']
COUPLINGS = [.07,.1,1.]

# At one size use only complete energy differences at the same bond dimension.
def values(e):
    out = {}
    if 'g' in e:
        out['g'] = e['g']
    if not {'b00','bT','pp0'}<=e.keys():
        return out
    v = (e['bT']-e['b00'])/3
    if 'bJ' in e:
        out['vT_over_vJ'] = 2*v/(e['bJ']-e['b00'])
    if 'p0m' in e:
        out['end'] = (e['p0m']-(e['b00']+e['pp0'])/2)/v
    if 'ppQ1' in e:
        out['pm'] = (e['ppQ1']-e['pp0'])/v
    if 'ex1' in e:
        out['z'] = (e['ex1']-e['pp0'])/v
    return out

# Read the stored overlaps and energies without using any reported extrapolation.
def load():
    data = {}
    for path in sorted((SRC/'ed').glob('*_h0_-0.084.json')):
        r = json.loads(path.read_text())
        n,h = r['N_orb'],r['h']
        if h not in COUPLINGS or n>11 or 'E_pp_Q0_M0' not in r:
            continue
        e = dict(b00=r['E00'],bT=r['E_bulk_Q0_M2'][0],bJ=r['E_bulk_Q0_M1'][0],
                 pp0=r['Epp'],ppQ1=r['E_pp_Q1_M0'][0],p0m=r['E_p0_Q_half'][0],
                 ex1=next(x['E'] for x in r['E_pp_Q0_M0'][1:] if x['C']<0),
                 g=(r['g']['ov_p000']/r['g']['ov_p0pp'])**2)
        data[n,h,0] = values(e)
    files = [p for d in DMRG for p in d.glob('nm*_h0-0.084*/post_h*.txt')]
    for path in sorted(files,key=lambda p:f'{p.parent.name}/{p.name}'):
        n = int(path.parent.name.split('_')[0][2:])
        h = float(path.stem.split('_h')[1].split('_')[0].replace('p','.'))
        if n<10 or h not in COUPLINGS:
            continue
        bybond = {}
        for line in path.read_text().splitlines():
            s = line.split()
            if len(s)<5 or s[0] not in ['G','E'] or s[1]!='D':
                continue
            e = bybond.setdefault(int(s[2]),{})
            if s[0]=='G':
                e['g'] = (float(s[4])/float(s[6]))**2
                assert abs(e['g']-float(s[8]))<1e-9
            else:
                e[s[3]] = float(s[4])
        for bond,e in bybond.items():
            data[n,h,bond] = values(e)
    return data

# Use ED where available. Otherwise choose the largest complete D for each observable.
def select(data,cap):
    best = {}
    for (n,h,b),row in sorted(data.items()):
        if b>cap:
            continue
        for key,value in row.items():
            label = (n,h,key)
            if label not in best or best[label][0]!=0:
                best[label] = (b,value)
    return best

# Fit a common intercept with separate amplitudes by unweighted least squares.
def fit(best,key,lo,hi,p=None,sub=False):
    points = sorted((n,h,v) for (n,h,k),(b,v) in best.items() if k==key and lo<=n<=hi)
    n,h,v = np.array(points).T
    groups = np.array([h==t for t in COUPLINGS]).T
    # Profile the amplitudes and limit at fixed exponent.
    def linear(power):
        X = np.column_stack([np.ones_like(n),groups*n[:,None]**(-power)])
        if sub:
            X = np.column_stack([X,groups/n[:,None]])
        coef = np.linalg.lstsq(X,v,rcond=None)[0]
        return coef[0],np.sqrt(np.mean((X@coef-v)**2))
    if p is None:
        p = minimize_scalar(lambda x:linear(x)[1],bounds=(.05,2.),method='bounded').x
    limit,rms = linear(p)
    return dict(key=key,lo=lo,hi=hi,count=len(n),power=p,subleading=sub,limit=limit,rms=rms)

if __name__=='__main__':
    data = load()
    best = select(data,4000)
    fits = []
    for key in OBS:
        for lo in (4,6,8,10):
            for p in (.30,.375,None,1.):
                fits.append(fit(best,key,lo,13,p))
            for p in (.30,.375,None):
                fits.append(fit(best,key,lo,13,p,True))
        for cap in (1500,2000,2500):
            fits.append(dict(fit(select(data,cap),key,4,13,None,True),cap=cap))
        fits.append(fit(best,key,4,18,None,True))
    # Compare finite-size plateaus and the independent bulk-current calibration.
    plateau = {}
    for key in OBS[1:]:
        vals = [best[n,h,key][1] for n in range(10,14) for h in COUPLINGS[:2]]
        current = [best[n,h,key][1]*best[n,h,'vT_over_vJ'][1]
                   for n in range(10,14) for h in COUPLINGS[:2]]
        plateau[key] = dict(stress=[min(vals),max(vals)],current=[min(current),max(current)])
    raw = [dict(n=n,h=h,D=b,**r) for (n,h,b),r in sorted(data.items()) if r]
    chosen = [dict(n=n,h=h,key=k,D=b,value=v) for (n,h,k),(b,v) in sorted(best.items())]
    (BASE/'data/halon.json').write_text(json.dumps(dict(raw=raw,chosen=chosen,fits=fits,plateau=plateau),indent=1)+'\n')
    for n in [10,11,12,13]:
        for h in COUPLINGS:
            print(n,h,' '.join('%s %.6f D%d'%(k,*best[n,h,k][::-1]) for k in OBS if (n,h,k) in best))
    for r in fits:
        if r['lo'] in [4,8] and 'cap' not in r:
            print(r['key'],r['lo'],r['hi'],round(r['power'],4),r['subleading'],round(r['limit'],6),round(r['rms'],6))

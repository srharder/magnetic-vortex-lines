"""Carry leading-order guard digits from Pufu (3.9) into the last column.
Round numerical sensitivities outward in steps of five units at 10^-5.
"""
from results import load,folder
import mpmath as mp
import json,math

# Sum the binomial expansion starting after the zero-energy shell.
def leading(Q,n):
    with mp.workdps(35):
        q=mp.mpf(Q)/2
        return float(-2*mp.fsum(mp.binomial(.5,k)*(-q*q)**k*mp.zeta(2*k-2,q+1) for k in range(n)))

# Print conservative errors with a common charge-dependent resolution for all channels.
def row(Q,v):
    f=leading(Q,120)
    assert abs(f-leading(Q,80))<1e-13
    H,G,P,D,Z=[v[k]['value'] for k in 'HGPDZ']
    unit=5.e-5
    e=unit*max(Q,math.ceil(max(v[k]['error'] for k in 'GPD')/unit))
    delta=2*f+H
    assert abs(H-G-P)<1.e-14 and abs(Z-G-2*D)<1.e-14
    assert abs(v['differences']['paper'])<2*e
    return dict(Q=Q,F=f,G=G,P=P,H=H,D=D,Z=Z,at_N1=delta,
                sensitivity=dict(G=e,P=e,D=e,H=2*e,Z=3*e,at_N1=2*e))

if __name__=='__main__':
    out=[row(int(q),v) for q,v in load('results.json').items()]
    for r in out:
        print(r['Q'],*['%.8f'%r[k] for k in ('F','G','P','H','at_N1','D','Z')],r['sensitivity']['G'])
    (folder/'table.json').write_text(json.dumps(out,indent=1)+'\n')

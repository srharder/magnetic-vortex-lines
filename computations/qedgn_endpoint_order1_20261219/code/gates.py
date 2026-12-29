"""Report all sensitivity tests. Never treat fit envelopes as certified bounds."""
import json,sys
from pathlib import Path
import numpy as np

# The angular forecast must hold for A and B at every test ceiling.
def passes(tests):
    return all(d['maximum']<=.002 and d['rms']<=.0005 for seq in tests.values() for d in seq)

# Absolute maximum of a collection of matched scalar responses.
def norm(*x):
    return float(np.max(np.abs(np.array(x))))

# Evaluate numerical checks directly from the independently estimated diagnostics.
def gates(record):
    X=record['changes']
    risks={}
    flags={}
    forecasts=record.get('upper',record['inner'])
    retain=[f['shifts'] for f in forecasts.values() if f['retained']]
    flags['inner_forecast']=bool(retain) if 'upper' in record else forecasts['4']['retained']
    risks['inner']=max([norm(X['raw']),norm(X['R56']),norm(X['X48'])]+[norm(x) for x in retain])
    if 'upper' in record:
        risks['inner']=max(risks['inner'],norm(X['upper72']),norm(X['upper_model']))
        flags['last_upper']=norm(X['last_upper'])<=.0015 and record['upper_rms']
    flags['inner']=risks['inner']<=.004
    p=str(record['angular_power'])
    tests=record['angular']
    flags['angular_forecast']=passes(tests[p])
    use=[u for u in tests if passes(tests[u]) or record['angular_all']]
    risks['angular']=max([norm(X['anchor24']),norm([d['project'] for d in tests[p]['hold']])]+
                         [norm(X['angular'+u]) for u in use])
    flags['angular']=risks['angular']<=.0035
    outer=record['outer']
    flags['outer_residual']=max(row['residual']['rms'] for row in outer)<=.001
    flags['outer_prediction']=max(row['prediction']['rms'] for row in outer)<=.002
    risks['outer']=max(.0005,norm([row['changes'] for row in outer]))
    alternatives=[v for trace in record['ope'] for k,v in trace.items() if k not in ('primary','joint')]
    flags['reduced_residual']=max(v['residual']['rms'] for v in alternatives)<=.001
    flags['reduced_prediction']=max(v['prediction']['rms'] for v in alternatives)<=.002
    risks['outer']=max(risks['outer'],norm([v['shift'] for v in alternatives]))
    flags['outer_sensitivity']=risks['outer']<=.0035
    flags['outer_plateau']=norm([row['bins'] for row in outer])<=.0035
    risks['trace']=abs(record['trace_shift'])
    flags['trace']=risks['trace']<=.0035
    risks['energy']=max(norm(X['E252'],X['E320']),norm(X.get('E400',[0.])))
    risks['frequency']=norm(X['GL6'],np.subtract(X['GL8'],X['GL6']))
    risks['spectrum']=norm(X['spectrum'])
    risks['saddle']=max(norm(X['saddle']),record['saddle'][0])
    for key in ('energy','frequency','spectrum','saddle'):
        flags[key]=risks[key]<=.002
    risks['cap']=record['cap']
    flags['cap']=risks['cap']<=.001
    return dict(flags=flags,sensitivities=risks,total=sum(risks.values()))
if __name__=='__main__':
    folder=Path(sys.argv[1])
    data=json.loads((folder/'limits.json').read_text())
    result=gates(data)
    print(result)
    (folder/'gates.json').write_text(json.dumps(result,indent=2)+'\n')

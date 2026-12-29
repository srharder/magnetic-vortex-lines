"""Window and response tests of the amended inner-cutoff rules.

Run c47_forecasts.py on the complete table first. Use r4 for the first
two increments, r7 for the last two, and r7 at 72 as the anchor. The
sets ending at 80 and 88 enter only the analytic tolerance ratio.
"""
import numpy as np
import pandas as pd
from c32_shapes import DATA, train
from c34_curves import matrix, extrapolate, corrected
from c35_budget import select, outer
from c47_forecasts import rms

GRID = [16,20,24,30,36,42,48,56,64,72,80,88]
ENDS = [36,48,56,64,72]
FAMILIES = {'fourth':['4'], 'mixlog':['log','4'], 'mixcore':['core','4'],
            'mix2818':['2.818','4'], 'mix5':['core','5']}
SIDES = ['A','B','gap']


# Use a scaled abscissa to avoid loss of precision in the cubic coefficients.
def responses():
    result = {}
    for end in ENDS+[80,88]:
        stop = GRID.index(end)+1
        v = np.array(GRID[stop-5:stop], dtype=float)
        z = (1/v - 1/v[-1])/(1/v[0]-1/v[-1])
        z0 = (-1/v[-1])/(1/v[0]-1/v[-1])
        w = z0**np.arange(4) @ np.linalg.pinv(np.vander(z, 4, increasing=True))
        np.testing.assert_allclose(w @ np.vander(1/v,4,increasing=True),
                                   [1,0,0,0],rtol=0,atol=1e-12)
        result[end] = {'log': w @ (np.log(v)/v), 'core': w @ v**(-.9090891),
                       **{p:w @ v**(-float(p)) for p in ['2.818','4','5']}}
    h = pd.DataFrame.from_dict(result,orient='index')
    return h / h.loc[56]


# Normalize the shorter final step to the slow logarithmic response.
def late_factor(h):
    ratios = [abs((h.loc[i,'log']-h.loc[i-8,'log'])/(1-h.loc[i,'log']))
              for i in (72,88)]
    return .20*ratios[0]/ratios[1]


# Use a fixed design and an independent right-hand side for each row.
def refit(h, increments, anchor, path, start):
    x = h.loc[ENDS,FAMILIES[path]].to_numpy()
    design = np.diff(x,axis=0)[start:]
    b = increments[start:].reshape(len(design),-1)
    coef, _, rank, _ = np.linalg.lstsq(design,b,rcond=None)
    assert rank == design.shape[1]
    np.testing.assert_allclose(np.linalg.pinv(design) @ design,
                               np.eye(rank),atol=2e-12,rtol=0)
    tail = (x[-1] @ coef).reshape(anchor.shape)
    return anchor-tail


# Apply the original angular and moment coefficients with the same masks.
def projection(y, fit):
    z = extrapolate(y, fit)
    p = pd.Series({s:outer(z[s])['intercept'] for s in SIDES})
    assert abs(p.B-p.A-p.gap) < 1.e-9
    return p


# All raw comparisons use the common 102-row production window at g=28.
def late_steps(h, changes, fit, decisions):
    first, last = (select(q.xs(28,level='lg')) for q in changes[-2:])
    assert len(first) == len(last) == 102
    out = pd.DataFrame(index=SIDES)
    out['rms_64_56'] = first.apply(rms)
    out['rms_72_64'] = last.apply(rms)
    out['P_72_64'] = projection(changes[-1],fit)
    out['tolerance'] = late_factor(h)*decisions.S
    out['pass_late'] = ((out.rms_72_64 <= 1.2*out.rms_64_56) &
                        (out.rms_72_64 <= out.tolerance) & (out.P_72_64.abs() <= .001))
    return out


# A failed discrimination keeps the previous extrapolation envelope.
def budget(est, late, scores, grid, old):
    center = old.central
    fits = est.drop(index='R72')
    span = fits.max()-fits.min()
    shift = (est-center).abs().max()
    b = pd.concat([span,shift],axis=1).max(axis=1)
    passed = (grid.pass_r6 & scores.pass_K & scores.reject_J &
              late.pass_late & (b <= .005))
    inner = b.where(passed, np.maximum(b,old.inner))
    pad = grid.grid_error + old.reference
    previous_pad = old.grid + old.reference
    lo = np.minimum(old.lower + previous_pad, est.min())-pad
    hi = np.maximum(old.upper - previous_pad, est.max())+pad
    other = old.failed.map(lambda names: ','.join(s for s in names.split(',') if s!='inner'))
    total = inner+old.angular+old['outer']+old.trace+pad
    complete = passed & (other == '')
    # Preserve the broad pre-amendment envelope for comparison on failed traces.
    # The total column is a sensitivity even when an acceptance test fails.
    return pd.DataFrame(dict(central=center,Y=fits.loc['all_mixlog'],shift=shift,
                             span=span,B=b,pass_inner=passed,inner=inner,
                             other_failures=other,pass_all=complete,
                             grid=grid.grid_error,total=total,
                             lower_if_failed=lo,upper_if_failed=hi))


# Exercise each response on known amplitudes at two ceilings and on both windows.
def self_check(h):
    np.testing.assert_allclose(late_factor(h),.4610104354,rtol=1.e-8)
    for path, names in FAMILIES.items():
        a = np.arange(1,1+len(names)*6).reshape(len(names),6)/100
        series = (h.loc[ENDS,names].to_numpy() @ a).reshape(5,2,3) + .2
        for start in (0,2):
            z = refit(h,np.diff(series,axis=0),series[-1],path,start)
            np.testing.assert_allclose(z,.2,atol=1e-13,rtol=0)


# Assemble the two differences on each numerical grid without a cross-grid step.
def run():
    decisions = pd.read_csv(DATA/'c47_decisions.csv').set_index('side').rename(index={'G':'gap'})
    overlap = pd.read_csv(DATA/'c47_overlap.csv')
    assert len(overlap)==6 and overlap.max_abs.max()<=1e-8
    grid = pd.read_csv(DATA/'c46_matched_grid.csv').set_index('side')
    old = pd.read_csv(DATA/'c35_r4all_budget.csv').set_index('side')
    assert set(old.missing) == {'refined'}
    h = responses()
    self_check(h)
    t4 = pd.read_csv(DATA/'c26_r4all.csv')
    t7 = pd.read_csv(DATA/'c26_r7.csv')
    fit = train(t4)
    x = corrected(t4)
    np.testing.assert_allclose(projection(x,fit),old.central.loc[SIDES],atol=2e-13,rtol=0)
    levels = {}
    changes = []
    for run, t, ends in [('r4',t4,[36,48,56]),('r7',t7,[56,64,72])]:
        last = None
        for end in ends:
            y = matrix(t[(t.key==f'R{end}') & t.lg.isin([24,28])])[SIDES]
            if last is not None:
                assert y.index.equals(last.index)
                changes.append(y-last)
            last = y
            levels[f'{run}_R{end}'] = projection(y,fit)
    anchor = last
    assert all(q.index.equals(anchor.index) for q in changes)
    late = late_steps(h,changes,fit,decisions)
    increments = np.stack([dy.to_numpy() for dy in changes])
    estimates = {}
    for label, start in [('all',0), ('late',2)]:
        for path in FAMILIES:
            z = refit(h,increments,anchor,path,start)
            estimates[label+'_'+path] = projection(z,fit)
    estimates['R72'] = levels['r7_R72']
    est = pd.DataFrame(estimates).T
    q = budget(est,late,decisions,grid,old)
    assert np.isfinite(q.select_dtypes('number')).all().all()
    for key, name, table in [('responses','end',h), ('levels','level',pd.DataFrame(levels).T),
                             ('late','side',late), ('estimates','fit',est), ('budget','side',q)]:
        table.rename_axis(name).to_csv(DATA/f'c48_{key}.csv',float_format='%.15g')
    print(late.to_string())
    print(q.to_string())


if __name__ == '__main__':
    run()

"""Score the locked absolute forecasts and within-grid increments before any refit.

data/c47_frozen.csv holds the inner-cutoff predictions fixed before the
r6 and r7 runs (its checksum is tested). Use the amended inner-cutoff rules. The --test option requires only the original r4 and matched r6.
All residuals below are observed minus predicted. G is the direct gap.
"""
import argparse
import hashlib
import numpy as np
import pandas as pd
from c32_shapes import DATA
from c34_curves import matrix
from c35_budget import select

SHA = '8c8b6f4707570e3905e9d00bbb0c6ed5644d033bfe49f59b3f77a591148c0df6'
K = ['fourth', 'mixlog', 'mixcore', 'mix2818', 'mix5']
J = ['joint', 'jointcore', 'joint4', 'joint5']
INDEX = ['observable', 'x0', 'L']
ENDS = [64, 72, 80, 88]


# Keep the three observables on exactly the registered 102 rows per ceiling.
def sample(t, end, g=28):
    u = matrix(t[t.key == f'R{end}']).xs(g, level='lg')
    a = select(u).rename(columns={'gap': 'G'})
    assert len(a) == 102 and set(a.columns) == {'A','B','G'}
    return a.rename_axis(columns='observable').stack().reorder_levels(INDEX).sort_index()


# Validate the original absolute anchors and all keys before loading new totals.
def locked():
    path = DATA/'c47_frozen.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    p = pd.read_csv(path)
    assert (p.g == 28).all() and set(p.end) == set(ENDS)
    assert np.isfinite(p[K+J]).all().all()
    old = sample(pd.read_csv(DATA/'c26_r4all.csv'), 56)
    rows = {}
    for end, frame in p.groupby('end'):
        f = frame.set_index(INDEX).sort_index()
        assert f.index.equals(old.index)
        np.testing.assert_allclose(f.R56, old, atol=2e-12, rtol=0)
        rows[end] = f
    return rows


# Stop before scoring if the independent projections disagree.
def overlap(t6, t7):
    checks = []
    for g in (24, 28):
        ref, new = (sample(t, 56, g) for t in (t6, t7))
        assert ref.index.equals(new.index)
        for side, d in (new-ref).groupby(level='observable'):
            assert len(d) == 102
            checks.append(dict(g=g, side=side, mean=d.mean(), max_abs=d.abs().max()))
    out = pd.DataFrame(checks)
    assert out.max_abs.max() <= 1e-8, out
    return out


# Preserve the sign only outside the one-sector sensitivity at 80.
def adjusted(r, side):
    factor = 2 if side == 'G' else 1.5
    allowance = factor * .000897 * r.index.get_level_values('L').to_numpy()/(32*np.pi)
    return np.sign(r) * np.maximum(0., abs(r) - allowance)


# The RMS norms use equal weights on the registered rows.
def rms(y):
    return np.mean(np.square(np.asarray(y)))**.5


# Record raw errors for all four sets and the additional diagnostic at 80.
def scores(frozen, obs):
    records = []
    for end in ENDS:
        p = frozen[end]
        assert p.index.equals(obs[end].index) and p.index.equals(obs[56].index)
        for model in K+J:
            absolute = obs[end] - p[model]
            inc = (obs[end]-obs[56]) - (p[model]-p.R56)
            for kind, e in [('abs', absolute), ('inc', inc)]:
                for side, r in e.groupby(level='observable'):
                    variants = {'raw': r}
                    if end == 80:
                        variants['edge'] = adjusted(r, side)
                    for variant, v in variants.items():
                        records.append(dict(side=side, end=end, path=model, kind=kind,
                                            variant=variant, mean=v.mean(), rms=rms(v),
                                            max_abs=abs(v).max()))
    q = pd.DataFrame(records)
    assert len(q) == 270 and np.isfinite(q[['mean','rms','max_abs']]).all().all()
    return q


# Choose one path per family over both deciding sets, never a row-specific path.
def verdicts(frozen, q):
    p = frozen[72]
    decisions, ranks = [], []
    for side, d in (p.mixlog-p.R56).groupby(level='observable'):
        scale = rms(d)
        assert scale > 0
        use = q[(q.side == side) & (q.kind == 'inc') & q.end.isin([64,72])]
        best = {}
        for family, paths in [('K', K), ('J', J)]:
            entries = []
            for model in paths:
                w = use[use.path == model].set_index('end').sort_index()
                assert list(w.index) == [64,72]
                error = max(rms(w.rms), w.loc[72,'rms']) / scale
                worst = w.max_abs.max() / scale
                entries.append((error, model, worst))
                ranks.append(dict(side=side, family=family, path=model, e=error,
                                  worst_over_S=worst))
            best[family] = min(entries)
        ek, k, peak = best['K']
        ej, j, _ = best['J']
        passed = ek <= .35 and peak <= 1.5
        decisions.append(dict(side=side, S=scale, best_K=k, e_K=ek, peak_K=peak,
                              best_J=j, e_J=ej, pass_K=passed,
                              reject_J=passed and ej >= .5 and ej >= 2*ek))
    return pd.DataFrame(decisions), pd.DataFrame(ranks)


# Recover an exact forecast trajectory, then perturb only the excluded sets.
def test(f, t6):
    overlap(t6, t6)
    obs = {56:f[64].R56}
    obs.update({end:f[end].mixlog for end in ENDS})
    q = scores(f, obs)
    v, z = verdicts(f, q)
    assert (v.best_K == 'mixlog').all() and (v.e_K == 0).all() and v.pass_K.all()
    obs[80] += 1e-5
    obs[88] -= .02
    d = scores(f, obs)
    for original, changed in zip((v,z), verdicts(f, d)):
        pd.testing.assert_frame_equal(original, changed)
    x = d[(d.path == 'mixlog') & (d.end == 80)]
    assert (x[x.variant == 'edge'].max_abs == 0).all()
    np.testing.assert_allclose(x[x.variant == 'raw']['mean'], 1e-5, rtol=0, atol=1e-15)
    print('Locked anchors, synthetic forecasts and excluded-set checks passed.')
    print(v[['side','S']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true')
    f = locked()
    t6 = pd.read_csv(DATA/'c26_r6.csv')
    if parser.parse_args().test:
        test(f, t6)
    else:
        t7 = pd.read_csv(DATA/'c26_r7.csv')
        match = overlap(t6, t7)
        obs = {end:sample(t7,end) for end in [56]+ENDS}
        q = scores(f, obs)
        v, z = verdicts(f, q)
        for key, t in [('overlap',match), ('errors',q), ('ranks',z), ('decisions',v)]:
            t.to_csv(DATA/f'c47_{key}.csv',index=False,float_format='%.15g')
        print(match.to_string(index=False))
        print(v.to_string(index=False))

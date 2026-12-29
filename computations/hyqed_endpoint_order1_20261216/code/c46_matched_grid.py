"""Compare r6 with r4 at both inner sets and at their registered combination.

Run with --test for a known constant shift on the r4 grid. The normal run
only reads the older tables and writes data/c46_matched_grid.csv. Follow
the amended inner-cutoff rules, numerical and predictive test 1.
"""
import argparse
import numpy as np
import pandas as pd
from c32_shapes import DATA, train
from c34_curves import F, corrected, extrapolate, matrix
from c35_budget import outer, select


# Keep the original angular training sample and match every upper-grid row.
def compare(old, new):
    fit = train(old)
    base = old[old.lg.isin([24, 28])]
    assert set(new.lg) == {24, 28} and set(new.key) == {'R48', 'R56'}
    result = {}
    for key in ('R48', 'R56', 'X'):
        # Combine before angular extension, exactly as for the r4 central value.
        def values(t):
            return corrected(t) if key == 'X' else matrix(t[t.key == key])
        a, b = values(base), values(new)
        assert a.index.equals(b.index)
        dy = extrapolate(b-a, fit)
        assert len(select(dy)) == 102
        result[key] = {s: outer(dy[s])['intercept'] for s in dy}
    table = pd.DataFrame(result)
    np.testing.assert_allclose(table.X, table.R56 + F*(table.R56-table.R48),
                               atol=2e-13, rtol=0)
    np.testing.assert_allclose(table.loc['B']-table.loc['A'], table.loc['gap'],
                               atol=1e-9, rtol=0)
    earlier = pd.read_csv(DATA/'c35_r4all_fits.csv')
    table['r5_grid'] = earlier[earlier.variation == 'r5_grid'].set_index('side')['shift']
    table['grid_error'] = table[['X','r5_grid']].abs().max(axis=1)
    table['pass_r6'] = table.X.abs() <= .003
    assert not table.isna().any().any()
    return table.rename_axis('side')


# Use a synthetic shift to check the sign, direct gap, threshold and grid envelope.
def check(old):
    new = old[old.lg.isin([24, 28]) & old.key.isin(['R48','R56'])].copy()
    shift = new.side.map({'A':.001, 'B':.006, 'B-A':.005}) * (new.key == 'R56')
    new.full_b_ref += shift
    table = compare(old, new).loc[['A','B','gap']]
    np.testing.assert_allclose(table.R48, 0, atol=1e-13)
    np.testing.assert_allclose(table.R56, [.001, .006, .005], atol=1e-13)
    assert list(table.pass_r6) == [True, False, False]
    new.full_b_ref -= shift
    table = compare(old, new)
    assert table.pass_r6.all()
    np.testing.assert_allclose(table.grid_error, table.r5_grid.abs(), atol=1e-13)
    print('Matched-grid synthetic and zero-shift checks passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true')
    old = pd.read_csv(DATA/'c26_r4all.csv')
    if parser.parse_args().test:
        check(old)
    else:
        out = compare(old, pd.read_csv(DATA/'c26_r6.csv'))
        out.to_csv(DATA/'c46_matched_grid.csv', float_format='%.15g')
        print(out.to_string())

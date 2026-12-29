"""Regression checks on reported numbers, cutoff grids and external comparisons.
Run after table.py. These are deterministic consistency checks of saved files.
"""
import json
import numpy as np
from results import load,folder

# Ensure every quoted sensitivity covers the actual variations and comparisons.
def check():
    runs=load('results.json')
    table=load('table.json')
    hold=load('holdout.json')
    ref=load('reference.json')
    sharp=load('sharp.json')
    spot=load('spot.json')
    validations=load('validation.json')
    assert validations['symbols']['n']==1236 and validations['symbols']['max_abs']<2e-16
    assert max(max(z.values()) for z in validations['relative'].values())<3e-10
    for k,row in spot.items():
        if k!='omega':
            for J in ('80','120'):
                assert max(row[J][v] for v in ('det','ward'))<1e-9
    assert spot['0_1']['120']['vac_error']<1e-9
    for row in table:
        q=str(row['Q'])
        v=runs[q]
        for k in ('G','P','D','H','Z'):
            assert v[k]['value']==row[k]
            assert v[k]['error']<=row['sensitivity'][k]
        diff=v['differences']
        assert abs(diff['dupuisG'])<6e-6 and abs(diff['dupuisZ'])<5e-5
        assert abs(diff['singleReal'])>.07
        assert abs(ref[q]['angular']-ref[q]['angular160'])<1.e-12
        for channel in hold[q].values():
            for x in channel.values():
                assert abs(x['miss'])<5e-7 and abs(x['shift'])<9e-7
        assert round(sharp[q]['80']['quadratic'],4 if q=='1' else 3)==[-.0383,-.194,-.422,-.706][int(q)-1]
        for f in ('quadratic','cubic'):
            assert abs(sharp[q]['48'][f]-sharp[q]['80'][f])<1.e-9
        print(q,' '.join('%s %.2f/%.2f'%(k,v[k]['error']*1e6,row['sensitivity'][k]*1e6)
                        for k in ('G','P','D','H','Z')))
    for r in load('combined.json')['numerical_vacuum'].values():
        assert max(abs(f['shift']) for f in r['fits'])<3.e-5
        assert max(abs(f['shift']) for f in r['fits'] if 'fixed_log' in f)<1.1e-6
    assert abs(load('direct_640_96_12_0.json')['pair']['0.3'][-1])<5.e-9
    assert round(sharp['1']['80']['cubic'],5)==-.03823
    octdata=folder.parents[1]/'hyqed_mirror_endpoint_20261009/data/audit_repair/extrapolation_results.json'
    old=json.loads(octdata.read_text())['step1_calibration']['cases']['q2_so3']['total']
    assert old['n']==14 and round(old['truth'],8)==-.03206301
    assert round(old['halfrange'],3)==round(old['max_abs_miss_over_fits'],3)==.013
    if (folder/'series.json').exists():
        both=load('series.json')
        for J in (300,420):
            for Q in range(1,5):
                for k in ('gauge','gn','pair'):
                    for x in ('.3','.5'):
                        a=both[f'{J}_{Q}_{k}']['0'+x]
                        assert len(a)==len(both['L']) and np.isfinite(a).all()
        print('All 24 new sector sequences checked.')
    else:
        print('Only archived sector data present.')

if __name__=='__main__':
    check()

"""Regression checks of the generated π-flux traces, triangle and leading logarithms."""
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]/'data'

# Load a recorded numerical diagnostic.
def read(name):
    return json.loads((root/(name+'.json')).read_text())

# Test the continuum normalizations and the sensitivity claims against the files.
def verify():
    target=np.array([.5,1.,1.])/np.pi
    for name in ['joint','fine','offset','channel','grid']:
        a=read(name)
        assert np.max(abs(a['constant']-target))<4e-10
        assert abs(a['angle']-29.0620950)<1e-7
        assert np.max(abs(a['wrong_real_half']-target))>.1
    a=read('joint')
    assert a['mf_error']<3e-12 and a['ward_relative']<1.3e-10
    assert np.max(abs(np.array(a['sample'][-1][-3:])-1))<.000061
    c=read('comparison')
    v=c['values']
    for key,value,err in [('adj',2.609874,4e-6),('block',.9113458,2e-7),('C',2.902601,4e-6),
                          ('absolute_bal',.00049377,5e-7),('f_uni',.10920689,3e-7)]:
        assert abs(v[key]-value)+sum(row[key] for row in c['sensitivities'].values())<err
    assert abs(v['ell0']+v['principal']+v['harmonic']-v['f_uni'])<1e-12
    assert np.max(abs(np.asarray(c['absolute'])-[.00049377,.10970065,-.01068421]))<5e-7
    ctrl=read('controls')
    assert max(ctrl['max_grid_change'])<1.34e-7
    assert max(abs(np.array(ctrl['limits'])-v['absolute_bal']))<1e-8
    mesh=np.load(root/'triangle.npz')
    assert np.isfinite(mesh['f']).sum()==ctrl['points']==2507
    assert np.nanmin(mesh['fx'])>.131 and np.nanmax(mesh['fy'])<-.027
    assert abs(mesh['f'][-1,-1]-v['f_uni'])<3e-7
    b=read('diagrams')
    assert b['endpoint_per_Nf']=='-28/3' and b['bilinear_per_Nf']==['-32/3','-80/3']
    assert np.max(abs(np.array(b['mixed_cutoff'][-1]['both_over_8'])-[2,1,0]))<7.5e-8
    print('PASS: continuation, Ward identity, ultraviolet limit, determinant, curvatures, mesh, diagrams')

if __name__=='__main__':
    verify()

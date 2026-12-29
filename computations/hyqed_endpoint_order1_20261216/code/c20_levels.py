"""Recompute the single-fermion contribution to the mirror image on D1A.

This follows the r4 generator c05 with the QR solver at the fixed saddle.
Use only the three spin sectors in eq:hyqed-mirror-LO. Keep both signs of
each angular label as an independent numerical check of the low spectrum.
Run python code/c20_levels.py. The energy and solver sensitivity are distinct
from the uncertainty of the saddle and from a 1/N self-energy.
"""
from pathlib import Path
import csv
import json
import os
import sys
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[var]='1'
HERE=Path(__file__).resolve().parent
OCT=HERE.parents[1]/'hyqed_mirror_endpoint_20261009'
sys.path[:0]=[str(HERE/'runs'),str(OCT/'code'/'common')]
import numpy as np
import hyqed_endpoint_solver as hs
import sideB_solver_ext as sx


# The one protected level at m=0 is filled before adding the extra fermion.
def levels(profile,m,nb):
    basis=hs.SectorBasis(m,nb,max(3*nb,120),hs.SouthBC.smooth(0),hs.SIGMA_STAR)
    signed=sx.solve_sector_signed(basis,profile.values(basis.theta))['E']
    energies=np.sort(abs(signed))
    if m==0:
        assert energies[0]<1e-4 and energies[1]>.1
        energies=energies[1:]
    return energies[0],energies[1]


# Use the same pinned saddle at each Galerkin basis size.
def main():
    assert Path(hs.__file__).parent==HERE/'runs'
    pj=json.loads((OCT/'data'/'hyqed_final_profile.json').read_text())
    prof=hs.DraftAnsatz(int(pj['P']),np.concatenate([pj['a'],pj['b']]),pj['sigma_star'],pj['p_c'])
    with (HERE.parent/'data'/'c20_levels.csv').open('w',newline='') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(['basis_size','jprime','lowest_nonzero_abs','second_nonzero_abs'])
        for nb in (96,128,160,300):
            for m in (0,-1,1):
                v=levels(prof,m,nb)
                out.writerow([nb,m,*v])
                print(nb,m,*v,flush=True)


if __name__=='__main__':
    main()

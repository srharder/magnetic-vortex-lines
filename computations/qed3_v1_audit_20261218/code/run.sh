#!/bin/sh
# Run the independent projections and the sensitivity variations from code/.
set -eu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
py=${PYTHON:-python}
base='--L 72 --J 28 --D 20 --radial 14 --n 15 --step .14 --umax 68. --tol 7e-13'
"$py" integrate.py ../data/joint.json $base
"$py" integrate.py ../data/fine.json $base --direct
"$py" integrate.py ../data/channel.json $base --J 8 --D 8
"$py" integrate.py ../data/grid.json $base --n 10
"$py" integrate.py ../data/offset.json --L 72 --J 24 --D 18 --radial 16 --n 16 --step .16 --umax 62. --tol 1e-12 --offset=-0.5

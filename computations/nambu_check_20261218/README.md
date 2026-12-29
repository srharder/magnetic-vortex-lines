# nambu_check_20261218

Checks that the Nambu basis of appendix C reproduces the fermion terms of the Higgs-Yukawa-QED3 Lagrangian, by comparing
both as Grassmann bilinears on a few lattice sites with random derivatives, gauge field and Higgs field.

In the paper: appendix C (Fermions at $\pi$-flux), the Nambu basis and operator of eq. (C.1), for the Lagrangian (7.1).

## Files
- `code/check_nambu.py` — the comparison; prints the largest mismatch for four variants of the basis.
- `data/check_nambu_output.txt` — its output: the basis of (C.1) (with the factor $-i$) matches exactly; without $-i$ it
  does not, unless the off-diagonal blocks and the partner's sign change as well.

## Run
From this folder: `python code/check_nambu.py` — under a second, prints the table in `data/check_nambu_output.txt`.

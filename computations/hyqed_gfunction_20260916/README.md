# hyqed_gfunction_20260916

Leading large-N defect entropy log g of the paired pi-flux lines of Higgs-Yukawa-QED3, from the fermion determinant
on H^2 x S^1 normalized by the trivial line. The script evaluates log g directly and by integrating the gap equation,
finds the root s0 of the gap equation, and reproduces the free half-flux value (1/4) log 2 + 7 zeta(3)/(8 pi^2) as a check.

In the paper: section 7.3, eq. (7.18) (`eq:hyqed-LeLm`): s0 = 0.3136 and log g = 0.2044 N (per Yukawa pair);
table 1 (`tab:intro-pi-lines`): 0.1022 N_f; appendix C, eq. (C.9) (`eq:app-gap`): s0 = 0.3135856. The free value
0.2799 N_f (QED3) is the check.

## Files

- `code/compute_hyqed_gfunction.py`: evaluation and checks; uses `src/adar_piflux/hyqed_gfunction.py` and `hyqed_paired.py`.
- `data/results.json`: output (s0 = 0.3135855777, log g = 0.2043514587 per pair, free value 0.2798563948 per flavor).

## Run

From this folder: `python code/compute_hyqed_gfunction.py` (about 3 s; rewrites `data/results.json`, option `--output`).

## Notes

- Leading order only.
- Whether this log g belongs to one line or to the pair L_e + L_m was not settled when it was computed; the two
  normalizations differ by log 2 at order N^0, which does not affect the leading term.

# hyqed_endpoint_order1_20261216

The $\mathcal O(N^0)$ terms of the dimensions of the endpoints of $L_e$ and $L_m$ in Higgs-Yukawa-QED3 with
$|q_\mathcal M|=\frac12$ (side A) and $\frac32$ (side B): the fluctuation determinant around the leading-order saddles,
regulated by an inner cutoff $\Lambda$ on the kernels and an outer cutoff $L$ on the angular momentum, and extrapolated.
Also the fermion levels $\varepsilon(j')$ of the side-A saddle.

In the paper:
- Eq. (7.20): the $\mathcal O(N^0)$ terms $-0.039(7)$ of $\Delta_{1/2}$ and $-0.051(10)$ of $\Delta_{3/2}$
  (`data/c48_budget.csv`: $-0.039453\pm0.007070$ and $-0.050972\pm0.009611$). The $\mathcal O(N)$ terms come from
  `../hyqed_mirror_endpoint_20261009`.
- Section 7.4, eq. (7.26), figure 19 (`fig:hyqed-mirror`) and its caption, and the introduction (section 1.4): the
  endpoints at $N=1$, $\Delta_{1/2}+\varepsilon(0)=1.107$, $\Delta_{1/2}+\varepsilon(\pm1)=1.419$, $\Delta_{3/2}=0.872$,
  and their gaps relative to the mean, $24(1)\%$ and $48(1)\%$ (`data/c44_summary.csv`, rows `conditional`). The levels
  $\varepsilon(0)=0.90314$ and $\varepsilon(\pm1)=1.21492$ are in `data/c20_levels.csv`.

## Files
- From the stored reduced tables to the printed numbers (all run in seconds):
  - `code/c20_levels.py` — $\varepsilon(j')$ on the side-A saddle with the QR solver, at four basis sizes → `data/c20_levels.csv`.
  - `code/c35_budget.py` — fixed fits in the outer cutoff and the error budget (inner, angular, outer, trace, grid,
    reference) → `data/c35_r4all_*.csv`. Imports `c32_shapes.py`, `c33_joint.py`, `c34_curves.py` (angular response,
    joint extrapolation, matched curves) and through them `c03`, `c17`, `c24`, `c28`, `c29`.
  - `code/c46_matched_grid.py` — the r6 run against r4 on matched grids → `data/c46_matched_grid.csv`.
  - `code/c47_forecasts.py` — scores the inner-cutoff predictions `data/c47_frozen.csv`, which were fixed before the runs
    r6 and r7 → `data/c47_*.csv`.
  - `code/c48_inner_test.py` — the final window and response tests in the inner cutoff, with r7 →
    `data/c48_budget.csv` (and `c48_estimates`, `c48_late`, `c48_levels`, `c48_responses`).
  - `code/c44_mirror_range.py` — the endpoints of eq. (7.26) at $N=1$ and their gaps, at all corners of the error box
    → `data/c44_mirror.csv`, `data/c44_summary.csv`.
- From the raw kernels to the reduced tables (need the raw kernels, not shipped): `code/c01_cluster_job.py` (one
  configuration per job: eigen-data and kernels), `code/c05_gen_data.py` (eigen-data generator),
  `code/runs/hyqed_endpoint_solver.py` (the solver of `../hyqed_mirror_endpoint_20261009/code/common/` with one change:
  a thin QR replaces the Cholesky factor of the Gram matrix, which fails for basis sizes above about 300),
  `code/b02_common.py`, `code/c02_stageB_tables.py`, `code/c03_stageB_fits.py`, `code/c17_production.py`,
  `code/c25_moments.py`, `code/c26_four_tapers.py`, `code/c31_channels.py`, and `code/runs/packed.py`,
  `code/runs/project.py` (read the packed kernels of r6 and r7).
- `code/c24_score.py`, `code/c28_angular.py`, `code/c29_angular_score.py`: scores of forecasts made before the r4 data
  were examined; their outputs `data/c24_r4_point.csv`, `data/c29_r4all_score.csv` are inputs of `c35_budget.py`.
- Reduced data: `data/c26_r4all.csv`, `c26_r4fullsingle.csv`, `c26_r5.csv`, `c26_r6.csv`, `c26_r7.csv` (totals by run,
  taper, cutoffs), `data/c31_r4all.csv.gz` (by sector), `data/c25_moments.csv` (taper moments).

## Run
From the repository root, in this order (each a few seconds; `c20_levels.py` 6 s):
```
python computations/hyqed_endpoint_order1_20261216/code/c20_levels.py
python computations/hyqed_endpoint_order1_20261216/code/c35_budget.py --r5
python computations/hyqed_endpoint_order1_20261216/code/c46_matched_grid.py
python computations/hyqed_endpoint_order1_20261216/code/c47_forecasts.py
python computations/hyqed_endpoint_order1_20261216/code/c48_inner_test.py
python computations/hyqed_endpoint_order1_20261216/code/c44_mirror_range.py
```
Run `c35_budget.py` before `c48_inner_test.py`: `c48` checks its projection against `data/c35_r4all_budget.csv` to
$2\times10^{-13}$, and with the stored file from another machine the two differ by $5\times10^{-12}$.
The kernels came from cluster runs r4 to r7 (about 22 GB, not shipped). `c24_score.py` and `c29_angular_score.py` read
their frozen forecasts from Git blobs of the original repository, which are not part of this one.

## Notes
- $\delta_{1/2}=-0.0395$ is conditional: side A fails one of the fixed checks (the change between two trace
  prescriptions, 0.0040, exceeds the allowed 0.004; `other_failures = split` in `data/c48_budget.csv`). Side B and the
  difference pass. The quoted errors are the sum of the inner, angular, outer, trace, grid and reference allowances.
- The gaps: $23.75\%$ (range 23.0-24.6) for $j'=0$ and $47.73\%$ (range 47.0-48.7) for $j'=\pm1$ over the corners of the
  error box, with the errors of $\Delta_{1/2}$ and $\Delta_{3/2}$ correlated through the directly computed difference
  $-0.0115(42)$.
- The $\mathcal O(1/N)$ terms are not computed.

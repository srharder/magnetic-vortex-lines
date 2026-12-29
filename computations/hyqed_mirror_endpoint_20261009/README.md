# hyqed_mirror_endpoint_20261009

Endpoints of the paired pi-flux lines of Higgs-Yukawa-QED3 on the once-pierced sphere at leading order (magnetic
charge 1/2 and 3/2), their lowest quasiparticle levels, and the SO(3) determinant engine for the order-N^0 terms of
monopole operators. The engine and the solver modules in `code/common/` are also used by
`hyqed_endpoint_order1_20261216`, `hyqed_sphere_checks_20261213` and `monopole_charge4_20261217`.

In the paper:
- Section 7.3.1, eq. (7.20) (`eq:hyqed-endpoints`): leading terms Delta_{1/2} = 0.24376 N (F_{1/2} = 0.1218760 per
  flavor, `00_leading_order`) and Delta_{3/2} = 0.92330(30) N (F_{3/2} = 0.46165(15) per flavor, `02_sideB_LO`).
- Section 7.4, figure 19 (`fig:hyqed-mirror`): the quasiparticle levels eps(0) = 0.90314 and eps(+-1) = 1.21492
  (`01_sideA_LO`), used by the figure script.
- Section 7.4, table 5 (`tab:hyqed-monopoles`): the q_M = 1 kernels (`data/so3_store_J360_L60.json`) and the q_M = 2, 3
  pairing kernels (`data/audit_repair/so3_monopole_pair_gauge_q2q3.json`) behind the O(N_f^0) column; the extrapolation is
  in `monopole_charge4_20261217`.

## Files

- `code/common/`: solver and engine modules. `hyqed_endpoint_solver.py` is the leading-order endpoint solver; its
  Cholesky factorization of the Gram matrix fails for basis sizes above about 300, so the order-N^0 runs of
  `hyqed_endpoint_order1_20261216` use their own patched copy. `hyqed_determinant.py` is the SO(3) determinant engine.
- `code/00_leading_order/run_leading_order.py`: s0 and F_{1/2} on the stored saddle `data/hyqed_final_profile.json`.
- `code/01_sideA_LO/run_sideA_quasiparticles.py`: eps(j') on that saddle; compares with `data/sideA_quasiparticles.json`.
- `code/02_sideB_LO/run_sideB_leading_order.py`: F_{3/2} on the stored saddle `data/sideB_profile.json` (which also
  holds the extrapolated 0.46165 and its error 0.00015).
- `code/03_determinant_engine_and_validation/run_so3_validation.py`: recomputes tapered sums of the stored q_M = 1
  kernels and compares with `data/so3_validation_series.json`; re-evaluates a few kernels fresh.
- `code/04_sideB_ONO/gen_data.py`, `code/05_sideA_ONO/gen_data.py`: fermion eigen-data for the order-N^0 kernels of the
  two endpoints (inputs of `hyqed_endpoint_order1_20261216`).
- `code/audit_repair/extrapolation/`: `extrapolation_audit.py` and `refpart.py` (fit forms, tapered sums, reference
  parts; imported by `monopole_charge4_20261217`), `so3_worker.py` (wrote the q_M = 2, 3 kernel file).
- `data/audit_repair/extrapolation_results.json`: record of the extrapolation of 9 October, with the q_M = 1 and 3
  values of table 5 (`step1_calibration/truths`). `data/audit_repair/ward_gauge_results.json`: Ward-identity sector data
  read by `hyqed_endpoint_order1_20261216`.

## Run

From this folder (single-threaded BLAS is forced by the scripts):
- `python code/00_leading_order/run_leading_order.py`: about 30 s.
- `python code/01_sideA_LO/run_sideA_quasiparticles.py`: about 40 s.
- `python code/02_sideB_LO/run_sideB_leading_order.py [--skip-scan]`: about 10 s with `--skip-scan`, about 2 min without.
- `python code/03_determinant_engine_and_validation/run_so3_validation.py --workers 1`: about 4 min (fresh kernels at
  l = 1, 2, 5, 10; `--fresh-ls` with no values skips them).

## Notes

- The Gram matrices of side B are ill-conditioned: a fresh evaluation of F_{3/2} at Lambda = 24 differs from the
  stored one by 6e-7 per flavor, far below the quoted error 0.00015.
- Only the leading-order endpoints and the monopole kernels are kept. The order-N^0 endpoint terms of eq. (7.20) are
  computed in `hyqed_endpoint_order1_20261216`; the earlier order-N^0 endpoint values of this folder, its first mirror
  comparison and its audit stages are superseded and not included, nor are the raw kernel files.
- The q_M = 3 gauge part of table 5 (-0.42108) is a stored value, computed with the same engine on 9 October; its
  kernels are not kept, so it cannot be recomputed with this engine without rerunning it. `monopole_on0_errors_20261218`
  computes it independently: -0.42108(20).

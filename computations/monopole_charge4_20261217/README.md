# monopole_charge4_20261217

Order-N_f^0 terms of the dimensions of the S = 0 monopole operators M_(q) of Higgs-Yukawa-QED3, q = 1..4, with the
Higgs field given its kernel of gauge charge two: delta = delta_gauge + delta_pair, from the SO(3) determinant engine of
`hyqed_mirror_endpoint_20261009` (J = 360 fermion shells, l <= 60), extrapolated in the outer cutoff.

In the paper: section 7.4, table 5 (`tab:hyqed-monopoles`), O(N_f^0) column 0.0243, -0.0321, -0.1343, -0.2708, and the
N = 1 column 0.5545, 1.3143, 2.2386, 3.3030 (= 2 f(q) + delta, with the O(N_f) coefficients f(q) = 0.2651, 0.6732, 1.1864,
1.7869 of QED3 from the literature); Delta[M_(2)] = 1.314 in section 7.4 and figure 19.

| q | gauge part | pairing part | total | source |
|---|---|---|---|---|
| 1 | -0.038145 | 0.062435 | 0.02429 | `analyse.py` on the q = 1 kernels of `hyqed_mirror_endpoint_20261009` (see Run) |
| 2 | -0.193411 | 0.161356 | -0.032056 | `analyse.py` on `data/so3_kernels_q2_q4.json` |
| 3 | -0.42108 | 0.28677 | -0.13431 | gauge part stored (9 October); pairing part from `analyse.py` on the q = 2, 3 kernels of `hyqed_mirror_endpoint_20261009` |
| 4 | -0.704802 | 0.43401 | -0.27079 | `analyse.py` on `data/so3_kernels_q2_q4.json` |

## Files

- `code/kernels.py`: SO(3) gauge and charge-two pairing kernels for given q (`data/so3_kernels_q2_q4.json`, q = 2, 4).
- `code/analyse.py`: extrapolation of the gauge sum, the relative pairing part and the reference part
  (`data/monopole_ON0_q2_q4.json`; its `ref` is the median over all fit forms). It imports
  `hyqed_mirror_endpoint_20261009/code/common/hyqed_determinant.py` and
  `hyqed_mirror_endpoint_20261009/code/audit_repair/extrapolation/{extrapolation_audit.py, refpart.py}`.

## Run

From this folder:
- `python code/analyse.py data/so3_kernels_q2_q4.json out.json ../hyqed_mirror_endpoint_20261009/data/audit_repair/so3_monopole_pair_gauge_q2q3.json`
  (the third argument adds the q = 3 pairing part); about 6 s.
- q = 1: `python -c "import json; s = json.load(open('../hyqed_mirror_endpoint_20261009/data/so3_store_J360_L60.json')); json.dump({'gauge_q1': s['gauge'], 'pair_q1': s['pair']}, open('q1.json', 'w'))"`,
  then `python code/analyse.py q1.json out_q1.json`; about 3 s.
- `python code/kernels.py data/so3_kernels_q2_q4.json 2 4`: recomputes missing kernels (about 6 min on two cores;
  it skips the kernels already in the file).

## Notes

- These values come from one engine and one extrapolation recipe. An independent computation with errors and limit
  checks is `monopole_on0_errors_20261218`; table 5 prints its values and errors, with which these agree.
- In this recipe the half-spread of the fit forms is largest for the reference part of the pairing term: 0.0007, 0.0027, 0.0055, 0.0081 for q = 1, 2, 3, 4 (`ref_err` in the output); the quoted
  values use the median.

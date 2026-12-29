# hyqed_wilson_mirror_20261030

Order-1/N dimension of the fermion endpoint of the charge-one Wilson line W_1 of Higgs-Yukawa-QED3 (N_f = 2N), from the
photon self-energy, line self-energy, exchange and pairing diagrams in three gauges (the gauge dependence cancels), and
the O(N_f) monopole coefficient f(1) of QED3 as a check.

In the paper: section 7.3.1: the W_1 endpoint Delta = 1 - 14/(3 pi^2 N) + O(1/N^2) (coefficient -0.4728322).

## Files

- `code/wilson_endpoint_check.py`: the diagram coefficients and the checks; writes `data/wilson_endpoint_numbers.json`
  and exits with an error if a value differs from the stored one.

## Run

From this folder: `python code/wilson_endpoint_check.py` (about 2 s).

## Notes

- The N = 1 entries of the output (fermion and monopole endpoints with delta_1 = 0.0243 or 0.10285) are evaluations of
  the formulas at N = 1, not new computations; delta_1 itself comes from `monopole_charge4_20261217`.

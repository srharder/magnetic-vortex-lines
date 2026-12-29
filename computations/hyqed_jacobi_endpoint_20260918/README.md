# hyqed_jacobi_endpoint_20260918

Leading large-N dimension of the endpoint of the paired pi-flux lines L_e, L_m of Higgs-Yukawa-QED3 (magnetic charge
1/2), with a Jacobi spectral method on the once-pierced sphere: the flux and pairing profiles are expanded in Legendre
polynomials, the Dirac problem is solved channel by channel, and the regulated energy is extrapolated in the cutoff with
weights that cancel the 1/Lambda and log(Lambda)/Lambda corrections. The optimized profile gives 0.2437662 per Yukawa pair.

In the paper: section 7.3.1, eq. (7.20) (`eq:hyqed-endpoints`): leading term of Delta_{1/2} = 0.24376 N; introduction,
eq. (1.3) (`eq:intro-endpoints`) and table 1 (`tab:intro-pi-lines`): 0.1219 N_f. This is one of two independent
evaluations; the other is `hyqed_mirror_endpoint_20261009/code/00_leading_order` (0.1218760 per flavor).

## Files

- `code/run_hyqed_endpoint.py`: profile minimizations at fixed cutoff (`data/hyqed_endpoint_20260909/ladder.json`).
- `code/extrapolate_hyqed_endpoint.py`: minimization of the cutoff-extrapolated functional (`extrapolated.json` at
  cutoffs 8, 12, 16; `extrapolated_high.json` at 12, 18, 24 via `--cutoffs` and `--output`).
- `code/diagnose_hyqed_endpoint.py`: withheld profile directions and static Hessian (`diagnostic_low.json`,
  `diagnostic_high.json`; the latter holds 0.24376624490 at cutoffs 16, 24, 32).
- `code/verify_hyqed_boundary_endpoint_20260918.py`: re-derivation checks of the boundary analysis and a fresh
  evaluation of the stored profile at Lambda = 8 (`data/hyqed_boundary_endpoint_20260918/verification.json`, figure).
- `data/hyqed_endpoint_20260909/final_fixed_profile.json`, `final_fixed_profile_fits.json`: the fixed profile evaluated
  to Lambda = 48 and its fits over cutoff windows (0.24375542-0.24377301 per pair). Records: they were written by
  direct calls of `src/adar_piflux/hyqed_endpoint.py`; no driver script is kept.
- Module: `src/adar_piflux/hyqed_endpoint.py`.

## Run

From this folder:
- `python code/verify_hyqed_boundary_endpoint_20260918.py`: about 40 s single-threaded; rewrites `verification.json`
  and the figure.
- `python code/run_hyqed_endpoint.py`, `code/extrapolate_hyqed_endpoint.py`, `code/diagnose_hyqed_endpoint.py`: minutes
  to tens of minutes each; see `--help`. They overwrite the stored records unless `--output` is given.

## Notes

- Eq. (7.20) quotes 0.24376 N without an error. The stored cutoff windows span 1.8e-5 per pair; an enlarged profile moves the
  extrapolated coefficient by 3-6e-4 (tests in `paper_numbers_check_20261218`).

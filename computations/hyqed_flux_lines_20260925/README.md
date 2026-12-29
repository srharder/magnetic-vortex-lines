# hyqed_flux_lines_20260925

Three leading-order computations for the pi-flux lines of Higgs-Yukawa-QED3: the roots of the gap equation of the paired
line, the pairing kernel K_Sigma of the unpaired lines on H^2 x S^1 (whose zero gives the stability threshold of the
normal lines), and an independent lattice evaluation of the endpoint of the paired lines on the pierced sphere.

In the paper: section 7.2, eq. (7.17) (`eq:hyqed-phi-unstable`): the threshold 0.118 (zero of K_Sigma(0) at
qbar = 0.11806); section 7.3 and eq. (C.9) (`eq:app-gap`): s0 = 0.3135856; the lattice endpoint cross-checks the leading
term 0.24376 N of Delta_{1/2} in eq. (7.20) (`eq:hyqed-endpoints`).

## Files

- `code/gap_roots.py`: roots of the gap function g_p(d) = g(d) + p cot(pi d): s0 = 0.3135855777 (p = 0), 0.2084429506
  (p = 1/4), none for p = 1/2.
- `code/check_pairing_kernels.py`: K_Sigma at nu = 0, 0.5, 1 for qbar = +1, -1 and 0.11806 (+0.0701828, -0.0889721,
  +3e-7), and the identity 2 pi int sinh(s) b0^2 P = sech(pi nu)/4; writes `data/pairing_kernels_sigma0.json`.
- `code/nambu_sphere.py`, `code/nambu_saddle.py`: Nambu (Bogoliubov) lattice on the once-pierced sphere and the
  endpoint functional (proper-time regulator, Gauss law).
- `code/nambu_extrap.py`: minimization of the cutoff-extrapolated functional for the paired line
  (`data/nambu_extrap_symmetric.json`, 0.243558 per pair at cutoffs 4, 8, 12).
- `code/nambu_scan2.py`: cutoff scan of a stored profile on two lattice spacings, Richardson extrapolation in h,
  extrapolation in Lambda (`data/scan2_nambu_extrap_symmetric_L10.json`: 0.24370 per pair; `data/scan2_sep18_L10.json`:
  the profile of `hyqed_jacobi_endpoint_20260918`, 0.232478 and 0.235849 at Lambda = 8, 12, as in that folder).

## Run

From this folder:
- `python code/gap_roots.py`: 2 s, prints the roots.
- `python code/check_pairing_kernels.py`: about 20 s; rewrites `data/pairing_kernels_sigma0.json`.
- `python code/nambu_extrap.py symmetric seed`: about an hour; writes `data/nambu_extrap_symmetric_L10.json` (the shipped
  record has the older name `nambu_extrap_symmetric.json`).
- `python code/nambu_scan2.py data/nambu_extrap_symmetric.json 10 0.02,0.01 6,8,12,16` and
  `python code/nambu_scan2.py sep18 10 0.02,0.01 8,12`: several minutes each; set `NAMBU_OUT` to another folder to keep the
  stored scans.

## Notes

- The lattice endpoint (0.2437 per pair, i.e. (0.1219 +- 0.0003) N_f with the spread of the extrapolation forms) is a
  cross-check; the printed value comes from `hyqed_jacobi_endpoint_20260918` and `hyqed_mirror_endpoint_20261009`.
- The timings of the lattice scripts are those of the original runs; they were not rerun for this repository.

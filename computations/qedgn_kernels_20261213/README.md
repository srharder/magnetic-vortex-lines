# qedgn_kernels_20261213

Leading-order fluctuation kernels on $H^2\times S^1$ of the Gross-Neveu-QED3 lines with a condensate, $L[(\frac\pi2)^{n_+},(-\frac\pi2)^{n_-}]$ at $\pi$-flux, for 27 values of $f=n_-/N_f\in[0,\frac12]$, 29 principal-series momenta $p\in[0,8]$ and transverse spin $\ell=0,\dots,6$, with Gauss's law imposed by eliminating $a_\tau$ (eq. (B.7)).

In the paper: section 6.3: the lines with only standard flavors are completely stable (all kernels positive); lines with alternate flavors are unstable through the holonomy unless $n_-/N_f<0.023$ ($f_c=0.0231983$); appendix C.3: $K_{\mathcal E}(0)=0.35711$ (recomputed, 0.3571061), with $K_\sigma(0)=0.44097$ and $K_{\rm std}(0)=0.23596$ at $f=\frac12$, $\Sigma=0$ as benchmarks.

## Files
- `code/kernels_core.py` — kernel library: channel propagators with a condensate, spherical transforms, Gauss-law elimination, saddle helpers.
- `code/run_c4_cluster.py` — production run (all $f$, $p$, $\ell$ and the convergence checks); writes `code/c4_results/`, whose files were moved to `data/`.
- `code/apply_kss_tail_fix.py` — adds the exact large-cutoff tail of the constant $\sigma$ mode at $\ell\ge1$ to the stored data (idempotent) and records cutoff checks.
- `code/audit_stage_b.py` — checks the stored data (Ward identities, $\sigma$-photon decoupling, positivity, convergence spreads) and writes the CSV tables and `audit_stage_b.json`.
- `data/c4_ell0.npz`, `data/c4_ell0_summary.json`, `data/c4_ell0_table.csv` — $\ell=0$: kernels, threshold $f_c$ (`stability_threshold`), complex dimensions for $f>f_c$, defect dimensions.
- `data/c4_ell1_to_6.npz`, `data/c4_ell1_to_6_summary.json`, `data/c4_ell1_to_6_summary.csv`, `data/c4_harmonic_oneforms.csv` — $\ell=1,\dots,6$.
- `data/c4_validation.json`, `data/audit_stage_b.json` — benchmarks and convergence (`k_B_0` is $K_{\mathcal E}(0)$).

## Run
From this folder:
- `python code/audit_stage_b.py` — under 1 s; reproduces the three CSV tables and `audit_stage_b.json`.
- `python code/run_c4_cluster.py --workers 16` — about 18 min on 16 cores (`--smoke` for a two-point test); then move `code/c4_results/*` to `data/` and run `python code/apply_kss_tail_fix.py`.

## Notes
- On $L[\pm\frac\pi2]$ ($f=0$) the lowest defect dimensions are 2.1146 (holonomy) and 1.9091 ($\sigma$); the minima of all kernels over $f$, $p$ and $\ell\le6$ are positive (`global_minima` in `c4_ell1_to_6_summary.json`).
- `run_c4_cluster.py` and `apply_kss_tail_fix.py` were not rerun for this release.

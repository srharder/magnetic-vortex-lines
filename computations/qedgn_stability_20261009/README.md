# qedgn_stability_20261009

Leading-order kernels on $H^2\times S^1$ of the current-free $\pi$-flux lines of Gross-Neveu-QED3 without a condensate: the kernel $K_\sigma(p)$ of $\sigma$ for $\theta=\pm\frac\pi2$, the holonomy kernel $K_{\rm std}(p)$, the photon kernel $K_{\mathcal E}(p)$, and the lowest eigenvalue of the holonomy-$\sigma$ block of eq. (6.9) for all boundary data $(s_2,s_{12})$.

In the paper: section 6.3, eq. (6.9) and the text below it: $K_{\rm std}(0)+K_\sigma(0)-1=0.23596+0.44097-1<0$ and the complex dimension $\frac12\pm0.41\,i$ of $L[(0)^{N_f/2},(\pi)^{N_f/2}]$; appendix C.3: $K_\sigma(0)=0.44097$, $K_{\mathcal E}(0)=0.35711$ (from the input table), and $K_{\rm std}-1/\cosh\pi p<0$ for $p<0.574$ on $L[\pm\frac\pi2]$.

## Files
- `code/gnk/core.py`, `code/gnk/closed_forms.py`, `code/gnk/__init__.py` — channel propagators, radial grids, spherical transform onto $P_{-\frac12+ip}$, zeta-regularized constant modes.
- `code/run_ell0.py` — $K_\sigma$, the trivial-line kernel and $K_{\rm std}$ at $\ell=0$ on the 189 momenta of the photon table; writes `sigma_ell0.npz`, `sigma_ell0_summary.json`.
- `code/run_ell1.py` — the $\sigma$ block at $\ell=1$; writes `sigma_ell1.npz`, `sigma_ell1.json`.
- `code/run_stability.py` — stability of the block for all $(s_2,s_{12})$; writes `stability_ell0.json`, `stability_curves.npz` (and `stability_disk.npz`, not shipped).
- `code/run_checks.py`, `code/run_grid_convergence.py` — closed forms and exact relations; radial-grid convergence.
- `code/collect_results.py` — summary `data/results_qedgn_stability_20261009.json`.
- `data/cache/ell0_dense_photon_copy.npz` — input: the QED3 photon kernels $K_{\rm std}$, $K_{\mathcal E}$ on 189 momenta.
- `data/*.json`, `data/*.npz` — outputs of the scripts above.

## Run
From this folder:
- `python code/run_stability.py` — 3 s; in `data/stability_ell0.json`: `A(0)=K_std(0)` 0.23596, `Sigma(0)` 0.44097, `k_B(0)` 0.35711, `balanced_split_sigma_block_nu0` 0.40829 ($p_0$ of $\frac12\pm ip_0$), `QED3_mass_split_nu0` 0.57409.
- `python code/run_checks.py` — 35 s, writes `data/checks.json`.
- `python code/run_ell0.py` — about 1 min, writes the channel cache to `data/cache/`.
- `python code/run_ell1.py`, `python code/run_grid_convergence.py`, then `python code/collect_results.py`.

## Notes
- The code calls the principal-series momentum $\nu$ instead of $p$.
- $K_{\rm std}$ is recomputed by `run_ell0.py` and agrees with the input table; $p_0=0.57409$ is the same with either. $K_{\mathcal E}$ (`k_B`) is not recomputed here; `qedgn_kernels_20261213` recomputes $K_{\mathcal E}(0)=0.357106$.
- `run_ell0.py`, `run_ell1.py` and `run_grid_convergence.py` were not rerun for this release.

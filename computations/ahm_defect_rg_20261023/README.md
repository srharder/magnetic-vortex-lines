# ahm_defect_rg_20261023

Flows of the ultraviolet-defined pi-flux line of large-$N_f$ scalar QED$_3$ along $\lambda/\lambda_4$ from the critical point ($u=\infty$) to the tricritical point ($u=0$), on the lattice of `uv_vortex_line_20261022`: screened saddles and their screening radii, negative modes of the $\mathsf C_\pi$-symmetric profile versus box size, cores with the alternate boundary condition for a fraction of the flavors, and the holonomy kernel at the tricritical and critical pi-flux saddles.

In the paper: figure 6 (reads `data/full_flows/saddle_u100.json` and `saddle_u0.0001.json`); eq. (4.5), $\lambda r_s\approx9\times10^2$ for $\lambda/\lambda_4\to\infty$; appendix D.1, eq. (D.1), the table $\lambda r_s=104.8,105.0,106.7,118.4,170.1,318.8,588.2,797.3,863.3$, positive second variation of each screened saddle, scaling identity to $3\times10^{-4}$, and the alternate-flavor flows at $\alpha=0.3,0.4$ (eight of ten bind a state, two do not converge); section 4.3, one unstable mode per $\pi/p_0\approx3.8$ in $\log r$, and $\hat\Delta_f=\tfrac12\pm0.565\,i$ at the tricritical point.

## Files
- `code/full_flows/ff_common.py`, `fast_blocks.py` — shared solvers (Newton, screening radius, scaling identity) and blocks of the second variation.
- `code/full_flows/run_trajectories.py` — screened saddles at $u/\lambda=100,10^{-2},10^{-3},10^{-4}$ → `data/full_flows/saddle_u*.json`.
- `code/full_flows/run_tricritical.py` — $u=0$ → `data/full_flows/saddle_u0_outer*.json`.
- `code/full_flows/run_alternate.py` — alternate cores → `data/full_flows/alternate_*.json`.
- `code/full_flows/run_symmetric_scans.py` — negative modes of the symmetric profile versus box size → `data/full_flows/symmetric_scan_*.json`.
- `code/full_flows/collect_step1.py` — the $\lambda r_s$ table with second variation and scaling identity (also reads the $u=\infty,10,1,0.1$ saddles of `uv_vortex_line_20261022`), the mode spacings → `data/full_flows/step1_table.json`, `step1_profiles.json`, `step1_scans.json`.
- `code/full_flows/collect_step2.py` — endpoints and bound states of the alternate flows → `data/full_flows/step2_table.json`, `step2_profiles.json`.
- `code/gauge_stages/gauge_kernels.py`, `run_kernel_scan.py` — $K_{bb}$ on the principal series and its zero: cases `tri_half`, `tri_half_m40` ($p_0^T=0.5650762$), `crit_half` ($p_0=0.8280156$) → `data/gauge_stages/kernel_scan_*.json`.

## Run
From this folder, one thread:
- `python code/full_flows/collect_step1.py`, `python code/full_flows/collect_step2.py` — 1 s each; an existing output is first moved to `data/full_flows/archive/`.
- `run_trajectories.py <case>`, `run_tricritical.py <outer> [<center>]`, `run_alternate.py <case>`, `run_symmetric_scans.py <mode>` — 1 to 30 min per case.
- `python code/gauge_stages/run_kernel_scan.py <case>` — 4 to 7 min per case.

## Notes
- The count "eight of ten" is read from `step2_table.json`: in eight flows the alternate channel has a negative lowest level far from the line, in two it does not and Newton did not converge; the two cores with $f=0.3$, $u=\infty$ have no gap root and were not run.
- The mode spacing of the symmetric profile on the lattice is 3.6 ($n_\varphi=24$) and 3.7 ($n_\varphi=48$), against the continuum $\pi/p_0=3.79$.
- `collect_step1.py` lists two box checks (`saddle_u0.01_core-8`, `saddle_u100_core-10`) that were never computed; it skips them. Stored provenance paths in `step1_table.json`, `step2_table.json` are relative to the repository root; a rerun writes absolute paths.

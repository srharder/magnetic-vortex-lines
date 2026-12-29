# pi_flux_lines_20260923

Homogeneous conformal saddles of holonomy lines in large-$N_f$ scalar QED$_3$ (the critical $\mathbb{CP}^{N_f-1}$ model) on $H^2\times S^1$: the gap equation and the standard pi-flux saddle, the holonomy kernel $K_{bb}$ and its zero, saddles with the alternate boundary condition for a fraction of the flavors, and their instabilities on a radial lattice. The radial-lattice code is also used by `uv_vortex_line_20261022` and `ahm_defect_rg_20261023`.

In the paper: section 4.3 (Conformal Lines at Large $N_f$): $\Sigma_*=-0.1684$ (eq. (4.8)), $\partial_\alpha^2V=-0.74$, $\tilde K_{bb}(0)=-0.436$ and $p_0=0.828$ (eq. (4.9)), $\pi/p_0\approx3.8$, $\nu=\sqrt{1/4+\Sigma_*}=0.286$; appendix D.1: homogeneous saddles with alternate flavors and nonzero holonomy exist only for $0.395<\alpha<0.605$, and those examined are unstable.

## Files
- `code/homogeneous_saddles.py` — gap function $G$ and current $F$ of homogeneous lines (closed forms and direct sums), roots of the gap equation, alternate-flavor families.
- `code/collective_kernel.py` — fluctuation kernels $K_{ss}$, $K_{sb}$, $K_{bb}$ of a homogeneous line on the principal series.
- `code/radial_lattice_general.py`, `code/lattice_full_kernel.py` — radial lattice in $\log r$ (continuous time, $n_\varphi$ angular sites) and its gauge-projected kernel.
- `code/run_stage1_checks.py` — $\Sigma_*$, $\partial_\alpha F$ at half flux, closed forms against direct sums and a digamma series → `data/stage1_checks.json`.
- `code/run_stage1_scan.py` — $\Sigma_*(\alpha)$ of the standard line, the alternate-flavor curves A1, A01 and families → `data/stage1_saddles.json`.
- `code/make_tables.py` — start point $\alpha_{\min}=0.39502$ of the alternate curves → `data/stage1_curve_edges.json` (also LaTeX fragments of an earlier report in `data/table_fragments/`, not printed and not shipped).
- `code/run_stage2_checks.py` — kernel identities, $K_{bb}$ at half flux and its zero $p_0$ → `data/stage2_checks.json`.
- `code/run_stage2_kernels.py`, `code/run_stage2b_constrained.py` — kernels of the alternate-flavor saddles → `data/stage2_kernels_*.json`, `data/stage2b_constrained_*.json`.
- `code/run_stage3_tachyons.py`, `code/run_stage3b_sectors.py`, `code/run_stage3c_box.py` — growing modes of these saddles on the radial lattice → `data/stage3_tachyons.json`, `data/stage3b_sectors.json`, `data/stage3c_box.json`.

## Run
From this folder, one thread (`OMP_NUM_THREADS=1`):
- `python code/make_tables.py` — 1 s.
- `python code/run_stage1_checks.py` — about 1 min; `run_stage1_scan.py` about 2 min.
- `python code/run_stage2_checks.py` — about 7 min.
- `run_stage2_kernels.py [label ...]` and `run_stage2b_constrained.py [label ...]` — 12 to 50 min per case.
- `run_stage3_tachyons.py` about 5 min, `run_stage3b_sectors.py` about 3 min, `run_stage3c_box.py` about 1 min. `run_stage3_tachyons.py` also writes mode profiles `data/stage3_*_pole*.npz` (not shipped).

## Notes
- $p_0=0.8280157$ is the zero at the angular-momentum cutoff $m_{\max}=40$; extrapolated in the cutoff it is $0.8280158$. $\tilde K_{bb}(0)=-0.43576$. $0.605=1-0.395$ by $\alpha\to1-\alpha$.
- The growth rates in `stage3_*.json` are at a finite regulator, per unit Weyl radius; the paper uses only their sign.
- Screened saddles in the conformal frame from the same computation are not shipped; the screening radii of the paper come from `uv_vortex_line_20261022` and `ahm_defect_rg_20261023`.
- Identifiers `gap_adar_series` and `adar_G1_min` name the digamma-series check and the alternate-core bound.

# qedgn_radial_flows_20261213

Leading-order radial flows of the $\pi$-flux lines of Gross-Neveu-QED3: Ampère's law and the gap equation (6.5) for the holonomy $a(r)$, the condensate $\Sigma(r)=r\sigma$ and the electric potential, solved on a grid in $\log r$ with the fermion sources from transfer matrices (appendix D.1), for $\lambda/y^2=10^{-2},1,10^2$.

In the paper:
- section 5.2 and appendix D.1: a coarser value $\lambda r_s=21.68(2)$ of the screening radius of $L[\pi]$ (`screening_radius.json`, `checks.json`); the paper quotes $21.77(1)$ from `qed3_flow_figures_20261219`, where the sum over modes is extrapolated.
- figures 12b and 13 plot these flows recomputed with the mode sum and the grid extrapolated (`qedgn_flows_continuum_20261228`), which starts from the profiles stored here (`slow_refined_0.npz`, `profiles/screen_*`, `split_*`, `quarter_*`).
- section 6.2, the four classes of flows: release of the unstable modes of $L[(0)^{N_f/2},(\pi)^{N_f/2}]$ (to $\Sigma_*=\mp0.3136$) and $L[(\frac\pi2)^{N_f/2},(-\frac\pi2)^{N_f/2}]$ (screened) in `modes.json`; the negative $\sigma$ curvature of the screening $L[\pi]$ at $\lambda/y^2=10^{-2}$ and positive at $1$, $10^2$ (`slow_screen_*.json`, `screen_7_*.json`).
- section 7.3: the scaling limit of the condensate with a mass, half value at $Mr=0.1219$–$0.1224$ for $K=12$–$24$ (`scaling_refinement.json`), an independent check of $Mr\approx0.12$ (same gap equation).

## Files
- `code/radial.py`, `code/improved.py` — grid, transfer-matrix sources, residuals and Newton solver; `Fine` adds substep extrapolation.
- `code/scan.py`, `code/modes.py` — the scan over line types (`screen` $=L[\pi]$ with $\sigma=0$, `cloud` $=L[\frac\pi2]$, `split`, `turn`, `quarter`, `one`, ...), $\lambda/y^2$, quartic coupling and holonomy; Gauss-projected curvature; release of unstable modes.
- `code/summarize.py` — accepts converged runs, writes `data/flows.csv` and `data/profiles/`; `code/audit.py` checks them.
- `code/localcheck.py`, `code/refine.py`, `code/precision.py` — refinement to $K=12$ angular pairs (`profiles/hi_*.npz`).
- `code/slow_screen.py`, `code/branch_screen.py`, `code/branch_check.py`, `code/branch_mesh.py` — the condensate of $L[\pi]$ at $\lambda/y^2=10^{-2}$: unstable mode, released branch, refinement and finer mesh (`slow_seed.npz`, `slow_branch_*.npz`, `slow_refined_*.npz`, `slow_mesh_*.npz`).
- `code/checks.py` — constants against `qedgn_gn_cloud_20261009`, induced charge, and grid convergence of $L[\pi]$ and $L[\frac\pi2]$ (`checks.json`); `code/screening_radius.py` — $\lambda r_s$ on finer grids (`screening_radius.json`).
- `code/tailcheck.py`, `code/scaling_refine.py` — scaling limit with a mass (`scaling_*.npz`, `scaling_refinement.json`).
- `data/profiles/` — 218 accepted profiles, named `kind_lambda_quartic_alpha_fraction_level`.

## Run
From `code/`:
- `python screening_radius.py [i ...]` — grid $i=0..5$ of $(h,K,\text{sub})$; 8 s to 2 min each, over 7 min for $h=\frac1{16}$.
- `python checks.py` — a few minutes.
- `python scan.py N [indices]` with N processes (writes `<tag>.npz` in `code/`), then `python summarize.py <folders>` and `python audit.py` (1 s).
- `python branch_screen.py seed`, `python branch_screen.py 0`, `python branch_check.py 0`, `python branch_mesh.py 0` for figure 12b.

## Notes
- The condensate of $L[\pi]$ at $\lambda/y^2=10^{-2}$ (`slow_refined_0.npz`) is not converged: its peak is $0.198$ here and $0.186$ in `qedgn_flows_continuum_20261228`.
- $\lambda r_s$ at $(h,K,\text{sub})=(\frac14,6,2)$, $(\frac14,12,2)$, $(\frac14,20,2)$, $(\frac18,12,2)$, $(\frac18,12,4)$: 21.631, 21.680, 21.683, 21.673, 21.694. The value 21.673 at $h=\frac1{16}$, $K=12$ comes from an earlier run of the same code and was not repeated here.
- `checks.py` compares with `hyqed_defect_rg_20261025/data/solver/S3_A0h05.json` if present; `tailcheck.py` and `scaling_refine.py` need `hyqed_defect_rg_20261025/data/solver/S2_summary.json`.
- The scan (`scan.py`, `precision.py`) and the branch scripts were not rerun for this release; `checks.py` was rerun for its constants and its first screening rows.

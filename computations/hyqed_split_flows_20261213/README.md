# hyqed_split_flows_20261213

Leading-order radial flows of the $\pi$-flux lines of Higgs-Yukawa-QED3 that violate the stability condition (7.17), at
the critical point, in units $y^2=1$ with $\rho=\log y^2r$: the condensate $s(r)$, the boundary condition of the
singular modes along the radius, and the second variation (pairing and gauge field) around the flows.

In the paper (section 7.2 and table 4, `tab:hyqed-flows`):
- Table 4, row $L[(0)^N,(\pi)^N]$: "a condensate winding once forms at $y^2r\sim\mathcal O(10)$ and the line reaches the
  paired boundary condition" (Stage A).
- "The second variation of the effective action around the condensates of ... $L[(0)^N,(\pi)^N]$ is positive,
  including the fluctuations of the gauge field, for $\lambda/y^2>10^{-2}$" (Stage A).
- "On the other lines the condensate competes with screening: for $\lambda\ll y^2$ it forms first, while for
  $\lambda\gg y^2$ the holonomy screens as in QED3 unless the pairs are split by nearly $\pi$", and the levels
  $\kappa_j=\frac12$ beyond the condensate (Stage B (e), the family $L[(0)^N,(\Delta\theta)^N]$).
- The lines with the paired boundary condition on only some of the fermions (section 7.3) (Stage B (f)).

## Files
- `code/bdg_split.py` — staggered Bogoliubov-de Gennes solver on the radial lattice: flows, static gauge Hessian
  (with the tree-level Higgs terms), flavor charge densities, boundary-condition flow of the singular modes.
- `code/nambu_riccati_split.py` — Nambu-Dirac Riccati/scattering radial solver for the coupled fields $(a,s,U)$
  (Numba if installed, NumPy otherwise); an extension of `../hyqed_misc_flows_20261213/code/nambu_riccati.py`.
- Stage A ($L[(0)^N,(\pi)^N]$, $\lambda_4/y^2=0,1,10$, $\lambda/y^2=10^{-2},1,10^2,\infty$):
  `code/run_stageA_cluster.py` (production: flows, boundary-condition flow, gauge Hessians), `code/run_stageA_riccati.py`,
  `code/run_stageA_riccati_precision.py` (tube radius down to $y^2\epsilon=e^{-40}$), `code/verify_classes_stageA.py`,
  `code/verify_stageA_review_fixes.py` (IR exponent, kernels at $s=0$, Hessians with the Higgs terms).
  Results in `data/stageA_*.json`; `data/stageA_summary.json` collects them.
- Stage B (e), (f): `code/run_stageB_e_frozen_cluster.py`, `code/run_stageB_e_dyn_cluster.py`, `code/run_stageB_f_cluster.py`
  (the computations), driven on a cluster by `code/run_stageB_bdg_cluster.py`, `code/run_stageB_nf_fast_cluster.py`,
  `code/run_stageB_e_dyn_fast_cluster.py`; local runs and checks `code/polish_stageB_nf_local.py`,
  `code/run_stageB_e_dyn_qed_high_angle.py`, `code/run_stageB_e_dyn_cloud_local.py`, `code/verify_stageB_*.py`.
  Results in `data/stageB_*.json`; the three `*_summary.json` collect them.

## Run
The production runs are cluster runs (Stage A: a 16-core job of up to 2 h; Stage B BdG: 75 min); the local scripts take
from seconds to 45 min each. Their raw per-run outputs are not shipped; the curated JSON files are. Two scripts read
other folders: `verify_stageB_theory.py` reads the stored scan
`../hyqed_defect_rg_20261025/data/inputs/hyqed_unpaired_full_stability_20260920/fine.npz`, and part 4 of
`verify_stageA_review_fixes.py` reads the per-run profiles of `run_stageA_cluster.py` from `$STAGEA_RUNS_DIR`.

## Results and notes
- $L[(0)^N,(\pi)^N]$ at $y^2\epsilon=e^{-8}$: the condensate reaches half its final value at $y^2r=37.7$, $40.7$ and $65$
  for $\lambda_4/y^2=0,1,10$ (extrapolated to zero lattice spacing); over $\log y^2\epsilon\in[-\infty,-4]$ the half radius
  ranges over 17-53. The gauge Hessians are positive at all sampled $\lambda/y^2$.
- Stage B (e): the pairing threshold of $L[(0)^N,(\Delta\theta)^N]$ is $\Delta\theta_c=83.22^\circ$; the phase diagram
  with dynamical holonomy is computed for $90^\circ$-$180^\circ$. Whether the coexistence windows at
  $100^\circ$-$120^\circ$ end in a first-order transition is not computed.
- Stage B (f): the threshold of the partially split lines is $k_c/N=0.440973$. Gauge stability at $k/N=\frac34$ in the
  limit $y^2\epsilon\to0$ for $\lambda\gg y^2$ is open.

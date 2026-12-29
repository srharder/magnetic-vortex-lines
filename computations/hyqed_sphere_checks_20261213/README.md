# hyqed_sphere_checks_20261213

Higgs-Yukawa-QED3 at leading order in 1/N on the sphere around an endpoint: (A) the stability of $\Phi=0$ on the
once-pierced sphere around the endpoints of the normal lines, and (B) the profiles of the lowest endpoint of $L_e$.

In the paper:
- Section 7.3.1: "the endpoints of the stable normal lines are those of QED3, since $\Phi=0$
  stays stable on the pierced sphere", with eq. (5.20) (Stage A).
- Figure 17 (`fig:hyqed-endpoint`): its data `data/le_endpoint_sphere_profiles.json` (Stage B). The figure script is in
  `figures/`.
- Section 7.2, eq. (7.17): a cross-check of the threshold 0.118 (the primary computation is in `hyqed_flux_lines_20260925`).

## Files
- `code/phi_kernel.py` — the charge-two kernel $K_\Phi$ on the pierced sphere: staggered-grid Dirac solver, fluctuation
  basis, proper-time regulated kernel, and a direct Nambu finite-difference check.
- `code/test_benchmarks.py`, `code/exact_monopole_benchmark.py` — benchmarks of `phi_kernel.py`: Nambu finite
  differences, the empty sphere, the unit monopole (against an exact Wigner-3j sum), and the straight line.
- `code/run_stageA_recon.py` — the straight line ($H^2\times S^1$) against `adar_piflux.hyqed_flavor_split_unpaired`, and a
  first scan of the pierced sphere.
- `code/run_stageA_fast.py` — scan at grid spacing 0.04 over the stored QED3 endpoint saddles, with split-$U(N)$ controls.
- `code/run_stageA_cluster.py` — the production run (spacing 0.02, cutoffs 8-24, windings $-2\dots3$, eight normal
  lines, benchmarks, convergence); a job folder with `inputs/` (the saddle files) and 12 cores.
- `code/export_stageB_data.py` — evaluates the $L_e$ endpoint saddle (stored in
  `../hyqed_mirror_endpoint_20261009/data/hyqed_final_profile.json`) on the sphere: $A(\theta)$, $B_r$, $H$,
  $s=\sin\theta\,H$, and the density of the zero modes $c_j$. Writes `data/le_endpoint_sphere_profiles.json` and a 2D grid.
- `data/stageA_phi_stability_summary.json`, `data/stageA_benchmarks_and_convergence.json` — the results of the production
  run; `data/fresh_saddle_*.json` — the two saddles solved in that run; `data/stageA_fast_scan.json`,
  `data/conv_L12_local.json` — the coarser scan and a box-length check.
- `data/le_endpoint_sphere_profiles.json` — 181 polar angles: `A`, `B_r`, `H`, `s_rescaled`, zero-mode densities.

## Run
From the repository root:
- `python computations/hyqed_sphere_checks_20261213/code/export_stageB_data.py` — a few seconds; rewrites the $L_e$ files
  and skips its second part (QED3 sphere data, not used in the paper), whose inputs are not in this repository.
- `python .../code/test_benchmarks.py` — the benchmark suite (more than 1 min); `exact_monopole_benchmark.py` 2 s.
- The Stage A scans read the QED3 endpoint saddles of the folder `qed3_dressed_endpoints_20261012`, which is not in this
  repository; they cannot be rerun from it. The production run took 1.5 h on 12 cores.

## Results and notes
- Stage A: none of the eight normal lines that are stable at the straight line ($L[\pm\frac\pi2]$, the C-family at 70°,
  45°, 20°, $L[(0)^N,(\pi)^N]$, the T-family at 10°, 15°, 25°) has a negative mode of $K_\Phi$ on the pierced sphere for
  windings $w=-2,\dots,3$. Only the sign (no negative mode) is meaningful; the eigenvalues depend on the norm used.
  Windings $|w|\ge4$ and the cap $\theta\lesssim1/\Lambda$ around the puncture are argued, not computed. With the split
  pairings, the lines with $\bar q\le0$ develop negative modes at the puncture, as eq. (7.17) predicts.
- The saddles of Stage A are the QED3 endpoint saddles of 12 October (folder `qed3_dressed_endpoints_20261012`), whose
  endpoint dimensions differ by up to 0.003 from those printed in section 5; with the 24 September saddles the
  lowest eigenvalue moves by at most 0.005 and stays positive.
- The minima of the straight-line kernel, $+0.0701828$ at $\bar q=+1$ and $-0.0889721$ at $\bar q=-1$, interpolate
  linearly to zero at $\bar q=0.11806$, the threshold 0.118 of eq. (7.17).
- Stage B: the zero modes have 58.7% of their weight in the northern hemisphere (the puncture is at $\theta=0$); the zero
  of $\Phi$ is a simple zero at $\theta=\pi$.

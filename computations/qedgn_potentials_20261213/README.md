# qedgn_potentials_20261213

The leading-order potential $V(\alpha,\Sigma)$ of Gross-Neveu-QED3 on $H^2\times S^1$, with its derivatives $F=\partial_\alpha V$ and $G=\partial_\Sigma V$, for one standard and one alternate flavor on the plane of holonomy and condensate (R1); the valleys $G=0$ and the minima along them for fractions $f=n_-/N_f$ of alternate flavors (R2); and a scan for joint roots $F=G=0$ away from $\pi$-flux (C8).

In the paper: figure 13 (shading from `r1_potential_grid.npz`, curves from `r2_valley_curves.npz` and `r1_half_flux_branches.csv`); section 6.3: $\log g=0.2799\,N_f$ at $(\frac12,0)$ (eq. (6.6)), $\Sigma_*=\mp0.3136$ and $\log g=0.1022\,N_f$ (eq. (6.8)); appendix D.2: the homogeneous value $2\pi\Delta V=-0.177681$ (from `r1_half_flux_branches.csv`, see `qedgn_endpoints_20261213/code/compare.py`).

## Files
- `code/potentials_core.py` — evaluators of $V$, $F$, $G$ for standard and alternate flavors (spectral integrals and digamma mode sums).
- `code/run_stage_a.py` — computes R1, R2 and C8 and writes all files in `data/`.
- `code/validate_stage_a.py` — checks against the tables of `qedgn_gn_cloud_20261009`, closed forms, independent evaluators, symmetries and a mutation test; writes `data/validation_stage_a.json`.
- `data/r1_potential_grid.npz` — R1 on a $129\times401$ grid in $(\alpha,\Sigma)$ (`alpha`, `c`, `V_std`, `logg_std`, `F_std`, `G_std`, `V_alt`, ...).
- `data/r1_half_flux_branches.csv` — $V$, $\log g$, $G$ along $\alpha=\frac12$ for both signs of the singular-mode condition.
- `data/r2_valley_curves.npz`, `data/r2_minima_summary.{json,csv}` — R2 for 55 fractions $f$.
- `data/c8_joint_roots_scan.{json,csv}` — C8: no joint root with $\Sigma\ne0$ and $\alpha\ne\frac12$ for $f=j/32$.

## Run
From this folder: `python code/run_stage_a.py` — 25 s, then `python code/validate_stage_a.py` — 8 s (needs `computations/qedgn_gn_cloud_20261009/data`).

## Notes
- In the code $c=\Sigma=r\sigma$ and $\log g/N_f=2\pi[V(\alpha,c)-V(0,0)]$.
- `run_stage_a.py` also writes `r1_potential_grid.csv` (8 MB) and `r2_valley_curves.csv` (1.3 MB), CSV copies of the two npz files; they are not shipped.
- All potentials are at zero electric field; saddles with $\alpha\ne\frac12$, $\Sigma\ne0$ can induce charge, and such saddles with an electric field are not part of the C8 scan.

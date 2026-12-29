# qedgn_endpoints_20261213

Leading-order energies on the pierced sphere (eq. (3.14), appendix D.2) of the endpoints of $L[\pm\frac\pi2]$ with their condensate in Gross-Neveu-QED3, of their defect operators that change the magnetic charge by one and two units, and of the QED3 controls (endpoints without condensate, monopole operators, and the twice-pierced sphere).

In the paper:
- eq. (6.11) and eq. (1.3), table 1: $\Delta_{\rm end}=0.1789\,N_f$ (`B_fits.json`, `C_fits.json`: 0.178938 at $P=7$, 0.178937 at $P=10$); section 6.3: $\hat\Delta=0.420\,N_f$ and $0.621\,N_f$ (`C_fits.json`: 0.420424, 0.621305).
- eq. (5.20), eq. (1.3), table 1, eq. (D.4) rows $P=4,7$ of $L[\pm\frac\pi2]$ and $L[(0)^{N_f/2},(\pi)^{N_f/2}]$: 0.1345 and 0.0849 (`A_fits.json`: `qed4`, `qed7`, `balanced4`, `balanced7`).
- appendix D.2 and section 5.3: monopoles $0.265096\,N_f$ and $0.673153\,N_f$ (`A_fits.json`: `flux1`, `flux2`; zeta sum in `check.py`).
- appendix D.2: $2\pi\Delta V=-0.17768(10)$ on the twice-pierced sphere against $-0.177681$ on $H^2\times S^1$ (`A_checks.json`: `integrated`, `H2`; `partner.json`).
- figure 11b: profiles of `data/A/qed7.json` and `data/A/balanced7.json`.

## Files
- `code/sphere.py` — Dirac operator on the pierced sphere in a Jacobi basis, profiles, level filling and the two regulated energies.
- `code/scan.py` — saddle equations in the Legendre coefficients, Newton iteration over the cutoffs $\Lambda=12,\dots,32$; `code/batch.py` — the production cases of runs A, B, C.
- `code/curate.py` — compact records in `data/A`, `data/B`, `data/C` and `*_fits.json`, `*_checks.json`; uses `extrapolate.py` (cutoff fits, with the $\log\Lambda/\Lambda$ term of a condensate) and `check.py` (zeta sum for the monopoles, $\partial_\Sigma V$ on $H^2\times S^1$, staggered-lattice levels).
- `code/pole.py`, `code/errors.py` — predicted versus fitted $\log\Lambda/\Lambda$ coefficient; error budget (`B_poles.json`, `C_poles.json`, `B_errors.json`).
- `code/levels.py`, `code/reflection.py`, `code/curvature.py`, `code/cap_test.py`, `code/gauss.py`, `code/local_charge.py`, `code/contacts.py`, `code/validate.py` — level ordering, reflection-odd and local deformations, projected Hessian, Gauss-law residuals, local charge, quadrature and regression tests (`B_levels.json`, `C_levels.json`, `B_reflection.json`, `B_curvature.json`, `B_caps.json`, `gauss.json`, `B_local.json`, `C_local.json`, `contacts.json`, `regression.json`).
- `code/compare.py` — compares $\partial_\Sigma V$ on the twice-pierced sphere with `qedgn_potentials_20261213/data/r1_half_flux_branches.csv` (`partner.json`).
- `data/A/` — QED3 controls ($P=4,7$), monopoles, nine straight lines $\Sigma\in[-0.3136,0]$; `data/B/` — cloud endpoints at $n_-/N_f=0,0.01,0.02$ and defect operators, $P=4,7$; `data/C/` — the same at $P=10$.

## Run
From `code/`:
- `python extrapolate.py ../data/C` — under 1 s, prints the fits (`value` is the common intercept).
- `python check.py ../data/A` — 1 s; `python errors.py`; `python pole.py ../data/B`; `python compare.py ../../qedgn_potentials_20261213/data/r1_half_flux_branches.csv`.
- `python batch.py A|B|C` — production scans (minutes per case with 8 threads; C needs the `data/B/*7.json` records beside the scripts as seeds), then `python curate.py A|B|C <run directory>`.

## Notes
- Energies are per two-component flavor at leading order in $1/N_f$. The errors in the paper are sensitivity estimates from varying $P$, the cutoff window, the fit degree and the logarithm (`B_errors.json`), not rigorous bounds.
- Gauss's law is imposed in the resolved Legendre modes; residuals in the next modes are in `gauss.json` (largest for $n_-/N_f=0.01,0.02$ and charge two).
- `computations/qed3_endpoint_families_20261216` imports `code/sphere.py` and `code/scan.py` from this folder.
- The production scans were not rerun for this release; all fits and checks from the stored records were.

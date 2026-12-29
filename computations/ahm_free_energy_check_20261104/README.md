# ahm_free_energy_check_20261104

A second, independent quadrature of the defect entropy of the pi-flux saddle of large-$N_f$ scalar QED$_3$: the free energy on $H^2\times S^1$ is rebuilt from its derivatives (current and gap source) along $(0,0)\to(\tfrac12,0)\to(\tfrac12,\Sigma_*)$.

In the paper: eq. (4.8), $\Sigma_*=-0.1684$ and $\log g_*=0.1617\,N_f$ (also section 1.3).

## Files
- `code/ahm_free_energy_check.py` — the quadrature.
- `data/ahm_free_energy_check_output.txt` — its printed output: $\Sigma_*=-0.1683737709$, $\log g_*/N_f=0.16170$.

## Run
From this folder: `python code/ahm_free_energy_check.py` — 1 s, prints the numbers.

## Notes
- $\Sigma_*$ agrees with the closed form of `scalar_holonomy_potential_20260929` ($-0.1683737686$) to $2\times10^{-9}$, the quadrature tolerance.

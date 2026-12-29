# scalar_holonomy_potential_20260929

The holonomy potential $V(\alpha,\Sigma)$ of homogeneous lines in large-$N_f$ scalar QED$_3$ on $H^2\times S^1$: the root $\Sigma(\alpha)$ of the gap equation, the current $F=\partial_\alpha V$, and $\log g_*/N_f$ of the pi-flux saddle along two integration paths.

In the paper: eq. (4.8), $\Sigma_*=-0.1684$ and $\log g_*=0.1617\,N_f$ (also section 1.3, and the estimate $N_f^\star\approx\log2/0.1617=4.29$ of eq. (4.13)); section 4.3, $\partial_\alpha^2V=-0.74$. It also evaluates the QED$_3$ value $\log g=0.2799\,N_f$ of eq. (1.2).

## Files
- `code/holonomy_potential.py` — gap function, current, the two paths for $\log g_*$, and a 201-point tabulation.
- `data/holonomy_potential_numbers.json` — $\Sigma_*=-0.16837377$, $c_*=\log g_*/N_f=0.16170178$ on both paths, $\partial_\alpha F(\tfrac12,\Sigma_*)=-0.73519157$, fermion $\log g/N_f=0.27985639$.
- `data/holonomy_potential_data.npz` — $\Sigma(\alpha)$, $F$ and $V$ on the gap-equation solution for $0\le\alpha\le\tfrac12$ (the critical-point current of figure 7a), and the fermion current.

## Run
From this folder: `python code/holonomy_potential.py` — 6 s, writes both data files.

## Notes
- The first leg of the two-leg path ($\alpha$ at $\Sigma=0$) gives $\log g/N_f=0.066717$ of the tricritical pi-flux line; it is not printed in the paper.

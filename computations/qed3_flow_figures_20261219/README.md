# qed3_flow_figures_20261219

The data of figures 9, 10 and 16(c): the holonomy potential of QED$_3$ and the radial flows of its $\pi$-flux lines, at leading order in $1/N_f$.

In the paper:
- figure 9 (`fig:qed-flows-std`) and figure 10 (`fig:qed-flow-overview`), drawn by `figures/make_qed3_figures.py`; figure 16(c), drawn by `figures/make_hyqed_flowchart.py`.
- section 5.2 and appendix D.1: $\lambda r_s=21.77(1)$ of $L[\pi]$ (`data/qed3_Lpi_continuum.npz`).
- eq. (5.15): $\log g=0.279856\,N_f$ (`data/potentials_checks.json`).

## Method
- `code/potentials.py`: $F_{\rm std}$ of eq. (5.10) and its integral, the surface $2\pi V_k(\alpha)/N_f$ and its minimum $\alpha_{\rm IR}(k)$.
- `code/qed3_solver.py`, `code/compute_flows.py`: Ampère's law on a grid in $x=\log\lambda r$ from the tube at $x=-4$, with the current of each mode from
  transfer matrices and Newton's method. Figure 9 uses $x\le20$, figure 10(b) $x\le26$ (read off at $x=20$), both with $h=\frac18$, modes $|j|\le12$ and two substeps.
- `code/refined_Lpi.py`: $L[\pi]$ again, with the current from ordinary differential equations integrated in continuous $x$, the sum over modes extrapolated in
  $1/K$ and the grid in $h^2$. Figures 9 and 16(c) plot this profile and its $\mathsf C_\pi$ image $L[0]$.

## Files
| File | Content | Producer |
|---|---|---|
| `data/qed3_potentials.npz` | potentials of one flavor, the surface on a $501\times501$ grid, contour levels, $\alpha_{\rm IR}(k)$ | `code/potentials.py` |
| `data/potentials_checks.json` | special values and checks | `code/potentials.py` |
| `data/qed3_fig9_fig16c_flows.npz` | $a_\varphi$ and $F$ of $L[\pi]$, $L[0]$ and the two flows of the unstable line | `code/compute_flows.py --part fig9` |
| `data/qed3_fig10b_flows.npz` | the ten flows of figure 10(b) | `code/compute_flows.py --part fig10b` |
| `data/flows_checks.json` | solver checks, lowest eigenvalues, convergence tables | `code/compute_flows.py` |
| `data/qed3_Lpi_continuum.npz` | continuum profile of $L[\pi]$ and $L[0]$, $\lambda r_s$ | `code/refined_Lpi.py` |

## Run
From `code/`: `python potentials.py` (6 s); `python compute_flows.py --part fig9` (1 min), `fig10b` (3 min), `stability`, `conv` or `all` (20 min);
`python refined_Lpi.py` (1 min, starts from the output of `--part fig9`).

## Checks
- The potential agrees with $\frac14\log2+\frac{7\zeta(3)}{8\pi^2}$ at half flux, with 50-digit polylogarithms and with a direct mode sum.
- The solver reproduces $F_{\rm std}$ and $F_{\rm alt}$ at constant holonomy to $10^{-6}$, and the solver of `qedgn_radial_flows_20261213` to $4\times10^{-7}$.
- With Gauss's law imposed, the lowest eigenvalue is positive for $L[(0)^{N_f/2},(\pi)^{N_f/2}]$, $L[\pm\frac\pi2]$ and the screened saddle of
  $L[(\frac\pi2)^{N_f/2},(-\frac\pi2)^{N_f/2}]$, and negative for the latter line at $a_\varphi=\frac12$.
- $\lambda r_s=21.80$, $21.78$ at $h=\frac18,\frac1{16}$ in `refined_Lpi.py`, and $21.77$ extrapolated.

## Notes
The transfer matrices of `compute_flows.py` converge slowly, like $1/K$, and their substep error grows with $K$: they give $\lambda r_s=21.67$ at the settings of
the figure and an error of at most $1.4\times10^{-3}$ in $a_\varphi$ of $L[\pi]$. The gray curves of figure 9 and the flows of figure 10(b) still come from them.

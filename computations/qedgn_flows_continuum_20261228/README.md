# qedgn_flows_continuum_20261228

The radial flows of Gross-Neveu-QED$_3$ drawn in figures 12(b) and 13, at leading order in $1/N_f$ and extrapolated in the number of modes and in the grid spacing.

In the paper: figure 12(b) (`fig:qedgn-flows`) and the flows of figure 13 (`fig:qedgn-conformal`), drawn by `figures/make_qedgn_figures.py`.

| Flow | Quantity | `qedgn_radial_flows_20261213` | here |
|---|---|---|---|
| $L[\pi]$ with condensate, $\lambda/y^2=10^{-2}$ | peak of $\lvert\Sigma\rvert$ | 0.198 | 0.186 |
| | $\lambda r_s$ | 22.14 | 22.37 |
| $L[\pi]$ with $\Sigma=0$, $\lambda/y^2=10^{-2}$ | $\lambda r_s$ | 21.40 | 21.73 |
| $L[\pi]$ with $\Sigma=0$, $\lambda=y^2$ | $\lambda r_s$ | 21.59 | 21.73 |
| $L[(0)^{N_f/2},(\pi)^{N_f/2}]$ | end value of $\lvert\Sigma\rvert$ | 0.3136 | 0.3136 |
| $L[(\frac\pi2)^{n_+},(-\frac\pi2)^{n_-}]$, $n_-/N_f=\frac14$ | end value of $\lvert\Sigma\rvert$ | 0.2085 | 0.2086 |

The tube is at $y^2\epsilon=e^{-8}$. It is at $\lambda\epsilon=e^{-4}$ in figure 9, which gives $\lambda r_s=21.77$ there.

## Method
Ampère's law, the gap equation and Gauss's law on a grid in $x=\log y^2r$. The sources of each mode come from differential equations integrated in continuous
$x$; the integrand of constant fields is subtracted and its exact sum added back. The sum over modes is extrapolated in $1/K$ and the grid in $h^2$.
The Newton iterations start from the profiles of `qedgn_radial_flows_20261213` and use the classical terms of its `code/radial.py`.

## Files
- `code/flows.py` — one flow at spacing $h$ and $K$ modes; writes `data/NAME_hH_KK.npz`.
- `code/extrapolate.py` — the limit $h\to0$; writes `data/flows_continuum.npz` (keys `NAME_x`, `NAME_Y` with rows $a_\varphi$, $\Sigma$, $U=rA_0$), which the figures use.
- `code/check_sources.py`, `code/check_old_solver.py` — comparison with the solver of `qedgn_radial_flows_20261213`.

## Run
From `code/`: `python flows.py NAME H K` with NAME one of `condensate_0.01`, `screen_0.01`, `screen_1`, `split`, `quarter` (30 s to 7 min); `python extrapolate.py` (seconds).

## Checks
- The gap equation holds at the constant saddle $\Sigma_*=0.3135856$. At $K=12$ the older solver approaches these sources as its substep is refined.
- Peak of the condensate at $h=\frac14$: $0.1863$, $0.1863$, $0.1864$ for $K=12,24,48$; $0.1862$ at $h=\frac18$.
- `python check_old_solver.py 12 SUB`: the older solver gives $0.1979$, $0.1923$, $0.1906$ for 1, 2, 4 substeps.

# sqed_phase_diagram_20261218

The critical mass $m_c$ of the $\pi$-flux line of scalar QED$_3$ at $N_f=\infty$, and the data and script of figure 8. As the
bulk gap $m$ is lowered, the $\mathsf C_\pi$-symmetric line ($\alpha_{\rm IR}=\frac12$) first loses radial stability at $m_c$;
below $m_c$ the stable lines have $\alpha_{\rm IR}<\frac12$ and its image $1-\alpha_{\rm IR}$ (a pitchfork).

In the paper:
- figure 8 (`fig:sqed-phases`): drawn by `code/make_figure.py` from `data/branches.csv` and `data/limits.csv`; the output is the
  printed file.
- section 4.3: $m_c\approx(0.10$–$0.13)/r_s$ (`data/limits.csv`, column `product`: $0.0976$–$0.1333$ over the nine ratios
  $\lambda/\lambda_4=0,0.01,\dots,10^4,\infty$).
- eq. (4.5) and appendix D.1: the continuum radii $\lambda r_s\approx115$ ($1.1\times10^2$) at $\lambda/\lambda_4=0$ and
  $1.4\times10^3$ at $\lambda/\lambda_4=\infty$ (`data/limits.csv`, column `rs`: $114.63$ and $1356.5$; `data/power.csv`: $1371$–$1374$
  with a free power).

## Method
- Units $\lambda=1$, $\rho=\log(\lambda r)$, $u=\lambda/\lambda_4$, $a=a_\varphi$. The auxiliary field is $S=r^2(\sigma-m^2)$, the
  departure from the massive bulk saddle of eq. (4.2), where $m$ is the bulk gap. The no-flux gap equation at the same gap on the
  same lattice is subtracted, which leaves the gradient $-\pi u h e^{-2\rho_i}S_i$ of the local quadratic term of eq. (4.4). At
  $u=\infty$, $S=0$.
- Lattice: spacing $h$ in $\rho$ from the tube at $\rho=-4$ ($a=\frac12$, $\lambda\epsilon=e^{-4}$) to $L=14$ ($22$ for the broken
  branches), $n_\varphi$ angular sites (lattice momentum $[\frac2d\sin\frac{d(j-a)}2]^2$, $d=2\pi/n_\varphi$), matter padding of
  length 5 (6 for $n_\varphi=32,40,64$), inner falloff and outer Dirichlet wall as in `../uv_vortex_line_20261022/code/uv_lattice.py`.
  The scalar determinant is evaluated with tridiagonal inverses at each line momentum $\omega$ (trapezoid rule in $\log\omega$, step
  0.3); its zero-frequency pivots check positivity.
- $m_c$ is the first zero of the lowest eigenvalue of $H_{aa}v=\eta Mv$ on the symmetric saddle, with $M$ the Hessian of the Maxwell
  energy (at $a=\frac12$ the mixed block vanishes by $j\leftrightarrow1-j$). $r_s$ is the radius where the massless screened
  holonomy first reaches $\frac14$, eq. (4.5).
- Continuum limits: fits $A+Bh+Ch^2$ at fixed $n_\varphi h=4.8$, on $n_\varphi=24,32,40,48,64,72,96,192$ at $u=0,\infty$, on
  $24,48,96,192$ at $u=1,100$, and on $24,48,72,96$ otherwise. The quoted spreads add the changes under other fit windows and
  degrees, the aspect $n_\varphi h=7.2$, and the box, padding and quadrature shifts; they are sensitivities, not bounds.
- Broken branches (shading and contours of figure 8): stable lower-holonomy solutions at 29 masses $m/m_c\in[0,0.999]$ for 33 ratios
  at $L=22$, $n_\varphi=24$, $h=0.2$; stability from the Schur complement of the auxiliary block.

## Files
| File | Content | Producer |
|---|---|---|
| `code/radial.py` | determinant, Newton solver, stability tests | — |
| `data/thresholds.csv` | $m_c$, $\lambda r_s$, $m_cr_s$ on every lattice, root brackets, residuals | `code/scan.py` |
| `data/profiles.npz` | per lattice: field grid `_rho`, critical $S$ `_sigma_c`, soft mode `_soft`, massless $S$ and $a$ (`_sigma_0`, `_a_0`), root search `_search` | `code/scan.py` |
| `data/limits.csv` | continuum fits and their spreads (`dmc`, `drs`, `dproduct`) | `code/limits.py` |
| `data/power.csv` | fits $A+Bh^p$ with free $p$ on three lattices | `code/stress.py` |
| `data/spectral.csv` | gap equation and soft-mode curvature from direct oscillator sums | `code/spectral.py` |
| `data/branches.csv` | broken branches: $\alpha_{\rm IR}$, $(\frac12-\alpha_{\rm IR})/\sqrt{1-m/m_c}$, residual, lowest eigenvalue | `code/branches.py` |
| `data/broken.npz` | the broken states, keys `L{outer}_i{index of the ratio}` | `code/branches.py` |
| `data/audit.csv` | contours solved again, charge-conjugation residuals, Hessian checks | `code/audit.py` |
| `figures/sqed_phase_diagram.pdf` | figure 8 | `code/make_figure.py` |

## Run
From this folder (Python with NumPy, SciPy, Numba, Matplotlib; two threads):
```sh
python code/make_figure.py [OUTPUT_FOLDER]   # figure 8 from data/, 3 s
python code/limits.py data                   # refits data/limits.csv from data/thresholds.csv, under 1 s
python code/stress.py data                   # data/power.csv, under 1 s
python code/spectral.py data                 # data/spectral.csv from data/profiles.npz, about 15 min
python code/scan.py out 0                    # all lattices at u = 0 only (omit 0 for all ratios)
python code/scan.py out; python code/branches.py out; python code/limits.py out
python code/stress.py out; python code/spectral.py out; python code/audit.py out
```
`scan.py` and `branches.py` keep one cache file per lattice in `out/` and resume after an interruption; the lattices with
$n_\varphi=192$ dominate their cost. One threshold on the coarse lattice, `threshold(Grid(), 0)` in `code/scan.py`, takes a few
seconds.

## Checks
- All 77 roots change sign between $m_c(1\pm10^{-5})$; the second eigenvalue stays above 0.96; residuals are below $1.2\times10^{-10}$,
  and the massless screened solutions have a positive reduced Hessian.
- Direct sums over the radial oscillator eigenstates (`spectral.py`) reproduce the gap equation, and the soft-mode curvature cancels
  the Maxwell term to $2.3\times10^{-10}$ (relative).
- $L=14\to22$ changes $m_c$ by less than $2\times10^{-13}$ and $r_s$ by less than $3\times10^{-5}$ (relative); padding $5\to8$,
  tube $-4\to-6$ and frequency step $0.3\to0.2$ change the masses by less than $10^{-6}$, $1.1\times10^{-5}$ and $3\times10^{-13}$.
- Fixed-aspect sequences $n_\varphi=48,96,192$: $\lambda r_s=109.42,111.96,113.28$ at $u=0$ and $1074.1,1206.0,1279.9$ at $u=\infty$.
  The linear term is resolved (slopes of $10^3m_c$ in $h$: $0.558,0.550$ at $u=0$), so fits in $h^2$ alone are not used. With a
  free power the $u=\infty$ radius moves to $1371$–$1374$, outside the polynomial spread $1356.5\pm4.9$; hence $\approx1.4\times10^3$.
- Broken branches: $L=18$ and $L=22$ agree in $\alpha_{\rm IR}$ to $1.3\times10^{-6}$ at $m>0$; all 1218 reduced Hessians are
  positive; $(\frac12-\alpha_{\rm IR})/\sqrt{1-m/m_c}$ changes by less than 0.03% between $0.995m_c$ and $0.999m_c$ (a continuous
  pitchfork). Solving again at the 27 marked contour masses gives $|\Delta\alpha_{\rm IR}|<1.9\times10^{-5}$.

## Notes
- Only static, rotationally invariant fluctuations are tested; other saddles and instabilities outside that sector are not excluded.
- The shading, contours and filled symbols of figure 8 are on the lattice $n_\varphi=24$, $h=0.2$; the open symbols are the continuum
  fits at $u=0,1,100,\infty$.

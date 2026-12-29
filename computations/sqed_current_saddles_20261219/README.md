# sqed_current_saddles_20261219

The data of figure 7: the current of scalar QED$_3$ at constant holonomy, and the two screened saddles of the $\pi$-flux line, at $N_f=\infty$.

In the paper:
- figure 7 (`fig:sqed-potential`), drawn by `figures/make_qed3_figures.py`.
- eq. (4.8): $\Sigma_*=-0.168374$, $\log g_*=0.161702\,N_f$, and $\partial_\alpha^2V=-0.735192$ at the saddle (`data/panel_a_summary.json`).
- eq. (4.5): $\lambda r_s=114.63(6)$ at $\lambda/\lambda_4=0$ in the continuum (`data/panels_bc_summary.json`).

## Method
- Panel (a): $F(\alpha)=\partial_\alpha V$ per flavor, with $\Sigma(\alpha)$ from the gap equation (critical) or $\Sigma=0$ (tricritical). The half-flux
  values and the extrema use 30-digit arithmetic, the 401-point curves double precision.
- Panels (b), (c): the radial lattice solver `sqed_phase_diagram_20261218/code/radial.py` at $m=0$, $\lambda/\lambda_4=0$, for the screening and the
  antiscreening saddle independently. Eight lattices from $(h,n_\varphi)=(0.2,24)$ to $(0.025,192)$ at $n_\varphi h=4.8$, and thirteen that vary the
  aspect ratio, box, tube, padding and quadrature. The figure plots the finest lattice; it differs from the continuum
  extrapolation by at most $0.0020$ in (b) and $0.0026$ in (c).

## Files
| File | Content | Producer |
|---|---|---|
| `data/panel_a_curves.npz` | $\alpha$, $\Sigma(\alpha)$, critical and tricritical $F$, values at half flux and at the extrema | `code/compute_panel_a.py` |
| `data/panel_a_summary.json` | the same numbers with their checks | `code/compute_panel_a.py` |
| `data/panels_bc_profiles.npz` | $a_\varphi$, $\Sigma$, $F$ of both saddles: coarsest (`base_`), finest (`fine_`), continuum (`cont_`) | `code/compute_panels_bc.py` |
| `data/panels_bc_convergence.csv` | $\lambda r_s$, peak of the current, residuals and lowest eigenvalue on every lattice | `code/compute_panels_bc.py` |
| `data/panels_bc_summary.json` | extrapolations, controls, checks | `code/compute_panels_bc.py` |

## Run
`python code/compute_all.py` computes everything in about 2 min (one minute per script).

## Checks
- Panel (a): 30 against 40 digits; direct proper-time integration ($G$ to $6\times10^{-12}$, $F$ to $10^{-16}$); a digamma series for the gap equation;
  $\log g_*$ along two paths; the closed form $(1-2\alpha)^2\tan(\pi\alpha)/8$ of the tricritical curve.
- Panels (b), (c): the two saddles are $\mathsf C_\pi$ images to $10^{-9}$; the scaling identity $\Delta E_{\rm scalars}/E_{\rm Maxwell}=-2$ holds to
  $6\times10^{-5}$; the cloud flux is $\mp\frac12$; the lowest eigenvalue of the reduced Hessian is positive; the aspect ratio $n_\varphi h=7.2$ gives $\lambda r_s=114.63$–$114.64$.

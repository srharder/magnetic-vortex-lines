# qed3_lifting_hyqed_condensate_20261219

The data of figure 11(a), $\Delta\log g$ of the current-free lines of QED$_3$ at $\mathcal O(N_f^0)$, and of figure 16(b), the condensate of the paired lines of Higgs-Yukawa-QED$_3$.

In the paper:
- figure 11(a) (`fig:qed-stability`), drawn by `figures/make_qed3_figures.py`. Panel (b) uses `qedgn_endpoints_20261213/data/A`.
- figure 16(b) (`fig:hyqed-flowchart`), drawn by `figures/make_hyqed_flowchart.py`.

## Method
- Figure 11(a): $\Delta\log g=2\pi[V_1(s_1^2,s_2)-V_1(0,0)]$ and the stability line $s_2=0.235960+1.134914\,s_1^2$, from the photon kernels of
  `qed3_v1_audit_20261218/code` with angular momentum and momentum up to 72 and the leading tail added.
- Figure 16(b): the gap equation for $s(r)$ at $a_\varphi=\frac12$, with $s=0$ at the tube $y^2\epsilon=e^{-8}$, for $\lambda_4/y^2=0,1,10$, with the solver
  `hyqed_split_flows_20261213/code/nambu_riccati_split.py` at $h=\frac18$, $K=14$.

## Files
| File | Content | Producer |
|---|---|---|
| `data/fig11a_surface.npz` | $\Delta\log g$ on a mesh fitted to the stable region, and on a $101\times101$ grid; the stability line | `code/compute_fig11a.py` |
| `data/fig11a_checks.json` | cutoff extrapolations at 13 points, comparison with the older surfaces | `code/compute_fig11a.py` |
| `data/fig16b_profiles.npz` | $s$ against $\log y^2r$ for the four lines, a coarser grid, and the second solver | `code/compute_fig16b.py` |
| `data/fig16b_checks.json` | convergence and checks | `code/compute_fig16b.py` |

## Run
From `code/`: `python compute_fig11a.py` (12 s), `python compute_fig16b.py` (7 min).

## Checks
- Figure 11(a): agrees with `qed3_orbit_space_20261007` to $3\times10^{-5}$ in $\Delta\log g$ and with `qed3_v1_audit_20261218` to $2\times10^{-12}$; cutoff
  errors at the test points are below $10^{-6}$.
- Figure 16(b): a second solver (`bdg_split.py`) at $\lambda_4=0$ agrees to $0.005$ in $s$, which we take as the error of that curve. The estimated errors at
  $\lambda_4/y^2=1$ and $10$ are $0.0015$ and $0.0006$. The profiles do not depend on $\lambda$: with the gauge field dynamical, $a_\varphi$ stays at $\frac12$ and $s$ at
  $\lambda/y^2=0.1$ and $10$ agrees to $10^{-12}$. The normal line $L[\frac\pi2]$ has $s=0$.

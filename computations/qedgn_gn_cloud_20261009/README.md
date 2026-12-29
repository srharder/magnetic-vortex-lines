# qedgn_gn_cloud_20261009

Leading-order potential $V(\alpha,\Sigma)$ and gap function $G=\partial_\Sigma V$ of Gross-Neveu-QED3 on $H^2\times S^1$ for a condensate $\sigma=\Sigma/r$, the roots of the gap equation at $\pi$-flux for every fraction $f=n_-/N_f$ of alternate flavors, and the $\ell=0$ kernel of $\sigma$ on these lines.

In the paper: section 6.3 (Conformal Lines at Large $N_f$): $\log g=0.2799\,N_f$ at $(\alpha,\Sigma)=(\frac12,0)$ in eq. (6.6) (also eq. (1.2) and table 1); $\Sigma_*=\mp0.3136$ and $\log g=0.1022\,N_f$ in eq. (6.8) (also table 1); appendix D.2: $2\pi\Delta V=-0.177681$ of the homogeneous saddle; $K_\sigma(0)=0.44097$ (appendix C.3) as an independent check of `qedgn_stability_20261009`.

## Files
- `code/qedgn_core.py` — $V$, $G$, the current and their closed forms (digamma channel sums, zeta-regularized).
- `code/saddles.py` — roots of the gap equation at half flux ($f\in[0,1]$) and zero holonomy, $\log g$, $V''$, defect dimensions, integer configurations $(N_f,n_+,n_-)$; tables of $V$, $G$.
- `code/validate.py` — ten checks of `qedgn_core.py`: $-F_{S^3}$, flat-space limit, closed form of $\log g(\frac12,0)$, position space, large $|\Sigma|$, proper-time regularization, AdS$_2$ propagators.
- `code/kernel_sigma.py` — $\ell=0$ kernel of $\sigma$ on the lines with a condensate; its zeros are defect dimensions.
- `code/collect_results.py` — collects the main numbers into `data/results_qedgn_gn_cloud_20261009.json`.
- `data/saddles.json`, `data/saddle_curve.csv` — roots, $\log g/N_f$, $V''$ and dimensions versus $f$.
- `data/tables_V_G.npz`, `data/table_V_G_alpha0.csv`, `data/table_V_G_half.csv` — $V$ and $G$ on grids of $\Sigma$ (read by `qedgn_radial_flows_20261213` and `qedgn_potentials_20261213`).
- `data/validation.json`, `data/kernel_sigma.json`, `data/results_qedgn_gn_cloud_20261009.json` — script outputs.

## Run
From this folder:
- `python code/validate.py` — 2 s, writes `data/validation.json`; prints $2\pi[V(\frac12,0)-V(0,0)]=0.27985639$.
- `python code/saddles.py` — about 5 min, writes `saddles.json`, `saddle_curve.csv` and the tables ($\Sigma_*=-0.31358558$, $\log g/N_f=0.10217573$ at $f=0$).
- `python code/kernel_sigma.py` — 1–2 min, needs `saddles.json` and `saddle_curve.csv`.
- `python code/collect_results.py` — under 1 s.

## Notes
- In the code $c=\Sigma=r\sigma$, the boundary condition of the singular mode is $s=\pm1$, and $\log g/N_f=2\pi[V(\alpha,c)-V(0,0)]$.
- `saddles.json` also lists $N_f=2$: $\log g=0.2044$ ($n_+=2$, $\Sigma=\Sigma_*$) and $0.5597$ ($n_+=n_-=1$, $\Sigma=0$) and the neutral bilinear $1+2|\Sigma_*|=1.627$, numerically the values of eqs. (7.18)–(7.19); those are computed in the Higgs-Yukawa-QED3 folders.
- `saddles.py` and `kernel_sigma.py` were not rerun for this release; `validate.py` and the root $\Sigma_*$, $\log g$ and $2\pi\Delta V$ from `qedgn_core.py` were.

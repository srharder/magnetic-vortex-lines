# hyqed_misc_flows_20261213

Leading-order radial flows of Higgs-Yukawa-QED3 at the critical point (units $y^2=1$, $x=\log y^2r$), with a 4-component
Nambu-Dirac Riccati solver for the coupled fields $(a,s,U)$.

In the paper:
- Section 7.3: "the gap equation only has a root for $w=1$" — the conformal gap function $g_c(d)$ for relative winding
  $c=w-1\neq0$ has no root (`hy8_conformal_gap.py`), and condensates with $c=\pm1,\pm2$ started in an island decay
  (`hy8_island_flows.py`).
- Table 4, row $L_e$, $L_m$: "the condensate forms near $y^2r\sim1$ and settles to $s_0$" — the flow from the tube in
  check 5 of `test_nambu_riccati.py`.
- Table 4, normal lines: $\Phi=0$ stays stable along the screening flow of $L[\pi]$ (`hy1_screening_stability.py`).
- Section 7.2: "for $\lambda\ll y^2$ [the condensate] forms first, while for $\lambda\gg y^2$ the holonomy screens as in
  QED3 unless the pairs are split by nearly $\pi$" — the all-split T- and C-family lines (`hy2_tfamily.py`,
  `hy2_cfamily.py`).

## Files
- `code/nambu_riccati.py` — the radial solver (`NambuGrid`, `NambuFine`), flavor charge, zero-energy reflection matrix.
- `code/test_nambu_riccati.py` — six checks of the solver (against `scipy.linalg.expm`, the conformal kernels,
  `hy8_conformal_gap.py`, `../qedgn_radial_flows_20261213/code/radial.py`, the flow from the tube, variational symmetry).
- `code/hy8_conformal_gap.py` — $g_c(d)$ for $1\le|c|\le10$ (digamma sum, spectral integral, `adar_piflux`) →
  `data/hy8_conformal_gap_c1_to_10.json`.
- `code/hy8_island_flows.py` — flows from a Higgs island with $c=\pm1,\pm2$ at frozen holonomy $\frac12$ →
  `data/hy8_island_flows.json`, `data/hy8_island_profiles.npz`.
- `code/hy1_screening_stability.py` — pairing Hessians along the screening flow of $L[\pi]$ (profiles from
  `../qedgn_radial_flows_20261213/data/profiles/`) for $\lambda/y^2=10^{-2},1,10^2$ and $w=1,0,-1,2$ →
  `data/hy1_screening_stability.json`.
- `code/hy2_tfamily.py` — $L[(\frac\pi2)^N,(-\frac\pi2)^N]$ with dynamical holonomy and pairing →
  `data/hy2_tfamily.json`, `data/hy2_tfamily_profiles.npz`.
- `code/hy2_cfamily.py` — $L[(\theta)^N,(\pi-\theta)^N]$ for $\theta=0^\circ$-$40^\circ$ and $60^\circ$ →
  `data/hy2_cfamily.json`, `data/hy2_cfamily_profiles.npz`.

## Run
From the repository root, `python computations/hyqed_misc_flows_20261213/code/<script>.py`. Runtimes (2 cores):
`hy8_conformal_gap.py` 4 s, `test_nambu_riccati.py` 8 s, `hy8_island_flows.py` 2.5 min, `hy1_screening_stability.py`
14 min, `hy2_cfamily.py` 14 min, `hy2_tfamily.py` 25 min. `nambu_riccati.py` needs Numba.

## Results and notes
- $g_c(d)>0$ for all $c\neq0$: its minima are 1.3655, 2.1982, 3.0362 for $|c|=2,3,4$.
- The flow from the tube peaks at $s=0.460$, reaches half its peak at $y^2r=0.80$, and ends at $s=0.3136=s_0$.
- T-family: the condensate forms for $\lambda/y^2<0.469$; for larger $\lambda$ the holonomy screens first. The paired
  and screened flows coexist up to $\lambda/y^2=12.36$, and their energies cross near $\lambda/y^2\approx1.6$
  (bracketed in $[1,2]$). The barrier between them is found at $\lambda/y^2=10$ only.
- C-family: unstable to $\Phi$ below $\theta=48.4^\circ$. In $\theta\in(40^\circ,48.4^\circ)$ the condensate forms only
  at $y^2r\gtrsim10^6$ and the nonlinear flow is not computed.
- Holonomy is frozen in the island flows; the island flows with dynamical holonomy are not computed.

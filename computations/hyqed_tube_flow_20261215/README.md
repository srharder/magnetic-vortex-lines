# hyqed_tube_flow_20261215

Radial saddle-point equations of Higgs-Yukawa-QED$_3$ (leading order in $1/N$, critical point, $y^2=1$) with the tube that defines
a paired line included: from the edge $r_1$ of the centre, where the Yukawa partners have normal boundary conditions with phases
$\pi\mp\Delta\theta/2$, through a well $-(V_0/\epsilon^2)|\Phi|^2$ for $r_1<r<\epsilon$, to the infrared. Nothing is imposed at $r=\epsilon$.

In the paper:
- Appendix C.2, last paragraph: with the well included the holonomy stays $\frac12$ and $s(r)$ settles to $s_0=0.3136$ independently
  of $\epsilon$, $\lambda_4$ and the depth of the well (`production.json`); small condensates (`condensate_size_*.json`,
  `condensate_from_below.json`).
- Appendix D.1, last sentence: the independent staggered-lattice solution agrees with the profile $s(r)$ up to $0.016$, $0.004$ and
  $0.001$ for field spacings $\frac14$, $\frac18$, $\frac1{16}$ (`check_lattice_refined.json`: largest differences 0.01555, 0.00374, 0.00110).

## Files
- `code/tube_flow.py` — the solver with the tube (extends `NambuFine` of `../hyqed_split_flows_20261213/code/nambu_riccati_split.py`).
- `code/production.py` — 32 runs: $\Delta\theta$ from $0$ to $180^\circ$, $V_0=2,6,15$, $\lambda_4/y^2=0.2,1,10$, $y^2\epsilon=e^{-4},e^{-8},e^{-12}$,
  holonomy frozen or free ($\lambda/y^2=0.1$ to $100$). → `data/production.json`.
- `code/check_lattice.py`, `code/check_lattice_refined.py` — the second solution on the staggered lattice of
  `../hyqed_split_flows_20261213/code/bdg_split.py`, which shares no code with the Riccati solver. → `data/check_lattice*.json`.
- `code/condensate_size.py`, `code/condensate_from_below.py` — the condensate $s(\epsilon)$ prescribed and lowered (or raised from $10^{-5}$),
  the depth of the well solved for. → `data/condensate_size_{free,frozen}.json`, `data/condensate_from_below.json`.

## Run
From `code/`, e.g. `python production.py`. Each run takes 0.5–2.5 min on one core; the scripts use 5–6 processes, so
`production.py` takes about 10 min and the condensate scans longer. The h = 1/4 comparison of `check_lattice_refined.py` alone takes about 2.5 min.

## Results and notes
- In every run with $\Delta\theta\neq0$ the profile ends at $s=0.3136$ with holonomy $\frac12$ (deviation at most $1.4\times10^{-4}$ when it is
  free) and the normal reflection $|W|\to0$ (largest $8.7\times10^{-4}$, still falling, for a weak well at $\Delta\theta=15^\circ$).
- With $\Delta\theta=0$ (a tube that preserves $SO(2N)$) the holonomy screens and $|W|=1$: the line is not paired.
- Small condensates: at $\Delta\theta=180^\circ$ the line ends paired for every condensate followed (down to $10^{-5}$), also without the well.
  At smaller $\Delta\theta$ there is a threshold, which depends on $\lambda/y^2$; only $\lambda=y^2$ was computed.
- The residuals are at most $10^{-8}$, except $\Delta\theta=0$ with free holonomy and $\lambda/y^2=1,10$ ($2\times10^{-8}$, $6\times10^{-8}$).
- Leading order in $1/N$ only. The second variation around the profile with the tube was not computed.

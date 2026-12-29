# hyqed_island_cores_20261213

Free fermions in a fixed background (no $1/N$ expansion): the flow of the reflection matrix $R$ of eq. (7.6) through
microscopic cores ("islands") of Higgs-Yukawa-QED3 lines, and the charges and classes of their endpoints from the
singular channel on the pierced sphere.

In the paper:
- Appendix C.1: without pairing a core ends on a normal boundary condition, "checked numerically on random cores";
  a condensate that winds once plus a mass that splits $\psi_j$ from $\psi_{N+j}$ gives the paired condition (Stage A).
- Section 7.1.2: the levels $\kappa_j$ of eqs. (7.13), (7.14) and the endpoint classes $(q_e,q_m)$ of eq. (7.4) for
  normal, split and $\mathsf D$-image lines with Wilson dressing (Stage B); the $\eta$-invariant against eq. (5.6).

## Files
- `code/flowlib.py` — Riccati flow of $R$ through a core at zero and finite energy, and the radial Bogoliubov rows as an
  independent check.
- `code/stage_a_islands.py` — Riccati flow against the radial rows on random cores; winding-one islands with and without
  a split, 20 random $SO(2N)$-invariant cores and 20 random $U(N)$-breaking perturbations, for $N_f=2,4,6$ →
  `data/stage_a_islands.json` (log `data/stage_a_log.txt`).
- `code/stage_a_beta.py` — the split angle $\beta\neq\frac\pi4$: $\|W\|$ and $\kappa_j$ → `data/stage_a_beta.json`.
- `code/stage_b_sphere.py` — the singular channel on the sphere pierced at $q_\mathcal M=\frac12$: levels, $\eta$, zero
  modes, and a smooth cap as the tube → `data/stage_b_sphere.json` (log `data/stage_b_log.txt`).
- `code/stage_b_eta.py` — $\eta(\theta')$ extrapolated in the cutoff → `data/stage_b_eta.json` (log `data/stage_b_eta_log.txt`).
- `code/stage_b_classes.py` — endpoint charges $(q_a,q_j,q_\mathcal M)$ and classes $(q_e,q_m)$ mod 1 for $N=1,\dots,4$,
  $n_W\in\{0,\pm\frac12,\pm1\}$, $q_\mathcal M=\pm\frac12$ → `data/stage_b_classes.json`.

## Run
From this folder or the repository root: `python code/<script>.py`. `stage_a_islands.py` takes 11 min,
`stage_b_eta.py` and `stage_b_sphere.py` more than 1.5 min, `stage_a_beta.py` 5 s, `stage_b_classes.py` 8 s.

## Results and notes
- The Riccati flow agrees with the radial rows to $4\times10^{-12}$ on random cores. The random $SO(2N)$-invariant cores
  give $V=0$ (normal) to $2\times10^{-12}$.
- $\|W\|=[1+\sin^2(2\beta)\sinh^2(2I)]^{-1/2}$ with $I=\int|\Delta|dr$, to $10^{-16}$. $\kappa_j$ at the edge of the island
  reaches $\frac12$ only as $I\to\infty$ (0.4843 at $I=3$, $\beta=0.05$).
- $\eta(\theta')=1-\theta'/\pi$ to $1.5\times10^{-3}$ after extrapolation (residual from a $\delta\log\delta$ tail).
- Every endpoint state allowed by Gauss's law gives the same $(q_e,q_m)$ mod 1 for a given line.
- The smooth cap gives $\theta'=\pi$, i.e. $L[\pi]$. A potential that overlaps the flux in the cap gives only a partial
  rotation (0.64 instead of 0.785 at $\int A_0=\pi/8$); the full rotation $2\int A_0$ of appendix C.1 needs the potential
  where the flux is complete. The classes do not depend on this.
- Reading $\kappa_j(r)$ as the $q_j$ charge inside $r$ (Friedel sum rule) is not checked here.

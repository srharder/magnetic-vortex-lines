# kondo_photon_20261215

Dimensions of the lowest flavor-singlet line operators carried by the photon on the balanced $\pi$-flux line
$L[(0)^{N_f/2},(\pi)^{N_f/2}]$ of QED3 at leading order in $1/N_f$: the zeros of its holonomy and electric kernels at
circle momentum 0, continued to imaginary $\nu = iy$, $\hat\Delta = \frac12 + y$.

In the paper:
- Section 5.2: the lowest holonomy operator of $L_k$ at $\pi$-flux, $\hat\Delta = 1.307$ (holonomy kernel zero).
- Section 7.3.2: the line operators of the topological Kondo line that preserve $SO(2N)$ are irrelevant (lowest
  $\hat\Delta = 1.307$, holonomy, and $1.871$, electric). This uses that the photon kernels of the Kondo line are those
  of the balanced line; that equality was checked by a separate computation that is not included.

## Files
- `code/step3_line_operators.py` — the two kernels on a grid of $\hat\Delta$ and their zeros.
- `code/common.py` — paths and the output writer.
- `data/step3_line_operators.json` — kernels and zeros (holonomy 1.3070863, electric 1.8713246).

Uses `../qed3_orbit_space_20261007/code/old/ell_kernels.py` (the leading-order kernels of QED3 on $H^2\times S^1$).

## Run
From `code/`: `python step3_line_operators.py` — about 1 s; prints the kernels and the zeros and rewrites
`data/step3_line_operators.json`.

## Notes
- Leading order in $1/N_f$ only.

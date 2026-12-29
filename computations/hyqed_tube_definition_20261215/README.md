# hyqed_tube_definition_20261215

The boundary condition that a tube with flux $\pi$ and a condensate winding once imposes on one Yukawa pair outside it, at zero
energy, from the four radial Dirac equations integrated from $r=0$ to the wall. The centre carries the mass $m_3$ that separates the
phases of the partners.

In the paper: appendix C.2, eq. (C.5) (`eq:app-tube-wall`) and the statements after it: with different phases at the centre the normal
reflection is $|W|=1/\cosh 2\varrho$ in the limit of a large mass and the tube imposes the paired boundary condition; without the mass
the second term vanishes ($V=0$).

## Files
- `code/tube_reflection.py` — layered tube (20 cases) compared with the closed form, and a smooth tube in which the flux, condensate and
  mass overlap.
- `data/tube_reflection.json` — $|W|$, $|V|$ for every case and the largest deviation from the formula.

## Run
From `code/`: `python tube_reflection.py` — about 1 s.

## Results and notes
- Layered tube: agrees with the formula to $8.5\times10^{-13}$. Without the mass $V=0$; with $m_3r_1=10$ and $\varrho=3$, $|W|=0.0050$.
- Smooth tube: $V=0$ without the mass; $|W|$ falls from 0.30 to 0.0012 as the condensate grows with the mass, so the layers are not essential.
- Free fermions in a fixed background; the charge $q_j=\frac12{\rm sgn}(m_j)$ of the tube is not computed here.

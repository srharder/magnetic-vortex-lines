# hyqed_tube_prescription_20261216

The tube that defines the paired lines $L_e$ and $L_m$ of Higgs-Yukawa-QED3: free fermions in a fixed background (masses
$\pm m_j$ in a core of radius $r_1$, the flux $\pi$ at $r_1$, a condensate winding once for $r_1<r<\epsilon$).

In the paper: appendix C.1 and C.2.
- The charge of the tube on the sphere around an endpoint, $q_j=\frac12{\rm sgn}(m_j)$ ("as we have confirmed numerically"),
  which with Gauss's law gives eq. (C.6) and the classes of eq. (7.8): $L_m$ for $m_1\cdots m_N>0$, $L_e$ for $m_1\cdots m_N<0$.
- The boundary condition at the wall of the tube against the closed formula eq. (C.5).
- The sign in eq. (C.2), $\theta=\pi+2\arctan(I_1/I_0)$, for one flavor with a mass in the core.

## Files
- `code/class_of_the_tube.py` — (1) levels of the Nambu operator of one Yukawa pair on the pierced sphere and the regularized
  charge $q_j$ for $m_j=\pm4,\pm12$ at three cutoffs; (2) the four radial equations through the condensate against (C.5)
  for five masses and three condensate strengths; (3) the phase $\theta$ of one flavor with a mass in the core.
  Writes `data/class_of_the_tube.json`; its printed output is `data/run_log.txt`.
- `code/sign_of_theta.py` — the sign in (C.2) from the one-point function $4\pi^2r^2\langle i\bar\psi\psi\rangle$ and from the
  flow with a tail $\Sigma/r$. Writes `data/sign_of_theta.json`; printed output in `data/sign_of_theta_log.txt`.

## Run
From this folder: `python code/class_of_the_tube.py` (40 s) and `python code/sign_of_theta.py` (more than 1.5 min).

## Notes
- For $m_j=\pm4$ the charge with the outer mode empty is $-0.107,-0.051,-0.029$ at cutoffs 8, 12, 16 (limit 0) and
  $-0.893,-0.949,-0.971$ for $m_j=-4$ (limit $-1$): the tube contributes $\frac12{\rm sgn}(m_j)$. For $m_j=\pm12$ the
  mass is comparable to the cutoffs and the numbers are not converged; they are not used.
- The wall formula agrees with the direct solution to $6\times10^{-12}$; the phase of $V$ differs by a constant factor
  $i$, a choice of origin of the angle $\vartheta$.
- In `class_of_the_tube.py` part 3, $\chi_+$ is the outgoing wave, which gives $\theta=\pi-2\arctan(I_1/I_0)$; with the
  incoming wave, the convention of the paper, the sign is that of (C.2). `sign_of_theta.py` checks this convention.
- That smooth or overlapping profiles give the same lines is argued (the zero modes stay lifted and the charge is
  quantized), not scanned.

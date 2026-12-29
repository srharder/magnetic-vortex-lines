# animations

Four animations of results of the paper. Every one is drawn from the stored data of `computations/`, at leading order in $1/N_f$.
None of them is an evolution in time: in the first three the animation parameter is the distance $r$ from the line (the scale of the
renormalization group flow), and in the fourth the motion only shows the direction of the flux.

| File | Shows | Data | Figure of the paper |
|---|---|---|---|
| `flux_screening.gif` | the lines $L[\pi]$, $L[(0)^{N_f/2},(\pi)^{N_f/2}]$ and $L[0]$ of QED$_3$ | `qed3_flow_figures_20261219` | 9 |
| `symmetry_breaking.gif` | the two screened saddles of the $\pi$-flux line of scalar QED$_3$, $\lambda/\lambda_4=0$ | `sqed_current_saddles_20261219` | 7 |
| `condensate.gif` | flows of Gross-Neveu-QED$_3$ in the plane of holonomy and condensate | `qedgn_potentials_20261213`, `qedgn_flows_continuum_20261228` | 12, 13 |
| `half_monopole.gif` | the endpoint of $L[\pm\frac\pi2]$ in QED$_3$ and the unit monopole | `qedgn_endpoints_20261213` | 11(b) |

## How to read them
- **Disks.** The plane around the line, with $\log r$ as the radial coordinate; the black dot is the tube, with its flux pointing at the viewer. Violet
  is the flux within $r$, teal the condensate. The number of moving dots is proportional to the computed current $F[r]$, and they turn in its
  direction; their speed has no meaning. In the balanced line each half of the flavors carries the current of half a flux quantum, and the two cancel.
- **`symmetry_breaking.gif`.** The hill is $\log g$ of the homogeneous configurations at the critical point. The ball marks the holonomy of the saddle at the scale $r$;
  its height is read off the hill.
- **`condensate.gif`.** The surface is $\log g$ of the lines with only standard flavors. Teal: $L[(0)^{N_f/2},(\pi)^{N_f/2}]$, which ends on $L[\frac\pi2]$ or
  $L[-\frac\pi2]$. Red: $L[\pi]$ at $\lambda/y^2=1$, which screens without a condensate, and at $\lambda/y^2=10^{-2}$, where a condensate forms first and then
  decays slowly (it has not vanished at the end of the animation). The disk shows the teal flow.
- **`half_monopole.gif`.** Every ray carries the same flux, so the density of rays is the computed flux density on the sphere. The endpoint has magnetic charge
  $\pm\frac12$; one sign is shown.

## Run
`python make_flux_screening.py`, `make_symmetry_breaking.py`, `make_condensate.py`, `make_half_monopole.py` (5 to 15 s each, output folder as an optional
argument; needs ffmpeg). `python check_animations.py` compares what is drawn with the numbers of the paper and the directions of the currents with Ampère's law.

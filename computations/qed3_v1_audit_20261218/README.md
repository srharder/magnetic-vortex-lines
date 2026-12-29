# qed3_v1_audit_20261218

An independent computation of the photon determinant of QED$_3$ at $\pi$-flux on $H^2\times S^1$ (the function $V_1-V_{1,0}$ of
eq. (5.19)) and of the $1/N_f$ coefficients of section 5.3 that follow from it, and a diagrammatic computation of two
$\mathcal O(1/N)$ coefficients of Higgs-Yukawa-QED$_3$. The code shares nothing with `qed3_orbit_space_20261007`; its stored tables
(`../qed3_orbit_space_20261007/data/data/`) are read only for the comparisons in `assess.py` and `controls.py`.

In the paper:
- section 5.3: $1-2.61/N_f$, $1-0.91/N_f$ and $1+2.90/N_f$, with coefficients $-2.609874(4)$, $-0.9113458(2)$, $+2.902601(4)$
  (`data/comparison.json`: `adj`, `block`, `C`); the angle $29.06^\circ$ ($29.0620950^\circ$), and $K_{\rm std}(0)=0.23596$ and $1.13491$
  of eq. (5.18) (`data/joint.json`: `angle`, `zero`, `slope`).
- appendix C.3: $K_{\mathcal E}(0)=0.35711$ and $K_\sigma(0)=0.44097$ (`data/joint.json`: `zero`).
- section 7.3.1: the endpoint of the Wilson line $W_1$, $1-14/(3\pi^2N)$; section 7.4: the bilinear $2-16/(3\pi^2N)$, as in
  eq. (10.18) of Dumitrescu, Niro and Thorngren, arXiv:2602.23420 (`data/diagrams.json`: `endpoint_per_Nf` $=-28/3$ and
  `bilinear_per_Nf` $=-32/3$ in units of $1/(\pi^2N_f)$, $N_f=2N$).

## Method
- The photon matrix is $2\pi$ times the one-flavor polarization, as after eq. (C.7). The radial channel functions are built from
  Legendre functions of the second kind; the half-odd-integer vacuum channel sums are subtracted from the integer $\pi$-flux sums, and
  an Euler transform completes the alternating outer wings. The spherical transform is that of eq. (C.8).
- With $x=s_1^2$, $y=s_2$ of eq. (5.16) and $\lambda=p^2+\frac14$, the relative principal determinant is
  $1+xM^2/(B\lambda E)-y\,\delta_{\ell0}/(B\cosh\pi p)$, with $B$ the circle kernel, $E$ the coexact kernel and $iM s_1$ the mixing in the
  gauge of eq. (B.6). Its logarithm is integrated with the measure of eq. (B.5) under a joint cutoff $p^2+\ell^2\le R^2$, together
  with the harmonic term $\log(1+xG^2/H^2)/(4\pi)$ for each spin $\ell>0$. The result is extrapolated in $1/R$ with the known leading
  tail $32/(\pi^5R)$.
- The dimension coefficients are $8\pi$ times the directional derivatives of $f=V_1-V_{1,0}$ along $(-1,-1)$, $(0,1)$ and $(1,1)$ in
  $(x,y)$.
- `diagrams.py` computes the logarithms of the Wilson-line endpoint and of the charge-two bilinear in the Nambu basis of eq. (C.1)
  with a general gauge parameter $\zeta$ and checks that $\zeta$ cancels.

## Files
| File | Content | Producer |
|---|---|---|
| `code/bubbles.py` | Dirac sums and Hodge projections of the kernels | — |
| `code/integrate.py`, `code/run.sh` | traces with the joint cutoff, vacuum subtraction, parameter sets | — |
| `data/joint.json` | main run: cutoffs $R=6,\dots,72$, kernels at $p=0$, angle, Ward and normalization checks | `run.sh` |
| `data/fine.json`, `channel.json`, `grid.json`, `offset.json` | variations: direct circle projection, shorter angular sum, lower order, shifted cutoff | `run.sh` |
| `data/comparison.json` | extrapolated values, their sensitivities, and the differences from `qed3_orbit_space_20261007` | `code/assess.py` |
| `data/controls.json`, `data/triangle.npz` | smooth-cutoff check of the vacuum offset; $f$, $\partial_xf$, $\partial_yf$ on the stable triangle | `code/controls.py` |
| `data/diagrams.json` | the two $\mathcal O(1/N)$ coefficients and the $\zeta$-independence | `code/diagrams.py` |
| `code/verify.py` | regression checks of all stored files | — |

## Run
From `code/`, with two threads (`export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`):
```sh
sh run.sh            # the five kernel runs (long; PYTHON=... selects the interpreter)
python assess.py     # data/comparison.json
python controls.py   # data/controls.json, data/triangle.npz
python diagrams.py   # data/diagrams.json
python verify.py     # checks the stored files
```

## Checks
- At $p=i/2$ the three constant kernels equal $(1/(2\pi),1/\pi,1/\pi)$ to $4\times10^{-10}$ in all runs; the Ward residual is below
  $1.3\times10^{-10}$; at $p\simeq64$ the kernels approach their flat-space limits to $6\times10^{-5}$.
- The uniform-minus-balanced value at $R=48,60,72$ is $0.109207036$, $0.109206963$, $0.109206930$, extrapolated $0.10920689(30)$; the
  balanced-minus-trivial offset is $0.00049377(50)$, and a smooth taper gives $0.000493765$–$0.000493771$.
- All 2507 stable nodes of the triangle agree with the mask of `qed3_orbit_space_20261007`; changing the spectral radius and the
  momentum order changes $f$ and its derivatives by at most $1.34\times10^{-7}$. On the mesh, $f$ and its derivatives differ from
  the stored ones of `qed3_orbit_space_20261007` by at most $1.4\times10^{-5}$.
- In `diagrams.py` the gauge parameter cancels in the endpoint logarithm $56/3$ and in the bilinear $-32/3$ (units $1/(\pi^2N_f)$).

## Notes
- The quoted uncertainties are sensitivities to the numerical parameters; they do not bound common systematic errors. Higher orders
  in $1/N_f$ are not computed.

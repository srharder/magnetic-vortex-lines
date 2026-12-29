# paper_numbers_check_20261218

Scripts for printed numbers that had no script of their own: a holonomy dimension and an endpoint of QED$_3$ at $\alpha_k=0.3$, the
paired-line kernels, the cutoff fits of appendix D.2, the screening radius of appendix D.1, and the halon fits of appendix E. In
QED$_3$, $N_f$ counts two-component flavors; in Higgs-Yukawa-QED$_3$, $N_f=2N$.

In the paper:
- section 5.2: $\hat\Delta=1.205$ at $\alpha_k=0.3$ and $1.307$ at $\pi$-flux, the first zero of the holonomy kernel continued to
  $p=iy$, $\hat\Delta=\frac12+y$ (`holonomy.py`: $1.204619766$, $1.307086254$).
- section 5.3: the endpoint $0.0449\,N_f$ of $L_k$ at $\alpha_k=0.3$ (eq. (3.14) on the pierced sphere; `endpoint.py`: $0.045056$,
  $0.044968$, $0.044934$, $0.044915$ per flavor for $P=6,10,14,18$ functions; `profile_limit.py`: limits $0.04484$–$0.04492$).
- appendix C.4: the holonomy and amplitude kernels $0.1558$ and $0.1278$ of the paired lines at $p=0$ (`paired.py`: $0.15584410$,
  $0.12775816$), from the Nambu sums of `src/adar_piflux/hyqed_paired.py`.
- appendix D.2: all 32 entries of eq. (D.4) with the cubic fit in $1/\Lambda$ (the quadratic fit and the primitive regulator give the
  same rounded table); $1.4\times10^{-5}$ for $\Lambda\,16\to32$ and $P\,6\to8$ on the endpoint of $L_e$ (`cutoffs.py`, `shift`).
- eq. (7.20): $0.24376\,N$, twice the mirror energy per $N_f$ ($0.24376373$; `cutoffs.py`, `per_N`).
- eq. (4.5), appendix D.1: $\lambda r_s\approx115$ at $\lambda/\lambda_4=0$ (`radius.py`).
- table 3, appendix E: $g=1.46(3)$, $\Delta_{\rm end}=0.068(4)$, $\hat\Delta(S^\pm)=0.138(12)$, $\hat\Delta(S^z)=0.52(5)$, and
  $g=1.324$ at $N_{\rm orb}=13$, $h=1$ in eq. (E.1) (`halon.py`).

## Files
| File | Content | Producer |
|---|---|---|
| `data/holonomy.json` | first zero of the continued holonomy kernel at $\alpha_k=0.5,0.3$, three resolutions | `code/holonomy.py` |
| `data/endpoint.json` | Jacobi profiles, regulated energies, charge and levels of the endpoint at $\alpha_k=0.3$ (and $0.25$, $0.5$) | `code/endpoint.py` |
| `data/profile_limit.json` | fits of the energy in the number $P$ of profile functions | `code/profile_limit.py` |
| `data/lattice.json` | the same endpoint on the logarithmic lattice of `qed_boundary_conditions_20260924` ($P=6$) | `code/lattice.py` |
| `data/paired.json` | Nambu kernels at $p=0$ at four resolutions | `code/paired.py` |
| `data/cutoffs.json` | the 32 refits of eq. (D.4); paired-line shift; fits of the $0.24376\,N$ coefficient | `code/cutoffs.py` |
| `data/radius.json` | separate and joint refinements of $\lambda r_s$ | `code/radius.py` |
| `data/halon.json` | dimensions, $g$ per size, coupling and bond dimension; common-limit fits; finite-size windows | `code/halon.py` |
| `data/check.json` | sensitivities and diagnostics | `code/check.py` |
| `data/regulator_checks.csv` | $\lambda r_s$ on the lattices of `uv_vortex_line_20261022` (equal to `lam_r_half` of its `data/note_numbers.json`) | input |
| `data/enlarged_profile.json` | side-A energies of the enlarged endpoint profile at $\Lambda=16,24,32$ (from a stored check of `hyqed_mirror_endpoint_20261009` that is not shipped there) | input |
| `data/dmrg/` | DMRG records (`post_h*.txt`) at $N_{\rm orb}=10,11,14$–$18$, in the format of `halon_fuzzy_sphere_20260928/data/dmrg/` | input |

The scripts also read `../qed3_orbit_space_20261007/code/old/fermion_kernel.py`, `../qedgn_endpoints_20261213/code/`,
`../qed3_endpoint_families_20261216/data/`, `../qed_boundary_conditions_20260924/code/`, `../hyqed_mirror_endpoint_20261009/data/`,
`../hyqed_jacobi_endpoint_20260918/data/hyqed_endpoint_20260909/`, `../sqed_phase_diagram_20261218/data/thresholds.csv` and the ED
and DMRG records of `../halon_fuzzy_sphere_20260928/data/`.

## Run
From this folder (each script rewrites its file in `data/`):
```sh
for name in holonomy paired cutoffs radius halon check; do python code/$name.py; done   # under 30 s in all
python code/endpoint.py; python code/profile_limit.py   # about 30 min on one thread
python code/lattice.py                                   # about 7 min on two threads
```

## Checks
- The holonomy kernel at $p=0$ is $0.235960072741$, as in `qed3_v1_audit_20261218` ($2\times10^{-9}$); changing the channel cutoff
  20 → 32 and the quadrature order 32 → 48 changes $\hat\Delta$ by less than $10^{-9}$.
- The endpoint at $\pi$-flux with $P=4$ is $0.085032$ per flavor, as in `qed3_endpoint_families_20261216`; the regulated total charge is
  below $10^{-8}$. The six-function value at $\alpha_k=0.3$ is $0.0451$, as on the logarithmic lattice ($0.04510$, spacing 0.01,
  quadratic fit over $8\le\Lambda\le48$); the value falls with $P$, hence $0.0449$.
- Halving the minimum radial distance changes the paired holonomy kernel from $0.15584423$ to $0.15584410$; the constant modes satisfy
  the gap equation (C.9) to $10^{-8}$.
- $\lambda r_s$: fits in $n_\varphi^{-2}$ and $h^2$ to the four lattices of `uv_vortex_line_20261022` give $109.2$, which misses the
  joint refinement; a quadratic in $h$ through the fixed-aspect radii $109.42$, $111.96$, $113.28$ ($n_\varphi=48,96,192$, from
  `sqed_phase_diagram_20261218`) gives $114.63$.
- Halon: the common fit $g_h=g+A_hn^{-x}+B_h/n$ on sizes 4–13 and couplings $h=0.07,0.1,1$ gives $x=0.372$ and $g=1.4619$; other
  windows, fixed $x=0.30,0.375$, smaller bond caps and sizes 4–18 move it by at most $0.030$. A pure $1/n$ fit (rms residual 0.019
  against 0.00013) is not used. $\Delta_{\rm end}$, $\hat\Delta(S^\pm)$, $\hat\Delta(S^z)$ are ranges over $N_{\rm orb}=10$–$13$ and
  $h=0.07,0.1$ (`plateau`), with the speed from the stress tensor or from the current.
- At $N_{\rm orb}=13$, $h=1$, $g=1.3247$ and $1.3244$ at bond dimensions 2500 and 3000.

## Notes
- Eq. (7.20) quotes $0.24376\,N$ without an error: the cutoff fits of the Jacobi profile agree to $2\times10^{-5}$, while the enlarged
  profile moves the extrapolated coefficient by $3.0$–$6.0\times10^{-4}$ (`check.json`).
- The errors here are changes under the stated tests, not bounds; higher orders in $1/N_f$ are not included.

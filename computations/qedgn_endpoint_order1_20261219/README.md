# qedgn_endpoint_order1_20261219

The $\mathcal O(N_f^0)$ term of the endpoint dimension of $L[\pm\frac\pi2]$ with its condensate in Gross-Neveu-QED$_3$: half the
logarithm of the determinant of the kernel of the photon and of $\sigma$, with Gauss's law imposed, on the once-pierced sphere (D1), minus
half its values on the twice-pierced (DD) and the empty sphere, at the filling of the leading-order saddle.

In the paper: eq. (6.11), $\Delta_{\rm end}=0.1789\,N_f+0.44(3)$, and the paragraph on the method in appendix D.2.

## Result
**The sum has not converged at the largest cutoff.** At $L=16$ it is $0.36$ to $0.37$ and still rises by $0.004$ per unit of $L$, so the value
depends on the fit in $1/L$:

| Fit on $8\le L\le16$ (`tail_laws.py`) | Value at $L\to\infty$ |
|---|---:|
| $1/L$, $1/L^3$ (planned before the data) | $0.418$ |
| $1/L$ and $\log L/L$; $L^{-0.909}$ and $\log L/L$; $L^{-0.909}$ and $1/L$ | $0.441$ to $0.445$ |
| all three slow terms | $0.451$ (badly conditioned) |

The laws with a slow tail predict the rows $14<L\le16$ from $L\le14$ better than the planned one. The error $0.03$ is the sum of the largest
changes under other cutoffs, grids and fits ($0.031$, `data/primary/gates.json`). It covers every fit in the table and is not statistical.
The planned tests of the outer fit fail (`outer_sensitivity` and `outer_plateau` in `gates.json`); all others pass.

## Files
| File in `data/` | Content | Script in `code/` |
|---|---|---|
| `saddles.json`, `selection.json` | the saddles; `GN9` is used, `GN6` is the control | `export.py`, `fractional.py`, `held.py`, `select_profiles.py` |
| `w2_cap2_trial*.json`, `held_w2_cap2_trial*.json` | solutions with 6 and 9 polynomials plus the powers $1.909$ and $2.115$; their response to a rescaled condensate | `fractional.py`, `held.py` |
| `defect.json`, `defect_fine.json` | the two powers, from the straight line with condensate | `defect.py` |
| `primary/tables.npz`, `tables.json` | contributions of every azimuthal sector; grid settings | `run.py`, `assemble.py` |
| `primary/limits.json`, `gates.json`, `finite.json` | planned extrapolation, its tests, the values at finite $L$ | `limits.py`, `gates.py`, `finite.py` |
| `leading.json`, `pilot.json`, `ward.json`, `straight.json`, `cloud.json`, `uniform.json`, `monopole_100.json`, `fast.json`, `check_trace.json` | checks of the leading energy, the kernels, gauge invariance, the straight line, the counterterms and the traces | the script of the same name (`monopole.py 100.25`) |

`gn.py`, `core.py`, `fast.py`, `traces.py`, `outer_ope.py`, `refine.py` and `cap.py` are modules. A term linear in $L$,
$3L\,I_x\,\Delta I/\pi^2$ with $\Delta I$ the difference of the integrated squared condensates, is subtracted (`CT:` in the tables).

## Run
From `code/`, one thread each:
```sh
python tail_laws.py                                    # 1 s, the table above
python limits.py ../data/primary; python gates.py ../data/primary; python finite.py ../data/primary     # 3 s
python leading.py; python pilot.py; python ward.py; python straight.py; python cloud.py; python fast.py; python check_trace.py     # 40 s
```
The tables come from many-core nodes (up to 3 h per sector). `python run.py GRID GN9 GN6 M0 M1 CORES` computes the sectors $M_0\le M<M_1$
for the grids `base`, `angular` ($M<14$), `E252`, `E320`, `quadrature`, `basis`; `python run.py GRID DD DD M0 M1 CORES` does the
twice-pierced sphere. Then `python assemble.py FOLDER_OF_CURVES ../data/primary`. `python run.py smoke GN9 DD 0 2 2` is a test of a second.

The scripts import `qedgn_endpoints_20261213/code`, `hyqed_mirror_endpoint_20261009/code/common` and `qed3_v1_audit_20261218/code`.

## Checks
- The leading coefficient is $0.178937$, as in `qedgn_endpoints_20261213`.
- The determinant and the kernel sums agree with direct evaluations to $3\times10^{-13}$; the violation of gauge invariance is below $6\times10^{-6}$ after
  the core term is subtracted.
- `tail_laws.py` shares only the tables with `limits.py` and reproduces its extrapolated value $0.41772$.
- The production runs were not repeated for this release; the fits and checks under "Run" were.

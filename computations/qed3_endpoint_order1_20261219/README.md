# qed3_endpoint_order1_20261219

The $\mathcal O(N_f^0)$ terms $\delta$ of the endpoint dimensions $\Delta_{\rm end}=N_fF+\delta+\mathcal O(1/N_f)$ of two $\pi$-flux lines of
QED$_3$: half the logarithm of the determinant of the photon kernel, with Gauss's law imposed, on the once-pierced sphere (D1), minus half
its values on the twice-pierced (DD) and the empty sphere (11), at the filling of the leading-order saddle.

In the paper: section 5.3, $-0.186(9)$ for $L[\pm\frac\pi2]$ (C90 in the files) and $-0.027(2)$ for $L[(0)^{N_f/2},(\pi)^{N_f/2}]$ (C0);
the paragraph on the method in appendix D.2.

| Line | $\delta$ | Sum of the measured changes | Error in the paper |
|---|---:|---:|---|
| $L[(0)^{N_f/2},(\pi)^{N_f/2}]$ | $-0.02734$ | $0.0018$ | $0.002$ |
| $L[\pm\frac\pi2]$ | $-0.18579$ | $0.0034$ | $0.009$: these changes plus $0.005$ for a further tail that the data cannot exclude |

## Method
- The kernels are sums over the fermion modes of the pierced sphere up to energy $280$, with Gaussian cutoffs $16,\dots,56$ and an
  extrapolation in them. The traces have a smooth cutoff $L$ in $l(l+1)+\omega^2$ with four shapes, $4\le L\le16$, and are
  extrapolated in the largest angular momentum $g$.
- The outer fit uses $8\le L\le16$. For the balanced line it is a constant, $1/L$ and $1/L^3$ (`limits.py`). For $L[\pm\frac\pi2]$ this fit
  gives $-0.175$ and fails its own tests, because the condensate at the puncture adds a tail $b\,\log L/L$. `ope.py` fixes $b=0.13286$
  from the one-point function of the mass bilinear at leading order and repeats the fit; all its tests pass.
- The errors are sums of the largest changes under other cutoffs, grids and fits. They are not statistical. For $L[\pm\frac\pi2]$ it is
  assumed, not proven, that the puncture adds no further term of order $\log L/L$.

## Files
| File in `data/` | Content | Script in `code/` |
|---|---|---|
| `saddles.json` | the leading-order saddles (from `qed3_endpoint_families_20261216`) and their energies | `spectra.py` |
| `pri.npz`, `ang.npz` | central run; run with $g=36$ | `produce.py`, `curate.py` |
| `e252`, `e320`, `c252`, `c280`, `gl6`, `gl8`, `res`, `p10` (`.npz`) | other energy cutoffs, frequency grids, resolution, saddle truncation | `produce.py`, `curate.py` |
| `fit0.json`, `fit90.json` | extrapolations of the two lines, with every test | `limits.py` |
| `pole.npz`, `s*.npz`, `pole_limit.json` | the mass bilinear near the puncture and the coefficient $b$ | `onepoint.py`, `extract.py` |
| `ope_diagnostic.json` | $L[\pm\frac\pi2]$ with the $\log L/L$ tail | `ope.py` |
| `uniform.json`, `axial1.npz`, `axial2.npz`, `quarter.json` | uniform flux: the monopoles, and the tail from a change of filling | `uniform.py`, `quarter.py` |
| `pilots.json`, `controls.json`, `trace_checks.json`, `audit.json` | gauge invariance, symmetries, sums over sectors | `axial.py`, `checks.py`, `trace_checks.py`, `audit.py` |

In the tables `sector[geometry,M,tag,trace,shape,L]` is relative to the empty sphere, $M>0$ includes $-M$, `tags` lists
($g$, largest inner cutoff, extrapolated or not), and the two traces are two prescriptions for the logarithm.
`matched` is D1 minus half of DD.

## Run
From `code/`, one thread each; the scripts write to `data/`:
```sh
python limits.py                                       # 1 s, fit0.json and fit90.json
python ope.py --independent .13285380112828412 --sensitivity .00015404814416172807     # 1 s
python extract.py; python quarter.py; python audit.py; python trace_checks.py          # a few seconds
python checks.py                                       # 15 s
```
The two arguments of `ope.py` are $b$ from an independent solver, which is not included here, and the uncertainty of $b$.

The tables come from a node with 16 cores. In an empty folder, `python .../code/produce.py ARGUMENTS`, then
`python .../code/curate.py FOLDER LABEL`. `produce.py --mode smoke --emax 40 --workers 2` tests the chain in a few seconds.

| Label | Arguments |
|---|---|
| `pri`; `ang` | `--mode primary`; `--mode angular` |
| `e252`, `e320` | `--mode control --emax 252` (`320`) |
| `c252`; `c280` | `--mode control --emax 252 --basis-top 280`; `--mode control --emax 280 --basis-top 320 --workers 6` |
| `gl6`, `gl8` | `--mode control --order 6` (`8`) |
| `res`; `p10` | `--mode control --nth 780 --extra 72`; `--mode control --P 10` |

`onepoint.py --emax E --extra K --mmax M --P P --prefix NAME` with $(E,K,M,P)=(180,32,48,14)$, $(320,42,88,14)$, $(420,52,108,14)$,
$(540,62,134,14)$, $(420,52,108,10)$ gives `pole`, `s320`, `s420`, `s540`, `s420p10`.

The scripts import `qedgn_endpoints_20261213/code/sphere.py` and `hyqed_mirror_endpoint_20261009/code/common/hyqed_determinant.py`.

## Checks
- The leading energies agree with `qed3_endpoint_families_20261216` to $4\times10^{-11}$.
- Uniform flux gives $-0.03821$ for the charge-$\frac12$ monopole of QED$_3$, against $-0.0383$ in the literature.
- The photon kernel agrees with the one of `qedgn_endpoint_order1_20261219` at zero condensate to $2\times10^{-14}$.
- The production runs were not repeated for this release; the fits, the checks above under "Run" and a small run of the chain were.

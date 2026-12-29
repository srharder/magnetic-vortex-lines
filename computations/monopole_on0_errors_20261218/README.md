# monopole_on0_errors_20261218

An independent computation of the $\mathcal O(N_f^0)$ terms of the dimensions of the monopole operators of Higgs-Yukawa-QED$_3$
(table 5), with errors and limit checks. With $N_f=2N$ two-component fermions and flux $2\pi Q$ on the unit sphere,
$Q=q_\mathcal M=1,\dots,4$, the dimension is $N_fF_Q+G_Q+P_Q+\mathcal O(1/N_f)$: $G_Q$ is the photon and $P_Q$ the charge-two
Higgs determinant on $S^2\times\mathbb R$ (the Higgs saddle vanishes). Replacing the Higgs field by two real neutral scalars gives
$G_Q+2D_Q$, with $D_Q$ one real Gross-Neveu scalar, which is the limit checked against the literature.

In the paper: table 5 (`tab:hyqed-monopoles`), the $\mathcal O(N_f^0)$ column $0.0243(3)$, $-0.0321(3)$, $-0.1343(4)$, $-0.2708(6)$
and the $N=1$ column $0.5545(3)$, $1.3143(3)$, $2.2386(4)$, $3.3030(6)$; $\Delta[\mathcal M_{(2)}]=1.314$ (section 7.4, figure 19);
the paragraph on the method of table 5 in appendix D.2.

| $Q$ | photon $G$ | Higgs $P$ | $G+P$ | $G+2D$ (neutral) | dimension at $N=1$ |
|---:|---:|---:|---:|---:|---:|
| 1 | −0.03814(15) | 0.06245(15) | 0.02431(30) | 0.10285(45) | 0.5545(3) |
| 2 | −0.19340(15) | 0.16135(15) | −0.03205(30) | 0.18664(45) | 1.3143(3) |
| 3 | −0.42108(20) | 0.28677(20) | −0.13431(40) | 0.26529(60) | 2.2386(4) |
| 4 | −0.70482(30) | 0.43401(30) | −0.27081(60) | 0.34265(90) | 3.3030(6) |

(`data/table.json`; the $N=1$ column is $2F_Q+G_Q+P_Q$ with $F_Q$ from Pufu, arXiv:1303.6125, eq. (3.9).)

## Method
- Each integrand is cut off smoothly in $\lambda_s+\omega^2$ at $L^2$ ($\lambda_s=l(l+1)-s^2$), with a taper that is one below
  $x_0=0.3$ or $0.5$ and zero above one. $G_Q=\frac12T_0[\log(256EB/p^2)]$ ($E,B$ the transverse photon eigenvalues, $p^2=l(l+1)+\omega^2$,
  $l\ge1$), $D_Q=\frac12T_0[\log(D/D_0)]$, and $P_Q=T_Q[\log(P/D_0(h,\omega))]+R_Q$ with $h=\sqrt{\lambda_Q+\frac14}-\frac12$, where
  $T_s[f]=\sum_{l\ge s}(2l+1)\int_0^\infty d\omega\,f_l(\omega)/\pi$. The vacuum part $R_Q$ is evaluated in angular zeta regularization,
  $R_Q=\sum_{k\ge0}\binom{1/2}{k}(-Q^2)^k\zeta(2k-2,Q+\frac12)$, and checked against the tapered sums of the engine of
  `hyqed_mirror_endpoint_20261009` up to $L=256$ (`reference.py`).
- `recouple.py` builds the kernels directly from spin-weighted Wigner $3j$ symbols (downward recursion, normalized), summing all
  fermion shells $a<J$ and adding the tail in $(a+\frac12)^{-2n}$ with Hurwitz zeta functions. It shares no code with the sector
  quadrature of `hyqed_mirror_endpoint_20261009/code/common/hyqed_determinant.py`, which `spot.py`, `series.py` and `shells.py` use.
- Extrapolation: a constant and $L^{-3}$ for $G_Q$ and $D_Q$, a constant, $L^{-1}$ and $L^{-3}$ for the relative part of $P_Q$, on
  even $L=32,\dots,96$ of the central run $(J,L_{\max},n_g)=(640,96,12)$, averaged over the two tapers.
- The errors add, without a probability model, the largest changes under other fit windows and forms, other shell cutoffs
  ($J=480,240$), quadrature ($n_g=10$), the sector engine at $J=300,360,420$ through $L=60$, and, for $P_Q$, the spread of the tapered
  fits of $R_Q$. They are rounded up to multiples of $0.00005$, at least $0.00005Q$ per channel (`table.py`). They describe numerical
  sensitivity at this order only.

## Files
| File | Content | Producer |
|---|---|---|
| `data/direct_J_Lmax_ng_Q.json` | $G_Q$, relative $P_Q$ and $D_Q$ at every cutoff and taper | `code/recouple.py J Lmax ng Q...` |
| `data/reference.json` | $R_Q$ from the zeta sums and from tapered traces, with fits | `code/reference.py` |
| `data/spot.json`, `data/validation.json` | sector-engine kernels and Ward checks; $3j$ symbols against SymPy, the two engines compared | `code/spot.py`, `code/validate.py` |
| `data/stored.json`, `data/series.json` | cutoff sequences from the stored sector kernels; with the $J=300,420$ runs of `shells.py` | `code/series.py` |
| `data/holdout.json` | predictions of $L=120$ from $L\le96$ | `code/holdout.py` |
| `data/sharp.json` | sharp cutoff $l(l+1)+\omega^2\le L(L+1)$ and polynomial fits, as in the literature | `code/sharp.py` |
| `data/combined.json` | fits of the unsplit $P_Q$ and the $Q=0$ vacuum control | `code/combined.py` |
| `data/results.json` | values, error budgets and differences from the literature and from the printed table | `code/results.py` |
| `data/table.json` | table 5 with the rounded errors | `code/table.py` |

`checks.py` tests the stored files against the quoted numbers. Several scripts import
`../hyqed_mirror_endpoint_20261009/code/common/hyqed_determinant.py` and
`../hyqed_mirror_endpoint_20261009/code/audit_repair/extrapolation/{extrapolation_audit.py,refpart.py}` and read stored kernels of that
folder and of `monopole_charge4_20261217`.

## Run
From this folder, with two threads:
```sh
python code/results.py; python code/table.py; python code/checks.py     # from the stored series, 2 s
python code/reference.py; python code/spot.py; python code/validate.py   # about 20 s
python code/series.py; python code/holdout.py; python code/sharp.py      # about 15 s
python code/combined.py                                                  # about 15 min
python code/recouple.py 240 60 8 1 2 3 4        # 6 s; the other direct runs are 480 96 12, 640 96 10, 640 96 12 (Q = 0..4),
                                                # 800 120 12 and 1100 208 8 (Q = 0..4), longer
```
`series.py` without an argument writes `data/stored.json`; with the folder of the 24 outputs of `shells.py` (a 16-worker job of
42 min) it writes `data/series.json`, which `results.py` uses when present.

## Checks
- The $3j$ recursion agrees with 1236 SymPy symbols to $2\times10^{-16}$; the two engines agree at $l=Q$, $\omega=0.125,1,3.5$ to
  $3\times10^{-10}$ in all four kernels; Ward residuals and zero-flux kernel errors are below $10^{-9}$.
- The fits through $L=96$ predict $L=120$ to $5\times10^{-7}$; refitting through $L=120$ moves the values by less than $9\times10^{-7}$.
- With the sharp cutoff and a quadratic in $1/L$ on $L=5,\dots,45$, $G_Q=-0.0383,-0.1938,-0.4217,-0.7056$, which round to the values
  of Dyer, Mezei and Pufu (arXiv:1309.1160, table 1); the cubic gives $-0.0382272$ at $Q=1$ against $-0.03823$ of Dupuis et al.
  (arXiv:2108.05922, eq. (4.62)).
- $G_Q$ agrees with the QED$_3$ column of Dupuis, Boyack and Witczak-Krempa (arXiv:2108.05922, table I) to $6\times10^{-6}$, and
  $G_Q+2D_Q$ with their complex neutral column to $5\times10^{-5}$.
- Fitting the unsplit $P_Q$ (ill-conditioned fits with a free $\log L/L$ term) moves it by up to $4.2\times10^{-3}$ through $L=120$
  and $2.7\times10^{-4}$ through $L=208$; subtracting the numerical $Q=0$ vacuum at each cutoff reduces this to $3\times10^{-5}$, and
  fixing the $\log L/L$ coefficient at its analytic value to $1.1\times10^{-6}$ (`combined.json`). These fits do not enter the errors.
- The sector-engine sequences at $J=420$ differ from the central run by up to $1.1\times10^{-4}$, growing with the cutoff; the cause
  is not identified, and the full shift is included in the errors.

## Notes
- Not tested: competing saddles, common finite-part ambiguities, and terms of order $1/N_f$.
- The values of `monopole_charge4_20261217` (one engine, one extrapolation recipe) agree with these within the errors above.

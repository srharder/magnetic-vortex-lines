# Endpoint dimensions of the π-flux lines of QED₃

Leading-order (large N_f) dimensions Δ_end/N_f of the lowest endpoint operators of the current-free π-flux lines of QED₃: L[±π/2], the C-family (θ, π−θ), L[(0)^{N_f/2},(π)^{N_f/2}] and the T-family (θ, θ+π), from the saddle on the once-pierced sphere.

**In the paper:** section 5.3, table eq. (5.20); the value 0.1345 in eq. (1.3); appendix D.2, convergence table eq. (D.4) (rows P = 4, 7, 10, 14).

## Files

- `code/families.py`: the solver. It imports `sphere.py` and `extrapolate.py` from `../qedgn_endpoints_20261213/code/` (Jacobi basis on the pierced sphere, electric potential included) and puts one half of the flavors at the phase θ and the other half at π−θ (C) or θ+π (T). The central j = 1/2 level of the second group is filled to the fraction that Gauss's law requires: 1/2 for the C-family, 1/2 − θ/π for the T-family.
- `data/<family><angle>_P<P>.json`: 32 records, for the C-family at 0°, 20°, 45°, 70°, 90° and the T-family at 10°, 15°, 25°, each with P = 4, 7, 10, 14 profile functions. The key `joint` is Δ_end/N_f. C 90° is L[±π/2] and C 0° is L[(0),(π)].
- `data/run_log.txt`: one line per record (energy, the three cutoff fits, total charge, residual gradient, lowest levels).

Δ_end/N_f (key `joint`):

| P | L[±π/2] | C 70° | C 45° | C 20° | L[(0),(π)] | T 10° | T 15° | T 25° |
|---|---|---|---|---|---|---|---|---|
| 4 | 0.134466 | 0.115772 | 0.098110 | 0.087663 | 0.085032 | 0.084180 | 0.083108 | 0.079620 |
| 7 | 0.134496 | 0.115803 | 0.098083 | 0.087540 | 0.084873 | 0.083987 | 0.082866 | 0.079183 |
| 10 | 0.134505 | 0.115814 | 0.098079 | 0.087500 | 0.084817 | 0.083914 | 0.082768 | 0.078971 |
| 14 | 0.134509 | 0.115821 | 0.098079 | 0.087477 | 0.084785 | 0.083869 | 0.082703 | 0.078810 |
| power-law fit in P | 0.13451 | 0.11583 | 0.09808 | 0.08745 | 0.08474 | 0.0838 | 0.0826 | 0.078 |
| eq. (5.20) | 0.1345(1) | 0.1158(2) | 0.0981(1) | 0.0876(3) | 0.0849(4) | 0.084 | 0.083 | 0.079 |

## Run

From `code/`:

```sh
python families.py C 45 7 --jobs 2 --out ../data     # family (C or T), angle in degrees, P
```

`--jobs` sets the number of threads (default 6); `--out` the output folder (default: the current folder). At P = 4 one record takes about 30 s with two threads; the time grows with P. The script needs `qedgn_endpoints_20261213/code/` next to this folder.

## Notes

- The profiles are solved with the gradient extrapolated over cutoffs Λ = 8–16; the energies are fitted with 1, 1/Λ, 1/Λ², 1/Λ³ jointly in two cutoff prescriptions over Λ = 12–32.
- Checks in the records: total charge zero to 3·10⁻⁶ after extrapolation; residual gradient below 3·10⁻⁹; fits with and without a term log Λ/Λ agree to 6·10⁻⁶. C 90° and C 0° agree with the corresponding records of `qedgn_endpoints_20261213` at P = 4 and 7.
- The T-family values still decrease with P, fastest at 25°, so the paper quotes them as upper bounds.
- Only the leading order in 1/N_f is computed.

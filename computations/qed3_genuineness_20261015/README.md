# Endpoint charge of the π-flux lines of QED₃

The gauge charge of the Dirac sea per flavor at the endpoint of a π-flux line, on the once-pierced sphere with magnetic charge q_M = −½, for one flavor with boundary phase η in the core channel. The result is q(η) = η/2π − ½ sgn η, that is (η − π)/2π for 0 < η < π.

**In the paper:** section 5.1.2, eq. (5.6): with η identified with the boundary phase θ, (η − π)/2π is the contribution of one flavor to the level κ_a = Σ_i (θ_i − π)/2π (the sea charge is −½ times the η-invariant of the singular modes); section 5.3: Gauss's law at the endpoint is met by filling single-particle levels, N_f/4 of them for L[±π/2] (q = −¼ per flavor at η = π/2).

## Files

- `code/qed_piflux_endpoint_charge.py`: shooting solver for the core channel on the once-pierced sphere; `levels(eta, defo)` gives the single-particle levels, `qsea` the regulated sea charge. `defo` deforms the flux profile while keeping its values at the poles.
- `code/check_endpoint_charge.py`: runs the solver for eight cases (η = 0.3, π/2, 2.0, 2.8, −1.0 with the uniform profile; η = π/2 and 2.0 with deformed profiles), extrapolates the charge in the cutoff (Richardson), and compares with the formula and with the stored values; also the four levels closest to zero at η = π/2.
- `data/endpoint_charge.json`: the results. The Richardson values agree with the formula to 2.4·10⁻⁴ (e.g. −0.250100 at η = π/2, +0.340929 at η = −1.0) and do not depend on the profile deformation within this accuracy.

## Run

From `code/`:

```sh
python check_endpoint_charge.py            # about 20-50 s, rewrites data/endpoint_charge.json
python check_endpoint_charge.py --quick    # eta = pi/2 and -1.0 only, about 4 s, writes nothing
```

Exit status 1 if a value differs from the stored one by more than 2·10⁻⁶ or from the formula by more than 10⁻³.

## Notes

- The sea charge is defined with the normal ordering that is symmetric between particles and holes (the C-symmetric charge assignment).
- Only the leading order in 1/N_f (free fermions in the uniform saddle flux) is computed.

# Boundary conditions of QED₃ holonomy lines: currents, symmetry actions and the endpoint at α_k = ¼

Checks of the induced angular currents and of the symmetry actions on the boundary phase θ, and the leading-order endpoint dimension of the conformal line L_k at α_k = ¼ (with the same method at π-flux as a cross-check).

**In the paper:** section 5.2, eq. (5.10) (F_std and F_alt); section 5.1.2, eq. (5.7) (C_π: θ → π − θ, T_π: θ → θ + π); section 5.3, the endpoint dimension 0.0365 N_f of L_k at α_k = ¼.

## Files

`code/`:

| script | output in `data/` | content |
|---|---|---|
| `free_fermion_onepoint.py` | `free_fermion_current_check.json` | standard-condition current from the Poisson-resummed heat kernel against F_std(α) = (1 − 4α²) tan πα / 8, at ten values of α (agreement to 15 digits) |
| `ads2_dirac.py` | `propagator_checks.json` | Dirac propagators on H² for the standard and alternate conditions; the alternate shift 2[b₀^alt − b₀^std](κ) = −κ cot πκ, which gives F_alt(α) = F_std(α) + (α − ½) tan πα = −F_std(1 − α) |
| `symmetry_actions.py` | `symmetry_actions.json` | spinor matrices of C, P, T and their action on θ: C_π: θ → π − θ, P and T: θ → θ + π, CT: θ → −θ |
| `endpoint_sphere.py` | — | library: the Dirac problem on the once-pierced sphere in the cylinder frame |
| `endpoint_energy.py` | — | library: regulated endpoint energy Δ = E₁[A, μ] − (E₂ + E₀)/2 |
| `endpoint_saddle.py` | `endpoint_saddle_<case>_…json` | leading-order saddle of the endpoint (gauge-field profile A and potential μ on the sphere) |
| `endpoint_final.py` | `endpoint_final_<case>_…json` | evaluates a saddle at cutoffs Λ = 6 … 48 and extrapolates Λ → ∞ |
| `endpoint_mu_artifact.py` | `endpoint_mu_artifact.json` | the spurious regulator term κ(Λ)∫√g μ², subtracted by the two scripts above |
| `endpoint_validate_monopole.py` | `endpoint_validate_monopole.json` | the same scheme on the bulk unit monopole: 0.265399 against 0.265096 |

Stored endpoint records (`alpha025` is L_k at α_k = ¼, `balanced` is L[(0)^{N_f/2},(π)^{N_f/2}]):

| record | fits of Δ_end/N_f (3 terms Λ ≥ 8; 4 terms Λ ≥ 6; 3 terms Λ ≥ 12) |
|---|---|
| `endpoint_final_alpha025_nopunct_L12_h0.01.json` | 0.036528, 0.036502, 0.036488 |
| `endpoint_final_alpha025_nopunct_L12_h0.005.json` (half the lattice spacing, Λ ≤ 24) | 0.036544, 0.036533, 0.036523 |
| `endpoint_final_alpha025_nopunct_L14_h0.01.json` (larger box, Λ ≤ 24) | 0.036425, 0.036412, 0.036401 |
| `endpoint_final_balanced_nopunct_L12_h0.01.json` | 0.085125, 0.084977, 0.084923 |

The saddles are `endpoint_saddle_alpha025_L10_h0.04_Lam12_P6_nopunct.json` and `endpoint_saddle_balanced_L10_h0.04_Lam12_P6_nopunct.json`.

## Run

From `code/`, one thread:

```sh
python free_fermion_onepoint.py      # 1 s
python ads2_dirac.py                 # 1 s
python symmetry_actions.py           # 3 s
python endpoint_final.py ../data/endpoint_saddle_alpha025_L10_h0.04_Lam12_P6_nopunct.json 12 0.01   # 5-6 min; rewrites the final record
python endpoint_validate_monopole.py # 5 min
python endpoint_mu_artifact.py       # about 20 min
python endpoint_saddle.py alpha025 10 0.04 12 6 none   # profile solve; each evaluation on a fine lattice takes minutes, a full solve about an hour
```

The scripts write into `data/`.

## Notes

- The endpoint profiles were optimized at a single cutoff (Λ = 12, lattice spacing h = 0.04) and then evaluated at Λ = 6 … 48 and extrapolated; the profile was not re-optimized at each cutoff. The spread of the fits and of the lattice checks above puts the uncertainty of 0.0365 at about 1·10⁻⁴.
- The balanced-split record (0.0849) agrees with the value of eq. (5.20) from `qed3_endpoint_families_20261216`, which uses the later method with the profile solved at extrapolated cutoff.
- The field `source` in the final records names the saddle file by its original path.
- Superseded parts of the original computation are not included: the endpoint values of the C- and T-family lines of this method (superseded by `qed3_endpoint_families_20261216`), an earlier O(N_f⁰) computation (superseded by `qed3_orbit_space_20261007`), duplicate kernel modules, figures and drivers.

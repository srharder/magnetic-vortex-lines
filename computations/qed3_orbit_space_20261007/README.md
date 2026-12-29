# Current-free π-flux lines of QED₃: leading order, stability and the O(N_f⁰) potential V₁

Computes, at π-flux, the leading-order defect entropy, the holonomy kernels at zero circle momentum and the stability region in the (s₁², s₂) plane, the dimensions of the current-changing holonomy operators, and the O(N_f⁰) photon potential V₁(s₁, s₂) with its gradients (dimensions of the flavor-adjoint deformations) and critical points.

**In the paper:** section 5.3: eq. (5.15) (0.279856 N_f), eqs. (5.17)–(5.18) (K_std(0) = 0.23596, 1.13491), 29.06°, dimensions between ½ and 1, the critical points of V₁ for N_f = 4, 6, 8, the dimensions 1 − 2.61/N_f, 1 − 0.91/N_f, 1 + 2.90/N_f and |p − q| > 0.8205 N_f; figure 11(a) (the stability line and the V₁ shading); appendix C.3: K_E(0) = 0.35711 and p < 0.574.

## Files

`code/new/` (scripts; each writes to `data/data/`):

| script | output | content |
|---|---|---|
| `leading_order.py` | `leading_order.json` | log g/N_f at π-flux (key `logg_half_flux_per_Nf` = 0.2798563948) and on the split curve |
| `ell0_dense.py` | `ell0_dense.npz` | K_std(p) and K_E(p) (stored as `k_B`) on 189 values 0 ≤ p ≤ 30, and D(p) = 1/(π²(¼+p²)K_E) − 1/cosh πp, so that K_eff of L[±π/2] is K_std + D; uses `code/old/` |
| `envelope.py` | `envelope.json` | stability line s₂ < A₀ + B₀ s₁² with A₀ = K_std(0) = 0.23596007, B₀ = 4/(π²K_E(0)) = 1.134914; the line meets s₂ = 1 at s₁² = 0.67321 (√ = 0.8205); the minimum over p is at p = 0 |
| `ell_half_flux.py M L` | `ell_half_M<M>.npz` | kernels at circle momentum ℓ = 1 … L with a channel window M (run with `40 40` and `40 30`); uses `code/old/ell_kernels.py` |
| `f1lib.py` | — | library: V₁ (called f₁ in the code) relative to the balanced split and its gradient; reads `ell0_dense.npz`, `ell_half_M40.npz`, `Rhat.npy` |
| `f1_surface.py` | `f1_results.json`, `f1_surface.npz` | V₁ and its gradient on the stable region; the shading of figure 11(a) is 2π times the grid `F` in `f1_surface.npz` |
| `f1_total.py` | `f1_summary.json` | the same V₁ by direct quadrature, as a cross-check of `f1lib.py` |
| `critical.py` | `critical_points.json` | critical points of V₁ for N_f = 4, 6, 8 from random starts, with Morse indices |
| `imag_ell0.py` | `imag_ell0.json` | continuation of the ℓ = 0 kernels to imaginary p |
| `protected.py` | `protected_Cpi.json` | C_π-invariant lines: the pair-angle dimension 1 + γ/N_f (γ = 2.90 at the balanced split) |
| `delta0_map.py` | `delta0_map.npz` | dimension ½ + y₀ of the current-changing holonomy operator on the stable region (0.505 … 1); reads `protected_Cpi.json` |

`code/old/`: `fermion_kernel.py` (holonomy block K_std), `coexact_block.py` (electric block K_E and the mixing), `ell_kernels.py` (blocks at ℓ ≠ 0). They cache conical functions in `data/cache/` (built on first use, not shipped).

`code/check_stored_records.py` re-derives the printed numbers from the stored files without recomputing any kernel (89 checks; the last field of each check names where the paper prints the value, or "not printed") and writes `data/check_stored_records.json`.

`data/data/`: the outputs listed above, plus `Rhat.npy` (closed-form ℓ ≠ 0 harmonic-form ratios; `f1lib.py` rebuilds it if missing).

## Run

From `code/` (one thread):

```sh
python check_stored_records.py        # 1 s, reads only
python new/leading_order.py           # 1 s
python new/envelope.py                # 1 s
python new/f1_surface.py              # 1 s
python new/imag_ell0.py               # 1 s
python new/delta0_map.py              # 2 s
python new/critical.py                # 16 s
python new/ell0_dense.py              # about 1.5 min (builds data/cache/conical_table.npz)
python new/ell_half_flux.py 40 40     # about 1 min (builds data/cache/conical_log_grid.npz); also 40 30
python new/protected.py               # about 6 min
python new/f1_total.py                # about 6 min
```

## Notes

- The three adjoint dimensions come from the gradient of V₁: 1 − 8π(∂_{s₁²}V₁ + ∂_{s₂}V₁)/N_f = 1 − 2.61/N_f at L[±π/2], 1 + 8π ∂_{s₂}V₁/N_f = 1 − 0.91/N_f and 1 + 8π(∂_{s₁²}V₁ + ∂_{s₂}V₁)/N_f = 1 + 2.90/N_f at the balanced split (gradients in `f1_results.json`; the last also from `protected.py`). They were reproduced by an independent recomputation from the stored photon blocks. The critical-point statement (`critical.py`) was not recomputed independently.
- θ_c = 29.06° is arcsin √K_std(0); p < 0.574 is the zero of K_std(p) − 1/cosh πp (0.5741, checked in `check_stored_records.py`).
- `critical.py` uses random starts: a rerun finds the same two critical points (balanced split and L[±π/2]), but the number of repeated hits can differ from the stored file.
- The ℓ ≠ 0 kernels depend on the channel window M by at most 3·10⁻³ (relative) between M = 30 and 40.
- Superseded or unused parts of the original computation are not included: radial flows of the boundary data (they did not keep det W fixed), kernels at generic holonomy (an incorrect ℓ = 0 block), and note figures.

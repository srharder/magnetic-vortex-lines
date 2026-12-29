# hyqed_defect_rg_20261025

Leading large-N defect spectra of the pi-flux lines of Higgs-Yukawa-QED3, from kernels on H^2 x S^1 continued to real
dimension, and the flow of the paired line L_e when the Higgs field is gapped (radial Bogoliubov lattice).

In the paper:
- Section 7.3, eq. (7.19) (`eq:hyqed-spectrum`): amplitude mode of Phi 1.909, fermion bilinears >= 1 + 2 s0 = 1.627
  (`paired_continuation.py`).
- Section 7.3: on L[+-pi/2] the lightest charge-two operator has 1.373 (`pairing_spectrum.py`); the orientation modulus,
  whose dimension differs from one at O(1/N) (no number printed; here 1 - 0.4993/N from the Higgs field alone, with
  0.4993 = 4 pi C_phi, C_phi = 0.0397330, `pairing_spectrum.py`, `C_phi_adjoint`).
- Section 7.2, eq. (7.17) (`eq:hyqed-phi-unstable`): threshold 0.118 (`pairing_spectrum.py`, `qbar_threshold` =
  0.1180550; also `hyqed_flux_lines_20260925`).
- Appendix C, after eq. (C.9): at p = 0 the holonomy and amplitude kernels of the paired lines are 0.1558 and 0.1278
  (`paired_continuation.py` reads them from the stored kernels; `paired_scalar_channels.py` recomputes 0.1277582).
- Section 7.3.2, eq. (7.21) (`eq:hyqed-tail`): beyond M r = 0.12 the condensate decays as 1/(4 pi^2 M r)
  (`analyze_S2.py`: Sigma = s0/2 at M r = 0.1228; tail amplitude 1/(4 pi^2)).

## Files

- `code/spectra/pairing_spectrum.py`: pairing-channel kernels of the unpaired lines continued to real dimension; their
  roots and the order-1/N_f curvature of the SO(2N) adjoint -> `data/spectra/pairing_spectrum.json`.
- `code/spectra/paired_continuation.py`: continuation of the stored kernels of the paired line, with the exact vacuum
  tail for the amplitude root -> `data/spectra/paired_continuation.json`.
- `code/spectra/paired_scalar_channels.py`: amplitude and phase kernels of the paired line at all circle momenta ->
  `data/spectra/paired_scalar_channels.json`.
- `code/solver/bdg_radial.py`, `code/solver/saddle.py`: radial lattice and Galerkin-Newton solver.
- `code/solver/run_S2.py`: one saddle of the paired line with the Higgs mass M -> `data/solver/S2_<tag>.json`.
- `code/solver/analyze_S2.py`: combines the seven stored runs (lattice spacing, box, field basis, angular cutoff) ->
  `data/solver/S2_summary.json` and a diagnostic plot.
- `data/inputs/`: stored radial kernel data on H^2 x S^1 read by the spectra scripts (`hyqed_paired_20260909/ladder_*.npz`:
  the paired line at four radial resolutions; `hyqed_pairing_20260909/*.npz` and
  `hyqed_unpaired_full_stability_20260920/fine.npz`: the pairing channel of the unpaired lines). They were computed with
  `src/adar_piflux/hyqed_pairing.py` and `hyqed_flavor_split_unpaired.py`; the driver scripts are not included.

## Run

From this folder (each writes its JSON in `data/`):
- `python code/spectra/pairing_spectrum.py`: about 20 s.
- `python code/spectra/paired_scalar_channels.py`: about 10 s.
- `python code/spectra/paired_continuation.py`: about 20 s.
- `python code/solver/analyze_S2.py`: reads the stored runs, a few seconds.
- `python code/solver/run_S2.py base 0.1 0.25 -9 8 6 8`: about 40 s; the other runs are
  `h07 0.07 0.25 -9 8 6 8`, `h05 0.05 0.25 -9 8 6 8`, `boxIR 0.1 0.25 -9 10 6 10`, `boxUV 0.1 0.25 -11 8 8 8`, `H125 0.1 0.125 -9 8 6 8`,
  `kc35 0.1 0.25 -9 8 6 8 0.35` (arguments: tag, h, H, rho_a, rho_b, pad_in, pad_out [kc_fac] [warm-start Jacobian]).

## Notes

- Leading order in 1/N_f, except the curvature C_phi. C_phi gives only the contribution of the Higgs field to the
  order-1/N coefficient (0.4993/N, i.e. 0.999/N_f); the photon contribution to the same operator (2.61/N_f, the QED3
  value) is not computed here and is not included in 0.4993.
- The amplitude root 1.909 lies above the two-fermion threshold 1.627, where the continued kernel needs the vacuum tail
  added by hand; the roots at four radial resolutions are 1.90962, 1.90933, 1.90919, 1.90915. Without that tail the first
  sign change drifts with the radial box (1.837 to 1.877).

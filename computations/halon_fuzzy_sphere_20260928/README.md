# halon_fuzzy_sphere_20260928

The halon, a spin-$\tfrac12$ impurity coupled to the order parameter of the 3d $O(2)$ Wilson-Fisher fixed point, on the fuzzy sphere: exact diagonalization (Python) for $N_{\rm orb}=4$–$11$ and DMRG (Julia, FuzzifiED) for $N_{\rm orb}=12,13$. It gives the defect entropy $g$ from ground-state overlaps and the endpoint and defect-operator dimensions, with the speed fixed by the bulk stress tensor at $\Delta=3$.

In the paper: section 4.4 and table 3 ($\Delta_\phi=0.515$ at $N_{\rm orb}=11$, $g=1.46(3)$, $\hat\Delta(S^\pm)=0.138(12)$, $\hat\Delta(S^z)=0.52(5)$; $g=1.46(3)$ also in section 1.4); appendix E: eq. (E.1), $g$ at $h=1$ for $N_{\rm orb}=4$–$13$ ($1.243,\dots,1.324$), the displacement operator at $1.987$, $g=1.429$ ($h=0.1$, $N_{\rm orb}=12$), $g=1.492$ ($h=0.07$, $N_{\rm orb}=13$), $\Delta_{\rm end}=0.068(4)$, and $g=1.666$ at $h=0.04$, $N_{\rm orb}=8$.

## Files
- `code/halon_ed.py` — fuzzy-sphere Hamiltonian of the $O(2)$ model (couplings of arXiv:2512.02234) with the impurity at one or both poles, symmetry sectors, overlaps for $g$.
- `code/run_halon_ed2.py` — one point $(2s, h, h_0)$, $N_{\rm orb}=2s+1$ → `halon2_s2_<2s>_h_<h>_h0_<h0>.json` with raw energies, $\mathsf C$ parities, overlaps and $g$.
- `code/ed_table.py` — prints $g$ and the dimensions from these JSON files, in units of the stress-tensor calibration (T) and of the displacement operator (D).
- `code/halon_fz2.jl` — DMRG with FuzzifiED/ITensor: `prep` (sites, MPOs), `state` (bond-dimension ladder for one state), `post` (energies, $g$ at each bond dimension, $\mathsf C$-parity diagnostics); usage in its header.
- `data/ed/` — ED results at $h_0=-0.084$, $N_{\rm orb}=4$–$10$ for $h=0.02$–$4$ and $N_{\rm orb}=11$ for $h=0.1,1$; and at $h_0=-0.0834,-0.0846$ (bulk-coupling variations) for six couplings, $N_{\rm orb}=4$–$10$.
- `data/dmrg/nm<N_orb>_h0-0.084/` — DMRG at $N_{\rm orb}=12,13$ and $h=1,0.1,0.07$: `post_h<h>.txt` (lines `E D <bond dim> <state> <energy>` and `G D <bond dim> ... g <value>`), `rec_*.txt` (convergence per state and bond dimension).

## Run
From this folder:
- `python code/ed_table.py 'data/ed/halon2_s2_*_h0_-0.084.json'` — 1 s, prints the ED table ($g$ row of eq. (E.1) for $N_{\rm orb}\le11$, displacement 1.987, $g=1.666$).
- `python code/run_halon_ed2.py 7 0.04 -0.084 OUTDIR` — $N_{\rm orb}=8$ in 20 s; cost grows quickly with $N_{\rm orb}$ ($N_{\rm orb}=10,11$ need a large-memory node).
- `grep '^G ' data/dmrg/nm13_h0-0.084/post_h1.txt` — $g$ at each bond dimension.
- DMRG: `julia -t <threads> --project=<environment with FuzzifiED, ITensors, ITensorMPS, HDF5> code/halon_fz2.jl prep|state|post ...` — hours per state on a cluster node.

## Notes
- The joint fits behind $g=1.46(3)$ and the values $\Delta_{\rm end}=0.068(4)$, $\hat\Delta(S^\pm)=0.138(12)$, $\hat\Delta(S^z)=0.52(5)$ are computed from these records by `../paper_numbers_check_20261218/code/halon.py`. Not scripted: the ratios $2.10$–$2.16$ and $7.4(5)$, and the comparison with the spectrum of the earlier fuzzy-sphere study cited in appendix E ("eleven levels to 3%").
- At $N_{\rm orb}=13$, $h=1$, bond dimensions 2500 and 3000 give $g=1.3247$ and $1.3244$; eq. (E.1) prints $1.324$.
- The DMRG records at $N_{\rm orb}=10,11$ and $14$–$18$ (checks of the ED and of the fit windows) are in `../paper_numbers_check_20261218/data/dmrg/`. Not shipped: the DMRG states (tens of GB), the DMRG runs at $N_{\rm orb}=8,9$ and the cluster job scripts.

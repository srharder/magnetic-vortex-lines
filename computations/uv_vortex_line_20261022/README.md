# uv_vortex_line_20261022

Large-$N_f$ radial saddles of the pi-flux vortex line of scalar QED$_3$ defined in the ultraviolet (Maxwell term at finite $\lambda=e^2N_f$, quartic coupling $u$), on the radial lattice of `pi_flux_lines_20260923`: the $\mathsf C_\pi$-symmetric profile, the two screened saddles, their second variation, the screening radius $r_s$ (where the holonomy passes $\tfrac14$), and regulator, box and scaling checks. File names give $u/\lambda=\lambda_4/\lambda$: `main_l1` is $u=\infty$ ($\lambda/\lambda_4=0$), `u_10lam`, `u_eq_lam`, `u_0.1lam` are $\lambda/\lambda_4=10^{-1},1,10$.

In the paper: appendix D.1, eq. (D.1), the entries $104.8$, $106.7$, $118.4$, $170.1$ at $\lambda/\lambda_4=0,10^{-1},1,10$; $n_\varphi=36,48$ give $106.9$, $107.6$ and $h=0.1$ gives $105.3$. The full table is assembled in `ahm_defect_rg_20261023`; the continuum limits of eq. (4.5) and appendix D.1 are computed in `sqed_phase_diagram_20261218`.

## Files
- `code/uv_lattice.py` — the lattice action with Maxwell and quartic terms, its gradient and second variation.
- `code/run_saddles.py` — case sets `main`, `scaling`, `box`, `sites`, `spacing`, `quartic`, `alpha` → `data/saddle_*.json`.
- `code/run_symmetric_box.py` — negative modes of the symmetric profile versus box size → `data/symmetric_box_scan.json`.
- `code/run_tower.py`, `code/run_tower2.py` — excited screened saddles → `data/tower_*.json`.
- `code/note_numbers.py` — reads the saddles and writes `data/note_numbers.json` (screening radii `lam_r_half`, actions, scaling identity, regulator and box checks).
- `data/saddle_*.json`, `data/tower_*.json`, `data/symmetric_box_scan.json`, `data/note_numbers.json` — the stored results.

## Run
From this folder, one thread:
- `python code/note_numbers.py` — under 1 s, rewrites `data/note_numbers.json`.
- `python code/run_saddles.py <case-set>` — 1 to 30 min per case set; `run_tower.py`, `run_tower2.py`, `run_symmetric_box.py` — minutes each.

## Notes
- Fits $a+b/n_\varphi^2$ and $a+c\,h^2$ to these lattices give $\lambda r_s\approx109.2$ (`../paper_numbers_check_20261218/code/radius.py`); refining $h$ and $1/n_\varphi$ together gives the printed $\lambda r_s\approx115$ (`sqed_phase_diagram_20261218`).
- The $\alpha=0.3,0.4$ saddles (`saddle_alpha*.json`) are read by `ahm_defect_rg_20261023/code/full_flows/collect_step2.py`.

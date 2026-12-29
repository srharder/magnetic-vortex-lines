# figures

Scripts for the twelve figures of the paper that are included as files; their data are in `computations/`. Figures 1–5, 15 and 18 are TikZ drawings in the
LaTeX source of the paper and are not here. Figure 8 is drawn by `computations/sqed_phase_diagram_20261218/code/make_figure.py`.

## Build
```
python make_all.py OUTPUT_FOLDER
```
About 20 s of CPU time. Needs pdflatex (with `standalone`, `tikz`, `amsmath`) on the PATH. Writes the figures as printed, with the file names of the
paper, to `OUTPUT_FOLDER`. Each drawing script also runs alone: `python make_X.py OUTPUT_FOLDER`.

Every figure is drawn in one pass by its script; nothing is patched or placed over an older drawing. Panel (a) of figures 12 and 16
(the regimes along the radius) is drawn by functions in `make_flowcharts.py`, which `make_qedgn_figures.py` and `make_hyqed_flowchart.py`
import.

## Figures

| Fig. | Label | File | Script | Data |
|---|---|---|---|---|
| 6 | `fig:sqed-flows` | `sqed_flowchart.pdf` | `make_sqed_flowchart.py` | (a) schematic; (b), (c) `computations/ahm_defect_rg_20261023/data/full_flows/saddle_u100.json`, `saddle_u0.0001.json` |
| 7 | `fig:sqed-potential` | `sqed_current_saddles.pdf` | `make_qed3_figures.py` | `computations/sqed_current_saddles_20261219/data/panel_a_curves.npz`, `panels_bc_profiles.npz` |
| 8 | `fig:sqed-phases` | `sqed_phase_diagram.pdf` | `computations/sqed_phase_diagram_20261218/code/make_figure.py` | `computations/sqed_phase_diagram_20261218/data/branches.csv`, `limits.csv` |
| 9 | `fig:qed-flows-std` | `qed3_halfflux_flows.pdf` | `make_qed3_figures.py` | `computations/qed3_flow_figures_20261219/data/qed3_Lpi_continuum.npz`, `qed3_fig9_fig16c_flows.npz` |
| 10 | `fig:qed-flow-overview` | `qed3_potential_flows.pdf` | `make_qed3_figures.py` | `computations/qed3_flow_figures_20261219/data/qed3_potentials.npz`, `qed3_fig10b_flows.npz` |
| 11 | `fig:qed-stability` | `qed3_stability_lifting.pdf` | `make_qed3_figures.py` | (a) `computations/qed3_lifting_hyqed_condensate_20261219/data/fig11a_surface.npz`; (b) `computations/qedgn_endpoints_20261213/data/A/qed7.json`, `balanced7.json` |
| 12 | `fig:qedgn-flows` | `qedgn_flowchart.pdf` | `make_qedgn_figures.py`, `make_flowcharts.py` | (a) schematic; (b), (c) `computations/qedgn_flows_continuum_20261228/data/flows_continuum.npz` |
| 13 | `fig:qedgn-conformal` | `qedgn_conformal.pdf` | `make_qedgn_figures.py` | `computations/qedgn_potentials_20261213/data`, `computations/qedgn_flows_continuum_20261228/data/flows_continuum.npz` |
| 14 | `fig:hyqed-phases` | `hyqed_phase_diagram.pdf` | `make_hyqed_phase_diagram.py` | schematic, no data |
| 16 | `fig:hyqed-flowchart` | `hyqed_flowchart.pdf` | `make_hyqed_flowchart.py`, `make_flowcharts.py` | (a) schematic; (b) `computations/qed3_lifting_hyqed_condensate_20261219/data/fig16b_profiles.npz`; (c) `computations/qed3_flow_figures_20261219/data/qed3_Lpi_continuum.npz` |
| 17 | `fig:hyqed-endpoint` | `hyqed_le_endpoint.pdf` | `make_hyqed_le_endpoint.py` | `computations/hyqed_sphere_checks_20261213/data/le_endpoint_sphere_profiles.json` |
| 19 | `fig:hyqed-mirror` | `hyqed_mirror_terms.pdf` | `hyqed_mirror_terms.tex` | numbers of table 5 (`computations/monopole_charge4_20261217`) and `computations/hyqed_endpoint_order1_20261216/code/c44_mirror_range.py` |

## Checks
All twelve outputs of `make_all.py` were rasterized at 100 dpi and compared with the figures of the paper of 28 December 2026: they are identical pixel by pixel, and figure 8 is also identical byte by byte. Figures 12, 13 and 14 embed TrueType fonts, because some PDF
viewers drop thin strokes of matplotlib's default Type 3 fonts.

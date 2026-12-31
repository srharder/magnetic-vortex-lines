# Magnetic Vortex Lines and Their Fractional Endpoints — code and data

Sven Harder, Adar Sharon. [arXiv:2612.47300](https://arxiv.org/abs/2612.47300).

This repository holds the code and the data behind the figures, tables and quoted numbers of the paper. Each folder has a README
that says what it computes, which item of the paper it gives, how to run it, how long it takes, and its caveats. Numbers that the
paper derives in closed form, or quotes from the literature, are not here.

<table>
<tr>
<td width="50%"><img src="animations/flux_screening.gif" alt="Currents around three pi-flux lines of QED3 screen, balance and antiscreen the flux"><br>
<b>Screening.</b> In QED<sub>3</sub> the fermions around a π-flux line screen its flux, balance, or antiscreen it, depending on their boundary condition at the line.</td>
<td width="50%"><img src="animations/half_monopole.gif" alt="Flux leaving the endpoint of a pi-flux line, next to a unit monopole"><br>
<b>Half-monopoles.</b> The endpoint of a π-flux line emits half a flux quantum. At large <i>N<sub>f</sub></i> it is lighter than any local monopole operator.</td>
</tr>
<tr>
<td><img src="animations/symmetry_breaking.gif" alt="The pi-flux line of scalar QED3 rolls off a hill to one of two trivial lines"><br>
<b>Symmetry breaking.</b> In scalar QED<sub>3</sub> the symmetric π-flux line is unstable. It flows to one of two degenerate trivial lines.</td>
<td><img src="animations/condensate.gif" alt="Flows of pi-flux lines of Gross-Neveu-QED3 on the landscape of log g"><br>
<b>Condensation.</b> In Gross-Neveu-QED<sub>3</sub> a condensate of either sign forms around the line and stabilizes it (teal), or the flux is screened (red).</td>
</tr>
</table>

The animations are drawn from the computed solutions at large $N_f$. They run in the distance from the line, not in time; in the half-monopole the motion shows the
direction of the flux. See `animations/README.md`.

## Contents
- `figures/` — scripts of the twelve figures included as files, and `make_all.py`, which builds them (see `figures/README.md`).
- `animations/` — four animations of the results, with the scripts that draw them.
- `computations/<name>_<date>/` — one folder per computation, with `code/`, `data/` and a README. The short names `sqed`/`ahm`
  (scalar QED$_3$), `qed3`, `qedgn` (Gross-Neveu-QED$_3$) and `hyqed` (Higgs-Yukawa-QED$_3$) refer to the theories of sections 4–7.
- `src/adar_piflux/` — a small library of kernels and saddles on $H^2\times S^1$, imported by several computations.

## Environment
Python 3.12 with numpy 2.5, scipy 1.18, matplotlib 3.11, mpmath 1.3, sympy 1.14, pandas 3.1 and numba 0.68 (`requirements.txt`).
The figures need pdflatex. The DMRG runs of `halon_fuzzy_sphere_20260928` need Julia 1.12 with FuzzifiED and ITensors.
Scripts find the repository from their own location (`Path(__file__)`); run them with `python` as their READMEs say. Scripts that
import `adar_piflux` put `src/` on the path themselves.

Most checks take seconds to minutes on a laptop. The production runs (marked in the READMEs) took hours on many cores; their
curated results are stored in `data/`, their raw outputs are not.

## Figures

| Figure | Script (in `figures/` unless a path is given) | Data |
|---|---|---|
| 1–5, 15, 18 | TikZ in the LaTeX source | — |
| 6 | `make_sqed_flowchart.py` | `computations/ahm_defect_rg_20261023/data/full_flows/` |
| 7 | `make_qed3_figures.py` | `computations/sqed_current_saddles_20261219/data/` |
| 8 | `computations/sqed_phase_diagram_20261218/code/make_figure.py` | `computations/sqed_phase_diagram_20261218/data/` |
| 9 | `make_qed3_figures.py` | `computations/qed3_flow_figures_20261219/data/` |
| 10 | `make_qed3_figures.py` | `computations/qed3_flow_figures_20261219/data/` |
| 11 | `make_qed3_figures.py` | (a) `computations/qed3_lifting_hyqed_condensate_20261219/data/`; (b) `computations/qedgn_endpoints_20261213/data/A/` |
| 12 | `make_qedgn_figures.py`, `make_flowcharts.py` | `computations/qedgn_flows_continuum_20261228/data/` |
| 13 | `make_qedgn_figures.py` | `computations/qedgn_potentials_20261213/data/`, `computations/qedgn_flows_continuum_20261228/data/` |
| 14 | `make_hyqed_phase_diagram.py` | schematic, no data |
| 16 | `make_hyqed_flowchart.py`, `make_flowcharts.py` | (b) `computations/qed3_lifting_hyqed_condensate_20261219/data/`; (c) `computations/qed3_flow_figures_20261219/data/` |
| 17 | `make_hyqed_le_endpoint.py` | `computations/hyqed_sphere_checks_20261213/data/le_endpoint_sphere_profiles.json` |
| 19 | `hyqed_mirror_terms.tex` | `computations/hyqed_endpoint_order1_20261216`, `computations/monopole_charge4_20261217` |

`python figures/make_all.py OUTPUT_FOLDER` builds all twelve in about 20 s of CPU time.

## Tables and quoted numbers

| Paper | Quantity | Folder (in `computations/`) |
|---|---|---|
| Table 1, eq. (1.2) | $\log g$: $0.2799\,N_f$ (QED$_3$), $0.1022\,N_f$ | `qed3_orbit_space_20261007`, `scalar_holonomy_potential_20260929`, `qedgn_gn_cloud_20261009`, `hyqed_gfunction_20260916` |
| Table 1, eq. (1.3) | $\Delta_{\rm end}$: $0.1345\,N_f$, $0.1789\,N_f$, $0.1219\,N_f$ | `qedgn_endpoints_20261213`, `qed3_endpoint_families_20261216`, `hyqed_mirror_endpoint_20261009`, `hyqed_jacobi_endpoint_20260918` |
| Table 2 | singular modes | closed form (no code) |
| Table 3, sec. 4.4, app. E | halon on the fuzzy sphere: $\Delta_\mathcal M=0.515$, $g=1.46(3)$, $\hat\Delta(S^\pm)$, $\hat\Delta(S^z)$, eq. (E.1) | `halon_fuzzy_sphere_20260928`, `paper_numbers_check_20261218` (fits) |
| Table 4, sec. 7.2 | flows of the lines of Higgs-Yukawa-QED$_3$ | `hyqed_split_flows_20261213`, `hyqed_misc_flows_20261213`, `hyqed_flux_lines_20260925`, `hyqed_sphere_checks_20261213` |
| Table 5, sec. 7.4, fig. 19, app. D.2 | monopoles: $\mathcal O(N_f^0)$ column with errors, $\Delta$ at $N=1$, $\Delta[\mathcal M_{(2)}]=1.314$; limit checks | `monopole_on0_errors_20261218`, `monopole_charge4_20261217` (kernels in `hyqed_mirror_endpoint_20261009`) |
| App. D.1, eq. (D.1) | $\lambda r_s$ of the scalar $\pi$-flux line on the lattices | `uv_vortex_line_20261022`, `ahm_defect_rg_20261023` |
| Sec. 4.3, fig. 8, eq. (4.5), app. D.1 | $m_c\approx(0.10$–$0.13)/r_s$; continuum $\lambda r_s\approx115$ ($1.1\times10^2$) and $1.4\times10^3$ | `sqed_phase_diagram_20261218`, `paper_numbers_check_20261218` |
| Sec. 4.3, eqs. (4.8), (4.9) | $\Sigma_*=-0.1684$, $\log g_*=0.1617\,N_f$, $\partial_\alpha^2V=-0.74$, $\tilde K_{bb}(0)=-0.436$, $p_0=0.828$, $\nu=0.286$; tricritical $\frac12\pm0.565\,i$ | `pi_flux_lines_20260923`, `scalar_holonomy_potential_20260929`, `ahm_free_energy_check_20261104`, `ahm_defect_rg_20261023` |
| Sec. 5.1.2, eq. (5.6) | sea charge at the endpoint | `qed3_genuineness_20261015` |
| Sec. 5.2, eq. (5.10); sec. 5.3 | $F_{\rm std}$, $F_{\rm alt}$; endpoint $0.0365\,N_f$ of $L_k$ at $\alpha_k=\frac14$ | `qed_boundary_conditions_20260924` |
| Sec. 5.2, app. D.1 | $\lambda r_s=21.77(1)$ of $L[\pi]$ | `qed3_flow_figures_20261219` |
| Sec. 5.2 | $\hat\Delta=1.307$ at $\pi$-flux, $1.205$ at $\alpha_k=0.3$ | `kondo_photon_20261215`, `paper_numbers_check_20261218` |
| Sec. 5.3 | endpoint $0.0449\,N_f$ of $L_k$ at $\alpha_k=0.3$ | `paper_numbers_check_20261218` |
| Sec. 5.3, eqs. (5.15)–(5.18) | $0.279856\,N_f$, $K_{\rm std}(0)=0.23596$, $1.13491$, $29.06^\circ$, $1-2.61/N_f$, $1-0.91/N_f$, $1+2.90/N_f$, $0.8205\,N_f$ | `qed3_orbit_space_20261007`, `qed3_v1_audit_20261218` |
| Sec. 5.3, app. D.2 | $\mathcal O(N_f^0)$ endpoint terms of QED$_3$: $-0.186(9)$, $-0.027(2)$ | `qed3_endpoint_order1_20261219` |
| Eq. (5.20), app. D.2, eq. (D.4) | endpoint families of QED$_3$; $1.4\times10^{-5}$ | `qed3_endpoint_families_20261216`, `qedgn_endpoints_20261213`, `paper_numbers_check_20261218` |
| Sec. 6.3, eqs. (6.6), (6.8) | $\log g$, $\Sigma_*=\mp0.3136$ | `qedgn_gn_cloud_20261009`, `qedgn_potentials_20261213` |
| Eq. (6.9), app. C.3 | $\frac12\pm0.41\,i$, $K_\sigma(0)=0.44097$, $p<0.574$ | `qedgn_stability_20261009`, `qed3_v1_audit_20261218` |
| Sec. 6.3, app. C.3 | $n_-/N_f<0.023$, $K_{\mathcal E}(0)=0.35711$ | `qedgn_kernels_20261213`, `qed3_v1_audit_20261218` |
| Eq. (6.11), sec. 6.3 | $\Delta_{\rm end}=0.1789\,N_f$, $\hat\Delta=0.420\,N_f$, $0.621\,N_f$ | `qedgn_endpoints_20261213` |
| Eq. (6.11), app. D.2 | $\mathcal O(N_f^0)$ endpoint term of Gross-Neveu-QED$_3$: $0.44(3)$; $0.36$–$0.37$ at $L=16$, fits $0.42$–$0.45$ | `qedgn_endpoint_order1_20261219` |
| App. D.2 | monopoles $0.265096\,N_f$, $0.673153\,N_f$; $2\pi\Delta V=-0.17768(10)$ | `qedgn_endpoints_20261213` |
| Eq. (7.17) | threshold $0.118$ | `hyqed_flux_lines_20260925`, `hyqed_defect_rg_20261025` |
| Eq. (7.18), eq. (C.9) | $s_0=0.3136$, $\log g=0.2044\,N$ | `hyqed_gfunction_20260916`, `hyqed_flux_lines_20260925` |
| Eq. (7.19), secs. 7.3, 7.3.2, app. C.4 | $1.909$, $1.627$, $1.373$, $Mr\approx0.12$, $0.1558$, $0.1278$ | `hyqed_defect_rg_20261025` (and `qedgn_radial_flows_20261213` for $Mr$), `paper_numbers_check_20261218` |
| Eq. (7.20) | $0.24376\,N$, $0.92330(30)\,N$ | `hyqed_mirror_endpoint_20261009`, `hyqed_jacobi_endpoint_20260918`, `paper_numbers_check_20261218` |
| Eq. (7.20) | $\mathcal O(N^0)$ terms $-0.039(7)$, $-0.051(10)$ | `hyqed_endpoint_order1_20261216` |
| Sec. 7.3.1 | $W_1$ endpoint $1-14/(3\pi^2N)$ | `hyqed_wilson_mirror_20261030`, `qed3_v1_audit_20261218` |
| Sec. 7.4, eq. (7.26), fig. 19 | $1.107$, $1.419$, $0.872$, $24(1)\%$, $48(1)\%$ | `hyqed_endpoint_order1_20261216` |
| Sec. 7.4, fig. 19 | bilinear $2-16/(3\pi^2N)$ ($1.460$ at $N=1$) | `qed3_v1_audit_20261218` |
| Sec. 7.1.2, app. C.1 | levels $\kappa_j$, classes of the endpoints, cores | `hyqed_island_cores_20261213` |
| App. C, eq. (C.1) | Nambu basis | `nambu_check_20261218` |
| App. C.1, C.2 | the tube: $q_j=\frac12{\rm sgn}(m_j)$, eq. (C.5), the sign in (C.2) | `hyqed_tube_prescription_20261216`, `hyqed_tube_definition_20261215` |
| App. C.2, app. D.1 | the flow with the tube; the lattice check $0.016$, $0.004$, $0.001$ | `hyqed_tube_flow_20261215` |
| App. D.1 | alternate flavors: $0.395<\alpha<0.605$; flows at $\alpha=0.3,0.4$ | `pi_flux_lines_20260923`, `ahm_defect_rg_20261023` |

## Citation
Please cite the paper if you use this code or data (`CITATION.cff`).

## License
MIT, see `LICENSE`.

## Limitations
- **Not converged.** The $\mathcal O(N_f^0)$ endpoint term $0.44(3)$ of Gross-Neveu-QED$_3$ still rises at the largest cutoff and depends on the fit;
  the term $-0.186(9)$ of $L[\pm\frac\pi2]$ in QED$_3$ rests on a tail whose form is argued, not proven. See the READMEs of the two folders.
- **Numbers computed once.** The $\mathcal O(N^0)$ endpoint terms of eq. (7.20) come from one production of kernels; no
  independent code reproduces them.
- **Stored, not rerun here.** Several numbers come from long runs whose curated output is stored (e.g. $n_-/N_f<0.023$ and
  $K_{\mathcal E}(0)$, the halon DMRG, the endpoints of the $\mathsf C$- and $\mathsf T$-families at large $P$, the order-$N^0$ and order-$N_f^0$ endpoint terms).
  The raw kernels (about 22 GB) and the DMRG states are not included.
- **Leading endpoint coefficient.** $0.24376\,N$ in eq. (7.20) is quoted without an error: cutoff fits of the Jacobi profile agree to
  $2\times10^{-5}$, while extrapolating an enlarged profile in the cutoff moves it by $3$–$6\times10^{-4}$ (`paper_numbers_check_20261218`).
- **Not scripted:** the halon ratios $2.10$–$2.16$ and $7.4(5)$ and the comparison with an earlier fuzzy-sphere spectrum in appendix E.

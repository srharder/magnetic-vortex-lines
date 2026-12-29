"""Figure fig:hyqed-phases of the vortex-lines paper (figures/hyqed_phase_diagram.pdf): the schematic phase diagram of
Higgs-Yukawa-QED3 for N >= 2, in the Higgs mass and the mass i m_3 psi-bar (sigma_z x 1_N) psi, which breaks SO(2N)
to U(N). Schematic: no data.

Panel (b) of the two-panel script computations/hyqed_paper_figures_20261214/code/make_phase_diagram.py, drawn alone on
the page of the printed figure (244.8 x 241.2 pt); the frame, the axis arrows and the label positions were read from the
printed file. Drawn in one pass, with the final labels.

Usage:  python make_hyqed_phase_diagram.py [output_folder]
"""
import os
import sys

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon

OUTPUT = sys.argv[1] if len(sys.argv) > 1 else "."

PHASE_B = "#C44E52"   # lines and transitions
PHASE_A = "#1F4E9C"   # symmetry operators
NEUTRAL = "#555555"   # geometry and secondary labels
Z2_FILL = "#F0F0F0"   # Z2 gauge theory

PAGE_WIDTH, PAGE_HEIGHT = 244.8, 241.2                 # points
FRAME = (31.824, 33.768, 237.456, 231.552)             # left, bottom, right, top of the diagram, points from bottom left
TIP = (0.0, 0.05)                                      # the critical point, in diagram coordinates (-1..1)
EDGE_Y = -0.80                                         # height at which the transition lines leave the frame
TOP_Y = 0.74                                           # top of the line above the critical point

plt.rcParams.update({
    "pdf.fonttype": 42,   # TrueType: the default Type 3 fonts lose thin strokes in Overleaf's PDF viewer
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False,
    "axes.formatter.use_mathtext": True,
    "font.size": 9,
})


# Convert a point given in points from the bottom left of the page to figure coordinates
def page(x, y):
    return x / PAGE_WIDTH, y / PAGE_HEIGHT


# Draw the frame, the Z2 region, the two transition lines, the self-dual line and the critical point
def draw_regions(ax):
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(NEUTRAL)
        spine.set_linewidth(0.6)
    ax.add_patch(Polygon([(-1, -1), (-1, EDGE_Y), TIP, (1, EDGE_Y), (1, -1)], closed=True,
                         facecolor=Z2_FILL, edgecolor="none", zorder=0))
    ax.plot([-1, TIP[0]], [EDGE_Y, TIP[1]], color=PHASE_B, lw=2.0, zorder=2)
    ax.plot([TIP[0], 1], [TIP[1], EDGE_Y], color=PHASE_B, lw=2.0, zorder=2)
    ax.plot([0, 0], [-1, TIP[1]], color=NEUTRAL, lw=0.8, ls=(0, (1, 2)), zorder=1)
    ax.plot([0, 0], [TIP[1], TOP_Y], color="black", lw=1.6, zorder=2)
    ax.plot(*TIP, "o", color="black", ms=6, zorder=4)


# Draw the labels of the phases, the lines and the symmetry that exchanges psi_j and psi_{N+j}
def draw_labels(ax):
    baseline = -1 + 2 * (141.540 - FRAME[1]) / (FRAME[3] - FRAME[1])   # baseline of the printed label
    ax.text(0.07, baseline, "HYQED$_3$", fontsize=9.5, ha="left", va="baseline")
    ax.add_patch(FancyArrowPatch((-0.18, 0.835), (0.18, 0.835), arrowstyle="<->", mutation_scale=9,
                                 color=PHASE_A, lw=1.0))
    ax.text(0, 0.875, r"$\psi_j\leftrightarrow\psi_{N+j}$", color=PHASE_A, ha="center", va="bottom", fontsize=9)
    ax.text(-0.95, 0.93, r"$N\geq2$", color=NEUTRAL, va="top")
    ax.text(0.22, 0.835, r"acts as $\mathsf{D}$ for odd $N$", color=PHASE_A, ha="left", va="center", fontsize=8.5)
    ax.text(0.04, 0.62, r"QED$_3$, $N_f=2N$", ha="left", fontsize=8.5)
    ax.text(0.04, 0.52, r"conformal at large $N$", ha="left", fontsize=8.5)
    for side in (-0.55, 0.55):
        ax.text(side, 0.32, r"$U(1)$ broken", ha="center", fontsize=9.5)
        ax.text(side, 0.20, r"$S^1$", color=NEUTRAL, ha="center")
    label_box = dict(boxstyle="square,pad=0.1", facecolor=Z2_FILL, edgecolor="none")   # hides the dotted line behind text
    ax.text(-0.97, -0.04, r"$O(2)^*_m$ ($N$ even)", color=PHASE_B, ha="left", fontsize=8.5)
    ax.text(-0.97, -0.15, r"$O(2)^*_e$ ($N$ odd)", color=PHASE_B, ha="left", fontsize=8.5)
    ax.text(0.62, -0.33, r"$O(2)^*_m$", color=PHASE_B, rotation=-36, ha="center")
    ax.text(0.04, -0.90, r"$SO(2N)$ only at $m_3=0$", color=NEUTRAL, ha="left", va="center", fontsize=8.5)
    ax.text(0, -0.52, r"$\mathbb{Z}_2$ gauge theory", ha="center", fontsize=9.5, bbox=label_box)
    ax.text(0, -0.68, r"$e,m$: $S_\pm$ of Spin$(2N)$", color=NEUTRAL, ha="center", fontsize=8.5, bbox=label_box)


# Draw an axis arrow between two points given in figure coordinates
def draw_axis_arrow(fig, start, end):
    fig.patches.append(FancyArrowPatch(start, end, transform=fig.transFigure,
                                       arrowstyle="->", mutation_scale=9, color="black", lw=1.0))


# Draw the whole figure and save it to the output folder
def main():
    fig = plt.figure(figsize=(PAGE_WIDTH / 72, PAGE_HEIGHT / 72))
    left, bottom, right, top = FRAME
    ax = fig.add_axes([left / PAGE_WIDTH, bottom / PAGE_HEIGHT, (right - left) / PAGE_WIDTH, (top - bottom) / PAGE_HEIGHT])
    draw_regions(ax)
    draw_labels(ax)
    draw_axis_arrow(fig, (0.43, 0.085), (0.67, 0.085))
    draw_axis_arrow(fig, (0.09, 0.42), (0.09, 0.68))
    fig.text(*page(134.0, 7.2), r"$i\,m_3\,\bar\psi(\sigma_z\otimes\mathbf{1}_N)\psi$: breaks $SO(2N)\to U(N)$",
             ha="center", va="baseline", fontsize=9.5)
    fig.text(*page(11.016, 132.66), r"$m_\Phi^2-m_c^2$", ha="center", va="center", rotation=90, fontsize=9.5)
    fig.savefig(os.path.join(OUTPUT, "hyqed_phase_diagram.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()

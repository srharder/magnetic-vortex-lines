"""Figures of section 6 (Gross-Neveu-QED3) of the paper.

Reads the radial flows and potentials in ../computations/qedgn_flows_continuum_20261228/data and
../computations/qedgn_potentials_20261213/data and writes to the output folder
  qedgn_flowchart.pdf  (figure 12: (a) the regimes, from make_flowcharts.py; (b) L[pi] at lambda/y^2 = 10^-2)
  qedgn_conformal.pdf  (figure 13: potential of the holonomy and the condensate; its cut at pi-flux)
Usage:  python make_qedgn_figures.py [output_folder]
"""
import os
import sys

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

from make_flowcharts import add_panel_axes, draw_qedgn_panel

HERE = os.path.dirname(os.path.abspath(__file__))
COMPUTATIONS = os.path.normpath(os.path.join(HERE, "..", "computations"))
FLOWS = os.path.join(COMPUTATIONS, "qedgn_flows_continuum_20261228", "data", "flows_continuum.npz")
POTENTIALS = os.path.join(COMPUTATIONS, "qedgn_potentials_20261213", "data")
OUTPUT = sys.argv[1] if len(sys.argv) > 1 else "."

# Colors of the paper (preamble of main.tex)
PHASE_B = "#C44E52"   # lines and flux of the line's sign (holonomy)
PHASE_A = "#1F4E9C"   # screening flux, stable windows
MATTER = "#1B7F79"    # matter fields: the condensate of sigma
NEUTRAL = "#555555"   # geometry, secondary labels
GNY_FILL = "#F3E9D2"  # Gross-Neveu-Yukawa regime (as the Higgs-Yukawa regime of figure 16)
QED_FILL = "#E6E3F2"  # QED3 regime
CRIT_FILL = "#E8E8E8" # Gross-Neveu-QED3 regime

SIGMA_STAR = -0.313585577697  # condensate of L[pi/2], eq. (6.8)
LOG_LAMBDA_OVER_Y2 = np.log(0.01)

# Light background behind the labels of figure 13, so that the contours do not run through the text
LABEL_BOX = dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.8)


# Set matplotlib to the fonts and sizes of the paper
def set_style():
    plt.rcParams.update({
        "text.usetex": False,
        "pdf.fonttype": 42,   # TrueType: the default Type 3 fonts lose thin strokes in Overleaf's PDF viewer
        "mathtext.fontset": "cm",
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": True,
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "legend.fontsize": 7.5,
        "legend.frameon": False,
    })


# Load one radial profile: x = log(y^2 r) and the fields (a_phi, Sigma, U)
def load_profile(name):
    data = np.load(FLOWS)
    return data[name + "_x"], data[name + "_Y"]


# Panel (b) of the flow figure: L[pi] at lambda/y^2 = 0.01, with sigma held at zero and released,
# and the line L[(0)^{N_f/2},(pi)^{N_f/2}], which keeps holonomy 1/2 and does not screen
def draw_slow_screening(ax):
    x_min, x_max = -6.5, 12
    ax.axvspan(LOG_LAMBDA_OVER_Y2, 0, color=GNY_FILL, lw=0)
    ax.axvspan(0, x_max, color=CRIT_FILL, lw=0)
    x, fields = load_profile("condensate_0.01")
    log_lambda_r = x + LOG_LAMBDA_OVER_Y2
    x0, fields0 = load_profile("screen_0.01")
    # The C_pi-symmetric flow does not depend on lambda; its sign of Sigma is a choice (CT image)
    x_split, fields_split = load_profile("split")
    log_lambda_r_split = x_split + LOG_LAMBDA_OVER_Y2
    ax.plot(x0 + LOG_LAMBDA_OVER_Y2, fields0[0], color=PHASE_B, ls="--", lw=1.0)
    ax.plot(log_lambda_r_split, fields_split[0], color=PHASE_B, ls="-.", lw=1.0)
    ax.plot(log_lambda_r, fields[0], color=PHASE_B, lw=1.1)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.03, 0.75)
    ax.set_yticks([0, 0.25, 0.5])
    ax.set_yticklabels(["$0$", "$\\frac{1}{4}$", "$\\frac{1}{2}$"])
    ax.set_xlabel("$\\log\\lambda r$", labelpad=1)
    ax.set_ylabel("holonomy $a_\\varphi$", color=PHASE_B)
    twin = ax.twinx()
    twin.plot(log_lambda_r, fields[1], color=MATTER, lw=1.1)
    twin.plot(log_lambda_r_split, -fields_split[1], color=MATTER, ls="-.", lw=1.0)
    twin_top = 0.42
    twin.set_ylim(-0.03 / 0.75 * twin_top, twin_top)
    twin.set_yticks([0, 0.1, 0.2, 0.3])
    twin.set_ylabel("$\\Sigma$", color=MATTER, labelpad=2)
    twin.tick_params(direction="in")
    ax.text(-6.1, 0.735, "free", color=NEUTRAL, fontsize=8.5, va="top")
    ax.text(-4.4, 0.735, "GNY", color=NEUTRAL, fontsize=8.5, va="top")
    ax.text(0.3, 0.735, "GNQED$_3$", color=NEUTRAL, fontsize=8.5, va="top")
    ax.text(11.6, 0.6, "$L[(0)^{N_f/2},(\\pi)^{N_f/2}]$", ha="right", fontsize=8.5)
    ax.text(11.6, 0.27, "$L[\\pi]$", ha="right", fontsize=8.5)
    ax.text(5.4, 0.1, "$\\sigma=0$", color=PHASE_B, fontsize=8.5, ha="left")
    ax.text(2.6, 0.37, "condensate", color=MATTER, fontsize=8.5, ha="left")
    ax.text(-0.13, 1.02, "(b)", transform=ax.transAxes, fontsize=9.6, va="bottom")


# Figure for section 6.2: the regimes of the flows and L[pi] at small lambda/y^2
def make_flow_figure():
    plt.rcParams.update({"axes.labelsize": 9.6, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5})
    fig = plt.figure(figsize=(6.3, 2.75))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.22,
                            left=0.01, right=0.92, top=0.93, bottom=0.17)
    draw_qedgn_panel(add_panel_axes(fig, 453.6, 198.0, 191.0))   # page 453.6 x 198 pt; panel (a) left of 191 pt
    draw_slow_screening(fig.add_subplot(grid[0, 1]))
    fig.savefig(os.path.join(OUTPUT, "qedgn_flowchart.pdf"))
    plt.close(fig)


# Draw a radial flow as the curve (a_phi(r), Sigma(r)) with an arrow halfway along it
def draw_trajectory(ax, holonomy, condensate, color, style="-"):
    ax.plot(holonomy, condensate, color=color, lw=1.2, ls=style)
    length = np.cumsum(np.hypot(np.diff(holonomy), np.diff(condensate)))
    middle = int(np.searchsorted(length, 0.5 * length[-1]))
    ax.annotate("", xy=(holonomy[middle + 1], condensate[middle + 1]), xytext=(holonomy[middle], condensate[middle]),
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color=color, mutation_scale=9))


# Conformal figure: log g of the lines with standard flavors over (alpha, Sigma), its critical points,
# the radial flows of section 6.2, the roots of the lines with alternate flavors, and their expected
# flows when C_pi or their flavor symmetry is broken
def draw_landscape(ax):
    grid = np.load(os.path.join(POTENTIALS, "r1_potential_grid.npz"))
    holonomy, condensate, logg = grid["alpha"], grid["c"], grid["logg_std"]
    shades = matplotlib.colors.LinearSegmentedColormap.from_list("logg", ["#FFFFFF", "#E2E2E2", "#A6A6A6"])   # maps of log g
    image = ax.contourf(holonomy, condensate, logg.T, levels=np.linspace(0, 0.3, 13), cmap=shades, extend="max")
    ax.contour(holonomy, condensate, logg.T, levels=np.linspace(0.025, 0.275, 11), colors=NEUTRAL, linewidths=0.35, alpha=0.55)
    valley = np.load(os.path.join(POTENTIALS, "r2_valley_curves.npz"))
    for sign in (1, -1):
        ax.plot(valley["alpha"], sign * valley["c_star"][0], color=MATTER, lw=0.7, ls="--")
    # Screening flows of L[pi] (red) and the flow at pi flux shared by the split line and L[(pi/2)^n+,(-pi/2)^n-]
    _, flow = load_profile("screen_1")
    draw_trajectory(ax, flow[0], flow[1] + 0.004, PHASE_B)
    _, flow = load_profile("condensate_0.01")
    draw_trajectory(ax, flow[0], flow[1], PHASE_B)
    _, flow = load_profile("split")
    draw_trajectory(ax, flow[0], flow[1], MATTER)
    _, quarter = load_profile("quarter")
    quarter_root = quarter[1][-1]
    # Expected flows of the line with alternate flavors when a symmetry is broken (not computed)
    fate_color = dict(color=NEUTRAL, lw=0.9, ls=(0, (1.5, 1.5)))
    # Breaking the flavor symmetry: alternate flavors turn standard, down to L[pi/2] along alpha = 1/2
    t = np.linspace(0, 1, 60)
    arc_alpha = 0.488 - 0.075 * np.sin(np.pi * t)
    arc_sigma = (quarter_root - 0.012) + (SIGMA_STAR + 0.012 - quarter_root + 0.012) * t
    ax.plot(arc_alpha, arc_sigma, **fate_color)
    ax.annotate("", xy=(arc_alpha[-1], arc_sigma[-1]), xytext=(arc_alpha[-4], arc_sigma[-4]),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color=NEUTRAL, mutation_scale=8))
    # Breaking C_pi: the holonomy leaves pi flux, and the line is expected to screen
    ax.annotate("", xy=(0.975, -0.02), xytext=(0.525, quarter_root + 0.005),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color=NEUTRAL, ls=(0, (1.5, 1.5)), mutation_scale=8,
                                connectionstyle="arc3,rad=0.2"))
    ax.text(0.372, -0.205, "flavor\nbroken", color=NEUTRAL, fontsize=8.5, ha="right", va="center", linespacing=1.0, bbox=LABEL_BOX)
    ax.text(0.76, -0.075, "$\\mathsf{C}_\\pi$ broken", color=NEUTRAL, fontsize=8.5, ha="center", va="center", bbox=LABEL_BOX)
    # Critical points
    ax.plot([0, 1], [0, 0], "o", color=PHASE_A, ms=4, zorder=5, clip_on=False)
    ax.plot([0.5, 0.5], [SIGMA_STAR, -SIGMA_STAR], "o", color=MATTER, ms=4, zorder=5)
    ax.plot([0.5], [quarter_root], "o", mfc="white", mec=MATTER, mew=1.0, ms=4, zorder=6)
    ax.plot([0.5], [0], "o", mfc="white", mec=PHASE_B, mew=1.0, ms=4.5, zorder=6)
    ax.text(0.53, SIGMA_STAR - 0.025, "$L[\\frac{\\pi}{2}]$", color=MATTER, fontsize=9, va="top", bbox=LABEL_BOX)
    ax.text(0.53, -SIGMA_STAR + 0.025, "$L[-\\frac{\\pi}{2}]$", color=MATTER, fontsize=9, va="bottom", bbox=LABEL_BOX)
    ax.text(0.53, quarter_root + 0.055, "$\\frac{n_-}{N_f}=\\frac{1}{4}$", color=MATTER, fontsize=8.5, ha="left", va="center", bbox=LABEL_BOX)
    ax.text(0.085, 0.025, "trivial", color=PHASE_A, fontsize=9, va="bottom", bbox=LABEL_BOX)
    ax.text(0.03, 0.37, "$L[\\pi]$, $\\frac{\\lambda}{y^2}=10^{-2}$", color=PHASE_B, fontsize=8.5, ha="left", bbox=LABEL_BOX)
    ax.text(0.22, -0.035, "$L[\\pi]$, $\\frac{\\lambda}{y^2}=1$", color=PHASE_B, fontsize=8.5, ha="center", va="top", bbox=LABEL_BOX)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.52, 0.52)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["$0$", "$\\frac{1}{4}$", "$\\frac{1}{2}$", "$\\frac{3}{4}$", "$1$"])
    ax.set_yticks([-0.5, -0.25, 0, 0.25, 0.5])
    ax.set_yticklabels(["$-\\frac{1}{2}$", "$-\\frac{1}{4}$", "$0$", "$\\frac{1}{4}$", "$\\frac{1}{2}$"])
    ax.set_xlabel("holonomy $\\alpha$", labelpad=1)
    ax.set_ylabel("condensate $\\Sigma$", labelpad=1)
    return image


# Legend of the conformal figure, drawn beside the plot
def draw_conformal_legend(fig):
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], color=PHASE_B, lw=1.2, label="flows of $L[\\pi]$"),
        Line2D([], [], color=MATTER, lw=1.2, label="flows at $\\pi$-flux"),
        Line2D([], [], color=MATTER, lw=0.7, ls="--", label="roots of the gap equation"),
        Line2D([], [], color=NEUTRAL, lw=0.9, ls=(0, (1.5, 1.5)), label="a symmetry broken (expected)"),
        Line2D([], [], color=PHASE_A, marker="o", ms=4, ls="", label="trivial line"),
        Line2D([], [], color=MATTER, marker="o", ms=4, ls="", label="$L[\\pm\\frac{\\pi}{2}]$ with condensate"),
        Line2D([], [], mfc="white", mec=MATTER, mew=1.0, marker="o", ms=4, ls="",
               label="$L[(\\frac{\\pi}{2})^{n_+},(-\\frac{\\pi}{2})^{n_-}]$"),
        Line2D([], [], mfc="white", mec=PHASE_B, mew=1.0, marker="o", ms=4.5, ls="", label="lines with $\\Sigma=0$"),
    ]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.675, 0.53), frameon=False, fontsize=8.5,
               handlelength=1.8, labelspacing=0.75, borderaxespad=0)


# Figure for section 6.3: the conformal lines in the plane of the holonomy and the condensate
def make_conformal_figure():
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9.6, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5})
    fig = plt.figure(figsize=(6.3, 3.0))
    ax = fig.add_axes([0.088, 0.15, 0.47, 0.81])
    image = draw_landscape(ax)
    bar_axes = fig.add_axes([0.568, 0.15, 0.013, 0.81])
    bar = fig.colorbar(image, cax=bar_axes, ticks=[0, 0.1, 0.2, 0.3])
    bar.ax.tick_params(labelsize=8.5, direction="in", width=0.5)
    bar.set_label("$\\log g/N_f$, standard flavors", labelpad=4, fontsize=9)
    bar.outline.set_linewidth(0.5)
    draw_conformal_legend(fig)
    fig.savefig(os.path.join(OUTPUT, "qedgn_conformal.pdf"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUTPUT, exist_ok=True)
    set_style()
    make_flow_figure()
    make_conformal_figure()
    print("wrote", os.listdir(OUTPUT))

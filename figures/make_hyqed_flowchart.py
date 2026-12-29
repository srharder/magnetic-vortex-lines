"""Draw figure 16 of the vortex-lines paper, hyqed_flowchart.pdf (fig:hyqed-flowchart), included at textwidth.

  (a) the regimes of the bulk of Higgs-Yukawa-QED3 along the radius and what the pi-flux lines do in each
      (drawn by make_flowcharts.py);
  (b) the condensate s of a paired line against log y^2 r for lambda_4/y^2 = 0, 1, 10
      (computations/qed3_lifting_hyqed_condensate_20261219/data/fig16b_profiles.npz);
  (c) the holonomy of the normal lines against log lambda r
      (computations/qed3_flow_figures_20261219/data/qed3_Lpi_continuum.npz).

The figure is drawn in one pass at the text width of the paper (472 pt), so text prints at the sizes
set here: axis labels 10 pt, tick labels, legends and annotations 9 pt, the smallest labels 8.5 pt.

Usage:  python make_hyqed_flowchart.py [output_folder]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.interpolate import CubicSpline

from make_flowcharts import add_panel_axes, draw_hyqed_panel

COMPUTATIONS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "computations")
OUT = sys.argv[1] if len(sys.argv) > 1 else "."


# Slice a 1D curve (x, y) to the plotted x-window [xmin, xmax] so dash phases start cleanly at xmin.
def window(x, y, xmin, xmax):
    m = (x >= xmin - 1e-9) & (x <= xmax + 1e-9)
    return x[m], y[m]


# Place axes from its frame in points, y downward from the top edge of the figure.
def axes_pt(fig, W, H, x0, y0, x1, y1):
    return fig.add_axes([x0 / W, 1 - y1 / H, (x1 - x0) / W, (y1 - y0) / H])


# Draw the figure.
def main():
    PHASE_B, MATTER, NEUTRAL = "#C44E52", "#1B7F79", "#555555"
    HY_FILL, GAUGE_FILL = "#F3E9D2", "#E7E4F3"                        # regime bands
    LABEL, TEXT, SMALL, LETTER = 10, 9, 8.5, 10

    plt.rcParams.update({
        "text.usetex": False, "mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10"],
        "axes.formatter.use_mathtext": True, "axes.unicode_minus": True, "font.size": TEXT,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "in",
        "ytick.direction": "in", "xtick.labelsize": TEXT, "ytick.labelsize": TEXT, "axes.labelsize": LABEL,
        "legend.frameon": False, "pdf.fonttype": 42, "lines.solid_joinstyle": "round", "path.simplify": False})

    W, H = 472.0, 290.0
    db = np.load(os.path.join(COMPUTATIONS, "qed3_lifting_hyqed_condensate_20261219", "data", "fig16b_profiles.npz"))
    dc = np.load(os.path.join(COMPUTATIONS, "qed3_flow_figures_20261219", "data", "qed3_Lpi_continuum.npz"))
    S0 = float(db["s0"])
    fig = plt.figure(figsize=(W / 72, H / 72))

    # --- (a) the regimes along the radius (make_flowcharts.py), left of 248 pt --------------------------
    draw_hyqed_panel(add_panel_axes(fig, W, H, 248.0))

    # --- (b) the condensate of a paired line ------------------------------------
    B = axes_pt(fig, W, H, 272, 16, 466, 124)
    for sp in ("top", "right"):
        B.spines[sp].set_visible(False)
    B.axvspan(0, 12, color=HY_FILL, lw=0, zorder=0)
    B.axhline(S0, color=MATTER, lw=0.6, dashes=(3, 2), zorder=1)
    B.plot(*window(db["x_lam4_0"], db["s_lam4_0"], -6.0, 12.0), color=MATTER, lw=1.5)
    B.plot(*window(db["x_lam4_1"], db["s_lam4_1"], -6.0, 12.0), color=MATTER, lw=1.2, dashes=(3.7, 1.6))
    B.plot(*window(db["x_lam4_10"], db["s_lam4_10"], -6.0, 12.0), color=MATTER, lw=1.2, dashes=(6.4, 1.6, 1.0, 1.6))
    B.plot(*window(db["x_normal"], db["s_normal"], -6.0, 12.0), color=NEUTRAL, lw=1.3, dashes=(1.0, 1.2))
    B.set_xlim(-6, 12); B.set_ylim(-0.025, 0.8)
    B.set_xticks(np.arange(-6, 13, 2)); B.set_yticks([0, 0.2, 0.4, 0.6])
    B.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter(r"$%.1f$"))
    B.set_xlabel(r"$\log y^2r$", labelpad=1); B.set_ylabel(r"condensate $s$", color=MATTER, labelpad=3)
    B.text(-3, 0.035, "free", ha="center", va="bottom", color=NEUTRAL, fontsize=SMALL)
    B.text(11.9, 0.035, "Higgs-Yukawa", ha="right", va="bottom", color=NEUTRAL, fontsize=SMALL)
    B.text(-5.55, 0.775, "paired lines:\n$a_\\varphi=\\frac{1}{2}$\nat every $r$", ha="left", va="top", color=PHASE_B,
           fontsize=SMALL, linespacing=1.25)
    B.text(11.9, S0 + 0.012, "$s_0$", ha="right", va="bottom", color=MATTER, fontsize=SMALL)
    B.legend([Line2D([], [], color=MATTER, lw=1.5), Line2D([], [], color=MATTER, lw=1.2, dashes=(3.7, 1.6)),
              Line2D([], [], color=MATTER, lw=1.2, dashes=(6.4, 1.6, 1.0, 1.6)),
              Line2D([], [], color=NEUTRAL, lw=1.3, dashes=(1.0, 1.2))],
             [r"paired, $\lambda_4/y^2=0$", r"paired, $\lambda_4/y^2=1$", r"paired, $\lambda_4/y^2=10$",
              r"normal $L[\frac{\pi}{2}]$"], loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=SMALL,
             handlelength=2.2, handletextpad=0.5, borderpad=0, borderaxespad=0, labelspacing=0.25)

    # --- (c) the holonomy of the normal lines -------------------------------------
    C = axes_pt(fig, W, H, 272, 170, 466, 262)
    for sp in ("top", "right"):
        C.spines[sp].set_visible(False)
    C.axvspan(0, 12, color=GAUGE_FILL, lw=0, zorder=0)
    C.axhline(0.5, color=NEUTRAL, lw=1.4, zorder=2)
    xc, a_pi = window(dc["x"], dc["a_Lpi"], -4.0, 12.0)
    _, a_0 = window(dc["x"], dc["a_L0"], -4.0, 12.0)
    C.plot(xc, a_pi, color=PHASE_B, lw=1.4, zorder=3)
    C.plot(xc, a_0, color=PHASE_B, lw=1.4, dashes=(3.7, 1.6), zorder=3)
    xs = float(np.log(float(dc["lam_rs"])))
    ys = float(CubicSpline(xc, a_pi)(xs))
    C.plot([xs], [ys], "o", ms=3.4, color=PHASE_B, zorder=4)
    C.annotate(r"$\lambda r_s\approx21.8$", xy=(xs + 0.15, ys - 0.01), xytext=(-3.7, 0.2), color=PHASE_B,
               fontsize=SMALL, va="center", arrowprops=dict(arrowstyle="-", color=PHASE_B, lw=0.5, shrinkA=1, shrinkB=0))
    C.set_xlim(-4, 12); C.set_ylim(-0.04, 1.06)
    C.set_xticks([-4, 0, 4, 8, 12]); C.set_yticks([0, 0.5, 1]); C.set_yticklabels(["$0$", r"$\frac{1}{2}$", "$1$"])
    C.set_xlabel(r"$\log\lambda r$", labelpad=1); C.set_ylabel(r"holonomy $a_\varphi$", color=PHASE_B, labelpad=3)
    C.text(-2, 1.04, "free", ha="center", va="top", color=NEUTRAL, fontsize=SMALL)
    C.text(11.9, 0.62, "gauge field dynamical, $\\Phi=0$", ha="right", va="bottom", color=NEUTRAL, fontsize=SMALL)
    C.legend([Line2D([], [], color=PHASE_B, lw=1.4), Line2D([], [], color=PHASE_B, lw=1.4, dashes=(3.7, 1.6)),
              Line2D([], [], color=NEUTRAL, lw=1.4)],
             [r"normal $L[\pi]$", r"normal $L[0]$", r"$L_e$, $L_m$, $L[\pm\frac{\pi}{2}]$"], loc="lower right",
             bbox_to_anchor=(1.0, 0.1), fontsize=SMALL, handlelength=2.2, handletextpad=0.5, borderpad=0,
             borderaxespad=0, labelspacing=0.25)

    for x, y, s in [(226, 4, "(b)"), (226, 156, "(c)")]:
        fig.text(x / W, 1 - y / H, s, fontsize=LETTER, va="top", ha="left")

    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(OUT, "hyqed_flowchart.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    print("Wrote", out_path)


if __name__ == "__main__":
    main()

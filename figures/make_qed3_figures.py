"""Draw figures 7, 9, 10 and 11 of the vortex-lines paper from the data in computations/.

Figures (file name -> label in main.tex, width at which main.tex includes it):
  sqed_current_saddles.pdf    fig:sqed-potential     textwidth        current and pi-flux saddles of scalar QED3
  qed3_halfflux_flows.pdf     fig:qed-flows-std      0.72 textwidth   holonomy profiles of the pi-flux lines of QED3
  qed3_potential_flows.pdf    fig:qed-flow-overview  textwidth        holonomy potential and flows of QED3
  qed3_stability_lifting.pdf  fig:qed-stability      textwidth        stability of the current-free lines, endpoints

Data (in computations/): sqed_current_saddles_20261219 (figure 7), qed3_flow_figures_20261219 (figures 9, 10),
qed3_lifting_hyqed_condensate_20261219 (figure 11(a)), qedgn_endpoints_20261213 (figure 11(b)).
Positions are given in PDF points of the figure, with y downward from its top edge.

Text sizes are set by the size at which they print in the paper (12 pt body text, text width 472 pt):
axis labels 10 pt, tick labels, legends and annotations 9 pt, the smallest labels 8 pt.

Usage:  python make_qed3_figures.py [output_folder]
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.ticker import FormatStrFormatter
from numpy.polynomial.legendre import legvander

COMPUTATIONS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "computations")
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
ENDPOINTS = os.path.join(COMPUTATIONS, "qedgn_endpoints_20261213", "data", "A")
TEXTWIDTH = 472.03                     # pt, text width of main.tex

# Colors of the paper
PHASE_A, PHASE_B, MATTER, NEUTRAL = "#1F4E9C", "#C44E52", "#1B7F79", "#555555"
LOGG_MAP = LinearSegmentedColormap.from_list("logg", ["#FFFFFF", "#E2E2E2", "#A6A6A6"])   # maps of log g and of V

# Printed text sizes (pt)
LABEL, TEXT, SMALL, LETTER = 10, 9, 8, 10


def paper_style():
    plt.rcParams.update({
        "text.usetex": False, "mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10"],
        "axes.formatter.use_mathtext": True, "axes.unicode_minus": True,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.minor.visible": False, "ytick.minor.visible": False,
        "legend.frameon": False, "savefig.dpi": 400, "pdf.fonttype": 42,
        "lines.solid_joinstyle": "round", "lines.dash_joinstyle": "round", "path.simplify": False})


def sizes(W, fraction):
    """Font size in the figure that prints at p points, for a figure W pt wide included at fraction*textwidth."""
    scale = fraction * TEXTWIDTH / W
    return lambda p: p / scale


def affine(px, val):
    """Map from PDF points of the original figure to data, fixed by its tick marks."""
    a, b = np.polyfit(px, val, 1)
    return lambda q: a * np.asarray(q) + b


def load(folder, name):
    return np.load(os.path.join(COMPUTATIONS, folder, "data", f"{name}.npz"), allow_pickle=False)


def axes_pt(fig, W, H, x0, y0, x1, y1):
    """Axes from its frame in PDF points (y downward from the top edge)."""
    return fig.add_axes([x0 / W, 1 - y1 / H, (x1 - x0) / W, (y1 - y0) / H])


def open_frame(size, *axs):
    for ax in axs:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=size)


def arrow(ax, tail, tip, color, lw=0.9, scale=6, **kw):
    ax.annotate("", xy=tip, xytext=tail, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0,
                                                         shrinkB=0, mutation_scale=scale), **kw)


HALF_TICKS = ["$0$", "", r"$\frac{1}{2}$", "", "$1$"]


# --- current and pi-flux saddles of scalar QED3 -----------------------------------------------------
def fig_sqed_current_saddles():
    pa = load("sqed_current_saddles_20261219", "panel_a_curves")
    bc = load("sqed_current_saddles_20261219", "panels_bc_profiles")            # finest lattice, h = 0.025, n = 192
    x, x_nodes = bc["fine_rho_full"], bc["fine_rho_nodes"]
    c_screen, c_anti = bc["fine_Fn_screen"], bc["fine_Fn_anti"]                 # extended linearly to the tube
    c_screen = np.r_[max(0.0, 2 * c_screen[0] - c_screen[1]), c_screen]
    c_anti = np.r_[min(0.0, 2 * c_anti[0] - c_anti[1]), c_anti]
    W, H = 479.0331, 196.0
    F = sizes(W, 1.0)
    Xa = affine([44.2, 87.0, 129.9, 172.8, 215.6], [0, .25, .5, .75, 1])
    Ya = affine([148.0, 132.2, 116.5, 100.7, 85.0, 69.2, 53.5, 37.7, 22.0], np.arange(-4, 5) * 0.02)
    Xb = affine([274.6, 321.0, 367.4, 413.8, 460.2], [-4, 0, 4, 8, 12])
    Yb = affine([78.0, 48.1, 18.2], [0, .5, 1]); Yc = affine([148.2, 121.8, 95.5], [-1, 0, 1])
    fig = plt.figure(figsize=(W / 72, H / 72))
    A = axes_pt(fig, W, H, 50.0, 15.2, 215.6, 154.7)
    B = axes_pt(fig, W, H, 280.0, 15.2, 471.8, 81.0)
    C = axes_pt(fig, W, H, 280.0, 88.9, 471.8, 154.7)
    open_frame(F(TEXT), A, B, C)
    # (a) the current against the holonomy
    A.axhline(0, color=NEUTRAL, lw=0.5, zorder=0)
    A.plot(pa["alpha"], pa["F_crit"], color="black", lw=1.5)
    A.plot(pa["alpha"], pa["F_tricrit"], color=NEUTRAL, lw=1.2, dashes=(4, 2))
    A.plot([0.73, 0.51], [0.034, 0.002], color=PHASE_B, lw=0.5)
    A.plot(0.5, 0.0, "o", ms=4.5, mfc=PHASE_B, mec=PHASE_B, mew=1.0, zorder=5)
    for x0, x1 in [(0.33, 0.15), (0.71, 0.89)]:
        arrow(A, (x0, 0.010), (x1, 0.010), PHASE_A, scale=7)
    for xc in (0.24, 0.80):
        A.text(xc, 0.0145, "screening", color=PHASE_A, fontsize=F(TEXT), ha="center", va="baseline")
    A.text(0.99, 0.052, "$\\pi$-flux saddle,\n$\\partial_\\alpha F=-0.74$", color=PHASE_B, fontsize=F(TEXT),
           ha="right", va="center", linespacing=1.3)
    A.set_xlim(0, 1); A.set_ylim(Ya(154.7), Ya(15.2))
    A.set_xticks([0, .25, .5, .75, 1]); A.set_xticklabels(HALF_TICKS)
    A.set_yticks(np.arange(-4, 5) * 0.02); A.yaxis.set_major_formatter(FormatStrFormatter(r"$%.2f$"))
    A.set_xlabel(r"holonomy $\alpha$", fontsize=F(LABEL)); A.set_ylabel(r"current $F=\partial_\alpha V$", fontsize=F(LABEL))
    A.legend([Line2D([], [], color="black", lw=1.5), Line2D([], [], color=NEUTRAL, lw=1.2, dashes=(4, 2))],
             ["critical, $\\Sigma$ from\nthe gap equation", r"tricritical, $\Sigma=0$"], loc="lower left",
             bbox_to_anchor=(0.02, 0.025), fontsize=F(TEXT), handlelength=1.8, handletextpad=0.5, borderpad=0,
             borderaxespad=0, labelspacing=0.4)
    # (b), (c) the two C_pi images
    B.plot(x, bc["fine_a_screen"], color=PHASE_A, lw=1.3); B.plot(x, bc["fine_a_anti"], color=PHASE_B, lw=1.3)
    B.set_xlim(-4, Xb(471.8)); B.set_ylim(Yb(81.0), Yb(15.2))
    B.set_xticks([-4, 0, 4, 8, 12]); B.set_xticklabels([])
    B.set_yticks([0, .5, 1]); B.set_yticklabels(["$0$", r"$\frac{1}{2}$", "$1$"])
    B.set_ylabel(r"$a_\varphi$", fontsize=F(LABEL))
    B.text(0.02, 0.95, r"$\mathsf{C}_\pi$ images, $\lambda/\lambda_4=0$", transform=B.transAxes, fontsize=F(TEXT), va="top")
    B.text(0.995, 0.70, r"cloud flux $+\frac{1}{2}$", color=PHASE_B, transform=B.transAxes, fontsize=F(TEXT), ha="right", va="center")
    B.text(0.995, 0.25, r"cloud flux $-\frac{1}{2}$", color=PHASE_A, transform=B.transAxes, fontsize=F(TEXT), ha="right", va="center")
    C.axhline(0, color=NEUTRAL, lw=0.5, zorder=0)
    C.plot(np.r_[x[0], x_nodes], c_screen, color=PHASE_A, lw=1.3); C.plot(np.r_[x[0], x_nodes], c_anti, color=PHASE_B, lw=1.3)
    C.set_xlim(-4, Xb(471.8)); C.set_ylim(Yc(154.7), Yc(88.9))
    C.set_xticks([-4, 0, 4, 8, 12]); C.set_yticks([-1, 0, 1])
    C.set_xlabel(r"$\log\lambda r$", fontsize=F(LABEL)); C.set_ylabel(r"$F[r]$ (norm.)", fontsize=F(LABEL))
    for x, y, s in [(4.0, 4.0, "(a)"), (236.0, 4.0, "(b)"), (236.0, 82.0, "(c)")]:
        fig.text(x / W, 1 - y / H, s, fontsize=F(LETTER), va="top", ha="left")
    fig.savefig(os.path.join(OUT, "sqed_current_saddles.pdf")); plt.close(fig)


# --- holonomy profiles of the pi-flux lines of QED3 -----------------------------------------------
# Draw Figure 9 (fig:qed-flows-std, qed3_halfflux_flows.pdf).
def fig_halfflux_flows():
    d = load("qed3_flow_figures_20261219", "qed3_fig9_fig16c_flows")
    dl = load("qed3_flow_figures_20261219", "qed3_Lpi_continuum")                               # L[pi] and L[0]: refined_Lpi.py, same x
    x = d["x"]
    m = x <= 16.0 + 1e-9
    xp = x[m]
    W, H = 288.4836, 236.0                # 175.2 pt of plot, and the legend below it
    F = sizes(W, 0.72)
    X = affine([44.3, 90.9, 137.5, 184.1, 230.7, 277.3], [-4, 0, 4, 8, 12, 16])
    Y = affine([138.0, 106.6, 75.1, 43.7, 12.2], [0, .25, .5, .75, 1])
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = axes_pt(fig, W, H, 37.3, 7.2, 277.3, 143.0)
    open_frame(F(TEXT), ax)
    ax.plot(xp, dl["a_Lpi"][m], color=PHASE_A, lw=1.5)             # L[pi], screens
    ax.plot(xp, dl["a_L0"][m], color=PHASE_B, lw=1.5)              # L[0], antiscreens
    ax.plot([-4.0, 16.0], [0.5, 0.5], color="black", lw=1.5)      # stable current-free lines (starts at tube x=-4)
    for key in ("a_unstable_up", "a_unstable_down"):              # unstable line, two flows
        ax.plot(xp, d[key][m], color=NEUTRAL, lw=1.5, dashes=(4, 1.6))
    ax.set_xlim(X(37.3), X(277.3)); ax.set_ylim(Y(143.0), Y(7.2))
    ax.set_xticks([-4, 0, 4, 8, 12, 16]); ax.set_yticks([0, .25, .5, .75, 1]); ax.set_yticklabels(HALF_TICKS)
    ax.set_xlabel(r"$\log(\lambda r)$", fontsize=F(LABEL), labelpad=2)
    ax.set_ylabel(r"holonomy $a_\varphi$", fontsize=F(LABEL), labelpad=2)
    ax.text(0.99, 0.75, "tube at $\\lambda\\epsilon=e^{-4}$, holonomy $\\frac{1}{2}$\nleading order in $1/N_f$",
            transform=ax.transAxes, ha="right", va="top", fontsize=F(TEXT), linespacing=1.4)
    handles = [Line2D([], [], color=PHASE_A, lw=1.5), Line2D([], [], color=PHASE_B, lw=1.5),
               Line2D([], [], color="black", lw=1.5), Line2D([], [], color=NEUTRAL, lw=1.5, dashes=(4, 1.6))]
    labels = [r"$L[\pi]$: screens to the trivial line",
              r"$L[0]=\mathsf{C}_\pi(L[\pi])$: antiscreens to $\kappa_{\mathcal{M}}=1$",
              r"$L[(0)^{\frac{N_f}{2}},(\pi)^{\frac{N_f}{2}}]$, $L[\pm\frac{\pi}{2}]$: stable, conformal",
              r"$L[(\frac{\pi}{2})^{\frac{N_f}{2}},(-\frac{\pi}{2})^{\frac{N_f}{2}}]$: unstable, two flows"]
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(37.3 / W, 1 - 173.0 / H), fontsize=F(TEXT),
               handlelength=2.0, borderpad=0, borderaxespad=0, labelspacing=0.45)
    fig.savefig(os.path.join(OUT, "qed3_halfflux_flows.pdf")); plt.close(fig)


# --- holonomy potential and flows of QED3 ----------------------------------------------------------
# Draw Figure 10 (fig:qed-flow-overview, qed3_potential_flows.pdf).
def fig_potential_flows():
    dp = load("qed3_flow_figures_20261219", "qed3_potentials")
    df = load("qed3_flow_figures_20261219", "qed3_fig10b_flows")
    W, H = 470.0394, 240.0                # 206.5 pt of panels, and the legend of (b) below them
    F = sizes(W, 1.0)
    vmax = np.log(2.0)
    minpe = [pe.Stroke(linewidth=3.4, foreground="black"), pe.Normal()]
    fig = plt.figure(figsize=(W / 72, H / 72))
    A = axes_pt(fig, W, H, 39.4, 21.3, 200.3, 173.8)
    B = axes_pt(fig, W, H, 248.5, 21.3, 428.8, 173.8)
    cax = axes_pt(fig, W, H, 432.4, 21.3, 436.6, 173.8)
    open_frame(F(TEXT), A, B)
    # (a) the potential of one standard and one alternate flavor
    a1 = dp["alpha_1d"]
    vs = dp["V_std_2pi_1d"]
    va = dp["V_alt_2pi_1d"]
    v_half = float(np.interp(0.5, a1, vs))
    A.axvline(0.5, color="#CCCCCC", lw=0.6, zorder=0)
    A.plot(a1, vs, color=PHASE_A, lw=1.4); A.plot(a1, va, color=PHASE_B, lw=1.4)
    A.plot([0.5, 0.5], [v_half + 0.012, 0.54], color=NEUTRAL, lw=0.5)
    A.plot([0.5], [v_half], "o", color="black", ms=3.6, mew=0)
    A.text(0.5, 0.60, "current-free lines\n" + r"$\log g/N_f=0.2799$", ha="center", va="center", fontsize=F(TEXT),
           linespacing=1.35, bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    for x0, x1, c, s, xt in [(0.29, 0.12, PHASE_A, "screens", 0.205), (0.71, 0.88, PHASE_B, "antiscreens", 0.80)]:
        arrow(A, (x0, 0.36), (x1, 0.36), c)
        A.text(xt, 0.385, s, color=c, fontsize=F(TEXT), ha="center", va="baseline")
    A.set_xlim(0, 1); A.set_ylim(0, 0.86)
    A.set_xticks([0, .25, .5, .75, 1]); A.set_xticklabels(HALF_TICKS)
    A.set_yticks(np.arange(8) / 10); A.yaxis.set_major_formatter(FormatStrFormatter(r"$%.1f$"))
    A.set_xlabel(r"holonomy $\alpha$", fontsize=F(LABEL)); A.set_ylabel("potential per flavor", fontsize=F(LABEL))
    A.legend([Line2D([], [], color=PHASE_A, lw=1.4), Line2D([], [], color=PHASE_B, lw=1.4)],
             [r"standard: $2\pi V_{\rm std}(\alpha)$", r"alternate: $2\pi V_{\rm std}(1-\alpha)$"],
             loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=F(TEXT), handlelength=1.5,
             handletextpad=0.6, borderpad=0, borderaxespad=0, labelspacing=0.35)
    # (b) 2 pi V_k / N_f with its minimum and computed flows
    B.imshow(dp["V_surface_2pi"], extent=[0.0, 1.0, 0.0, 1.0], origin="lower", cmap=LOGG_MAP, norm=Normalize(0, vmax),
             aspect="auto", interpolation="bilinear", zorder=0)
    B.contour(dp["alpha_grid"], dp["f_grid"], dp["V_surface_2pi"], levels=dp["contour_levels"],
              colors=NEUTRAL, linewidths=0.35, alpha=0.55, zorder=1)
    B.plot(*dp["minpath_exact"].T, color="white", lw=2.2, solid_capstyle="butt", path_effects=minpe, zorder=2)
    a_uv = df["alpha_uv"]
    f_alt = df["f_alt"]
    a_20 = np.clip(df["a_at_20"], 0.0, 1.0)
    is_open = df["is_open"].astype(bool)
    for x0, x1, yv in zip(a_uv, a_20, f_alt):
        sgn = 1.0 if x1 > x0 else -1.0
        tail, tip = x0 + sgn * 0.0139, x1 - sgn * 0.0195
        if sgn * (tip - tail) > 0.0:
            arrow(B, (tail, yv), (tip, yv), PHASE_B, zorder=4)
    mk = dict(ls="none", zorder=5, clip_on=False)
    B.plot(a_uv, f_alt, "s", ms=3.0, mfc=PHASE_B, mec="black", mew=0.4, **mk)
    B.plot(a_20[~is_open], f_alt[~is_open], "o", ms=3.6, mfc=PHASE_B, mec="black", mew=0.5, **mk)
    B.plot(a_20[is_open], f_alt[is_open], "o", ms=3.6, mfc="white", mec="black", mew=0.5, **mk)
    B.set_xlim(0, 1); B.set_ylim(0, 1)
    B.set_xticks([0, .25, .5, .75, 1]); B.set_xticklabels(HALF_TICKS)
    B.set_yticks(np.arange(6) / 5); B.yaxis.set_major_formatter(FormatStrFormatter(r"$%.1f$"))
    B.set_xlabel(r"holonomy $\alpha$", fontsize=F(LABEL)); B.set_ylabel(r"$k/N_f$", fontsize=F(LABEL))
    handles = [Line2D([], [], color="white", lw=2.2, solid_capstyle="butt", path_effects=minpe),
               Line2D([], [], marker="s", ms=3.0, mfc=PHASE_B, mec="black", mew=0.4, ls="none"),
               Line2D([], [], marker="o", ms=3.6, mfc=PHASE_B, mec="black", mew=0.5, ls="none"),
               Line2D([], [], marker="o", ms=3.6, mfc="white", mec="black", mew=0.5, ls="none")]
    fig.legend(handles, [r"minimum $\alpha_{\rm IR}(k)$", "tube holonomy", r"holonomy at $\log\lambda r=20$",
                         "still far from the minimum"], loc="upper left", bbox_to_anchor=(236.0 / W, 1 - 204.0 / H), ncol=2,
               fontsize=F(TEXT), handlelength=1.6, handletextpad=0.5, columnspacing=1.0, borderpad=0,
               borderaxespad=0, labelspacing=0.35)
    cb = fig.colorbar(cm.ScalarMappable(norm=Normalize(0, vmax), cmap=LOGG_MAP), cax=cax)
    cb.set_ticks(np.arange(7) / 10); cb.ax.minorticks_off()
    cb.ax.yaxis.set_major_formatter(FormatStrFormatter(r"$%.1f$"))
    cb.ax.tick_params(labelsize=F(SMALL + 0.5), direction="out", length=3, width=0.6); cb.outline.set_linewidth(0.6)
    cb.set_label(r"$2\pi V_k/N_f$", fontsize=F(TEXT))
    for x, s in [(4.0, "(a)"), (210.0, "(b)")]:
        fig.text(x / W, 1 - 4.0 / H, s, fontsize=F(LETTER), va="top", ha="left")
    fig.savefig(os.path.join(OUT, "qed3_potential_flows.pdf")); plt.close(fig)


# --- stability of the current-free lines, Delta log g at O(N_f^0) -----------------------------------
# Draw panel (a).
def draw_stability(fig, Wf, Hf, ox, oy, F):
    """The triangle of current-free lines, drawn in the points of its original 283 x 245 pt frame, placed at
    (ox, oy) in a figure Wf x Hf pt."""
    d = load("qed3_lifting_hyqed_condensate_20261219", "fig11a_surface")
    X, Ym, Z = d["X"], d["Y"], d["Delta_log_g"]
    A0, x_top = float(d["A0"]), float(d["x_top"])
    W, H = Wf, Hf
    levels = np.linspace(-0.1, 0.7, 17)
    norm = Normalize(levels[0], levels[-1])
    cols = [LOGG_MAP(norm((a + b) / 2)) for a, b in zip(levels[:-1], levels[1:])]
    ax = axes_pt(fig, W, H, 42.9 + ox, 21.9 + oy, 231.1 + ox, 210.0 + oy)
    cax = axes_pt(fig, W, H, 239.5 + ox, 90.4 + oy, 246.5 + ox, 197.8 + oy)
    open_frame(F(TEXT), ax)
    ax.contourf(X, Ym, Z, levels=levels, colors=cols, alpha=0.85, zorder=1)
    ax.add_patch(Polygon([(0, A0), (x_top, 1), (0, 1)], closed=True, facecolor=PHASE_B, edgecolor="none", alpha=0.13, zorder=1))
    ax.contour(X, Ym, Z, levels=[-0.05], colors=[NEUTRAL], linewidths=0.45, linestyles=[(0, (3.7, 1.6))], zorder=2)
    ax.contour(X, Ym, Z, levels=[0.0, 0.5], colors=[NEUTRAL], linewidths=0.45, zorder=2)
    cs_lab = ax.contour(X, Ym, Z, levels=[0.1, 0.2, 0.3, 0.4, 0.6], colors=[NEUTRAL], linewidths=0.45, zorder=2)
    ax.clabel(cs_lab, inline=True, inline_spacing=3.0, fmt=lambda v: f"${v:g}$", fontsize=F(SMALL), colors=NEUTRAL,
              manual=[(0.16, 0.22), (0.30, 0.38), (0.45, 0.56), (0.58, 0.61), (0.88, 0.94)])
    ax.plot([0, 1], [0, 1], color="black", lw=0.9, zorder=3)                # C-family
    ax.plot([0, x_top], [A0, 1], color=PHASE_B, lw=1.6, zorder=3)          # stability boundary
    arrow(ax, (0.6525, 0.6675), (0.5313, 0.7887), "black", scale=7, zorder=4)
    ax.plot([1], [1], "o", ms=4.2, mfc="black", mec="black", mew=1.0, clip_on=False, zorder=5)
    ax.plot([0], [0], "o", ms=4.2, mfc="white", mec="black", mew=1.0, clip_on=False, zorder=5)
    ax.plot([0], [1], "s", ms=3.8, mfc="black", mec="black", mew=0, clip_on=False, zorder=5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([0, .5, 1]); ax.set_xticklabels(["$0$", r"$\frac{1}{2}$", "$1$"])
    ax.set_yticks([0, A0, .5, 1]); ax.set_yticklabels(["$0$", "$0.236$", r"$\frac{1}{2}$", "$1$"])
    ax.set_xlabel(r"$s_1^2$", fontsize=F(LABEL), labelpad=1, loc="right"); ax.set_ylabel(r"$s_2$", fontsize=F(LABEL), labelpad=1)
    T = lambda x, y, s, **k: fig.text((x + ox) / W, 1 - (y + oy) / H, s, fontsize=F(TEXT), va="baseline", **k)
    T(46.0, 13.5, r"$L[(\frac{\pi}{2})^{\frac{N_f}{2}},(-\frac{\pi}{2})^{\frac{N_f}{2}}]$")
    T(233.0, 13.5, r"$L[\pm\frac{\pi}{2}]$: maximum", ha="right")
    T(48.6, 232.0, r"$L[(0)^{\frac{N_f}{2}},(\pi)^{\frac{N_f}{2}}]$: saddle")
    T(95.0, 55.6, r"unstable at $N_f=\infty$", color=PHASE_B, ha="center")
    T(95.0, 68.0, r"$\hat\Delta=\frac{1}{2}\pm ip_0$", color=PHASE_B, ha="center")
    T(160.0, 64.0, r"lower $g$", path_effects=[pe.withStroke(linewidth=3, foreground="#DADADA")])   # breaks the contour behind it
    T(150.0, 121.0, r"$\mathsf{C}$-family", rotation=45, rotation_mode="anchor")   # below the diagonal, clear of the contour labels
    T(53.5, 148.0, r"$\mathsf{T}$-family", rotation=90, rotation_mode="anchor")   # inside, along the axis s_1 = 0
    cb = fig.colorbar(cm.ScalarMappable(norm=BoundaryNorm(levels, len(cols)), cmap=ListedColormap(cols)), cax=cax,
                      ticks=[0, .2, .4, .6])
    cb.solids.set_alpha(0.85); cb.ax.minorticks_off()
    cb.ax.yaxis.set_major_formatter(FormatStrFormatter(r"$%.1f$"))
    cb.ax.tick_params(labelsize=F(SMALL + 0.5), direction="out", length=3, width=0.6); cb.outline.set_linewidth(0.6)
    cb.set_label(r"$\Delta\log g$ at $\mathcal{O}(N_f^0)$", fontsize=F(TEXT))


# Evaluate the endpoint gauge field A(theta) on the once-pierced sphere for panel (b).
def endpoint_gauge_field(name):
    """A(theta) of an endpoint saddle on the once-pierced sphere (qedgn_endpoints_20261213/code/sphere.py, kinds
    'end' and 'balanced'): (1 + cos theta)/4 + sin^2(theta) sum_k y_k P_k(cos theta)."""
    with open(os.path.join(ENDPOINTS, name)) as fh:
        e = json.load(fh)
    P, y = e["settings"]["P"], np.array(e["solution"])
    th = np.linspace(0, np.pi, 721); x = np.cos(th)
    return th, 0.5 + e["settings"]["q"] * np.sin(th / 2) ** 2 + (y[:P, None] * np.sin(th) ** 2 * legvander(x, P).T[:P]).sum(0)


# --- stability of the current-free lines, and the gauge field of the endpoints of its two corners ------------
# Assemble panels (a) and (b) of Figure 11 and save qed3_stability_lifting.pdf.
def fig_stability_lifting():
    W, H = 472.0, 250.0
    F = sizes(W, 1.0)
    fig = plt.figure(figsize=(W / 72, H / 72))
    draw_stability(fig, W, H, 0.0, 2.0, F)
    # (b) the gauge field of the lowest endpoints of L[+-pi/2] and L[(0)^{N_f/2},(pi)^{N_f/2}], |q_M| = 1/2,
    #     endpoint run with 7 Legendre functions per profile (Delta_end/N_f = 0.1345 and 0.0849)
    B = axes_pt(fig, W, H, 322.0, 40.0, 466.0, 198.0)
    open_frame(F(TEXT), B)
    th, A1 = endpoint_gauge_field("qed7.json"); _, A2 = endpoint_gauge_field("balanced7.json")
    B.plot(th, (1 + np.cos(th)) / 4, color=NEUTRAL, lw=1.0, dashes=(1, 1.3))
    B.plot(th, A1, color=PHASE_B, lw=1.5)
    B.plot(th, A2, color="black", lw=1.3, dashes=(4, 1.6))
    B.set_xlim(0, np.pi); B.set_ylim(0, 0.53)
    B.set_xticks([0, np.pi / 2, np.pi]); B.set_xticklabels(["$0$", r"$\frac{\pi}{2}$", r"$\pi$"])
    B.set_yticks([0, 0.25, 0.5]); B.set_yticklabels(["$0$", r"$\frac{1}{4}$", r"$\frac{1}{2}$"])
    B.set_xlabel(r"$\theta$", fontsize=F(LABEL), labelpad=1); B.set_ylabel(r"$A(\theta)$", fontsize=F(LABEL), labelpad=2)
    B.legend([Line2D([], [], color=PHASE_B, lw=1.5), Line2D([], [], color="black", lw=1.3, dashes=(4, 1.6)),
              Line2D([], [], color=NEUTRAL, lw=1.0, dashes=(1, 1.3))],
             [r"$L[\pm\frac{\pi}{2}]$", r"$L[(0)^{\frac{N_f}{2}},(\pi)^{\frac{N_f}{2}}]$", "uniform flux"],
             loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=F(SMALL), handlelength=1.8, handletextpad=0.5,
             borderpad=0, borderaxespad=0, labelspacing=0.3)
    for x, s in [(4.0, "(a)"), (292.0, "(b)")]:
        fig.text(x / W, 1 - 4.0 / H, s, fontsize=F(LETTER), va="top", ha="left")
    fig.savefig(os.path.join(OUT, "qed3_stability_lifting.pdf")); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    paper_style()
    fig_sqed_current_saddles()
    fig_halfflux_flows()
    fig_potential_flows()
    fig_stability_lifting()

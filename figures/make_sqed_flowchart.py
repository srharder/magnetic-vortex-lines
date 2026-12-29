"""Figure fig:sqed-flows of the vortex-lines paper (figures/sqed_flowchart.pdf), included at textwidth.

(a) the regimes of the bulk of scalar QED3 in the plane of lambda_4 r and lambda r, with what the pi-flux line is in each;
(b), (c) the holonomy and Sigma = r^2 sigma of the screened pi-flux saddle along the two routes.

Reads the screened saddles of the defect-RG run of 23 October 2026
(../computations/ahm_defect_rg_20261023/data/full_flows/saddle_u100.json, saddle_u0.0001.json).
Drawn at the text width of the paper (468 pt), so text prints at the sizes set here: axis labels 10 pt,
tick labels and annotations 9 pt, the smallest labels 8.5 pt.

Usage:  python make_sqed_flowchart.py [output_folder] [full_flows_folder]
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
FLOWS = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "computations", "ahm_defect_rg_20261023",
    "data", "full_flows")

RED, TEAL, GREY = "#C44E52", "#1B7F79", "#555555"
CREAM, LAV, IRGREY = "#F3E9D2", "#E7E4F3", "#E6E6E6"      # regime bands
LABEL, TEXT, SMALL, LETTER = 10, 9, 8.5, 10

plt.rcParams.update({
    "text.usetex": False, "mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10"],
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": True, "font.size": TEXT,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "in",
    "ytick.direction": "in", "xtick.labelsize": TEXT, "ytick.labelsize": TEXT, "axes.labelsize": LABEL,
    "pdf.fonttype": 42, "lines.solid_joinstyle": "round"})

D = {k: json.load(open(os.path.join(FLOWS, f))) for k, f in [("b", "saddle_u100.json"), ("c", "saddle_u0.0001.json")]}

fig = plt.figure(figsize=(6.5, 3.55))
gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], wspace=0.42, hspace=0.72, left=0.02, right=0.885, top=0.91,
                      bottom=0.115)

# --- (a) the regimes ---------------------------------------------------------------------------------
axA = fig.add_subplot(gs[:, 0]); axA.set_xlim(0, 1); axA.set_ylim(0, 1); axA.axis("off")
axA.annotate("", xy=(0.99, 0.95), xytext=(0.035, 0.95), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.8))
axA.text(0.99, 0.975, r"$\lambda_4 r$", ha="right", va="bottom", color=GREY, fontsize=TEXT)
axA.annotate("", xy=(0.035, 0.02), xytext=(0.035, 0.95), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.8))
axA.text(0.005, 0.03, r"$\lambda r$", ha="right", va="bottom", color=GREY, fontsize=TEXT, rotation=90)
xL, xR, yT, yB, w, h = 0.275, 0.785, 0.745, 0.255, 0.33, 0.165
pos = {"free": (xL, yT), "O": (xR, yT), "tri": (xL, yB), "CP": (xR, yB)}
text = {"free": "free scalars", "O": r"$O(2N_f)$ model", "tri": "tricritical\nscalar QED$_3$",
        "CP": "$\\mathbb{CP}^{N_f-1}$\nmodel"}
fill = {"free": "white", "O": CREAM, "tri": LAV, "CP": IRGREY}
note = {"free": "free monodromy\ndefect", "O": "monodromy defect,\n" r"$\Sigma\to\Sigma_*$",
        "tri": r"unstable at $\alpha=\frac{1}{2}$", "CP": r"screened: TQM$_2$"}
for k, (x, y) in pos.items():
    axA.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.0,rounding_size=0.03",
                                 fc=fill[k], ec=GREY, lw=0.8))
    axA.text(x, y, text[k], ha="center", va="center", fontsize=TEXT, linespacing=1.2)
    axA.text(x, y - h / 2 - 0.022, note[k], ha="center", va="top", fontsize=SMALL, linespacing=1.15)
arr = dict(arrowstyle="-|>", color="black", lw=1.0, shrinkA=0, shrinkB=0)
for y in (yT, yB):
    axA.annotate("", xy=(xR - w / 2 - 0.01, y), xytext=(xL + w / 2 + 0.01, y), arrowprops=arr)
    axA.text((xL + xR) / 2, y + 0.02, r"$\sigma$" "\nappears", ha="center", va="bottom", fontsize=SMALL,
             linespacing=1.1)
ytop, ybot = yT - h / 2 - 0.19, yB + h / 2 + 0.01
for x in (xL, xR):
    axA.annotate("", xy=(x, ybot), xytext=(x, ytop), arrowprops=arr)
    axA.text(x + 0.015, (ytop + ybot) / 2, r"$a^{(1)}$" "\ndynamical", ha="left", va="center", fontsize=SMALL,
             linespacing=1.15)
axA.annotate("", xy=(xR - w / 2 + 0.01, yB + h / 2 + 0.005), xytext=(xL + w / 2 - 0.0, ytop + 0.01),
             arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.7, ls="--"))
axA.text(0.575, 0.44, r"$\lambda\sim\lambda_4$", ha="left", va="center", fontsize=SMALL, color=GREY)
axA.text((xL + xR) / 2, 0.895, "route (b)", ha="center", va="center", fontsize=SMALL, color=GREY, style="italic")
axA.text(0.075, (ytop + ybot) / 2, "route (c)", ha="center", va="center", fontsize=SMALL, color=GREY,
         style="italic", rotation=90)
axA.text(-0.02, 1.0, "(a)", ha="left", va="bottom", fontsize=LETTER, transform=axA.transAxes)


# --- (b), (c) the screened saddles -----------------------------------------------------------------
def profile(ax, d, xlim, bands, ratio, ticks, sig_star=None):
    s = d["screened"][0]
    x = np.asarray(s["rho"]); a = np.asarray(s["a_grid"]); S = np.asarray(s["sigma_grid"])
    keep = (x >= xlim[0]) & (x <= xlim[1])
    for (x0, x1, c, lab) in bands:
        if c:
            ax.axvspan(x0, x1, color=c, lw=0, zorder=0)
        ax.text((max(x0, xlim[0]) + min(x1, xlim[1])) / 2, 0.62, lab, ha="center", va="bottom", fontsize=SMALL,
                color=GREY)
    ax.plot(x[keep], a[keep], color=RED, lw=1.4)
    ax.set_xlim(*xlim); ax.set_ylim(-0.03, 0.6); ax.set_xticks(ticks)
    ax.set_yticks([0, 0.25, 0.5]); ax.set_yticklabels(["$0$", r"$\frac{1}{4}$", r"$\frac{1}{2}$"])
    ax.set_ylabel(r"holonomy $a_\varphi$", color=RED, labelpad=2); ax.tick_params(axis="y", colors=RED)
    ax.set_xlabel(r"$\log\lambda r$", labelpad=1)
    ax2 = ax.twinx(); ax2.plot(x[keep], S[keep], color=TEAL, lw=1.4)
    ax2.set_ylim(-0.215, 0.025); ax2.set_yticks([-0.2, -0.1, 0])
    ax2.set_ylabel(r"$\Sigma=r^2\sigma$", color=TEAL, labelpad=2); ax2.tick_params(axis="y", colors=TEAL)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_color(TEAL); ax.spines["left"].set_color(RED)
    ax.spines["top"].set_visible(False)
    if sig_star is not None:
        ax2.axhline(sig_star, color=TEAL, lw=0.7, ls="--")
        ax2.text(xlim[1] - 0.9, sig_star + 0.006, r"$\Sigma_*$", ha="right", va="bottom", fontsize=SMALL, color=TEAL)
    ax.text(xlim[1] - 0.9, 0.27, ratio, ha="right", va="center", fontsize=SMALL)


lb, lc = np.log(1e-2), np.log(1e4)   # the bulk changes regime where lambda_4 r = 1
axB = fig.add_subplot(gs[0, 1]); axC = fig.add_subplot(gs[1, 1])
profile(axB, D["b"], (-8, 13.4), [(-8, lb, None, "free"), (lb, 0, CREAM, r"$O(2N_f)$"),
                                  (0, 13.4, IRGREY, r"$\mathbb{CP}^{N_f-1}$")],
        r"$\lambda/\lambda_4=10^{-2}$", [-8, -4, 0, 4, 8, 12], sig_star=D["b"]["meta"]["sigma_star_lattice"])
profile(axC, D["c"], (-4, 16), [(-4, 0, None, "free"), (0, lc, LAV, "tricritical"),
                                (lc, 16, IRGREY, r"$\mathbb{CP}^{N_f-1}$")],
        r"$\lambda/\lambda_4=10^{4}$", [-4, 0, 4, 8, 12, 16])
for ax, L in [(axB, "(b)"), (axC, "(c)")]:
    ax.text(-0.32, 1.12, L, ha="left", va="bottom", fontsize=LETTER, transform=ax.transAxes)

if __name__ == "__main__":
    fig.savefig(os.path.join(OUT, "sqed_flowchart.pdf"))

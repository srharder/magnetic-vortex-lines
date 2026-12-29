"""Animation 1: fermions of QED3 screen, balance or antiscreen the flux of a pi-flux line.

Data: qed3_flow_figures_20261219 (figure 9 of the paper), leading order in 1/N_f, tube at lambda*epsilon = e^-4.
The animation parameter is the radius r, not time.

Usage:  python make_flux_screening.py [output_folder]
"""
import os
import sys

import numpy as np

from common import BLUE, FPS, GRAY, RED, LineDisk, ease, load, plt, set_style, tint, write_gif

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
LOG_R_MAX = 9.0
GROW, HOLD = int(6.0 * FPS), int(2.5 * FPS)


# Shade the enclosed flux: white for none, light violet-gray for one flux quantum
def flux_shading(log_r, holonomy):
    return lambda value: tint("#8F86C9", 0.72 * np.clip(np.interp(value, log_r, holonomy), 0, 1))


# Load holonomy and current of the three lines on log(lambda r) <= LOG_R_MAX.
# Currents are normalized to that of one standard flavor at half flux, 1/(2 pi); positive means counterclockwise.
def load_lines():
    flows = load("qed3_flow_figures_20261219", "qed3_fig9_fig16c_flows")
    fine = load("qed3_flow_figures_20261219", "qed3_Lpi_continuum")
    keep = flows["x"] <= LOG_R_MAX + 1e-9
    x, unit = flows["x"][keep], 1 / (2 * np.pi)
    # F > 0 screens, so for flux out of the plane that current runs clockwise
    screening, antiscreening = -flows["F_Lpi"][keep] / unit, -flows["F_L0"][keep] / unit
    # The balanced line keeps holonomy 1/2: each half of the flavors carries the constant current of half flux
    half = np.full(x.shape, 0.5)
    return x, [
        (r"$L[\pi]$", "screens", BLUE, fine["a_Lpi"][keep], [(BLUE, screening)]),
        (r"$L[(0)^{N_f/2},(\pi)^{N_f/2}]$", "balances", "black", half, [(BLUE, -half), (RED, half)]),
        (r"$L[0]$", "antiscreens", RED, fine["a_L0"][keep], [(RED, antiscreening)])]


def main():
    set_style()
    x, lines = load_lines()
    fig = plt.figure(figsize=(8, 5.3))
    disks, meters, curves = [], [], []
    for i, (name, verb, color, holonomy, currents) in enumerate(lines):
        ax = fig.add_axes([0.015 + 0.33 * i, 0.405, 0.31, 0.468])
        disks.append(LineDisk(ax, x, flux_shading(x, holonomy), currents, seed=3 + i))
        fig.text(0.17 + 0.33 * i, 0.945, name, ha="center", va="center", fontsize=13)
        fig.text(0.17 + 0.33 * i, 0.893, verb, ha="center", va="center", fontsize=12, color=color)
        meters.append(fig.text(0.17 + 0.33 * i, 0.375, "", ha="center", va="center", fontsize=11.5, color=color))
    plot = fig.add_axes([0.10, 0.105, 0.86, 0.215])
    plot.set_xlim(x[0], x[-1]); plot.set_ylim(-0.06, 1.06)
    plot.set_yticks([0, 0.5, 1]); plot.set_yticklabels(["$0$", r"$\frac{1}{2}$", "$1$"])
    plot.set_xlabel(r"distance from the line, $\log\lambda r$", labelpad=2)
    plot.set_ylabel("flux within $r$\n(flux quanta)", fontsize=10.5)
    for _, _, color, _, _ in lines:
        curves.append((plot.plot([], [], color=color, lw=2)[0], plot.plot([], [], "o", color=color, ms=6, clip_on=False)[0]))
    marker = plot.axvline(x[0], color=GRAY, lw=0.8, ls=(0, (4, 3)), zorder=0)

    # Draw one frame: the front moves outward at constant speed in log r, then the picture holds
    def draw(frame):
        front = x[0] + (x[-1] - x[0]) * min(frame / GROW, 1.0)
        grid = np.r_[x[x < front], front]
        marker.set_xdata([front, front])
        for disk, meter, (curve, dot), (_, _, _, holonomy, _) in zip(disks, meters, curves, lines):
            disk.update(front, 0.16 * frame)
            values = np.interp(grid, x, holonomy)
            curve.set_data(grid, values); dot.set_data([front], [values[-1]])
            meter.set_text(f"flux within $r$:  ${abs(values[-1]):.2f}$")

    write_gif(fig, draw, GROW + HOLD, os.path.join(OUT, "flux_screening.gif"))


if __name__ == "__main__":
    main()

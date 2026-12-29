"""Animation 2: the pi-flux line of scalar QED3 breaks its symmetry and ends as one of two degenerate trivial lines.

Data: sqed_current_saddles_20261219 (figure 7 of the paper), leading order in 1/N_f, lambda/lambda_4 = 0.
The hill is log g of the homogeneous configurations of holonomy alpha at the critical point, 2 pi times the integral of
the current F. The ball marks the holonomy of the computed saddles at the distance r; the animation parameter is r, not time.

Usage:  python make_symmetry_breaking.py [output_folder]
"""
import os
import sys

import numpy as np
from scipy.integrate import cumulative_simpson

from common import BLUE, FPS, GRAY, RED, LineDisk, load, plt, set_style, tint, write_gif

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
LOG_R_MIN, LOG_R_MAX = -2.0, 10.0
ROLL, HOLD, LAST = int(4.2 * FPS), int(0.9 * FPS), int(2.4 * FPS)
BALL_LIFT = 0.0085                                             # the ball sits on the curve, not in it


# log g / N_f as a function of the holonomy, from the current F = dV/dalpha at the critical point
def load_hill():
    curves = load("sqed_current_saddles_20261219", "panel_a_curves")
    return curves["alpha"], 2 * np.pi * cumulative_simpson(curves["F_crit"], x=curves["alpha"], initial=0)


# The two screened saddles: log(lambda r), holonomy, and current normalized to its peak (positive: counterclockwise)
def load_saddles():
    data = load("sqed_current_saddles_20261219", "panels_bc_profiles")
    keep = (data["cont_rho"] >= LOG_R_MIN - 1e-9) & (data["cont_rho"] <= LOG_R_MAX + 1e-9)
    return data["cont_rho"][keep], [
        ("clockwise current", BLUE, data["cont_a_screen"][keep], -data["cont_Fn_screen"][keep]),
        ("counterclockwise current", RED, data["cont_a_anti"][keep], -data["cont_Fn_anti"][keep])]


def main():
    set_style()
    alpha, hill = load_hill()
    x, saddles = load_saddles()
    fig = plt.figure(figsize=(8, 4.1))
    fig.text(0.5, 0.945, r"The $\pi$-flux line of scalar QED$_3$", ha="center", va="center", fontsize=14)
    # The hill
    ax = fig.add_axes([0.085, 0.15, 0.50, 0.70])
    ax.fill_between(alpha, 0, hill, color="#EFEDE6", lw=0)
    ax.plot(alpha, hill, color="black", lw=1.6)
    ax.set_xlim(-0.04, 1.04); ax.set_ylim(-0.004, 0.215)
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["$0$", r"$\frac{1}{2}$", "$1$"])
    ax.set_yticks([0, 0.05, 0.1, 0.15])
    ax.set_xlabel(r"flux within $r$ (flux quanta)", labelpad=1); ax.set_ylabel(r"$\log g\,/N_f$")
    ghosts = [ax.plot([end], [BALL_LIFT], "o", ms=15, color=color, mec="white", mew=1, alpha=0, clip_on=False, zorder=5)[0]
              for end, (_, color, _, _) in zip((0, 1), saddles)]
    labels = [ax.text(end, 0.026, "trivial\nline", color=color, ha=side, va="bottom", fontsize=11, alpha=0, linespacing=1.1)
              for end, side, (_, color, _, _) in zip((-0.015, 1.015), ("left", "right"), saddles)]
    ball = ax.plot([], [], "o", ms=15, mec="white", mew=1, zorder=6)[0]
    note = ax.text(0.5, 0.199, "", ha="center", va="center", fontsize=12)
    # The plane around the line, one disk for each outcome
    disks = []
    for text, color, holonomy, current in saddles:
        axis = fig.add_axes([0.625, 0.17, 0.355, 0.355 * 8 / 4.1])
        shading = lambda value, holonomy=holonomy: tint("#8F86C9", 0.72 * np.clip(np.interp(value, x, holonomy), 0, 1))
        disks.append((axis, LineDisk(axis, x, shading, [(color, current)], seed=8)))
    caption = fig.text(0.8025, 0.115, "", ha="center", va="center", fontsize=11.5)
    scale = fig.text(0.8025, 0.055, "", ha="center", va="center", fontsize=11, color=GRAY)

    # Draw one frame: roll one way, hold, roll the other way, hold with both endings visible
    def draw(frame):
        side = 0 if frame < ROLL + HOLD else 1
        local = frame - side * (ROLL + HOLD)
        front = x[0] + (x[-1] - x[0]) * min(local / ROLL, 1.0)
        text, color, holonomy, _ = saddles[side]
        here = float(np.interp(front, x, holonomy))
        ball.set_data([here], [np.interp(here, alpha, hill) + BALL_LIFT])
        ball.set_color("black" if abs(here - 0.5) < 0.02 else color); ball.set_markeredgecolor("white")
        landed = local >= ROLL
        ghosts[0].set_alpha(1.0 if side == 1 else 0.0)
        labels[0].set_alpha(1.0 if side == 1 or landed else 0.0)
        labels[1].set_alpha(1.0 if side == 1 and landed else 0.0)
        note.set_text("two degenerate endings: $g=2$" if side == 1 and landed else
                      "symmetric, but unstable" if abs(here - 0.5) < 0.02 else "")
        for i, (axis, disk) in enumerate(disks):
            axis.set_visible(i == side)
        disks[side][1].update(front, 0.16 * local)
        caption.set_text(text); caption.set_color(color)
        scale.set_text(rf"$\log\lambda r={front:.1f}$")

    write_gif(fig, draw, 2 * (ROLL + HOLD) + LAST, os.path.join(OUT, "symmetry_breaking.gif"))


if __name__ == "__main__":
    main()

"""Animation 4: the endpoint of a pi-flux line of QED3 is a half-monopole, shown next to the smallest local monopole.

Data: the endpoint of L[+-pi/2] (qedgn_endpoints_20261213/data/A/qed7.json, figure 11(b) of the paper) and the unit monopole
(flux1), leading order in 1/N_f. The directions of the rays follow the computed flux through the sphere around the
endpoint; the motion along the rays only shows the direction of the flux.

Usage:  python make_half_monopole.py [output_folder]
"""
import json
import os
import sys

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle
from numpy.polynomial.legendre import legvander

from common import COMPUTATIONS, FPS, GRAY, RED, plt, set_style, write_gif

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
RAYS = 150                                                     # rays per half flux quantum
FRAMES = 6 * FPS
TILT = np.radians(16)
VIOLET = "#5B4FA3"
DIMENSION_HALF, DIMENSION_UNIT = 0.1345, 0.2651                # leading order, per flavor: eq. (1.3) and appendix D.2


# Gauge field A(theta) of the endpoint saddle, as in figures/make_qed3_figures.py; A runs from 1/2 at the line to 0
def endpoint_gauge_field(theta):
    with open(os.path.join(COMPUTATIONS, "qedgn_endpoints_20261213", "data", "A", "qed7.json")) as handle:
        record = json.load(handle)
    count, solution = record["settings"]["P"], np.array(record["solution"])
    legendre = legvander(np.cos(theta), count)[:, :count]
    return 0.5 + record["settings"]["q"] * np.sin(theta / 2) ** 2 + np.sin(theta) ** 2 * (legendre @ solution[:count])


# Directions (theta, phi) of the rays, so that every ray carries the same flux
def ray_directions(gauge_field, count):
    theta = np.linspace(0, np.pi, 4001)
    enclosed = gauge_field(theta)
    crossed = (enclosed[0] - enclosed) / (enclosed[0] - enclosed[-1])     # share of the flux between the line and theta
    assert np.all(np.diff(crossed) > -1e-9), "the flux density changes sign"
    share = (np.arange(count) + 0.5) / count
    return np.interp(share, crossed, theta), np.arange(count) * np.pi * (3 - np.sqrt(5))


# Project points of space to the picture; returns horizontal, vertical and depth (toward the viewer)
def project(px, py, pz):
    return px, pz * np.cos(TILT) - py * np.sin(TILT), py * np.cos(TILT) + pz * np.sin(TILT)


class Source:
    """A point that emits flux along rays, with a dot on each ray and an optional line that feeds it from above."""

    def __init__(self, ax, directions, has_line):
        self.theta, self.phi = directions
        rng = np.random.default_rng(5)
        self.offset = rng.uniform(0, 1, len(self.theta))
        self.has_line = has_line
        ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.22, 1.62); ax.set_aspect("equal"); ax.axis("off")
        ax.add_patch(Circle((0, 0), 1.0, fc="#F3F1FA", ec="#C9C4E4", lw=1.0, zorder=0))
        turn = np.linspace(0, 2 * np.pi, 200)
        u, v, depth = project(np.cos(turn), np.sin(turn), 0 * turn)
        ax.plot(np.where(depth >= 0, u, np.nan), v, color="#B5AEDB", lw=0.9, zorder=1)
        ax.plot(np.where(depth < 0, u, np.nan), v, color="#B5AEDB", lw=0.7, ls=(0, (4, 3)), zorder=1)
        self.streaks = [ax.scatter([], [], lw=0, zorder=3) for _ in range(5)]
        if has_line:
            top = project(0, 0, 1.62)[1]
            ax.plot([0, 0], [0, top], color=RED, lw=5, solid_capstyle="butt", zorder=4)
            self.feed = ax.scatter([], [], s=14, color="white", lw=0, zorder=5)
            self.top = top
        ax.plot(0, 0, "o", ms=10, color="black", mec="white", mew=1.2, zorder=6)

    # Draw the dots at loop time t in [0, 1); everything returns to its start at t = 1
    def update(self, t):
        phi = self.phi + 0.35 * np.sin(2 * np.pi * t)             # the picture sways, so that the loop closes
        ux, uy, uz = np.sin(self.theta) * np.cos(phi), np.sin(self.theta) * np.sin(phi), np.cos(self.theta)
        color = np.array(to_rgb(VIOLET))
        for k, streak in enumerate(self.streaks):              # a dot and four fainter copies behind it
            radius = (self.offset + 3 * t) % 1.0 - 0.022 * k
            u, v, depth = project(radius * ux, radius * uy, radius * uz)
            fade = np.clip(radius / 0.12, 0, 1) * np.clip((1.0 - radius) / 0.10, 0, 1)
            weight = (1.0, 0.6, 0.4, 0.26, 0.15)[k]
            streak.set_offsets(np.c_[u, v])
            streak.set_sizes(np.clip(15 + 9 * depth, 4, 30) * weight)
            streak.set_facecolors(np.c_[np.tile(color, (len(u), 1)), weight * fade * np.clip(0.62 + 0.38 * depth, 0, 1)])
        if self.has_line:
            heights = self.top * (1 - (np.arange(9) + 9 * t) % 9 / 9)
            self.feed.set_offsets(np.c_[0 * heights, heights])


def main():
    set_style()
    fig = plt.figure(figsize=(8, 5.0))
    half = Source(fig.add_axes([0.02, 0.20, 0.47, 0.82]), ray_directions(endpoint_gauge_field, RAYS), True)
    unit = Source(fig.add_axes([0.51, 0.20, 0.47, 0.82]), ray_directions(lambda theta: np.cos(theta / 2) ** 2, 2 * RAYS), False)
    fig.text(0.295, 0.935, r"$\pi$-flux line", color=RED, fontsize=13, ha="left", va="center")
    for center, title, dimension, flux in [(0.255, "half-monopole", DIMENSION_HALF, r"flux $\frac{1}{2}$"),
                                           (0.745, "smallest local monopole", DIMENSION_UNIT, "flux $1$")]:
        fig.text(center, 0.185, f"{title}, {flux}", fontsize=13, ha="center", va="center")
        bar = fig.add_axes([center - 0.2, 0.095, 0.4, 0.035]); bar.axis("off")
        bar.set_xlim(0, 0.3); bar.set_ylim(0, 1)
        bar.barh(0.5, 0.3, height=1, color="#EEEDF3"); bar.barh(0.5, dimension, height=1, color=VIOLET)
        fig.text(center, 0.05, rf"scaling dimension $\Delta={dimension}\,N_f$", fontsize=12, ha="center", va="center", color=GRAY)

    # Draw one frame of the loop
    def draw(frame):
        half.update(frame / FRAMES); unit.update(frame / FRAMES)

    write_gif(fig, draw, FRAMES, os.path.join(OUT, "half_monopole.gif"))


if __name__ == "__main__":
    main()

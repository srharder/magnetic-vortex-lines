"""Animation 3: pi-flux lines of Gross-Neveu-QED3 roll on the landscape of log g while a condensate forms around them.

Data: qedgn_potentials_20261213 (the landscape, lines with only standard flavors) and qedgn_flows_continuum_20261228
(the flows), as in figures 12 and 13 of the paper, leading order in 1/N_f. The balls mark holonomy and condensate of the
computed saddles at the distance r; the animation parameter is r, not time.

Usage:  python make_condensate.py [output_folder]
"""
import io
import os
import sys

import numpy as np
from matplotlib.colors import LightSource, LinearSegmentedColormap
from mpl_toolkits.mplot3d import proj3d
from scipy.interpolate import RectBivariateSpline

from common import BLUE, DPI, FPS, GRAY, RED, TEAL, LineDisk, load, plt, set_style, tint, write_gif

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
SIGMA_MAX, SIGMA_STAR = 0.42, 0.313585577697                   # range shown; condensate of L[+-pi/2], eq. (6.8)
X_MIN, X_MAX = -5.0, 16.0                                      # range of log(y^2 r)
ROLL, HOLD = int(7.0 * FPS), int(2.5 * FPS)
WIDTH, HEIGHT = 8.0, 4.5
LAND = [-0.06, -0.10, 0.76, 1.13]                              # axes of the landscape in the figure


# Interpolated landscape log g / N_f over (holonomy, condensate)
def load_landscape():
    grid = load("qedgn_potentials_20261213", "r1_potential_grid")
    return RectBivariateSpline(grid["alpha"], grid["c"], grid["logg_std"], kx=1, ky=1)


# One computed flow on log(y^2 r) in [X_MIN, X_MAX]: x, holonomy, condensate
def load_flow(name):
    flows = load("qedgn_flows_continuum_20261228", "flows_continuum")
    x = np.linspace(X_MIN, X_MAX, 400)
    return x, *(np.interp(x, flows[name + "_x"], flows[name + "_Y"][row]) for row in (0, 1))


# Render the surface once; return its picture and the map from (holonomy, condensate, height) to figure coordinates
def render_surface(landscape):
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    ax = fig.add_axes(LAND, projection="3d", computed_zorder=False)
    holonomy, condensate = np.linspace(0, 1, 121), np.linspace(-SIGMA_MAX, SIGMA_MAX, 121)
    height = landscape(holonomy, condensate)
    X, Y = np.meshgrid(holonomy, condensate, indexing="ij")
    colors = LinearSegmentedColormap.from_list("land", ["#DCE6F2", "#F4F2EC", "#EBD9C0", "#D9B48F"])
    shaded = LightSource(azdeg=300, altdeg=50).shade(height, cmap=colors, vert_exag=1.2, dx=1 / 120, dy=2 * SIGMA_MAX / 120,
                                                      blend_mode="soft", vmin=0, vmax=0.3)
    ax.plot_surface(X, Y, height, facecolors=shaded, rstride=1, cstride=1, lw=0, antialiased=False, shade=False)
    ax.contour(X, Y, height, levels=np.arange(0.025, 0.3, 0.025), colors=GRAY, linewidths=0.4, alpha=0.5)
    ax.set_xlim(0, 1); ax.set_ylim(-SIGMA_MAX, SIGMA_MAX); ax.set_zlim(0, 0.32)
    ax.set_box_aspect((1.25, 1.15, 0.62)); ax.view_init(elev=42, azim=-62); ax.axis("off")
    fig.canvas.draw()
    matrix = ax.get_proj()

    def project(a, s, z):
        u, v, _ = proj3d.proj_transform(np.asarray(a, float), np.asarray(s, float), np.asarray(z, float), matrix)
        return fig.transFigure.inverted().transform(ax.transData.transform(np.c_[np.ravel(u), np.ravel(v)]))

    buffer = io.BytesIO()
    fig.savefig(buffer, dpi=2 * DPI, facecolor="white"); buffer.seek(0)
    picture = plt.imread(buffer)
    return picture, project, fig


def main():
    set_style()
    landscape = load_landscape()
    picture, project, surface_fig = render_surface(landscape)
    x, split_a, split_s = load_flow("split")
    _, slow_a, slow_s = load_flow("condensate_0.01")
    _, fast_a, fast_s = load_flow("screen_1")
    # name, color, holonomy, condensate; the second line is the mirror image of the first
    balls = [(TEAL, split_a, split_s), (TEAL, split_a, -split_s), (RED, slow_a, slow_s), (RED, fast_a, fast_s)]

    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    stage = fig.add_axes([0, 0, 1, 1]); stage.set_xlim(0, 1); stage.set_ylim(0, 1); stage.axis("off")
    stage.imshow(picture, extent=[0, 1, 0, 1], aspect="auto", interpolation="antialiased", zorder=0)
    height = lambda a, s: landscape(a, s, grid=False)
    place = lambda a, s, lift=0.0: project(a, s, height(a, s) + lift)
    tracks = [place(np.clip(a, 0, 1), s, 0.003) for _, a, s in balls]
    trails = [stage.plot([], [], color=color, lw=2.2, zorder=3)[0] for color, _, _ in balls]
    dots = [stage.plot([], [], "o", ms=13, color=color, mec="white", mew=1, zorder=5)[0] for color, _, _ in balls]
    targets = [(0.5, -SIGMA_STAR, r"$L[\frac{\pi}{2}]$", TEAL, (0.012, -0.075)),
               (0.5, SIGMA_STAR, r"$L[-\frac{\pi}{2}]$", TEAL, (0.02, 0.055)),
               (0.0, 0.0, "trivial line", BLUE, (-0.02, -0.075)), (1.0, 0.0, "trivial line", BLUE, (-0.075, 0.035))]
    for a, s, text, color, (dx, dy) in targets:
        (u, v), = place(a, s)
        stage.plot(u, v, "o", ms=8, mfc="white", mec=color, mew=1.6, zorder=2)
        stage.text(u + dx, v + dy, text, color=color, fontsize=12, ha="center", va="center", zorder=6)
    stage.text(0.215, 0.665, r"$L[\pi]$", color=RED, fontsize=12, ha="center", va="center", zorder=6)
    # Directions of the two axes, along the edges of the landscape
    for start, end, text, (dx, dy) in [((0.18, -SIGMA_MAX), (0.82, -SIGMA_MAX), "flux within $r$", (-0.01, -0.05)),
                                       ((1.0, -0.30), (1.0, 0.30), r"condensate $\Sigma$", (0.045, -0.045))]:
        shift = np.array([0.0, -0.022]) if start[1] == end[1] else np.array([0.016, -0.012])
        p, q = place(*start)[0] + shift, place(*end)[0] + shift
        stage.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.9), zorder=1)
        turn = np.degrees(np.arctan2((q - p)[1] * HEIGHT, (q - p)[0] * WIDTH))
        middle = (p + q) / 2 + np.array([dx, dy]) * 0.7
        stage.text(*middle, text, color=GRAY, fontsize=11, ha="center", va="center", rotation=turn, rotation_mode="anchor")
    stage.text(0.355, 0.945, r"$\pi$-flux lines of Gross-Neveu-QED$_3$", fontsize=14, ha="center", va="center")
    # The plane around the line that stays at half flux, shaded by its condensate
    stage.text(0.845, 0.945, "condensate around the\nline, $\\Sigma=r\\sigma$", fontsize=11.5, color=TEAL, ha="center", va="center", linespacing=1.1)
    side = 0.27
    disk = LineDisk(fig.add_axes([0.71, 0.415, side, side * WIDTH / HEIGHT]), x,
                    lambda value: tint(TEAL, 0.9 * np.abs(np.interp(value, x, split_s)) / SIGMA_STAR), [])
    plot = fig.add_axes([0.745, 0.13, 0.225, 0.25])
    plot.set_xlim(X_MIN, X_MAX); plot.set_ylim(0, 0.36); plot.set_yticks([0, 0.1, 0.2, 0.3])
    plot.set_xticks([-5, 0, 5, 10, 15]); plot.tick_params(labelsize=9.5)
    plot.set_xlabel(r"$\log y^2r$", labelpad=1); plot.set_ylabel(r"$|\Sigma|$", labelpad=2)
    curves = [plot.plot([], [], color=color, lw=1.8)[0] for color in (TEAL, RED)]

    # Draw one frame: r grows at constant speed in log r, then the picture holds
    def draw(frame):
        fraction = min(frame / ROLL, 1.0)
        front = X_MIN + (X_MAX - X_MIN) * fraction
        shown = max(int(fraction * (len(x) - 1)), 1)
        for (color, a, s), track, trail, dot in zip(balls, tracks, trails, dots):
            trail.set_data(track[:shown + 1, 0], track[:shown + 1, 1])
            (u, v), = place(np.clip(a[shown], 0, 1), s[shown], 0.003)
            dot.set_data([u], [v])
        disk.update(front, 0)
        for curve, values in zip(curves, (split_s, slow_s)):
            curve.set_data(x[:shown + 1], np.abs(values[:shown + 1]))

    write_gif(fig, draw, ROLL + HOLD, os.path.join(OUT, "condensate.gif"))
    plt.close(surface_fig)


if __name__ == "__main__":
    main()

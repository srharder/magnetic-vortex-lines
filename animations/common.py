"""Shared pieces of the animations: colors and fonts of the paper, data paths, the disk around the line, GIF writing."""
import os
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle

HERE = os.path.dirname(os.path.abspath(__file__))
COMPUTATIONS = os.path.join(HERE, "..", "computations")
FPS = 16
DPI = 125

# Colors of the paper
BLUE, RED, TEAL, GRAY = "#1F4E9C", "#C44E52", "#1B7F79", "#555555"
PALE = "#F4F2EC"


# Set matplotlib to the fonts of the paper
def set_style():
    plt.rcParams.update({
        "text.usetex": False, "mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10"],
        "axes.formatter.use_mathtext": True, "axes.unicode_minus": True, "font.size": 11,
        "axes.linewidth": 0.7, "xtick.direction": "in", "ytick.direction": "in",
        "axes.spines.top": False, "axes.spines.right": False})


# Load one npz file of computations/<folder>/data
def load(folder, name):
    return np.load(os.path.join(COMPUTATIONS, folder, "data", name + ".npz"), allow_pickle=False)


# Smooth step from 0 to 1 for t in [0, 1]
def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


# Mix a color with white; weight 1 gives the full color, 0 gives white. Works on arrays of weights
def tint(color, weight):
    weight = np.asarray(weight, dtype=float)[..., None]
    return 1 - weight * (1 - np.array(to_rgb(color)))


# Draw frames 0..count-1 with draw(frame) and write them as a looping GIF with one shared palette
def write_gif(fig, draw, count, path):
    with tempfile.TemporaryDirectory() as folder:
        for frame in range(count):
            draw(frame)
            fig.savefig(os.path.join(folder, f"{frame:04d}.png"), dpi=DPI, facecolor="white")
        filters = ("split[a][b];[a]palettegen=max_colors=160:stats_mode=full[p];"
                   "[b][p]paletteuse=dither=none:diff_mode=rectangle")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i",
                        os.path.join(folder, "%04d.png"), "-filter_complex", filters, "-loop", "0", path], check=True)
    plt.close(fig)
    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB, {count / FPS:.1f} s)")


class LineDisk:
    """The plane around the line, seen from above, with log r as the radial coordinate.

    The shading at radius r shows field(r), the moving dots show an angular current: they appear in proportion to
    |current(r)| and turn counterclockwise where it is positive. Only radii below the front are shown.
    """

    CORE = 0.09                                                # radius of the tube in the picture (outer radius is 1)
    TAIL = (1.0, 0.62, 0.42, 0.28, 0.16)                       # weights of a dot and of the copies that trail it

    def __init__(self, ax, log_r, field_rgb, currents, seed=1, dots=260):
        self.ax, self.log_r = ax, np.asarray(log_r)
        self.start, self.stop = self.log_r[0], self.log_r[-1]
        ax.set_xlim(-1.06, 1.06); ax.set_ylim(-1.06, 1.06); ax.set_aspect("equal"); ax.axis("off")
        axis = np.linspace(-1.06, 1.06, 420)
        self.pixel_radius = np.hypot(*np.meshgrid(axis, axis))
        self.field_rgb = field_rgb
        self.image = ax.imshow(np.ones((420, 420, 3)), extent=[-1.06, 1.06] * 2, origin="lower", zorder=0,
                               interpolation="bilinear")
        ax.add_patch(Circle((0, 0), 1.0, fill=False, ec="#CCCCCC", lw=0.8, zorder=1))
        self.front = ax.add_patch(Circle((0, 0), 0.1, fill=False, ec=GRAY, lw=1.0, ls=(0, (4, 3)), zorder=3))
        rng = np.random.default_rng(seed)
        self.groups = []
        for color, current in currents:
            radius = np.sqrt(rng.uniform(self.CORE ** 2 * 2.2, 0.97 ** 2, dots))
            threshold = (np.arange(dots) + 0.5) / dots         # a dot is shown where |current| exceeds its threshold
            rng.shuffle(threshold)
            copies = dots * len(self.TAIL)                     # each dot is followed by smaller, fainter copies
            points = ax.scatter(np.zeros(copies), np.zeros(copies), s=np.repeat([13 * w for w in self.TAIL], dots),
                                color=color, lw=0, zorder=4)
            self.groups.append((points, color, np.asarray(current), radius, rng.uniform(0, 2 * np.pi, dots), threshold))
        ax.add_patch(Circle((0, 0), self.CORE, fc="black", ec="white", lw=1.2, zorder=6))
        ax.plot(0, 0, "o", ms=2.6, color="white", zorder=7)     # flux pointing out of the plane

    # Radius in the picture of a value of log r
    def to_picture(self, value):
        return self.CORE + (1 - self.CORE) * (np.asarray(value) - self.start) / (self.stop - self.start)

    # Value of log r at a radius in the picture
    def to_log_r(self, radius):
        return self.start + (self.stop - self.start) * (np.asarray(radius) - self.CORE) / (1 - self.CORE)

    # Show the disk out to log r = front, with the dots turned to the given phase
    def update(self, front, phase):
        edge = float(self.to_picture(front))
        rgb = self.field_rgb(self.to_log_r(self.pixel_radius))
        rgb[self.pixel_radius > min(edge, 1.0)] = 1.0
        self.image.set_data(rgb)
        self.front.set_radius(edge)
        self.front.set_visible(front < self.stop - 1e-6)
        for points, color, current, radius, angle, threshold in self.groups:
            local = np.interp(self.to_log_r(radius), self.log_r, current)
            alpha = np.clip((np.abs(local) - threshold) / 0.06, 0, 1) * np.clip((edge - radius) / 0.04, 0, 1)
            swing = np.sign(local) * 0.34 / (0.25 + radius)
            turned = np.concatenate([angle + swing * (phase - 0.11 * k) for k in range(len(self.TAIL))])
            radii = np.tile(radius, len(self.TAIL))
            points.set_offsets(np.c_[radii * np.cos(turned), radii * np.sin(turned)])
            opacity = np.concatenate([alpha * weight for weight in self.TAIL])
            points.set_facecolors(np.c_[np.tile(to_rgb(color), (len(opacity), 1)), opacity])

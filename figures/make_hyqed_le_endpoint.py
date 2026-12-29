#!/usr/bin/env python3
"""Figure 17 of the paper (hyqed_le_endpoint.pdf): the minimal endpoint of L_e
(|q_M| = 1/2) on the once-pierced sphere, in the paper's colors:
  - phaseB  (red,  #C44E52): vortex line L_e, puncture, and gauge profile A(theta)
  - matter  (teal, #1B7F79): Higgs field |Phi|, its zero at theta=pi, and zero-mode density of c_j
  - neutral (gray, #555555): sphere geometry, equator, uniform-flux reference
  - black   (#000000):       endpoint point operator and main labels

Uses exact orthographic 3D->2D projection for Panel (a) so all arcs, punctures,
equator, and shading have exact z-ordering and crisp vector boundaries.

Reads ../computations/hyqed_sphere_checks_20261213/data/le_endpoint_sphere_profiles.json.
Writes hyqed_le_endpoint.pdf (and a 240-dpi PNG preview) to the output folder.

Usage:  python make_hyqed_le_endpoint.py [output_folder]
"""
import os, json, math, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import Circle, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "computations", "hyqed_sphere_checks_20261213", "data")

# Colors of the paper
PHASE_B = "#C44E52"
MATTER = "#1B7F79"
MATTER_DARK = "#0E4F4B"
NEUTRAL = "#555555"
BLACK = "#000000"


def apply_paper_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": True,
        "text.usetex": False,
        "pdf.fonttype": 42,
        # the figure is drawn at about its printed width (0.95 textwidth), so these are printed sizes
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.75,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "figure.dpi": 240,
    })


def ortho_project(X, Y, Z, tilt_deg=18.0):
    """Orthographic projection of unit sphere tilted forward toward viewer by tilt_deg
    (viewer along +y tilted upward by tilt_deg, so north pole is visible on top)."""
    a = math.radians(tilt_deg)
    ca, sa = math.cos(a), math.sin(a)
    # Rotate around x-axis by +a: y' = y cos a + z sin a (depth toward viewer), z' = -y sin a + z cos a
    u = X
    v = Z * ca - Y * sa
    depth = Y * ca + Z * sa
    return u, v, depth


def make_figure():
    apply_paper_style()
    prof = json.load(open(os.path.join(DATA_DIR, "le_endpoint_sphere_profiles.json")))

    th = np.array(prof["grid_1d"]["theta"], dtype=float)
    A = np.array(prof["grid_1d"]["A"], dtype=float)
    A_unif = np.array(prof["grid_1d"]["A_uniform"], dtype=float)
    s_res = np.array(prof["grid_1d"]["s_rescaled"], dtype=float)
    P_th = np.array(prof["grid_1d"]["zm_polar_density"], dtype=float)
    rho_zm = np.array([np.nan if v is None else float(v) for v in prof["grid_1d"]["zm_area_density"]], dtype=float)
    north_frac = float(prof["checks"]["zm_north_hemisphere_fraction_quad"])
    rho_south = float(prof["checks"]["zm_rho_south_pole"])
    s0 = float(prof["parameters"]["s0"])

    fig = plt.figure(figsize=(6.4, 4.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.05], height_ratios=[1.0, 1.0],
                          wspace=0.32, hspace=0.12, left=0.0, right=0.98, top=0.95, bottom=0.14)

    # =========================================================================
    # Panel (a): Orthographic 2D rendering of the pierced sphere
    # =========================================================================
    ax = fig.add_subplot(gs[:, 0])
    tilt = 17.0
    a_rad = math.radians(tilt)
    ca, sa = math.cos(a_rad), math.sin(a_rad)

    # Pixel grid covering unit disk u^2 + v^2 <= 1
    npix = 520
    u_lin = np.linspace(-1.02, 1.02, npix)
    v_lin = np.linspace(-1.02, 1.02, npix)
    UU, VV = np.meshgrid(u_lin, v_lin)
    R2 = UU ** 2 + VV ** 2
    inside = R2 <= 1.0
    # Visible front hemisphere has depth = sqrt(1 - u^2 - v^2) >= 0
    DD = np.sqrt(np.maximum(1.0 - R2, 0.0))
    # Inverse rotation to original sphere coordinates (X, Y, Z):
    #   X = u,  Y = depth * cos a - v * sin a,  Z = depth * sin a + v * cos a
    XX = UU
    YY = DD * ca - VV * sa
    ZZ = DD * sa + VV * ca
    TH_pix = np.arccos(np.clip(ZZ, -1.0, 1.0))

    # Interpolate solid-angle zero-mode density rho_zm(theta) onto visible pixels
    rho_valid_th = th[1:]
    rho_valid_val = rho_zm[1:]
    rho_pix = np.interp(TH_pix, rho_valid_th, rho_valid_val)

    # Paper matter-teal sequential colormap with gentle power-law contrast so the
    # entire north-to-south gradient is clear (rho_south=0.0602 -> equator 0.0727 -> north cusp)
    cmap_zm = LinearSegmentedColormap.from_list(
        "paper_matter",
        ["#F7FAF9", "#DCEEEB", "#9AD2CC", "#42A29B", "#1B7F79", "#0E4F4B"],
        N=256,
    )
    rho_vmin, rho_vmax = 0.058, 0.165
    norm = PowerNorm(gamma=0.65, vmin=rho_vmin, vmax=rho_vmax)
    rgba = cmap_zm(norm(np.clip(rho_pix, rho_vmin, rho_vmax)))

    # Soft Lambertian 3D shading (light from upper-front-left)
    lx, ly, lz = -0.38, 0.72, 0.58
    ln = math.sqrt(lx*lx + ly*ly + lz*lz)
    ndotl = np.clip((XX * lx + YY * ly + ZZ * lz) / ln, -0.3, 1.0)
    # Also subtle rim darkening near silhouette
    rim = 0.88 + 0.12 * (DD ** 0.45)
    shade = (0.78 + 0.22 * ndotl) * rim
    rgba[..., :3] = np.clip(rgba[..., :3] * shade[..., None], 0.0, 1.0)
    rgba[..., 3] = np.where(inside, 1.0, 0.0)

    ax.imshow(rgba, extent=[-1.02, 1.02, -1.02, 1.02], origin="lower", interpolation="bilinear", zorder=2)

    # Crisp sphere outline in neutral gray
    ax.add_patch(Circle((0.0, 0.0), 1.0, fill=False, edgecolor=NEUTRAL, linewidth=1.1, zorder=6))

    # Helper to plot a latitude circle theta = th0 (front solid, back dashed)
    def draw_lat_circle(th0, lw_front, ls_front, alpha_f, lw_back, alpha_b, color=NEUTRAL):
        phi = np.linspace(0, 2 * math.pi, 400)
        x = math.sin(th0) * np.cos(phi)
        y = math.sin(th0) * np.sin(phi)
        z = np.full_like(phi, math.cos(th0))
        u, v, d = ortho_project(x, y, z, tilt)
        front = d >= 0.0
        for mask, lw, ls, al, zo in [(front, lw_front, ls_front, alpha_f, 5), (~front, lw_back, "--", alpha_b, 3)]:
            uf = np.where(mask, u, np.nan)
            vf = np.where(mask, v, np.nan)
            ax.plot(uf, vf, color=color, lw=lw, ls=ls, alpha=al, zorder=zo)

    # Equator (theta = pi/2) prominent; subtle latitude guides at pi/4 and 3 pi/4
    draw_lat_circle(0.5 * math.pi, lw_front=0.95, ls_front="-", alpha_f=0.85, lw_back=0.75, alpha_b=0.45)
    draw_lat_circle(0.25 * math.pi, lw_front=0.45, ls_front=":", alpha_f=0.40, lw_back=0.35, alpha_b=0.20)
    draw_lat_circle(0.75 * math.pi, lw_front=0.45, ls_front=":", alpha_f=0.40, lw_back=0.35, alpha_b=0.20)

    # North pole (0, 0, 1) and south pole (0, 0, -1) projections
    uN, vN, _ = ortho_project(0.0, 0.0, 1.0, tilt)
    uS, vS, _ = ortho_project(0.0, 0.0, -1.0, tilt)
    u0, v0, _ = ortho_project(0.0, 0.0, 0.0, tilt)

    # Interior line segment from endpoint at center (0,0,0) to north puncture (subtle dashed red, matching fig:methods-frames)
    ax.plot([u0, uN], [v0, vN], color=PHASE_B, lw=1.45, ls="--", alpha=0.65, zorder=4)
    # Endpoint operator dot at sphere center (black: point operator)
    ax.scatter([u0], [v0], color=BLACK, s=20, zorder=5)
    ax.annotate(r"endpoint", xy=(u0 + 0.02, v0 - 0.01), xytext=(0.26, -0.11),
                color=BLACK, fontsize=9, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=BLACK, lw=0.55, shrinkA=1, shrinkB=3), zorder=8)

    # North puncture ring (small ellipse on the tilted sphere around theta = 0)
    draw_lat_circle(0.09, lw_front=1.35, ls_front="-", alpha_f=1.0, lw_back=1.35, alpha_b=1.0, color=PHASE_B)

    # Exterior vortex line L_e emerging vertically from the north pole (phaseB red)
    uTop, vTop, _ = ortho_project(0.0, 0.0, 1.56, tilt)
    ax.plot([uN, uTop], [vN, vTop], color=PHASE_B, lw=2.5, solid_capstyle="round", zorder=8)

    # South pole zero of Phi (matter teal dot with crisp white rim, reserving black for point operators)
    ax.scatter([uS], [vS], facecolor=MATTER, edgecolor="#FFFFFF", linewidth=0.9, s=34, zorder=8)
    # Small phase-winding loop around the south pole showing w = 1 winding of Phi
    phi_w = np.linspace(math.radians(-155), math.radians(130), 120)
    th_w = 0.21
    xw = math.sin(th_w) * np.cos(phi_w)
    yw = math.sin(th_w) * np.sin(phi_w)
    zw = np.full_like(phi_w, -math.cos(th_w))
    uw, vw, _ = ortho_project(xw, yw, zw, tilt)
    ax.plot(uw, vw, color=MATTER_DARK, lw=1.05, zorder=7)
    ax.annotate("", xy=(uw[-1], vw[-1]), xytext=(uw[-8], vw[-8]),
                arrowprops=dict(arrowstyle="->,head_length=0.35,head_width=0.22", color=MATTER_DARK, lw=1.05),
                zorder=8)

    # Crisp LaTeX labels around the sphere (paper coordinate theta from eq:methods-sphere)
    ax.text(0.09, vTop - 0.14, r"$L_e\ (\alpha=\frac{1}{2})$", color=PHASE_B, fontsize=9.5, ha="left", va="center")
    ax.text(-0.15, vN + 0.12, r"$\theta=0$", color=NEUTRAL, fontsize=9, ha="right", va="center")
    ax.text(0.24, vS - 0.14, r"$\Phi=0\ (\theta=\pi)$", color=MATTER_DARK, fontsize=9, ha="left", va="center")
    ax.text(1.06, -0.02, r"$\theta=\frac{\pi}{2}$", color=NEUTRAL, fontsize=9, ha="left", va="center")

    ax.set_xlim(-1.32, 1.44)
    ax.set_ylim(-1.20, 1.58)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(0.005, 0.985, "(a)", fontsize=10, ha="left", va="top")

    # Horizontal colorbar below Panel (a)
    cax = fig.add_axes([0.05, 0.085, 0.36, 0.03])
    sm = plt.cm.ScalarMappable(cmap=cmap_zm, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="max")
    cb.set_ticks([0.06, 0.08, 0.10, 0.13, 0.16])
    cb.ax.set_xticklabels([r"$0.06$", r"$0.08$", r"$0.10$", r"$0.13$", r"$0.16$"])
    cb.ax.tick_params(labelsize=8.5, length=2.5, pad=1.5)
    cb.set_label(r"zero-mode density of $c_j$ (per solid angle)", fontsize=9, labelpad=2)

    # =========================================================================
    # Panel (b) top: Zero-mode densities of c_j
    # =========================================================================
    ax_top = fig.add_subplot(gs[0, 1])
    x_th = th / math.pi

    mask_n = th <= 0.5 * math.pi + 1e-12
    ax_top.fill_between(x_th[mask_n], 0.0, P_th[mask_n], color=MATTER, alpha=0.16, linewidth=0)
    ax_top.axvline(0.5, color=NEUTRAL, lw=0.7, ls=":", alpha=0.8)

    ax_top.plot(x_th, P_th, color=MATTER, lw=1.75, label=r"per polar angle $d\theta$")
    ax_top.plot(x_th[2:], 2.0 * math.pi * rho_zm[2:], color=MATTER_DARK, lw=1.35, ls="--",
                label=r"$2\pi \times$ per solid angle $d\Omega$")
    ax_top.scatter([1.0], [2.0 * math.pi * rho_south], color=MATTER_DARK, s=16, zorder=5)

    ax_top.text(0.26, 0.16, rf"north: ${100*north_frac:.1f}\%$", color=MATTER_DARK, fontsize=9, ha="center")
    ax_top.set_xlim(0.0, 1.0)
    ax_top.set_ylim(0.0, 1.28)
    ax_top.set_ylabel(r"zero-mode density of $c_j$")
    ax_top.set_xticklabels([])
    ax_top.legend(loc="upper right", frameon=False, handlelength=1.8, borderpad=0.2)
    fig.text(ax_top.get_position().x0 - 0.1, 0.985, "(b)", fontsize=10, ha="left", va="top")

    # =========================================================================
    # Panel (b) bottom: Gauge profile A(theta) and rescaled Higgs s(theta)
    # =========================================================================
    ax_bot = fig.add_subplot(gs[1, 1])
    ax_bot.axvline(0.5, color=NEUTRAL, lw=0.7, ls=":", alpha=0.8)

    ax_bot.plot(x_th, A, color=PHASE_B, lw=1.75, label=r"$A(\theta)$ (gauge field)")
    ax_bot.plot(x_th, A_unif, color=NEUTRAL, lw=1.0, ls=":", label=r"$\frac{1+\cos\theta}{4}$ (uniform flux)")
    ax_bot.plot(x_th, s_res, color=MATTER, lw=1.75, ls="-.", label=r"$s(\theta)=\sin\theta\,H(\theta)$")
    ax_bot.scatter([0.0], [s0], color=MATTER, s=18, zorder=5)
    ax_bot.scatter([1.0], [0.0], color=MATTER, s=22, zorder=6)
    ax_bot.annotate(r"$s_0$", xy=(0.0, s0), xytext=(0.025, s0 + 0.012),
                    color=MATTER, fontsize=9, ha="left", va="bottom")
    ax_bot.annotate(r"$\Phi=0$", xy=(1.0, 0.0), xytext=(0.82, 0.075),
                    color=MATTER_DARK, fontsize=9, ha="center",
                    arrowprops=dict(arrowstyle="->", color=MATTER_DARK, lw=0.7, shrinkA=1, shrinkB=2))

    ax_bot.set_xlim(0.0, 1.0)
    ax_bot.set_ylim(-0.02, 0.54)
    ax_bot.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_bot.set_xticklabels([r"$0$", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
    ax_bot.set_xlabel(r"polar angle $\theta$")
    ax_bot.set_ylabel(r"$A(\theta),\ s(\theta)$")
    ax_bot.legend(loc="upper right", frameon=False, handlelength=1.8, borderpad=0.2)

    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    out_pdf = os.path.join(out_dir, "hyqed_le_endpoint.pdf")
    out_png = os.path.join(out_dir, "hyqed_le_endpoint.png")
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf} ({os.path.getsize(out_pdf)/1024:.1f} KB)")
    print(f"Saved {out_png} ({os.path.getsize(out_png)/1024:.1f} KB)")


if __name__ == "__main__":
    make_figure()

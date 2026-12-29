"""Panel (a) of figures 12 (Gross-Neveu-QED3) and 16 (Higgs-Yukawa-QED3): the regimes of the bulk along the
radius, with the two axes of the couplings that figure 6 (scalar QED3) has, and what the lines do in each regime.

Imported by make_qedgn_figures.py and make_hyqed_flowchart.py, which draw panel (a) and the computed panels in one
figure. Nothing is patched or placed over an older drawing.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# Colors of the paper, as in figure 6
PHASE_B = "#C44E52"      # lines
MATTER = "#1B7F79"       # condensates
NEUTRAL = "#555555"      # axes, box edges, secondary labels
FREE_FILL = "white"
YUKAWA_FILL = "#F3E9D2"  # fixed point without the gauge field (Gross-Neveu-Yukawa, Higgs-Yukawa)
GAUGE_FILL = "#E7E4F3"   # regime where the gauge field acts (QED3)
IR_FILL = "#E6E6E6"      # infrared theory

# Style of figure 6, read from its PDF: box edges 0.8 pt gray, corners about 5.5 pt,
# flow arrows 1 pt black, axes 0.8 pt gray, dashed arrow 0.7 pt gray, heads 3.6 pt.
BOX_EDGE_WIDTH = 0.8
BOX_ROUNDING = 5.5
FLOW_ARROW_WIDTH = 1.0
AXIS_WIDTH = 0.8
DASHED_WIDTH = 0.7
HEAD_SCALE = 9  # head length 0.4 x 9 = 3.6 pt, half width 0.2 x 9 = 1.8 pt
AXIS_LABEL_SIZE = 9.0
ROUTE_LABEL_SIZE = 8.5
LABEL_SIZE = 8.5


# Fonts of the paper's figures, used while a panel is drawn (the rest of the figure keeps its own style)
PANEL_STYLE = {
    "text.usetex": False,
    "mathtext.fontset": "cm",
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": True,
    "font.size": LABEL_SIZE,
}


# Add axes for panel (a) at the left edge of a figure of page_width x page_height points; its data
# coordinates are points from the top left corner, over a width of panel_width points
def add_panel_axes(figure, page_width, page_height, panel_width):
    axes = figure.add_axes([0, 0, panel_width / page_width, 1])
    axes.set_xlim(0, panel_width)
    axes.set_ylim(page_height, 0)
    axes.axis("off")
    return axes


# Draw a rounded box with centered text; (left, top) is its upper left corner
def draw_box(axes, left, top, width, height, text, fill, text_size):
    patch = FancyBboxPatch((left, top), width, height,
                           boxstyle=f"round,pad=0,rounding_size={BOX_ROUNDING}",
                           linewidth=BOX_EDGE_WIDTH, edgecolor=NEUTRAL, facecolor=fill)
    axes.add_patch(patch)
    axes.text(left + width / 2, top + height / 2, text, ha="center", va="center",
              multialignment="center", fontsize=text_size, linespacing=1.15)


# Draw an arrow from start to end, solid black (a flow) or dashed gray
def draw_arrow(axes, start, end, dashed=False, color="black", width=FLOW_ARROW_WIDTH):
    if dashed:
        color, width = NEUTRAL, DASHED_WIDTH
    axes.annotate("", xy=end, xytext=start, xycoords="data",
                  arrowprops=dict(arrowstyle="-|>", lw=width, color=color, mutation_scale=HEAD_SCALE,
                                  linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))


# Draw the two axes of the couplings as in figure 6: horizontal along the top, vertical along the left
def draw_coupling_axes(axes, corner, right_end, bottom_end, horizontal_label, vertical_label,
                       horizontal_route=None, vertical_route=None, vertical_route_y=None):
    corner_x, corner_y = corner
    draw_arrow(axes, (corner_x + 2, corner_y), (right_end, corner_y), color=NEUTRAL, width=AXIS_WIDTH)
    draw_arrow(axes, (corner_x, corner_y + 2), (corner_x, bottom_end), color=NEUTRAL, width=AXIS_WIDTH)
    axes.text(right_end + 2, corner_y - 4, horizontal_label, ha="right", va="baseline",
              color=NEUTRAL, fontsize=AXIS_LABEL_SIZE)
    axes.text(corner_x - 2, bottom_end, vertical_label, ha="right", va="bottom", rotation=90,
              color=NEUTRAL, fontsize=AXIS_LABEL_SIZE)
    if horizontal_route:
        axes.text((corner_x + right_end) / 2, corner_y + 3.5, horizontal_route, ha="center", va="top",
                  color=NEUTRAL, fontsize=ROUTE_LABEL_SIZE)
    if vertical_route:
        axes.text(corner_x + 3.5, vertical_route_y, vertical_route, ha="left", va="center", rotation=90,
                  color=NEUTRAL, fontsize=ROUTE_LABEL_SIZE)


# Write a caption line below a box, in the color of what it describes
def draw_caption(axes, center_x, top, text, color):
    axes.text(center_x, top, text, ha="center", va="top", multialignment="center",
              color=color, fontsize=LABEL_SIZE, linespacing=1.15)


# Panel (a) of figure 12: the regimes of Gross-Neveu-QED3 and the conformal lines in each
def draw_qedgn_panel(axes):
    with plt.rc_context(PANEL_STYLE):
        draw_qedgn_regimes(axes)


# The boxes, arrows and labels of panel (a) of figure 12, in points from the top left
def draw_qedgn_regimes(axes):
    box_width, box_height, box_text = 61.0, 33.5, 8.7
    left_x, right_x = 17.0, 127.0              # left edges of the two columns
    top_y, bottom_y = 33.0, 124.0              # top edges of the two rows
    left_center, right_center = left_x + box_width / 2, right_x + box_width / 2
    top_center, bottom_center = top_y + box_height / 2, bottom_y + box_height / 2

    axes.text(1.0, 1.5, "(a)", ha="left", va="top", fontsize=9.6)
    draw_coupling_axes(axes, corner=(12.0, 17.0), right_end=178.0, bottom_end=194.0,
                       horizontal_label="$y^2r$", vertical_label="$\\lambda r$",
                       horizontal_route="route (b)")

    draw_box(axes, left_x, top_y, box_width, box_height, "free fermions\nand free $\\sigma$", FREE_FILL, box_text)
    draw_box(axes, right_x, top_y, box_width, box_height, "Gross-Neveu-\nYukawa model", YUKAWA_FILL, box_text)
    draw_box(axes, left_x, bottom_y, box_width, box_height, "QED$_3$\n$+$ free $\\sigma$", GAUGE_FILL, box_text)
    draw_box(axes, right_x, bottom_y, box_width, box_height, "GNQED$_3$", IR_FILL, box_text)

    caption_gap = 3.0
    draw_caption(axes, left_center, top_y + box_height + caption_gap, "every $L[W]$", PHASE_B)
    draw_caption(axes, right_center, top_y + box_height + caption_gap,
                 "$L[\\pm\\frac{\\pi}{2}]$\nwith condensate", MATTER)
    draw_caption(axes, left_center, bottom_y + box_height + caption_gap,
                 "current-free $L[W]$;\n$L[\\pi]$ screens", PHASE_B)
    draw_caption(axes, right_center, bottom_y + box_height + caption_gap,
                 "$L[\\pm\\frac{\\pi}{2}]$\nwith condensate;\ntrivial line", MATTER)

    arrow_left, arrow_right = left_x + box_width + 2, right_x - 2
    middle = (arrow_left + arrow_right) / 2
    draw_arrow(axes, (arrow_left, top_center), (arrow_right, top_center))
    axes.text(middle, top_center - 3, "$y^2\\gg\\lambda$", ha="center", va="bottom")
    axes.text(middle, top_center + 3, "$r\\sim1/y^2$", ha="center", va="top")
    draw_arrow(axes, (arrow_left, bottom_center), (arrow_right, bottom_center))
    axes.text(middle, bottom_center - 3, "$r\\sim1/y^2$", ha="center", va="bottom")
    axes.text(middle, bottom_center + 3, "$\\sigma$\ndynamical", ha="center", va="top", linespacing=1.0)

    arrow_top, arrow_bottom = 98.0, bottom_y - 2.5
    label_y = (arrow_top + arrow_bottom) / 2
    draw_arrow(axes, (left_center, arrow_top), (left_center, arrow_bottom))
    axes.text(left_center + 4, label_y, "$\\lambda\\gg y^2$\n$r\\sim1/\\lambda$", ha="left", va="center",
              linespacing=1.15)
    draw_arrow(axes, (right_center, arrow_top), (right_center, arrow_bottom))
    axes.text(right_center - 4, label_y, "$r\\sim1/\\lambda$\n$a^{(1)}$ dynamical", ha="right", va="center",
              multialignment="right", linespacing=1.15)



# Panel (a) of figure 16: the regimes of Higgs-Yukawa-QED3 and what the lines do in each
def draw_hyqed_panel(axes):
    with plt.rc_context(PANEL_STYLE):
        draw_hyqed_regimes(axes)


# The boxes, arrows and labels of panel (a) of figure 16, in points from the top left
def draw_hyqed_regimes(axes):
    box_width, box_height, box_text = 76.0, 46.0, 9.0
    left_x, right_x = 30.0, 144.0
    top_y, bottom_y = 52.0, 190.0
    left_center, right_center = left_x + box_width / 2, right_x + box_width / 2
    top_center, bottom_center = top_y + box_height / 2, bottom_y + box_height / 2

    axes.text(4.0, 3.5, "(a)", ha="left", va="top", fontsize=10)
    draw_coupling_axes(axes, corner=(16.0, 31.0), right_end=212.0, bottom_end=262.0,
                       horizontal_label="$y^2r$", vertical_label="$\\lambda r$",
                       horizontal_route="route (b)", vertical_route="route (c)", vertical_route_y=152.0)

    draw_box(axes, left_x, top_y, box_width, box_height,
             "free fermions\nand Higgs field\n$+$ Gauss's law", FREE_FILL, box_text)
    draw_box(axes, right_x, top_y, box_width, box_height,
             "Higgs-Yukawa\nfixed point\n$+$ Gauss's law", YUKAWA_FILL, box_text)
    draw_box(axes, left_x, bottom_y, box_width, box_height,
             "QED$_3$\n$+$ free Higgs field", GAUGE_FILL, box_text)
    draw_box(axes, right_x, bottom_y, box_width, box_height,
             "HYQED$_3$", IR_FILL, box_text)

    caption_gap = 3.5
    draw_caption(axes, left_center, top_y + box_height + caption_gap, "monodromy defect", PHASE_B)
    draw_caption(axes, right_center, top_y + box_height + caption_gap, "paired lines: condensate", PHASE_B)
    draw_caption(axes, left_center, bottom_y + box_height + caption_gap, "normal $L[\\pi]$ screens", PHASE_B)
    draw_caption(axes, right_center, bottom_y + box_height + caption_gap,
                 "paired lines: $L_e$ or $L_m$", PHASE_B)

    arrow_left, arrow_right = left_x + box_width + 2, right_x - 2
    middle = (arrow_left + arrow_right) / 2
    draw_arrow(axes, (arrow_left, top_center), (arrow_right, top_center))
    axes.text(middle, top_center - 3, "$y^2\\gg\\lambda$", ha="center", va="bottom")
    axes.text(middle, top_center + 3, "$r\\sim1/y^2$", ha="center", va="top")
    draw_arrow(axes, (arrow_left, bottom_center), (arrow_right, bottom_center))
    axes.text(middle, bottom_center - 3, "$r\\sim1/y^2$", ha="center", va="bottom")
    axes.text(middle, bottom_center + 3, "Yukawa\ngrows", ha="center", va="top", linespacing=1.0)

    arrow_top, arrow_bottom = 118.0, bottom_y - 3.0
    label_y = 137.0  # above the label (c) of the next panel
    draw_arrow(axes, (left_center, arrow_top), (left_center, arrow_bottom))
    axes.text(left_center - 4, label_y, "$\\lambda\\gg y^2$\n$r\\sim1/\\lambda$", ha="right", va="center",
              multialignment="right", linespacing=1.15)
    draw_arrow(axes, (right_center, arrow_top), (right_center, arrow_bottom))
    axes.text(right_center + 4, label_y, "$r\\sim1/\\lambda$\n$a^{(1)}$ dynamical", ha="left", va="center",
              linespacing=1.15)
    draw_arrow(axes, (left_center + 22, arrow_top), (right_x + 14, bottom_y - 4), dashed=True)
    axes.text(left_center + 50, arrow_top + 9, "$\\lambda\\sim y^2$", ha="left", va="center",
              color=NEUTRAL, fontsize=9)

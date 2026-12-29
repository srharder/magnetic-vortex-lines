"""Check that what the animations draw agrees with the numbers of the paper and with the stated directions.

Usage:  python check_animations.py        (a few seconds; stops with an error if a check fails)
"""
import json
import os

import numpy as np

import make_condensate as condensate
import make_flux_screening as screening
import make_half_monopole as monopole
import make_symmetry_breaking as breaking
from common import COMPUTATIONS


# Print a value next to its reference and stop if they differ by more than the tolerance
def compare(name, value, reference, tolerance):
    assert abs(value - reference) < tolerance, f"{name}: {value} against {reference}"
    print(f"ok  {name}: {value:.5g} (paper {reference:g})")


# Direction of the current that Ampere's law gives for a holonomy profile: +1 counterclockwise, -1 clockwise.
# The flux density is B = a'(r)/r, and a flux out of the plane that decreases with r carries a counterclockwise current.
def current_direction(log_r, holonomy, window):
    slope = np.gradient(holonomy, log_r)
    density = slope * np.exp(-2 * log_r)
    inside = (log_r > window[0]) & (log_r < window[1])
    signs = np.sign(-np.gradient(density, log_r)[inside])
    assert np.all(signs == signs[0]), "the current changes sign in the window"
    return signs[0]


# Scale at which the holonomy passes the given value
def crossing(log_r, holonomy, value):
    order = np.argsort(holonomy)
    return np.exp(np.interp(value, holonomy[order], log_r[order]))


if __name__ == "__main__":
    x, lines = screening.load_lines()
    compare("QED3 lambda r_s of L[pi]", crossing(x, lines[0][3], 0.25), 21.77, 0.15)
    compare("QED3 lambda r_s of L[0]", crossing(x, lines[2][3], 0.75), 21.77, 0.15)
    for line in (lines[0], lines[2]):
        drawn = np.sign(line[4][0][1][len(x) // 2])
        assert drawn == current_direction(x, line[3], (-2, 6)), "direction of the dots, QED3"
        print(f"ok  current of {line[0]} runs {'counter' if drawn > 0 else ''}clockwise")

    alpha, hill = breaking.load_hill()
    compare("scalar QED3 log g/N_f at half flux", np.interp(0.5, alpha, hill), 0.1617, 2e-4)
    compare("scalar QED3 log g at holonomy one", hill[-1], 0.0, 1e-4)
    x, saddles = breaking.load_saddles()
    compare("scalar QED3 lambda r_s", crossing(x, saddles[0][2], 0.25), 114.63, 0.5)
    for text, _, holonomy, current in saddles:
        drawn = np.sign(current[np.argmax(np.abs(current))])
        assert drawn == current_direction(x, holonomy, (0, 7)), "direction of the dots, scalar QED3"
        assert (drawn > 0) == text.startswith("counter"), "caption of the current"
        print(f"ok  scalar QED3: {text}")

    landscape = condensate.load_landscape()
    compare("GNQED3 log g/N_f at half flux, no condensate", landscape(0.5, 0)[0, 0], 0.2799, 2e-4)
    compare("GNQED3 log g/N_f at L[pi/2]", landscape(0.5, -condensate.SIGMA_STAR)[0, 0], 0.1022, 2e-4)
    _, holonomy, sigma = condensate.load_flow("split")
    compare("GNQED3 condensate at the end of the flow", sigma[-1], -0.3136, 2e-4)
    compare("GNQED3 holonomy at the end of the flow", holonomy[-1], 0.5, 1e-9)

    theta = np.array([0.0, np.pi])
    ends = monopole.endpoint_gauge_field(theta)
    compare("flux of the endpoint", ends[0] - ends[1], 0.5, 1e-9)
    monopole.ray_directions(monopole.endpoint_gauge_field, 10)      # stops if the flux density changes sign
    with open(os.path.join(COMPUTATIONS, "qedgn_endpoints_20261213", "data", "A_fits.json")) as handle:
        fits = json.load(handle)
    compare("dimension of the half-monopole", fits["qed7"]["value"], monopole.DIMENSION_HALF, 1e-4)
    compare("dimension of the unit monopole", fits["flux1"]["value"], monopole.DIMENSION_UNIT, 1e-4)

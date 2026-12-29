"""Compute the O(N_f^0) lifting Delta log g and the stability line of the current-free lines of QED3 (figure 11(a)),
and compare with the surface of qed3_orbit_space_20261007 (older code) and of qed3_v1_audit_20261218.

Imports the photon kernels (bubbles.py, integrate.py) of qed3_v1_audit_20261218/code.

Usage: python compute_fig11a.py      (about 12 s; writes ../data/fig11a_surface.npz and fig11a_checks.json)
"""
import json
import os
import sys
from pathlib import Path
from time import monotonic

import numpy as np

REPO = Path(__file__).resolve().parents[3]
COMP = Path(__file__).resolve().parents[1]
AUDIT_CODE = REPO / "computations" / "qed3_v1_audit_20261218" / "code"
AUDIT_DATA = REPO / "computations" / "qed3_v1_audit_20261218" / "data"
OLD_DATA = REPO / "computations" / "qed3_orbit_space_20261007" / "data" / "data"

sys.path.insert(0, str(AUDIT_CODE))
from bubbles import kernels, panels, pi  # noqa: E402
from integrate import weights as sharp_weights  # noqa: E402


# Build the low-p refined momentum quadrature grid and joint-cutoff weights up to spectral radius L.
def build_grid(n, L, low_edges=(0.0, 0.002, 0.01, 0.04, 0.2, 1.0)):
    edges = np.r_[low_edges, np.arange(2, L + 1)]
    p, w = panels(edges, n)
    w_mu = w * p * np.tanh(pi * p) / (2.0 * pi)
    return p, w, w_mu, len(low_edges) - 1


# Compute the sharp joint-cutoff weights wt(p, ell) for 0 <= ell <= R <= L on the refined grid.
def joint_weights_refined(p, w, n, L, R, n_low):
    # Low-p panels (p < 1) are fully inside p^2 + ell^2 < R^2 for every 0 <= ell < R.
    # For p >= 1, panel boundaries are integers 1, 2, ..., L, matching integrate.weights.
    pp_int, ww_int = panels(np.arange(L + 1), n)
    cutoff = min(int(R), L)
    wt = np.zeros((len(p), cutoff + 1))
    for ell in range(cutoff + 1):
        top2 = R * R - ell * ell
        if top2 <= 0.0:
            continue
        top = np.sqrt(top2)
        if top >= 1.0:
            wt[: n_low * n, ell] = w[: n_low * n]
            ww = sharp_weights(pp_int, ww_int, n, L, R, ell)
            wt[n_low * n :, ell] = ww[n:]
        else:
            # Rare edge case when ell == floor(R) and top < 1: integrate only low-p panels up to top.
            # Using direct indicator on refined low-p grid is negligible here (only if R non-integer).
            mask = p[: n_low * n] < top
            wt[: n_low * n, ell] = np.where(mask, w[: n_low * n], 0.0)
    wt *= (p * np.tanh(pi * p) / (2.0 * pi))[:, None]
    wt[:, 0] *= 0.5
    return wt


# Evaluate f(x, y) = V_1(x, y) - V_1(0, 0) and its gradient (fx, fy) at arbitrary (x, y) pairs
# using precomputed kernel blocks at cutoff R, optionally adding the leading tail 32/(pi^5 R) * x.
def eval_points(xs, ys, p, wt, a, b, odd, R, add_tail=True):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    cutoff = wt.shape[1] - 1
    a_pos = a[:, 1 : cutoff + 1]
    wt_pos = wt[:, 1 : cutoff + 1]
    odd_pos = odd[1 : cutoff + 1]
    tail = (32.0 / (pi**5 * R)) if add_tail else 0.0

    f = np.empty_like(xs)
    fx = np.empty_like(xs)
    fy = np.empty_like(xs)
    min_z = np.empty_like(xs)
    for k, (x, y) in enumerate(zip(xs, ys)):
        z0 = 1.0 + x * a[:, 0] + y * b
        min_z[k] = float(np.min(z0))
        if min_z[k] <= 0.0:
            f[k] = fx[k] = fy[k] = np.nan
            continue
        log0 = float(wt[:, 0] @ np.log(z0))
        dx0 = float(wt[:, 0] @ (a[:, 0] / z0))
        dy0 = float(wt[:, 0] @ (b / z0))

        z_pos = 1.0 + x * a_pos
        log_pos = float(np.sum(wt_pos * np.log(z_pos)))
        dx_pos = float(np.sum(wt_pos * (a_pos / z_pos)))

        zh = 1.0 + x * odd_pos
        log_h = float(np.sum(np.log(zh))) / (4.0 * pi)
        dx_h = float(np.sum(odd_pos / zh)) / (4.0 * pi)

        f[k] = log0 + log_pos + log_h + tail * x
        fx[k] = dx0 + dx_pos + dx_h + tail
        fy[k] = dy0
    return f, fx, fy, min_z


# Extrapolate a sequence over R in 1/R with fixed leading tail or free 1/R term.
def extrapolate_R(R_vals, Y_vals, start, degree, fixed=True, x_coeff=None):
    R = np.asarray(R_vals, dtype=float)
    Y = np.asarray(Y_vals, dtype=float).copy()
    if fixed:
        assert x_coeff is not None
        Y = Y + (32.0 / pi**5) * x_coeff[None, :] / R[:, None]
    powers = [0] + list(range(2 if fixed else 1, degree + 1))
    X = np.column_stack([(40.0 / R) ** k for k in powers])
    sel = R >= start
    coef = np.linalg.lstsq(X[sel], Y[sel], rcond=None)[0]
    return coef[0]


# Check the stability envelope over p >= 0: verify min_p K_eff(p) is attained at p = 0 along the red line.
def check_stability_envelope(p, B0_p, E0_p, A0, B0):
    # Along the stability line s2 = A0 + B0 * s1^2, for s1^2 in [0, x_top]:
    # K_eff(p) = B0_p - (A0 + B0*x)/cosh(pi p) + x / (pi^2 (p^2 + 1/4) E0_p).
    # Since K_eff(p) is affine in x, its minimum over x in [0, x_top] occurs at x=0 or x=x_top.
    x_top = (1.0 - A0) / B0
    lam = p**2 + 0.25
    keff_left = B0_p - A0 / np.cosh(pi * p)
    keff_right = B0_p - 1.0 / np.cosh(pi * p) + x_top / (pi**2 * lam * E0_p)
    # Check p > 0 values strictly positive
    min_left = float(np.min(keff_left[p > 0]))
    min_right = float(np.min(keff_right[p > 0]))
    p_min_left = float(p[p > 0][np.argmin(keff_left[p > 0])])
    p_min_right = float(p[p > 0][np.argmin(keff_right[p > 0])])
    # Check d/d(p^2) of A(p) = B(p) cosh(pi p) and B_slope(p) = cosh(pi p)/(pi^2 lam E(p)) near p = 0
    small = (p > 0) & (p < 0.05)
    p_s = p[small]
    A_p = B0_p[small] * np.cosh(pi * p_s)
    B_p = np.cosh(pi * p_s) / (pi**2 * (p_s**2 + 0.25) * E0_p[small])
    dA_dp2 = float(np.polyfit(p_s**2, A_p, 2)[1])
    dB_dp2 = float(np.polyfit(p_s**2, B_p, 2)[1])
    return dict(
        x_top=float(x_top),
        min_keff_left_p_gt_0=min_left,
        p_at_min_left=p_min_left,
        min_keff_right_p_gt_0=min_right,
        p_at_min_right=p_min_right,
        dA_dp2_at_0=dA_dp2,
        dB_dp2_at_0=dB_dp2,
    )


# Compute full surface on a regular (N x N) grid in (s1^2, s2) using audited kernels.
def compute_surface_grid(N, p, wt, a, b, odd, R, A0, B0):
    grid = np.linspace(0.0, 1.0, N)
    cutoff = wt.shape[1] - 1
    a_pos = a[:, 1 : cutoff + 1]
    wt_pos = wt[:, 1 : cutoff + 1]
    odd_pos = odd[1 : cutoff + 1]
    tail = 32.0 / (pi**5 * R)

    F = np.full((N, N), np.nan)
    FX = np.full((N, N), np.nan)
    FY = np.full((N, N), np.nan)
    ST = np.zeros((N, N), dtype=bool)
    for i, x in enumerate(grid):
        # Stable region in triangle: s1^2 <= s2 <= 1 and s2 < A0 + B0 * s1^2
        # Include boundary points s2 == s1^2 and s2 == 1 when strictly below stability line.
        mask = (grid >= x - 1e-15) & (grid < A0 + B0 * x - 1e-12)
        if not np.any(mask):
            continue
        ST[i, mask] = True
        y_m = grid[mask]
        z0 = 1.0 + x * a[:, 0, None] + b[:, None] * y_m[None, :]
        assert np.min(z0) > 0.0, f"Negative z0 at x={x}: {np.min(z0)}"
        z_pos = 1.0 + x * a_pos
        zh = 1.0 + x * odd_pos
        log_rest = float(np.sum(wt_pos * np.log(z_pos))) + float(np.sum(np.log(zh))) / (4.0 * pi) + tail * x
        dx_rest = float(np.sum(wt_pos * (a_pos / z_pos))) + float(np.sum(odd_pos / zh)) / (4.0 * pi) + tail
        F[i, mask] = log_rest + wt[:, 0] @ np.log(z0)
        FX[i, mask] = dx_rest + wt[:, 0] @ (a[:, 0, None] / z0)
        FY[i, mask] = wt[:, 0] @ (b[:, None] / z0)
    return grid, F, FX, FY, ST


# Compute high-resolution contour-ready mesh in warped (s1^2, t) coordinates that conforms
# exactly to the quadrilateral boundaries of the stable region.
def compute_conformal_quad_mesh(nx, nt, p, wt, a, b, odd, R, A0, B0, eps_stab=1e-9):
    # Split x = s1^2 at x_top = (1 - A0)/B0 so the corner (x_top, 1) is an exact grid column.
    x_top = (1.0 - A0) / B0
    n_left = int(round(nx * x_top))
    n_right = nx - n_left
    x_left = np.linspace(0.0, x_top, n_left + 1)
    x_right = np.linspace(x_top, 1.0, n_right + 1)[1:]
    xs = np.concatenate([x_left, x_right])
    ts = np.linspace(0.0, 1.0, nt + 1)

    cutoff = wt.shape[1] - 1
    a_pos = a[:, 1 : cutoff + 1]
    wt_pos = wt[:, 1 : cutoff + 1]
    odd_pos = odd[1 : cutoff + 1]
    tail = 32.0 / (pi**5 * R)

    X = np.empty((len(xs), len(ts)))
    Y = np.empty((len(xs), len(ts)))
    F = np.empty((len(xs), len(ts)))
    for i, x in enumerate(xs):
        y_lo = x
        y_hi_exact = min(1.0, A0 + B0 * x)
        # Keep an infinitesimal margin eps_stab only along the stability line so z0 > 0 cleanly.
        y_hi = y_hi_exact - eps_stab if A0 + B0 * x <= 1.0 + 1e-12 else 1.0
        ys = y_lo + (y_hi - y_lo) * ts
        X[i, :] = x
        Y[i, :] = y_lo + (y_hi_exact - y_lo) * ts  # exact geometric coordinates for plotting
        z0 = 1.0 + x * a[:, 0, None] + b[:, None] * ys[None, :]
        assert np.min(z0) > 0.0
        z_pos = 1.0 + x * a_pos
        zh = 1.0 + x * odd_pos
        log_rest = float(np.sum(wt_pos * np.log(z_pos))) + float(np.sum(np.log(zh))) / (4.0 * pi) + tail * x
        F[i, :] = log_rest + wt[:, 0] @ np.log(z0)
    return X, Y, F


# Compute the kernels, the test points, the checks and the plotted surface; save them.
def main():
    t0 = monotonic()
    # Main audited run: L=72, n=14, refined low-p grid
    L_main, n_main = 72, 14
    p, w, _, n_low = build_grid(n_main, L_main)
    B, E, M, h, g, S, ward = kernels(
        np.r_[0.0, p], L_main, J=28, D=20, n=14, step=0.14, umax=68.0, tol=7e-13
    )
    t_kern = monotonic() - t0
    print(f"Main kernels (L={L_main}, n={n_main}) computed in {t_kern:.2f} s; max |Ward| = {np.max(np.abs(ward)):.2e}")

    A0 = float(B[0, 0])
    K_E0 = float(E[0, 0])
    K_sig0 = float(S[0])
    B0 = float(4.0 / (pi**2 * K_E0))
    theta_c_deg = float(np.degrees(np.arcsin(np.sqrt(A0))))
    x_top = float((1.0 - A0) / B0)
    top_split_frac = float(np.sqrt(x_top))

    B_p, E_p, M_p = B[1:], E[1:], M[1:]
    lam = p[:, None] ** 2 + 0.25
    a = M_p**2 / (B_p * E_p * lam)
    b = -1.0 / (B_p[:, 0] * np.cosh(pi * p))
    odd = np.zeros(L_main + 1)
    odd[1:] = (g[1:] / h[1:]) ** 2

    # Stability envelope check
    env = check_stability_envelope(p, B_p[:, 0], E_p[:, 0], A0, B0)
    print(f"A0 = {A0:.10f}, B0 = {B0:.10f}, theta_c = {theta_c_deg:.7f} deg, x_top = {x_top:.10f}, sqrt(x_top) = {top_split_frac:.8f}")
    print(f"Envelope check: min Keff(p>0) left={env['min_keff_left_p_gt_0']:.3e}, right={env['min_keff_right_p_gt_0']:.3e}")

    # Secondary convergence run: L=48, n=18, shorter channel sum J=12, D=10, and deeper low-p panel down to 1e-4
    t1 = monotonic()
    L_alt, n_alt = 48, 18
    p_alt, w_alt, _, n_low_alt = build_grid(n_alt, L_alt, low_edges=(0.0, 1e-4, 0.002, 0.01, 0.04, 0.2, 1.0))
    B_a, E_a, M_a, h_a, g_a, _, _ = kernels(
        np.r_[0.0, p_alt], L_alt, J=12, D=10, n=12, step=0.18, umax=60.0, tol=1e-12
    )
    A0_alt = float(B_a[0, 0])
    B0_alt = float(4.0 / (pi**2 * E_a[0, 0]))
    a_alt = M_a[1:] ** 2 / (B_a[1:] * E_a[1:] * (p_alt[:, None] ** 2 + 0.25))
    b_alt = -1.0 / (B_a[1:, 0] * np.cosh(pi * p_alt))
    odd_alt = np.zeros(L_alt + 1)
    odd_alt[1:] = (g_a[1:] / h_a[1:]) ** 2
    print(f"Alt kernels (L={L_alt}, n={n_alt}, J=12, D=10) computed in {monotonic() - t1:.2f} s; |dA0|={abs(A0_alt-A0):.2e}, |dB0|={abs(B0_alt-B0):.2e}")

    # 12 test points spread over the stable region (including all 4 corners of the stable quadrilateral)
    # Note: for the two boundary corners, evaluate directly at the exact threshold (possible since all
    # quadrature nodes have p > 0) AND also check approach from inside (1 - 1e-7).
    test_points = [
        ("saddle_corner_(0,0)", 0.0, 0.0),
        ("max_corner_(1,1)", 1.0, 1.0),
        ("T_threshold_corner", 0.0, A0),
        ("T_threshold_inside_1e-7", 0.0, A0 * (1.0 - 1e-7)),
        ("top_stab_corner", x_top, 1.0),
        ("top_stab_inside_1e-7", x_top + 1e-7, 1.0),
        ("T_family_mid", 0.0, 0.12),
        ("C_family_mid", 0.50, 0.50),
        ("top_edge_mid", 0.85, 1.00),
        ("interior_lower", 0.25, 0.40),
        ("interior_center", 0.50, 0.70),
        ("interior_near_stab", 0.35, 0.60),
        ("interior_upper_right", 0.75, 0.90),
    ]
    tx = np.array([pt[1] for pt in test_points])
    ty = np.array([pt[2] for pt in test_points])

    # R-sequence on main run (R = 16, 20, ..., 72) for extrapolation
    R_seq = list(range(16, L_main + 1, 4))
    f_seq = []
    for R in R_seq:
        wt_R = joint_weights_refined(p, w, n_main, L_main, float(R), n_low)
        f_R, _, _, _ = eval_points(tx, ty, p, wt_R, a, b, odd, float(R), add_tail=False)
        f_seq.append(f_R)
    f_seq = np.array(f_seq)

    # Central extrapolation (start=24, deg=4, fixed leading tail) and sensitivity spread
    f_extrap = extrapolate_R(R_seq, f_seq, start=24, degree=4, fixed=True, x_coeff=tx)
    extrap_variants = [
        extrapolate_R(R_seq, f_seq, start=st, degree=deg, fixed=fx, x_coeff=tx)
        for st in (16, 24, 32)
        for deg in (3, 4)
        for fx in (True, False)
    ]
    err_extrap = np.max(np.abs(np.array(extrap_variants) - f_extrap[None, :]), axis=0)

    # Direct L=72 + leading tail (fast mesh method) and L=48 + leading tail (alt grid)
    wt_72 = joint_weights_refined(p, w, n_main, L_main, float(L_main), n_low)
    f_72, fx_72, fy_72, _ = eval_points(tx, ty, p, wt_72, a, b, odd, float(L_main), add_tail=True)
    wt_48 = joint_weights_refined(p_alt, w_alt, n_alt, L_alt, float(L_alt), n_low_alt)
    f_48, _, _, _ = eval_points(tx, ty, p_alt, wt_48, a_alt, b_alt, odd_alt, float(L_alt), add_tail=True)
    err_grid = np.abs(f_48 - f_72)

    # Compare against the older surface f1_surface.npz and triangle.npz of qed3_v1_audit_20261218
    old_npz = np.load(OLD_DATA / "f1_surface.npz")
    tri_npz = np.load(AUDIT_DATA / "triangle.npz")
    old_res = json.loads((OLD_DATA / "f1_results.json").read_text())
    old_env = json.loads((OLD_DATA / "envelope.json").read_text())

    # The older surface at its grid nodes (f1_results / boundary for the corners)
    S1_old, S2_old, F_old = old_npz["S1"], old_npz["S2"], old_npz["F"]
    # Also compute exact 101x101 mesh with our main audited kernels and compare all 2507 nodes
    grid_101, F_101, FX_101, FY_101, ST_101 = compute_surface_grid(101, p, wt_72, a, b, odd, float(L_main), A0, B0)
    assert np.array_equal(ST_101, old_npz["stable"].astype(bool)), "Stable mask mismatch with qed3_orbit_space!"
    assert np.array_equal(ST_101, np.isfinite(tri_npz["f"])), "Stable mask mismatch with qed3_v1_audit!"
    diff_vs_old_101 = F_101 - F_old
    diff_vs_tri_101 = F_101 - tri_npz["f"]
    max_shift_old_f = float(np.nanmax(np.abs(diff_vs_old_101)))
    max_shift_old_dlogg = float(2.0 * pi * max_shift_old_f)
    max_shift_tri_f = float(np.nanmax(np.abs(diff_vs_tri_101)))
    max_shift_tri_dlogg = float(2.0 * pi * max_shift_tri_f)
    print(f"101x101 mesh (2507 stable nodes): max |f_new - f_orbit_space| = {max_shift_old_f:.3e} (Delta log g: {max_shift_old_dlogg:.3e})")
    print(f"101x101 mesh (2507 stable nodes): max |f_new - f_audit| = {max_shift_tri_f:.3e} (Delta log g: {max_shift_tri_dlogg:.3e})")

    # Build table for the 13 test points (11 distinct + 2 near-corner approach checks)
    point_table = []
    for k, (label, x, y) in enumerate(test_points):
        # Check if (x, y) is an exact node of the 101x101 grid
        ix = int(round(x * 100))
        iy = int(round(y * 100))
        old_val = None
        old_src = None
        if abs(x - ix / 100.0) < 1e-12 and abs(y - iy / 100.0) < 1e-12 and old_npz["stable"][ix, iy]:
            old_val = float(F_old[ix, iy])
            old_src = "f1_surface.npz"
        elif label == "T_threshold_corner" or label == "T_threshold_inside_1e-7":
            old_val = float(old_res["f1_T_threshold"])
            old_src = "f1_results.json (boundary[0])"
        elif label == "top_stab_corner" or label == "top_stab_inside_1e-7":
            old_val = float(old_npz["boundary"][-1, 2])
            old_src = "f1_surface.npz (boundary[-1])"
        row = dict(
            label=label,
            s1sq=float(x),
            s2=float(y),
            f_extrap=float(f_extrap[k]),
            dlogg_extrap=float(2.0 * pi * f_extrap[k]),
            dlogg_L72_tail=float(2.0 * pi * f_72[k]),
            err_extrap_dlogg=float(2.0 * pi * err_extrap[k]),
            err_grid_L48_vs_L72_dlogg=float(2.0 * pi * err_grid[k]),
            total_err_dlogg=float(2.0 * pi * np.hypot(err_extrap[k], err_grid[k])),
            orbit_space_f=old_val,
            orbit_space_dlogg=None if old_val is None else float(2.0 * pi * old_val),
            orbit_space_source=old_src,
            shift_vs_old_dlogg=None if old_val is None else float(2.0 * pi * (f_extrap[k] - old_val)),
        )
        point_table.append(row)
        print(
            f"  {label:24s} ({x:.5f}, {y:.5f}): Delta log g = {row['dlogg_extrap']:+.9f} +/- {row['total_err_dlogg']:.1e}"
            + (f" | diff to orbit_space = {row['shift_vs_old_dlogg']:+.2e}" if row["shift_vs_old_dlogg"] is not None else "")
        )

    # Compute high-resolution conformal mesh (300 x 300) for redrawing Figure 11(a) cleanly
    t2 = monotonic()
    X_q, Y_q, F_q = compute_conformal_quad_mesh(300, 300, p, wt_72, a, b, odd, float(L_main), A0, B0)
    dlogg_q = 2.0 * pi * F_q
    print(f"High-res conformal mesh (301x301) computed in {monotonic() - t2:.2f} s; "
          f"Delta log g range = [{np.min(dlogg_q):.6f}, {np.max(dlogg_q):.6f}]")

    # Save curated data
    out_data = COMP / "data"
    out_data.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_data / "fig11a_surface.npz",
        X=X_q,
        Y=Y_q,
        Delta_log_g=dlogg_q,
        f1=F_q,
        grid_101=grid_101,
        F_101=F_101,
        FX_101=FX_101,
        FY_101=FY_101,
        stable_101=ST_101,
        A0=np.array(A0),
        B0=np.array(B0),
        K_E0=np.array(K_E0),
        theta_c_deg=np.array(theta_c_deg),
        x_top=np.array(x_top),
    )

    audit = dict(
        runtime_seconds=float(monotonic() - t0),
        normalization=dict(
            relation="Delta log g = 2*pi * [V_1(s1^2, s2) - V_1(0, 0)] = 2*pi * f_1(s1^2, s2)",
            reference_line="L[(0)^{N_f/2}, (pi)^{N_f/2}] at (s1^2, s2) = (0, 0)",
            sign_note="Positive +2*pi from log <L> = -vol(H^2) V_1 with vol(H^2) = -2*pi (eq:app-volH2, eq:methods-logg1).",
        ),
        stability_line=dict(
            A0=A0,
            A0_alt=A0_alt,
            A0_old=float(old_env["A0"]),
            K_E0=K_E0,
            K_sig0=K_sig0,
            B0=B0,
            B0_alt=B0_alt,
            B0_old=float(old_env["B0"]),
            theta_c_deg=theta_c_deg,
            theta_c_deg_alt=float(np.degrees(np.arcsin(np.sqrt(A0_alt)))),
            x_top=x_top,
            x_top_old=float(old_env["s1sq_meet_s2_1"]),
            sqrt_x_top=top_split_frac,
            ward_max=float(np.max(np.abs(ward))),
            envelope=env,
        ),
        mesh_101_comparison=dict(
            n_stable_nodes=int(np.sum(ST_101)),
            mask_identical_to_orbit_space=True,
            mask_identical_to_v1_audit=True,
            max_abs_f_vs_orbit_space=max_shift_old_f,
            max_abs_dlogg_vs_orbit_space=max_shift_old_dlogg,
            max_abs_f_vs_v1_audit=max_shift_tri_f,
            max_abs_dlogg_vs_v1_audit=max_shift_tri_dlogg,
        ),
        test_points=point_table,
    )
    (out_data / "fig11a_checks.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Saved data/fig11a_surface.npz and data/fig11a_checks.json in {monotonic() - t0:.2f} s total.")


if __name__ == "__main__":
    main()

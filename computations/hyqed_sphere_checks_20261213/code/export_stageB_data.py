#!/usr/bin/env python3
"""Stage B: Export curated sphere-profile data for:
  1. Minimal endpoint of L_e (|q_M| = 1/2) in Higgs-Yukawa-QED:
     - Gauge field a^(1) = A(theta) dphi, radial flux density B_r(theta) = A'(theta)/sin(theta)
     - Higgs profile Phi(theta, phi) = H(theta) e^{i phi}, rescaled s(theta) = sin(theta) H(theta),
       unique simple zero at the south pole theta = pi
     - Density of the N endpoint zero modes c_j: polar density P_theta(theta) and solid-angle
       density rho_zm(theta) = P_theta(theta) / (2 pi sin(theta)), verifying 58.56% (~59%) in
       the northern hemisphere (theta < pi/2).
  2. QED3 endpoint of L[+-pi/2] (|q_M| = 1/2), data only for Section 5:
     - Gauge field A(theta), B_r(theta), deviation from uniform flux, and electric potential mu(theta).

Sources (read-only):
  - computations/hyqed_mirror_endpoint_20261009/data/hyqed_final_profile.json
  - computations/qed3_dressed_endpoints_20261012/data/cluster/saddle_symmetric_undressed_free_Pmu4_L10_h0.01_Lam8.json
  - computations/qed_boundary_conditions_20260924/data/endpoint_saddle_symmetric_L10_h0.01_Lam8_P6_nopunct.json (comparison)

Outputs in computations/hyqed_sphere_checks_20261213/data/:
  - le_endpoint_sphere_profiles.json
  - le_endpoint_sphere_grid.npz
  - qed3_Lpi2_endpoint_a_profile.json
  - qed3_Lpi2_endpoint_a_grid.npz
"""
import signal
signal.alarm(2700)

import os, sys, json, math
import numpy as np
from numpy.polynomial import legendre as Leg
from scipy.integrate import quad, cumulative_trapezoid

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DATA_DIR = os.path.join(HERE, "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)


def legval_and_deriv(x, c):
    """Evaluate sum_j c_j P_j(x) and its x-derivative sum_j c_j P_j'(x)."""
    c = np.asarray(c, dtype=float)
    val = Leg.legval(x, c)
    dc = Leg.legder(c)
    dval = Leg.legval(x, dc) if len(dc) else np.zeros_like(x)
    return val, dval


def eval_le_profiles(theta, pa):
    """Evaluate A, dA/dtheta, B_r, H, s = sin(theta)*H for the minimal L_e endpoint."""
    th = np.asarray(theta, dtype=float)
    s0 = float(pa["sigma_star"])
    pc = float(pa["p_c"])
    a = np.asarray(pa["a"], dtype=float)
    b = np.asarray(pa["b"], dtype=float)

    x = np.cos(th)
    st = np.sin(th)
    ht = 0.5 * th
    sh = np.sin(ht)
    ch = np.cos(ht)

    Pa, dPa = legval_and_deriv(x, a)
    Pb, _ = legval_and_deriv(x, b)

    A_unif = 0.25 * (1.0 + x)
    A = A_unif + (1.0 - x * x) * Pa
    # dA/dx = 1/4 - 2 x Pa + (1 - x^2) dPa; B_r = A'(th)/sin(th) = -dA/dx
    dAdx = 0.25 - 2.0 * x * Pa + (1.0 - x * x) * dPa
    B_r = -dAdx
    dAdth = -st * dAdx

    # H(th) = (s0/2) cot(th/2) + (s0/4) sin(th) + sin(th) * sin(th/2)^(pc-1) * Pb
    # s(th) = sin(th) * H(th) = s0 cos^2(th/2) + (s0/4) sin^2(th) + sin^2(th) * sin(th/2)^(pc-1) * Pb
    # Handle th == 0 and th == pi cleanly without 0/0 or inf*0
    sh_pos = np.where(sh > 0.0, sh, 1.0)
    s_rescaled = s0 * (ch ** 2) + 0.25 * s0 * (st ** 2) + np.where(sh > 0.0, (st ** 2) * (sh_pos ** (pc - 1.0)) * Pb, 0.0)

    H = np.empty_like(th)
    interior = (th > 1e-14) & (th < math.pi - 1e-14)
    H[interior] = (
        0.5 * s0 * ch[interior] / sh[interior]
        + 0.25 * s0 * st[interior]
        + st[interior] * (sh[interior] ** (pc - 1.0)) * Pb[interior]
    )
    H[th <= 1e-14] = np.inf
    H[th >= math.pi - 1e-14] = 0.0

    # South pole slope H_z = lim_{z->0} H(pi - z) / z = s0/2 + sum_j b_j (-1)^j
    # Wait: check! cot((pi-z)/2) = tan(z/2) ~ z/2 -> (s0/2)*(z/2) = s0*z/4;
    #       (s0/4) sin(pi-z) ~ s0*z/4; sum = (s0/2)*z;
    #       sin(pi-z) * sin((pi-z)/2)^(pc-1) * Pb(-1) ~ z * 1 * sum_j b_j (-1)^j.
    # Total H_z = s0/2 + sum_j (-1)^j b_j! (Matches independent_checks.py line 40!)
    H_z_south = 0.5 * s0 + float(np.sum(b * ((-1.0) ** np.arange(len(b)))))
    A_th2_north = -0.125 + float(np.sum(a))
    A_z2_south = 0.125 + float(np.sum(a * ((-1.0) ** np.arange(len(a)))))
    H_thp_north = (2.0 ** (1.0 - pc)) * float(np.sum(b))

    return dict(
        A=A, A_unif=A_unif, dAdth=dAdth, B_r=B_r, H=H, s_rescaled=s_rescaled,
        near_pole=dict(
            s0=s0, pc=pc, A_th2_north=A_th2_north, H_thp_north=H_thp_north,
            A_z2_south=A_z2_south, H_z_south=H_z_south,
        ),
    )


def compute_le_zero_mode(theta_eval, pa):
    """Compute exact normalized m=0 zero-mode profile u_0(theta) on theta_eval via
    analytic extraction of north/south pole singularities plus high-order quadrature of
    the smooth remainder g_reg(t) = H(t) + (A(t)-1/2)/sin(t) - s0*(1+cos t)/(2 sin t) + (1-cos t)/(4 sin t).

    Recall u_0'(t) / u_0(t) = H(t) + (A(t) - 1/2)/sin(t).
    Singular part:
      s0 * (1 + cos t)/(2 sin t) = s0 * d/dt log(sin(t/2))   [gives sin(t/2)^{s0}]
      -(1 - cos t)/(4 sin t)     = +1/2 * d/dt log(cos(t/2)) [gives cos(t/2)^{1/2}, since A(pi)=0 -> cS = -1/2]
    So u_0(t) = C * sin(t/2)^{s0} * cos(t/2)^{1/2} * exp(G_reg(t)), where G_reg(t) = int_{pi/2}^t g_reg(u) du
    is C^infty at the south pole and C^{p_c} at the north pole!
    """
    s0 = float(pa["sigma_star"])
    pc = float(pa["p_c"])
    a = np.asarray(pa["a"], dtype=float)
    b = np.asarray(pa["b"], dtype=float)

    def g_reg_scalar(t):
        if t <= 1e-14:
            return 0.0
        if t >= math.pi - 1e-14:
            return 0.0
        x = math.cos(t)
        st = math.sin(t)
        sh = math.sin(0.5 * t)
        Pa = float(Leg.legval(x, a))
        Pb = float(Leg.legval(x, b))
        # H - s0*cot(t/2)/2 = (s0/4)*sin(t) + sin(t)*sin(t/2)^{pc-1}*Pb
        # (A - 1/2)/sin(t) - (-1/2)*(1 - cos t)/(2 sin t) = (-(1-x)/4 + (1-x^2)Pa)/st + (1-x)/(4 st) = st * Pa
        # WAIT: CHECK THAT ALGEBRA!
        # A - 1/2 = (1+x)/4 - 1/2 + (1-x^2)Pa = -(1-x)/4 + (1-x^2)Pa.
        # Singular part subtracted: cS*(1-x)/(2 st) with cS = -1/2 -> -(1-x)/(4 st).
        # Difference = (1-x^2) Pa / st = st * Pa!! EXACT CANCELLATION OF 1/sin(t)!!
        return 0.25 * s0 * st + st * (sh ** (pc - 1.0)) * Pb + st * Pa

    # Build a dense quadrature grid to compute exact normalization and cumulative integral
    th_dense = np.unique(np.concatenate([
        [0.0, 0.5 * math.pi, math.pi],
        np.geomspace(1e-9, 0.05, 200),
        np.linspace(0.05, 0.5 * math.pi, 401),
        np.linspace(0.5 * math.pi, math.pi - 0.05, 401),
        math.pi - np.geomspace(0.05, 1e-9, 200),
    ]))

    def eval_G(ts):
        ts = np.asarray(ts, dtype=float)
        # Integrate g_reg from pi/2 to each t using adaptive quad
        out = np.empty_like(ts)
        for i, t in enumerate(ts):
            if abs(t - 0.5 * math.pi) < 1e-15:
                out[i] = 0.0
            else:
                out[i] = quad(g_reg_scalar, 0.5 * math.pi, float(t), limit=200, epsabs=1e-13, epsrel=1e-12)[0]
        return out

    # Compute unnormalized f2(t) = |u_0(t)|^2 on th_dense
    G_dense = eval_G(th_dense)
    sh_d = np.sin(0.5 * th_dense)
    ch_d = np.cos(0.5 * th_dense)
    f2_raw_d = (sh_d ** (2.0 * s0)) * ch_d * np.exp(2.0 * G_dense)
    # Exact normalization via adaptive quad
    def f2_raw_fn(t):
        if t <= 0.0 or t >= math.pi:
            return 0.0
        gval = quad(g_reg_scalar, 0.5 * math.pi, t, limit=200, epsabs=1e-13, epsrel=1e-12)[0]
        return (math.sin(0.5 * t) ** (2.0 * s0)) * math.cos(0.5 * t) * math.exp(2.0 * gval)

    norm_north, err_n = quad(f2_raw_fn, 0.0, 0.5 * math.pi, limit=400, epsabs=1e-13, epsrel=1e-12)
    norm_south, err_s = quad(f2_raw_fn, 0.5 * math.pi, math.pi, limit=400, epsabs=1e-13, epsrel=1e-12)
    norm_tot = norm_north + norm_south
    north_frac = norm_north / norm_tot

    # Also cross-check with trapezoid on th_dense
    norm_trap = float(np.trapezoid(f2_raw_d, th_dense))
    north_trap = float(np.trapezoid(f2_raw_d[th_dense <= 0.5 * math.pi], th_dense[th_dense <= 0.5 * math.pi])) / norm_trap

    # Evaluate on requested theta_eval grid
    th = np.asarray(theta_eval, dtype=float)
    G_eval = eval_G(th)
    sh = np.sin(0.5 * th)
    ch = np.cos(0.5 * th)
    P_th = ((sh ** (2.0 * s0)) * ch * np.exp(2.0 * G_eval)) / norm_tot

    # Solid-angle density rho_zm(theta) = P_th(theta) / (2 pi sin(theta))
    # Notice sin(th) = 2 sin(th/2) cos(th/2), so:
    #   rho_zm(th) = [ sin(th/2)^{2 s0 - 1} * exp(2 G_reg(th)) ] / (4 pi norm_tot) !!
    # COMPLETELY ANALYTIC AT THE SOUTH POLE th = pi (sin(pi/2) = 1 -> finite nonzero constant!)!
    rho_zm = np.empty_like(th)
    pos = th > 1e-14
    rho_zm[pos] = ((sh[pos] ** (2.0 * s0 - 1.0)) * np.exp(2.0 * G_eval[pos])) / (4.0 * math.pi * norm_tot)
    rho_zm[~pos] = np.inf
    rho_south_exact = float(math.exp(2.0 * eval_G([math.pi])[0]) / (4.0 * math.pi * norm_tot))

    # Cumulative probability C(theta) = int_0^theta P_th(t) dt on th
    cum_dense = cumulative_trapezoid(f2_raw_d / norm_tot, th_dense, initial=0.0)
    C_eval = np.interp(th, th_dense, cum_dense)

    # Check ODE residual on 50 interior points using centered finite difference h_fd = 1e-6
    t_chk = np.linspace(0.05, math.pi - 0.05, 50)
    h_fd = 1e-6
    def log_u0(t_arr):
        G_a = eval_G(t_arr)
        return s0 * np.log(np.sin(0.5 * t_arr)) + 0.5 * np.log(np.cos(0.5 * t_arr)) + G_a
    du_num = (log_u0(t_chk + h_fd) - log_u0(t_chk - h_fd)) / (2.0 * h_fd)
    prof_chk = eval_le_profiles(t_chk, pa)
    rhs_chk = prof_chk["H"] + (prof_chk["A"] - 0.5) / np.sin(t_chk)
    ode_max_err = float(np.max(np.abs(du_num - rhs_chk)))

    # Check median polar angle (where C(theta) = 0.5) and peak of P_theta
    th_median = float(np.interp(0.5, cum_dense, th_dense))
    i_peak = int(np.argmax(f2_raw_d))
    th_peak_polar = float(th_dense[i_peak])

    return dict(
        P_theta=P_th,
        rho_zm=rho_zm,
        cumulative=C_eval,
        north_fraction_quad=float(north_frac),
        north_fraction_trap=float(north_trap),
        norm_rel_diff=abs(norm_tot - norm_trap) / norm_tot,
        rho_zm_south_pole=rho_south_exact,
        rho_zm_equator=float(np.interp(0.5 * math.pi, th_dense[1:], ((sh_d[1:] ** (2.0 * s0 - 1.0)) * np.exp(2.0 * G_dense[1:])) / (4.0 * math.pi * norm_tot))),
        theta_median=th_median,
        theta_peak_polar_density=th_peak_polar,
        ode_max_err_interior=ode_max_err,
        quad_err=float(err_n + err_s) / norm_tot,
    )


def eval_qed3_profile(theta, rec):
    """Evaluate A(theta), B_r(theta), mu(theta), E_theta = -dmu/dtheta for a stored QED3 saddle."""
    th = np.asarray(theta, dtype=float)
    x = np.cos(th)
    st = np.sin(th)
    t = 0.5 * (1.0 - x)
    alpha = float(rec["alpha"])
    P = int(rec["basis"]["P"])
    mu_P = int(rec["basis"]["mu_P"])
    assert not rec["basis"].get("punct"), "unexpected puncture basis terms"
    assert not rec["basis"].get("mu_punct"), "unexpected mu puncture basis terms"
    xs = np.asarray(rec["x"], dtype=float)
    a = xs[:P]
    d = xs[P:P + mu_P]

    Pa, dPa = legval_and_deriv(x, a)
    Pm, dPm = legval_and_deriv(x, d)

    # A = alpha * [ (1 - t) + (1 - x^2) sum a_k P_k(x) ], where 1 - t = (1 + x)/2
    A_unif = 0.5 * alpha * (1.0 + x)
    A = A_unif + alpha * (1.0 - x * x) * Pa
    dAdx = 0.5 * alpha + alpha * (-2.0 * x * Pa + (1.0 - x * x) * dPa)
    B_r = -dAdx
    dAdth = -st * dAdx

    # mu = (1 - x) sum d_k P_k(x)  [vanishes at puncture x = 1]
    mu = (1.0 - x) * Pm
    dmudx = -Pm + (1.0 - x) * dPm
    dmudth = -st * dmudx
    E_theta = -dmudth

    return dict(A=A, A_unif=A_unif, delta_A=A - A_unif, dAdth=dAdth, B_r=B_r, mu=mu, E_theta=E_theta)


def main():
    # --- 1. Minimal L_e endpoint ---
    le_src = os.path.join(REPO, "computations", "hyqed_mirror_endpoint_20261009", "data", "hyqed_final_profile.json")
    pa = json.load(open(le_src))

    theta_1d = np.linspace(0.0, math.pi, 181)  # 1-degree spacing
    prof = eval_le_profiles(theta_1d, pa)
    zm = compute_le_zero_mode(theta_1d, pa)

    # Verify flux integral and strict positivity of H on (0, pi)
    flux_qM = float(np.trapezoid(prof["B_r"] * np.sin(theta_1d), theta_1d))  # int_0^pi B_r sin th dth = A(pi) - A(0) = -1/2
    min_H_interior = float(np.min(prof["H"][1:-1]))
    # Also check H on fine grid up to pi - 1e-6
    th_chk = np.linspace(1e-5, math.pi - 1e-5, 2000)
    H_chk = eval_le_profiles(th_chk, pa)["H"]
    assert np.all(H_chk > 0.0), "Unexpected zero of H in (0, pi)!"

    # Cross-check against stored profile_values in hyqed_final_profile.json
    th_stored = np.array(pa["profile_values"]["theta"])
    p_stored = eval_le_profiles(th_stored, pa)
    err_A_stored = float(np.max(np.abs(p_stored["A"] - np.array(pa["profile_values"]["A"]))))
    err_H_stored = float(np.max(np.abs(p_stored["H"] - np.array(pa["profile_values"]["H"]))))
    print(f"[L_e] stored profile check: max|dA|={err_A_stored:.2e}, max|dH|={err_H_stored:.2e}")
    print(f"[L_e] flux q_M = {flux_qM:+.12f} (exact -0.5)")
    print(f"[L_e] zero mode: north_frac = {zm['north_fraction_quad']:.8f} (trap {zm['north_fraction_trap']:.8f}), "
          f"median theta = {zm['theta_median']:.5f} rad ({math.degrees(zm['theta_median']):.2f} deg), "
          f"peak P_theta at {zm['theta_peak_polar_density']:.5f} rad ({math.degrees(zm['theta_peak_polar_density']):.2f} deg), "
          f"rho_zm(pi) = {zm['rho_zm_south_pole']:.6f}, rho_zm(pi/2) = {zm['rho_zm_equator']:.6f}")
    print(f"[L_e] ODE residual max|d/dth log u0 - (H + (A-1/2)/sin th)| = {zm['ode_max_err_interior']:.2e}")
    print(f"[L_e] H(theta) > 0 everywhere on (0, pi), unique simple zero at south pole theta=pi with slope H_z = {prof['near_pole']['H_z_south']:.6f}")

    # Curated JSON (replace inf at theta=0 with null for strict JSON compliance)
    def clean_list(arr):
        return [None if (not math.isfinite(float(v))) else float(v) for v in arr]

    a_hat_phi_1d = np.where(
        theta_1d > 1e-14,
        np.where(theta_1d < math.pi - 1e-14, prof["A"] / np.where(np.sin(theta_1d) > 1e-14, np.sin(theta_1d), 1.0), 0.0),
        np.inf,
    )
    le_json = dict(
        description="Curated sphere profiles for the minimal endpoint of L_e (|q_M|=1/2) in Higgs-Yukawa-QED at leading order in 1/N_f.",
        source_file="computations/hyqed_mirror_endpoint_20261009/data/hyqed_final_profile.json",
        conventions=dict(
            equations=["eq:hyqed-L", "eq:hyqed-radial", "eq:methods-sphere", "eq:methods-puncture", "eq:hyqed-endpoints", "eq:hyqed-gauss-endpoint", "eq:hyqed-classes"],
            puncture_pole="theta = 0 (north pole), A(0) = 1/2, H(theta) ~ s_0 / theta",
            smooth_pole="theta = pi (south pole), A(pi) = 0, unique simple zero of Phi: H(theta) ~ H_z * (pi - theta)",
            gauge_field="a^(1) = A(theta) dphi; orthonormal component a_hat_phi(theta) = A(theta)/sin(theta); radial magnetic field B_r(theta) = A'(theta)/sin(theta) = -dA/d(cos theta); q_M = (1/(2 pi)) int f^(2) = A(pi) - A(0) = -1/2",
            higgs_field="Phi(theta, phi) = H(theta) e^{i phi} on unit S^2 (t=0); rescaled amplitude s(theta) = sin(theta) H(theta)",
            zero_mode="N complex endpoint zero modes c_j (one per Yukawa pair); polar density P_theta(theta) = |u_0(theta)|^2 with int_0^pi P_theta dtheta = 1; solid-angle density rho_zm(theta) = P_theta(theta)/(2 pi sin theta) with int_{S^2} rho_zm dOmega = 1",
            endpoint_dimension_per_Nf=0.12188,
            endpoint_dimension_err=0.00010,
        ),
        endpoint_states=dict(
            zero_mode_count="N complex modes c_1, ..., c_N (one per Yukawa pair), spanning 2^N states forming the spinor of Spin(2N) with q_j = c_j^dag c_j - 1/2 and torus levels kappa_j = 1/2 mod 1",
            gauss_law="e^{i pi q_a} = +- (-1)^F = 1 with F = sum_{j=1}^N c_j^dag c_j (eq:hyqed-gauss-endpoint)",
            L_e="odd F (chirality S_+, 2^{N-1} states), class e = (q_e, q_m) = (1/2, 0) mod Z^2 (eq:hyqed-classes)",
            L_m="even F (chirality S_-, 2^{N-1} states), class m = (q_e, q_m) = (0, 1/2) mod Z^2 (eq:hyqed-classes)",
        ),
        parameters=dict(
            s0=float(pa["sigma_star"]),
            p_c=float(pa["p_c"]),
            P=int(pa["P"]),
            a_coeffs=pa["a"],
            b_coeffs=pa["b"],
            near_pole=prof["near_pole"],
        ),
        checks=dict(
            max_abs_diff_A_vs_stored=err_A_stored,
            max_abs_diff_H_vs_stored=err_H_stored,
            flux_qM_trapezoid=flux_qM,
            min_H_on_open_interval_1e_5_to_pi_minus_1e_5=float(np.min(H_chk)),
            zm_north_hemisphere_fraction_quad=zm["north_fraction_quad"],
            zm_north_hemisphere_fraction_trap=zm["north_fraction_trap"],
            zm_norm_rel_diff=zm["norm_rel_diff"],
            zm_ode_max_err_interior=zm["ode_max_err_interior"],
            zm_rho_south_pole=zm["rho_zm_south_pole"],
            zm_rho_equator=zm["rho_zm_equator"],
            zm_median_theta_rad=zm["theta_median"],
            zm_peak_polar_density_theta_rad=zm["theta_peak_polar_density"],
        ),
        grid_1d=dict(
            n_theta=len(theta_1d),
            theta=theta_1d.tolist(),
            cos_theta=np.cos(theta_1d).tolist(),
            A=prof["A"].tolist(),
            A_uniform=prof["A_unif"].tolist(),
            a_hat_phi=clean_list(a_hat_phi_1d),
            B_r=prof["B_r"].tolist(),
            H=clean_list(prof["H"]),
            s_rescaled=prof["s_rescaled"].tolist(),
            zm_polar_density=zm["P_theta"].tolist(),
            zm_area_density=clean_list(zm["rho_zm"]),
            zm_cumulative=zm["cumulative"].tolist(),
        ),
    )
    le_json_path = os.path.join(DATA_DIR, "le_endpoint_sphere_profiles.json")
    json.dump(le_json, open(le_json_path, "w"), indent=2)

    # 2D (theta, phi) grid NPZ for 3D / spherical plotting (91 x 181 -> compact ~300 KB)
    th_2d_1 = np.linspace(0.0, math.pi, 91)
    ph_2d_1 = np.linspace(0.0, 2.0 * math.pi, 181)
    TH, PH = np.meshgrid(th_2d_1, ph_2d_1, indexing="ij")  # (91, 181)
    p2 = eval_le_profiles(th_2d_1, pa)
    z2 = compute_le_zero_mode(th_2d_1, pa)
    H_2d = np.broadcast_to(p2["H"][:, None], TH.shape)
    s_2d = np.broadcast_to(p2["s_rescaled"][:, None], TH.shape)
    A_2d = np.broadcast_to(p2["A"][:, None], TH.shape)
    Br_2d = np.broadcast_to(p2["B_r"][:, None], TH.shape)
    zm_area_2d = np.broadcast_to(z2["rho_zm"][:, None], TH.shape)
    zm_pol_2d = np.broadcast_to(z2["P_theta"][:, None], TH.shape)
    # Unit sphere coordinates
    X = np.sin(TH) * np.cos(PH)
    Y = np.sin(TH) * np.sin(PH)
    Z = np.cos(TH)
    # Complex Phi = H(theta) e^{i phi} (and regularized sin(theta) Phi = s(theta) e^{i phi})
    H_fin = np.where(np.isfinite(H_2d), H_2d, 0.0)
    Phi_re = np.where(np.isfinite(H_2d), H_fin * np.cos(PH), np.nan)
    Phi_im = np.where(np.isfinite(H_2d), H_fin * np.sin(PH), np.nan)
    sPhi_re = s_2d * np.cos(PH)
    sPhi_im = s_2d * np.sin(PH)
    # Orthonormal gauge potential a_hat_phi = A / sin(theta) (nan at north pole, 0 at south pole)
    st_1 = np.sin(th_2d_1)
    a_hat_phi_1 = np.where(th_2d_1 > 1e-14, np.where(th_2d_1 < math.pi - 1e-14, p2["A"] / np.where(st_1 > 1e-14, st_1, 1.0), 0.0), np.inf)

    le_npz_path = os.path.join(DATA_DIR, "le_endpoint_sphere_grid.npz")
    np.savez_compressed(
        le_npz_path,
        theta=th_2d_1, phi=ph_2d_1,
        TH=TH, PH=PH, X=X, Y=Y, Z=Z,
        A_1d=p2["A"], A_uniform_1d=p2["A_unif"], B_r_1d=p2["B_r"], a_hat_phi_1d=a_hat_phi_1,
        H_1d=p2["H"], s_rescaled_1d=p2["s_rescaled"],
        zm_polar_density_1d=z2["P_theta"], zm_area_density_1d=z2["rho_zm"], zm_cumulative_1d=z2["cumulative"],
        A_2d=A_2d, B_r_2d=Br_2d, H_2d=H_2d, s_rescaled_2d=s_2d,
        Phi_re_2d=Phi_re, Phi_im_2d=Phi_im, sPhi_re_2d=sPhi_re, sPhi_im_2d=sPhi_im,
        zm_area_density_2d=zm_area_2d, zm_polar_density_2d=zm_pol_2d,
        north_fraction=np.array(zm["north_fraction_quad"]),
        s0=np.array(float(pa["sigma_star"])),
    )

    # --- 2. QED3 L[+-pi/2] endpoint profile of a (data only, for Section 5) ---
    q_src = os.path.join(REPO, "computations", "qed3_dressed_endpoints_20261012", "data", "cluster",
                         "saddle_symmetric_undressed_free_Pmu4_L10_h0.01_Lam8.json")
    q_src_sep = os.path.join(REPO, "computations", "qed_boundary_conditions_20260924", "data",
                             "endpoint_saddle_symmetric_L10_h0.01_Lam8_P6_nopunct.json")
    if not (os.path.exists(q_src) and os.path.exists(q_src_sep)):  # part 2 inputs are not part of this repository
        print("\n[QED3 L[+-pi/2]] input saddles not found; part 2 (data not used in the paper) skipped")
        return
    rec_oct = json.load(open(q_src))
    rec_sep = json.load(open(q_src_sep))
    q_oct = eval_qed3_profile(theta_1d, rec_oct)
    q_sep = eval_qed3_profile(theta_1d, rec_sep)

    # Checks
    flux_q_oct = float(np.trapezoid(q_oct["B_r"] * np.sin(theta_1d), theta_1d))
    A_eq_oct = float(eval_qed3_profile([0.5 * math.pi], rec_oct)["A"][0])
    mu_eq_oct = float(eval_qed3_profile([0.5 * math.pi], rec_oct)["mu"][0])
    mu_pi_oct = float(eval_qed3_profile([math.pi], rec_oct)["mu"][0])
    print(f"\n[QED3 L[+-pi/2]] 12 Oct re-solved: A(pi/2)={A_eq_oct:.6f} (stored {rec_oct['A_equator']:.6f}), "
          f"mu(pi/2)={mu_eq_oct:.6f} (stored {rec_oct['mu_equator']:.6f}), "
          f"mu(pi)={mu_pi_oct:.6f} (stored {rec_oct['mu_far_pole']:.6f}), flux={flux_q_oct:+.12f}")
    print(f"[QED3 L[+-pi/2]] max |A_oct - A_unif| = {float(np.max(np.abs(q_oct['delta_A']))):.5f}, "
          f"max |A_oct - A_sep| = {float(np.max(np.abs(q_oct['A'] - q_sep['A']))):.5f}")

    q_ahat_1d = np.where(
        theta_1d > 1e-14,
        np.where(theta_1d < math.pi - 1e-14, q_oct["A"] / np.where(np.sin(theta_1d) > 1e-14, np.sin(theta_1d), 1.0), 0.0),
        np.inf,
    )
    qed_json = dict(
        description="Curated gauge-field profile a^(1) = A(theta) dphi (and electric potential mu(theta)) on the once-pierced sphere for the QED3 endpoint of L[+-pi/2] at |q_M| = 1/2 (data only, for Section 5).",
        source_file_primary="computations/qed3_dressed_endpoints_20261012/data/cluster/saddle_symmetric_undressed_free_Pmu4_L10_h0.01_Lam8.json",
        source_file_24sep_comparison="computations/qed_boundary_conditions_20260924/data/endpoint_saddle_symmetric_L10_h0.01_Lam8_P6_nopunct.json",
        conventions=dict(
            equations=["eq:qed-Dend", "eq:methods-sphere", "eq:methods-puncture"],
            gauge_field="a^(1) = A(theta) dphi; A(0) = 1/2 at north puncture, A(pi) = 0 at smooth south pole; B_r(theta) = A'(theta)/sin(theta) = -dA/d(cos theta); q_M = A(pi) - A(0) = -1/2",
            electric_potential="a_tau = -i mu(theta) in the gauge mu(0) = 0; Fermi level at E_* = +0.464686 (1/4 of flavors filled in j = 1/2)",
            endpoint_dimension_per_Nf_12oct=0.1358,
            endpoint_dimension_per_Nf_draft_24sep=0.1345,
            note="The 12 Oct saddle includes the regulator electric-artifact subtraction kappa(Lambda) and is the primary profile; the 24 Sep (kappa=0) profile is included for comparison.",
        ),
        parameters_12oct=dict(
            alpha=float(rec_oct["alpha"]),
            P_A=int(rec_oct["basis"]["P"]),
            P_mu=int(rec_oct["basis"]["mu_P"]),
            a_coeffs=rec_oct["x"][:int(rec_oct["basis"]["P"])],
            d_coeffs_mu=rec_oct["x"][int(rec_oct["basis"]["P"]):],
            L=float(rec_oct["L"]), h=float(rec_oct["h"]), Lam=float(rec_oct["Lam"]),
            grad_norm=float(rec_oct["grad_norm"]),
        ),
        checks=dict(
            A_equator=A_eq_oct, A_equator_stored=float(rec_oct["A_equator"]),
            mu_equator=mu_eq_oct, mu_equator_stored=float(rec_oct["mu_equator"]),
            mu_far_pole=mu_pi_oct, mu_far_pole_stored=float(rec_oct["mu_far_pole"]),
            flux_qM_trapezoid=flux_q_oct,
            max_abs_delta_A_from_uniform=float(np.max(np.abs(q_oct["delta_A"]))),
            max_abs_diff_12oct_vs_24sep=float(np.max(np.abs(q_oct["A"] - q_sep["A"]))),
        ),
        grid_1d=dict(
            n_theta=len(theta_1d),
            theta=theta_1d.tolist(),
            cos_theta=np.cos(theta_1d).tolist(),
            A=q_oct["A"].tolist(),
            A_uniform=q_oct["A_unif"].tolist(),
            delta_A=q_oct["delta_A"].tolist(),
            a_hat_phi=clean_list(q_ahat_1d),
            B_r=q_oct["B_r"].tolist(),
            mu=q_oct["mu"].tolist(),
            E_theta=q_oct["E_theta"].tolist(),
            A_24sep=q_sep["A"].tolist(),
            B_r_24sep=q_sep["B_r"].tolist(),
            mu_24sep=q_sep["mu"].tolist(),
        ),
    )
    qed_json_path = os.path.join(DATA_DIR, "qed3_Lpi2_endpoint_a_profile.json")
    json.dump(qed_json, open(qed_json_path, "w"), indent=2)

    q2 = eval_qed3_profile(th_2d_1, rec_oct)
    q2_ahat = np.where(
        th_2d_1 > 1e-14,
        np.where(th_2d_1 < math.pi - 1e-14, q2["A"] / np.where(st_1 > 1e-14, st_1, 1.0), 0.0),
        np.inf,
    )
    qed_npz_path = os.path.join(DATA_DIR, "qed3_Lpi2_endpoint_a_grid.npz")
    np.savez_compressed(
        qed_npz_path,
        theta=th_2d_1, phi=ph_2d_1, TH=TH, PH=PH, X=X, Y=Y, Z=Z,
        A_1d=q2["A"], A_uniform_1d=q2["A_unif"], delta_A_1d=q2["delta_A"],
        a_hat_phi_1d=q2_ahat, B_r_1d=q2["B_r"], mu_1d=q2["mu"], E_theta_1d=q2["E_theta"],
        A_2d=np.broadcast_to(q2["A"][:, None], TH.shape),
        B_r_2d=np.broadcast_to(q2["B_r"][:, None], TH.shape),
        mu_2d=np.broadcast_to(q2["mu"][:, None], TH.shape),
    )

    for p in (le_json_path, le_npz_path, qed_json_path, qed_npz_path):
        print(f"Wrote {os.path.basename(p)} ({os.path.getsize(p)/1024:.1f} KB)")


if __name__ == "__main__":
    main()

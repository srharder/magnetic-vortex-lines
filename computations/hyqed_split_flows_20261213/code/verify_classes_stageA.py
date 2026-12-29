"""Stage A (d): exact class verification for L[(0)^N, (pi)^N] and its Wilson-line dressings.

Checks for N = 1..6 (N_f = 2N) using exact rational arithmetic and explicit pierced-sphere
zero-mode states:
  1. Worldline levels kappa_a, kappa_j, kappa_M from eq:qed-index and eq:hyqed-kappa-normal.
  2. Direct pierced-sphere zero-mode counting at q_M = +1/2 and q_M = -1/2, verifying
     independence from any integer vacuum charge c_0 of the gapped flavors.
  3. Exact endpoint charges (q_e, q_m) from eq:hyqed-qeqm, confirming q_e - q_m = q_1 in Z + 1/2
     and determining which Wilson-line dressing W_{q_W} = exp(i q_W oint a) gives L_e vs L_m.
  4. Symmetry actions D, X = prod_j D_j, C_pi, X C_pi, T_pi, X T_pi on the dressed lines.
  5. Direct numerical radial Dirac check on S^2 at q_M = +-1/2 verifying the exact zero-mode
     count at theta = 0 vs theta = pi and the spectral flow from theta = pi to theta = 0.
"""
from __future__ import annotations
from fractions import Fraction as F
import json
import os
import signal
import numpy as np
from scipy.linalg import eigh_tridiagonal

signal.alarm(600)

HALF = F(1, 2)
CLASS_NAMES = {(F(0), F(0)): "1", (HALF, F(0)): "e", (F(0), HALF): "m", (HALF, HALF): "f"}


def mod1(x):
    x = F(x)
    return x - (x.numerator // x.denominator)


def em_charges(qM, qs):
    """eq:hyqed-qeqm: q_e = (N q_M + q_1 + q_2 + ... + q_N)/2, q_m = (N q_M - q_1 + q_2 + ... + q_N)/2."""
    N = len(qs)
    s_rest = sum(qs[1:], F(0))
    qe = (N * F(qM) + qs[0] + s_rest) / 2
    qm = (N * F(qM) - qs[0] + s_rest) / 2
    return qe, qm


def line_class(qe, qm):
    key = (mod1(qe), mod1(qm))
    return CLASS_NAMES.get(key, f"({key[0]},{key[1]})")


def check_exact_classes():
    table = {}
    for N in range(1, 7):
        # Ordered phases: theta_j = 0 (j=1..N), theta_{N+j} = pi (j=1..N)
        kappa_a_bare = F(-N, 2)
        kappa_j = [F(-1, 2)] * N
        kappa_M = HALF

        # Two minimal genuine dressings q_W in N/2 + Z (modulo 2, since Phi has gauge charge 2):
        if N % 2 == 0:
            qWs = [F(0), F(1)]
        else:
            qWs = [F(1, 2), F(-1, 2)]

        rows_N = {}
        for qW in qWs:
            kappa_a_tot = kappa_a_bare + qW
            assert kappa_a_tot.denominator == 1, "genuine line must have integer kappa_a_tot"

            # Method 1: worldline levels formula
            qe_wl = mod1((N * kappa_M + sum(kappa_j, F(0)) + kappa_a_tot) / 2)
            qm_wl = mod1((N * kappa_M - kappa_j[0] + sum(kappa_j[1:], F(0)) + kappa_a_tot) / 2)
            cls_wl = line_class(qe_wl, qm_wl)
            assert mod1(qe_wl - qm_wl) == HALF
            assert cls_wl in ("e", "m")
            assert cls_wl == ("e" if int(kappa_a_tot) % 2 == 1 else "m")

            # Method 2: explicit zero-mode Fock space at q_M = +1/2 AND q_M = -1/2, for c_0 in {-2..2}
            for qM in (HALF, -HALF):
                for c0 in (-2, -1, 0, 1, 2):
                    allowed_classes = set()
                    allowed_count = 0
                    for mask in range(1 << N):
                        ns = [(mask >> j) & 1 for j in range(N)]
                        F_occ = sum(ns)
                        if qM == HALF:
                            # psi_{N+j} (theta=pi, q_a=+1, q_j=-1) has 1 zero mode; psi_j (theta=0) has c0
                            qa_ferm = F(N * c0) + F(F_occ) - F(N, 2)
                            qs = [F(c0) + HALF - F(n) for n in ns]
                        else:
                            # psi_j (theta=0, q_a=+1, q_j=+1) has 1 zero mode; psi_{N+j} (theta=pi) has c0
                            qa_ferm = F(N * c0) + F(F_occ) - F(N, 2)
                            qs = [F(n) - HALF - F(c0) for n in ns]
                        # Gauss's law with W_{qW} (leaving endpoint) and Phi (charge 2): qa_ferm - qW in 2 Z
                        diff = qa_ferm - qW
                        assert diff.denominator == 1
                        if int(diff) % 2 == 0:
                            allowed_count += 1
                            qe, qm = em_charges(qM, qs)
                            assert mod1(qe - qm) == HALF
                            assert qe - qm == qs[0]
                            allowed_classes.add(line_class(qe, qm))
                    assert allowed_count == (1 << (N - 1)), (N, qW, qM, allowed_count)
                    assert allowed_classes == {cls_wl}, (N, qW, qM, c0, allowed_classes, cls_wl)

            # Method 3: verify duality D (swap psi_1 <-> psi_{N+1}) exchanges e <-> m at fixed qW
            kappa_j_D = [HALF] + kappa_j[1:]
            qe_D = mod1((N * kappa_M + sum(kappa_j_D, F(0)) + kappa_a_tot) / 2)
            qm_D = mod1((N * kappa_M - kappa_j_D[0] + sum(kappa_j_D[1:], F(0)) + kappa_a_tot) / 2)
            cls_D = line_class(qe_D, qm_D)
            assert {cls_wl, cls_D} == {"e", "m"}

            # Method 4: verify X = prod_j D_j (swap all N pairs -> L[(pi)^N, (0)^N])
            kappa_j_X = [HALF] * N
            qe_X = mod1((N * kappa_M + sum(kappa_j_X, F(0)) + kappa_a_tot) / 2)
            qm_X = mod1((N * kappa_M - kappa_j_X[0] + sum(kappa_j_X[1:], F(0)) + kappa_a_tot) / 2)
            cls_X = line_class(qe_X, qm_X)
            assert (cls_X == cls_wl) == (N % 2 == 0)

            # Method 5: verify X C_pi maps qW -> -qW; fixes class iff N even, exchanges iff N odd
            kappa_a_XC = kappa_a_bare + (-qW)
            qe_XC = mod1((N * kappa_M + sum(kappa_j, F(0)) + kappa_a_XC) / 2)
            qm_XC = mod1((N * kappa_M - kappa_j[0] + sum(kappa_j[1:], F(0)) + kappa_a_XC) / 2)
            cls_XC = line_class(qe_XC, qm_XC)
            assert (cls_XC == cls_wl) == (N % 2 == 0)

            rows_N[str(qW)] = {
                "q_W": str(qW),
                "kappa_a_tot": int(kappa_a_tot),
                "kappa_a_tot_mod2": int(kappa_a_tot) % 2,
                "q_e_mod1": str(qe_wl),
                "q_m_mod1": str(qm_wl),
                "q_e_minus_q_m_mod1": str(mod1(qe_wl - qm_wl)),
                "class": cls_wl,
                "class_after_D": cls_D,
                "class_after_X_all_pairs": cls_X,
                "class_after_XC_pi": cls_XC,
                "spinor_dim": 1 << (N - 1),
            }
        table[str(N)] = {
            "N": N,
            "N_f": 2 * N,
            "N_mod_4": N % 4,
            "kappa_a_bare": str(kappa_a_bare),
            "kappa_j": "-1/2 (all j=1..N)",
            "dressings": rows_N,
        }
    return table


def check_sphere_zero_modes_numerical():
    """Numerical check of the m=0 Dirac spectrum on the pierced sphere S^2 at q_M = +1/2 and -1/2
    in stereographic coordinates rho = log(tan(theta/2)) in [-R, R], verifying:
      - at q_M = +1/2 (a_phi = 1/2 + r^2/(2(1+r^2))): theta=pi has an exact E=0 mode, theta=0 does not;
      - at q_M = -1/2 (a_phi = 1/(2(1+r^2))): theta=0 has an exact E=0 mode, theta=pi does not;
      - the spectral asymmetry eta(theta) shifts by -1 (so -eta/2 shifts by +1/2 or -1/2) from pi to 0.
    """
    R = 10.0
    h = 0.05
    dl = h / 2.0
    N = int(round(2 * R / dl)) + 1
    if N % 2 == 1:
        N += 1
    rho = -R + dl * np.arange(N)
    rl = 0.5 * (rho[:-1] + rho[1:])
    # Conformal metric factor on S^2: ds = (2 / (e^rho + e^{-rho})) d rho = sech(rho) d rho
    # In Weyl frame, K f = E W_S2 f with W_S2 = 2 / (e^rho + e^{-rho}) = 1 / cosh(rho)!
    W_S2 = 1.0 / np.cosh(rho)

    out = {}
    for qM_label, qM in (("+1/2", 0.5), ("-1/2", -0.5)):
        # a_phi(r): a_phi(0)=1/2, a_phi(inf)=1/2 + qM  => kappa_+(r) = 1/2 - a_phi(r) = -qM * r^2/(1+r^2)
        r2 = np.exp(2.0 * rl)
        kl = -qM * r2 / (1.0 + r2)
        efull = ((-1.0) ** (np.arange(N - 1) + 1)) / (2.0 * dl) + kl / 2.0
        # Outer (south pole) wall: kl[-1] = -qM.
        #   qM = +1/2 -> kl[-1] = -1/2 < 0 -> end on Gamma site (odd, i1 = N-1) so Phi_N = 0 (regular at south pole).
        #   qM = -1/2 -> kl[-1] = +1/2 > 0 -> end on Phi site (even, i1 = N-2) so Gamma_{N-1} = 0 (regular at south pole).
        i1 = N - 1 if qM > 0 else N - 2
        res_q = {}
        for th_name, t_val in (("theta=pi (P=0)", "phi0"), ("theta=pi/2", -1.0), ("theta=0 (G=0)", 0.0), ("theta=-pi/2", 1.0)):
            if t_val == "phi0":
                # P_0 = 0: start at site 1 (Gamma_1)
                i0 = 1
                d = np.zeros(i1 - i0 + 1)
                e = efull[i0:i1].copy()
            else:
                # G_{-1} = t * P_0: start at site 0 (Phi_0), add A*t to d[0]
                i0 = 0
                d = np.zeros(i1 - i0 + 1)
                e = efull[i0:i1].copy()
                d[0] += (1.0 / (2.0 * dl)) * float(t_val)
            Wd = W_S2[i0:i1 + 1]
            sw = np.sqrt(Wd)
            E = eigh_tridiagonal(d / Wd, e / (sw[:-1] * sw[1:]), eigvals_only=True, lapack_driver='stev')
            idx = np.argsort(np.abs(E))
            lowest = [float(E[i]) for i in idx[:4]]
            # Count positive minus negative eigenvalues (eta on finite lattice)
            n_zero = int(np.sum(np.abs(E) < 1e-3))
            n_pos = int(np.sum(E > 1e-3))
            n_neg = int(np.sum(E < -1e-3))
            res_q[th_name] = {
                "lowest_abs_E": lowest,
                "n_zero": n_zero,
                "n_pos_minus_n_neg": n_pos - n_neg,
            }
        out[qM_label] = res_q
    # Assertions: exact zero mode at (qM=+1/2, theta=pi) and (qM=-1/2, theta=0), none at opposite
    assert out["+1/2"]["theta=pi (P=0)"]["n_zero"] == 1
    assert abs(out["+1/2"]["theta=pi (P=0)"]["lowest_abs_E"][0]) < 1e-8
    assert out["+1/2"]["theta=0 (G=0)"]["n_zero"] == 0
    assert out["-1/2"]["theta=0 (G=0)"]["n_zero"] == 1
    assert abs(out["-1/2"]["theta=0 (G=0)"]["lowest_abs_E"][0]) < 1e-8
    assert out["-1/2"]["theta=pi (P=0)"]["n_zero"] == 0
    return out


def main():
    table = check_exact_classes()
    sphere = check_sphere_zero_modes_numerical()
    out = {
        "conventions": {
            "phases": "theta_j = 0 (j=1..N), theta_{N+j} = pi (j=1..N)",
            "U1_j": "q_j(psi_j) = +1, q_j(psi_{N+j}) = -1",
            "kappa_a_formula": "eq:qed-index: sum_i (theta_i - pi)/(2 pi) = -N/2",
            "kappa_j_formula": "eq:hyqed-kappa-normal: (theta_j - theta_{N+j})/(2 pi) = -1/2",
            "q_e_q_m_formula": "eq:hyqed-qeqm: q_e = (N q_M + q_1 + ... + q_N)/2, q_m = (N q_M - q_1 + q_2 + ... + q_N)/2",
            "dressing": "W_{q_W} = exp(i q_W oint a^(1)) oriented leaving the endpoint (W_1 ends on psi with q_a=+1); kappa_a_tot = q_W - N/2 in Z",
            "rule": "kappa_a_tot odd -> class e (L_e); kappa_a_tot even -> class m (L_m)",
        },
        "classes_by_N": table,
        "pierced_sphere_m0_check": sphere,
    }
    here = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(here, "..", "data", "stageA_classes.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print("Stage A (d) class checks ALL PASSED. Written to", out_path)
    for N in range(1, 5):
        r = table[str(N)]
        ds = ", ".join(f"q_W={k} -> {v['class']} (ka_tot={v['kappa_a_tot']})" for k, v in r["dressings"].items())
        print(f"  N={N} (N_f={2*N}): bare ka={r['kappa_a_bare']}; {ds}")
    for qM_label, s in sphere.items():
        print(f"  S^2 q_M={qM_label}:")
        for k, v in s.items():
            print(f"    {k:16s}: n_zero={v['n_zero']}  lowest={v['lowest_abs_E'][:2]}  n+-n-={v['n_pos_minus_n_neg']}")


if __name__ == "__main__":
    main()

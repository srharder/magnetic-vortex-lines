"""Checks for the HYQED charge-1 Wilson-line endpoint comparison (fermion vs monopole).

Conventions: N_f = 2N two-component Dirac fermions of gauge charge 1; large-N photon
D_mn(p) = (A/|p|)(d_mn - (1-xi) p_m p_n/p^2), A = 16/N_f = 8/N; <Phi Phi*>(p) = 8/(N|p|).
Writes data/wilson_endpoint_numbers.json.
"""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = REPO / "computations" / "hyqed_wilson_mirror_20261030" / "data"
OUT.mkdir(parents=True, exist_ok=True)
import numpy as np
import mpmath as mp
from scipy import integrate

# ---- fermion side: exchange-diagram angular integrals (scalar part per unit log) ----
def I1(t):  # int_{-1}^{1} dc c/(1-2tc+t^2), done analytically
    return (2*(1+t*t)*np.log(abs((1+t)/(1-t))) - 4*t)/(4*t*t)

J1 = (integrate.quad(I1, 0, 1, limit=400)[0] + integrate.quad(I1, 1, np.inf, limit=400)[0])
J2_of_t = {t: integrate.quad(lambda c: 2*(c-t)*(1-t*c)/(1-2*t*c+t*t)**2, -1, 1)[0]
           for t in (0.3, 0.8, 1.7, 5.0)}

def pieces_over_inv_N(xi):
    """Coefficients of 1/N in Delta_psi^W - 1 (N_f = 2N, A*N = 8)."""
    AN = 8.0
    psi_photon = -AN*(2-3*xi)/(12*np.pi**2)
    line_self  = -AN*(2-xi)/(4*np.pi**2)
    exchange   = -AN*xi*(J1/2)/(2*np.pi**2)      # J1/2 = 1
    psi_pair   = 2/(3*np.pi**2)
    return dict(psi_photon=psi_photon, line_self=line_self, exchange=exchange,
                psi_pair=psi_pair, total=psi_photon+line_self+exchange+psi_pair)

pieces = {xi: pieces_over_inv_N(xi) for xi in (0.0, 1.0, 2.0)}
c1 = pieces[0.0]["total"]
assert all(abs(p["total"] - c1) < 1e-12 for p in pieces.values())
assert abs(c1 + 14/(3*np.pi**2)) < 1e-12

# ---- monopole side: Pufu O(N) coefficient, unit Dirac flux (Pufu q = 1/2) ----
def f_pufu(q, variable="k"):
    """Casimir energy per two-component flavor. variable='k': Hurwitz zeta in k=j+1/2 (Pufu);
    variable='n': Riemann zeta in n (shown only to illustrate that it gives a different number)."""
    q = mp.mpf(q)
    if variable == "k":
        term = lambda k: 2*k*mp.sqrt(k*k-q*q) - 2*k*k + q*q
        s = mp.nsum(lambda n: term(n+q), [1, mp.inf])
        return -(s + 2*mp.zeta(-2, 1+q) - q*q*mp.zeta(0, 1+q))
    term = lambda n: 2*(n+q)*mp.sqrt(n*n+2*n*q) - (2*n*n + 4*q*n + q*q)
    return q/3 + q*q/2 - mp.nsum(term, [1, mp.inf])

f1 = float(f_pufu(0.5, "k"))
f1_wrong = float(f_pufu(0.5, "n"))

delta1 = {"DNT/DBWK neutral-GN pairing kernel": 0.10285,
          "charge-2 pairing kernel (project pipeline, QED -0.038144 + pair 0.06244)": 0.0243}

def fermion(N): return 1 + c1/N
def monopole(N, d): return 2*N*f1 + d

N = 1
out = {
    "J1": J1, "J2_of_t": J2_of_t,
    "Delta_psi_W_pieces_coeff_of_1_over_N": {str(k): v for k, v in pieces.items()},
    "Delta_psi_W_coeff_1_over_N": c1, "Delta_psi_W_coeff_closed_form": "-14/(3 pi^2)",
    "pufu_f_unit_flux": f1, "pufu_f_unit_flux_if_zeta_in_n": f1_wrong,
    "N1": {
        "fermion_LO": 1.0,
        "fermion_LO_plus_1overN": fermion(N),
        "fermion_alt_resummation_1_over_(1+x)": 1/(1 - c1/N),
        "monopole_LO": 2*N*f1,
        "monopole_LO_plus_N0": {k: monopole(N, d) for k, d in delta1.items()},
        "gap_monopole_minus_fermion": {k: monopole(N, d) - fermion(N) for k, d in delta1.items()},
    },
    "wilson_line_coulomb_parameter_LO": "E = 4q/(pi N); E(N=1,q=1) = %.4f; E_c = 1/2" % (4/np.pi),
}
json.dump(out, open(OUT / "wilson_endpoint_numbers.json", "w"), indent=2)


# ---- added 7 Nov 2026 for this repository: compare with the values of the 9 Oct run, exit 1 on mismatch ----
def _check(results):
    bad = [(k, v, e, tol) for k, (v, e, tol) in results.items() if not abs(v - e) <= tol]
    for k, v, e, tol in bad:
        print(f"MISMATCH {k}: got {v!r}, expected {e!r} (tol {tol})")
    print("all checks passed" if not bad else f"{len(bad)} check(s) failed")
    if bad:
        raise SystemExit(1)

_check({
    "J1": (J1, 2.0, 1e-9),
    "c1 = -14/(3 pi^2)": (c1, -14/(3*np.pi**2), 1e-12),
    "Pufu f(1)": (f1, 0.2650955491188586, 1e-12),
    "f(1) with zeta in n (wrong)": (f1_wrong, 0.30676221578552515, 1e-10),
    "fermion endpoint at N=1": (fermion(1), 0.5271678096690904, 1e-12),
    "monopole endpoint at N=1, delta_1 = 0.0243": (monopole(1, 0.0243), 0.5544910982377171, 1e-12),
    "monopole endpoint at N=1, delta_1 = 0.10285": (monopole(1, 0.10285), 0.6330410982377171, 1e-12),
})

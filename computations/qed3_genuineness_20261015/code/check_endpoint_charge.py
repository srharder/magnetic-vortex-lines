"""Check of qed_piflux_endpoint_charge.py: endpoint sea charge per flavor on the once-pierced sphere (q_M = -1/2).

Runs levels() and qsea() of qed_piflux_endpoint_charge.py and compares the Richardson value with the values tabulated
when the computation was first run (12 Oct 2026) and with the formula q = eta/2pi - sgn(eta)/2 (C-symmetric, i.e.
symmetric normal ordering).

    python check_endpoint_charge.py           # eight cases, about 50 s
    python check_endpoint_charge.py --quick   # eta = pi/2 and -1.0, about 4 s
It also checks the four levels closest to zero at eta = pi/2 (seed profile): 0.380769, -0.977924, 1.47461, -1.98678.
Exit status 1 if a value differs from the tabulated one by more than 2e-6 or from the formula by more than 1e-3.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qed_piflux_endpoint_charge import levels, qsea  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "computations" / "qed3_genuineness_20261015" / "data"
# (eta, profile deformation, q at Lambda = 12, Richardson) as tabulated on 12 Oct 2026
NOTE = [(0.3, 0, -0.452470, -0.452283), (np.pi / 2, 0, -0.250592, -0.250100), (2.0, 0, -0.182207, -0.181781),
        (2.8, 0, -0.054549, -0.054400), (-1.0, 0, 0.341382, 0.340929), (np.pi / 2, 0.3, -0.249778, -0.249851),
        (2.0, 0.3, -0.181478, -0.181555), (2.0, -0.2, -0.182676, -0.181932)]
SEED_LEVELS = [0.380769, -0.977924, 1.47461, -1.98678]  # eta = pi/2, ordered by |E|


def main():
    cases = [NOTE[1], NOTE[4]] if "--quick" in sys.argv else NOTE
    bad, rows = 0, []
    seed = None
    for eta, defo, q12_note, qr_note in cases:
        lev = levels(eta, defo)
        q12, qr = qsea(lev)
        if eta == np.pi / 2 and defo == 0:
            seed = [float(x) for x in lev[np.argsort(np.abs(lev))][:4]]
            ok_seed = np.allclose(seed, SEED_LEVELS, atol=1e-5)
            bad += not ok_seed
            print(f"levels closest to zero at eta = pi/2: {np.round(seed, 6).tolist()}  {'ok' if ok_seed else 'MISMATCH'}")
        formula = eta / (2 * np.pi) - 0.5 * np.sign(eta)
        ok = abs(q12 - q12_note) < 2e-6 and abs(qr - qr_note) < 2e-6 and abs(qr - formula) < 1e-3
        bad += not ok
        rows.append({"eta": eta, "deformation": defo, "q_Lambda12": float(q12), "q_richardson": float(qr),
                     "formula": float(formula)})
        print(f"eta = {eta:+.4f} defo = {defo:+.1f}: q(12) = {q12:+.6f}, Richardson {qr:+.6f}, formula {formula:+.6f}"
              f"  {'ok' if ok else 'MISMATCH'}")
    if "--quick" not in sys.argv:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "endpoint_charge.json").write_text(json.dumps({"sea_charge": rows, "levels_closest_to_zero_eta_pi_2": seed},
                                                         indent=1) + "\n")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

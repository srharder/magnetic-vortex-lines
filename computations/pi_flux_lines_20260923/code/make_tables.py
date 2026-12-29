#!/usr/bin/env python3
"""LaTeX table fragments for the paper from the stage-1 (and later stage-2) records; also the edge points of the curves."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from mpmath import mp, mpf, findroot, sqrt, tan, pi  # noqa: E402
import homogeneous_saddles as H  # noqa: E402

mp.dps = 15
OUT = H.OUT
REPO = Path(__file__).resolve().parents[3]  # <repo>/computations/pi_flux_lines_20260923/code/<file>.py
PARTS = OUT / "table_fragments"  # LaTeX fragments of an earlier report (not printed in the paper)
PARTS.mkdir(exist_ok=True)
S = json.load(open(OUT / "stage1_saddles.json"))


def edge_alpha(A):
    """Start of a mixed curve: the switched exponent h^-_1 -> 0 (mu_1 -> 1/2) with f tan(pi mu_1) -> c finite.
    Gap: G_std + c/2 (per switched channel...) -- for A={1}: G_std + c/2 = 0, F_std - c (1-alpha) = 0."""
    def eq(al):
        s = mpf(1) / 4 - (1 - al) ** 2  # mu_1 = 1/2 exactly
        if A == (1,):
            return 2 * (1 - al) * H.gap_std(al, s) + H.force_std(al, s)
        # A = (0,1): channel 0 has finite tan(pi mu_0) at the edge, channel 1 diverges; leading order in c: same
        return 2 * (1 - al) * H.gap_std(al, s) + H.force_std(al, s)
    al = findroot(eq, (mpf("0.39"), mpf("0.41")), solver="anderson", tol=1e-12)
    return float(al), float(mpf(1) / 4 - (1 - al) ** 2)


def main():
    edges = {"A1": edge_alpha((1,)), "A01": edge_alpha((0, 1))}
    print("curve start points (alpha_min, sigma):", edges)
    json.dump(edges, open(OUT / "stage1_curve_edges.json", "w"), indent=2)

    # A1 and A01 curves
    for key, fname, cols in (("A1", "table_curve_A1.tex", ("1",)), ("A01", "table_curve_A01.tex", ("0", "1"))):
        rows = sorted(S[key], key=lambda r: r["alpha"])
        head = "$\\alpha$ & $f$ & $\\sigma$ & " + " & ".join(f"$h^-_{{{c}}}$" for c in cols) + " & $\\mu_0$ & $\\mu_1$"
        lines = []
        for r in rows:
            lines.append(f"{r['alpha']:.3f} & {r['f']:.5f} & {r['sigma']:+.5f} & " +
                         " & ".join(f"{r['h_minus_switched'][c]:.4f}" for c in cols) +
                         f" & {r['mu']['0']:.4f} & {r['mu']['1']:.4f} \\\\")
        ncol = 5 + len(cols)
        (PARTS / fname).write_text("\\begin{tabular}{@{}" + "r" * ncol + "@{}}\n\\toprule\n" + head + "\\\\\n\\midrule\n" +
                                   "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    # standard line
    lines = []
    for r in S["standard_line"]:
        if round(r["alpha"] * 100) % 5 == 0:
            lines.append(f"{r['alpha']:.2f} & {r['sigma_std']:+.7f} & {r['F']:.6f} & {r['h_plus_0']:.5f} \\\\")
    (PARTS / "table_standard_line.tex").write_text("\\begin{tabular}{@{}rrrr@{}}\n\\toprule\n$\\alpha$ & $\\sigma_*(\\alpha)$ & $F(\\alpha,\\sigma_*)$ & $h^+_0$\\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    # families
    for key, fname, title in (("family_half_flux_A01", "table_family_half.tex", "half"), ("family_zero_flux_A0", "table_family_zero.tex", "zero")):
        rows = S[key]
        step = max(1, len(rows) // 12)
        lines = [f"{r['sigma']:+.4f} & {r['f']:.5f} & {r['mu']:.4f} & {r['h_minus']:.4f} \\\\" for r in rows[::step]]
        (PARTS / fname).write_text("\\begin{tabular}{@{}rrrr@{}}\n\\toprule\n$\\sigma$ & $f$ & $\\mu$ & $h^-$\\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    print("tables written")


if __name__ == "__main__":
    main()

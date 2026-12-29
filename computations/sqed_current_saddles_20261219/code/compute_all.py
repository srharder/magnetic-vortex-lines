#!/usr/bin/env python3
"""Regenerate all curated data for Figure 7 (panels a, b, and c) in one command.

Runs compute_panel_a.main() (~53 s) followed by compute_panels_bc.main() (~65 s)
to produce panel_a_curves.npz, panel_a_summary.json, panels_bc_profiles.npz,
panels_bc_convergence.csv, and panels_bc_summary.json in ../data/.
"""
import time

import compute_panel_a
import compute_panels_bc


# Run the two computations sequentially.
def main():
    t0 = time.time()
    print("=== Panel (a): homogeneous currents ===")
    compute_panel_a.main()
    print("\n=== Panels (b, c): screened saddles and convergence ===")
    compute_panels_bc.main()
    print(f"\nAll Figure 7 data regenerated in {time.time() - t0:.2f} s.")


if __name__ == "__main__":
    main()

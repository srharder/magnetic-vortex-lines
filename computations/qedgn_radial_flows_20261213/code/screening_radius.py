"""Convergence of the screening radius lambda r_s of L[pi] (holonomy passing 1/4), tube at lambda*eps = e^-4.
Runs run() of checks.py (field 0) on finer grids and higher angular cutoffs K; writes data/screening_radius.json.
Usage: python screening_radius.py [index ...]   (default: all grids)."""
import json, sys, time
from checks import run, data

GRIDS = [(.25, 6, 2), (.25, 12, 2), (.25, 20, 2), (.125, 12, 2), (.0625, 12, 2), (.125, 12, 4)]   # (h, K, sub)

# Solve each selected grid, print lambda r_s, and merge the rows into data/screening_radius.json.
def main(selected):
    path = data / 'screening_radius.json'
    rows = {json.dumps(r['grid']): r for r in (json.load(open(path)) if path.exists() else [])}
    for i in selected:
        h, K, sub = GRIDS[i]
        start = time.time()
        r = run(h, K, sub, 0)
        row = dict(grid=[h, K, sub], rs=float(r['rs']), residual=float(r['residual']), seconds=round(time.time() - start, 1))
        print(row, flush=True)
        rows[json.dumps(row['grid'])] = row
        json.dump(sorted(rows.values(), key=lambda r: GRIDS.index(tuple(r['grid']))), open(path, 'w'), indent=2)

if __name__ == '__main__':
    main([int(s) for s in sys.argv[1:]] or range(len(GRIDS)))

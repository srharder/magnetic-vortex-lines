"""Batch the K=12 refinement on the screening and coupled branches."""
from refine import *
from localcheck import fields

def solve_case(case):
    path=Path(__file__).resolve().parent/('_'.join(map(str,case))+'.npz')
    try:
        if not path.exists(): fields(case)
        if np.load(path)['error']<1e-5: refine(path)
    except Exception:
        print(path.name,traceback.format_exc(),flush=True)

if __name__=='__main__':
    todo=[c for c in cases() if c[-1]==0 and c[0] in ('screen','mix','broken','turn','ct','free')]
    with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:
        list(pool.map(solve_case,todo))

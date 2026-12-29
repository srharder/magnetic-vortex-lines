"""Stage B3: endpoint charges (q_a, q_1..q_N, q_M) and classes (q_e, q_m) mod 1 of eq:hyqed-qeqm for normal
pi-flux lines, from the per-flavor vacuum charge on the pierced sphere (stage_b_sphere.py):
   q_M = +1/2:  Q(theta) = (theta - pi)/2pi for 0 < theta < 2pi, no zero mode; theta = 0: one zero mode, Q = n - 1/2;
   q_M = -1/2:  by C (q_M, theta, Q) -> (-q_M, pi - theta, -Q): Q(theta) = (theta - pi)/2pi... evaluated as -Q_+(pi - theta),
                zero mode at theta = pi.
Flavor i has gauge charge 1 and q_j = +1 (i = j), -1 (i = N + j).  The line is dressed by exp(i n_W oint a), which adds n_W to
q_a at the endpoint; Gauss's law q_a = 0.  States: zero-mode fillings plus up to two extra particles or holes in
non-zero levels (local excitations), to check that (q_e, q_m) mod 1 is the same on all endpoint states of a line.
Output: ../data/stage_b_classes.json"""
import json, os, itertools
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data')


def Qvac(theta_over_pi, qM):
    # vacuum charge per flavor (Fraction) and whether there is a zero mode; theta in units of pi, in [0, 2)
    t = Fr(theta_over_pi) % 2
    if qM > 0:
        if t == 0: return Fr(-1, 2), True        # zero mode empty
        return (t - 1) / 2, False
    tc = (1 - t) % 2                              # C image
    if tc == 0: return Fr(-1, 2) * -1 - 1, True   # -( +1/2 - 1 ) ... zero mode empty: -Q_+(filled) = -1/2
    return -((tc - 1) / 2), False


def endpoint_classes(N, thetas, nW, qM):
    # thetas: list of 2N phases in units of pi (psi_1..psi_N, psi_{N+1}..psi_{2N})
    base_a = Fr(0); base_j = [Fr(0)] * N; zm = []
    for i, t in enumerate(thetas):
        Q, z = Qvac(t, qM)
        j, sgn = (i, 1) if i < N else (i - N, -1)
        base_a += Q; base_j[j] += sgn * Q
        if z: zm.append((j, sgn))
    found = set()
    exc = [(1, s, j) for j in range(N) for s in (1, -1)] + [(-1, s, j) for j in range(N) for s in (1, -1)]
    for fill in itertools.product((0, 1), repeat=len(zm)):
        for extra in itertools.chain([()], itertools.combinations_with_replacement(exc, 1), itertools.combinations_with_replacement(exc, 2)):
            qa = base_a + nW + sum(fill); qj = list(base_j)
            for f, (j, s) in zip(fill, zm): qj[j] += s * f
            for (pa, s, j) in extra:                 # pa = +1 particle, -1 hole of flavor (j, s)
                qa += pa; qj[j] += pa * s
            if qa != 0: continue
            qe = (N * Fr(qM) + sum(qj)) / 2; qm = (N * Fr(qM) - qj[0] + sum(qj[1:])) / 2
            found.add((str(qe % 1), str(qm % 1), str(qj[0] % 1)))
    return sorted(found)


out = {}
for N in (1, 2, 3, 4):
    lines = {'L[pi]': [1] * (2 * N), 'L[0]': [0] * (2 * N),
             'split L[(0)^N,(pi)^N]': [0] * N + [1] * N,
             'D(split): pair 1 flipped': [1] + [0] * (N - 1) + [0] + [1] * (N - 1),
             'two pairs flipped': ([1, 1] + [0] * (N - 2) + [0, 0] + [1] * (N - 2)) if N >= 2 else None,
             'L[pi/2]': [Fr(1, 2)] * (2 * N)}
    for name, th in lines.items():
        if th is None: continue
        for nW in (Fr(-1), Fr(-1, 2), Fr(0), Fr(1, 2), Fr(1)):
            for qM in (Fr(1, 2), Fr(-1, 2)):
                r = endpoint_classes(N, th, nW, qM)
                if r:
                    out.setdefault(f'N={N}', {}).setdefault(name, {}).setdefault(f'n_W={nW}', {})[f'q_M={qM}'] = r
for N, d in out.items():
    print(N)
    for name, dd in d.items():
        print('  ', name, {k: v for k, v in dd.items()})
json.dump(out, open(os.path.join(DATA, 'stage_b_classes.json'), 'w'), indent=1)

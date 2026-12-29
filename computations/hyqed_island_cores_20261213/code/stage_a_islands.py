"""Stage A: microscopic islands for N_f = 2N = 2, 4, 6 with the flow of the reflection matrix.
 A0  checks: Riccati flow against the radial rows for random N = 2, 3 cores; N = 1 split core against an earlier hand computation
     (||W|| = 4.957e-3 at int|Delta| = 3).
 A1  SO(2N)-symmetric winding-one island (pairing Delta(r) sigma_x (x) 1_N, no split): probability of reflection into
     antiparticles against E (singular values of the antiparticle block V), the 2N zero-energy resonances,
     and the normal condition at E = 0; plus random SO(2N)-invariant cores at E = 0.
 A2  split island (potential A_s(r) sigma_z (x) 1_N with int A_s = pi/4 on 0.2 < r < 0.4, then the pairing shell
     0.4 < r < 1): residual normal block ||W|| against int|Delta| and its exponent; no resonance down to E eps = 1e-6;
     the same with random U(N)-breaking perturbations that mix the pairs.
 A3  the zero modes and their bilinears: a weak split inside the shell moves the 2N resonances from E = 0 to E = t,
     t linear in the split, N-fold degenerate (U(N)); a U(N)-breaking perturbation lifts the degeneracy.
Units: the island radius eps = 1. Output: ../data/stage_a_islands.json"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from flowlib import *
DATA = os.path.join(HERE, '..', 'data')
rng = np.random.default_rng(1213)
out = {}
half = lambda r: 0.5                                   # flux at the centre, as in the split cores of the hand computation
ra = 0.2
tube = lambda r: 0.5 if r >= ra else 0.5 * np.sin(np.pi * r / (2 * ra)) ** 2   # smooth flux tube


def zeros(nf):
    return lambda r: np.zeros((nf, nf), complex)


def herm(n, s):
    X = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)); return s * (X + X.conj().T) / 2


def symm(n, s):
    X = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)); return s * (X + X.T) / 2


def Ypair(N):
    return np.kron(s1, np.eye(N))


def Spair(N):
    return np.kron(s3, np.eye(N))


def sv(M):
    return np.linalg.svd(M, compute_uv=False)


t0 = time.time()
# ---------------- A0. checks --------------------------------------------------------------------------------
chk = []
for N in (2, 3):
    nf = 2 * N
    for k in range(2):
        V0, M0, D0 = herm(nf, 2), herm(nf, 1.5), symm(nf, 5)
        Vf = lambda r, V0=V0: V0 * bump(r, 0.0, 0.8); Mf = lambda r, M0=M0: M0 * bump(r, 0.1, 0.9)
        Df = lambda r, D0=D0: D0 * bump(r, 0.2, 1.0)
        E = rng.uniform(0.05, 1.5)
        R1 = flow_R(nf, E, tube, Vf, Mf, Df, r0=1e-5, breaks=(ra,))
        R2 = rows_R(nf, E, tube, Vf, Mf, Df, r0=1e-5, breaks=(ra,))
        chk.append(dict(N=N, E=E, max_diff=float(np.abs(R1 - R2).max()),
                        unitarity=float(np.abs(R1.conj().T @ R1 - np.eye(2 * nf)).max())))
out['A0_riccati_vs_rows'] = chk
print('A0', chk, time.time() - t0, flush=True)


def split_core(N, L, beta=np.pi / 4, phase=0.0):
    # split core of the hand computation: split shell 0.2<r<0.4 with int A_s = beta, pairing shell 0.4<r<1 with int|Delta| = L
    Vf = lambda r: (beta / 0.1) * bump(r, 0.2, 0.4) * Spair(N)
    Df = lambda r: (L / 0.3) * bump(r, 0.4, 1.0) * np.exp(1j * phase) * Ypair(N)
    return Vf, Df


Vf, Df = split_core(1, 3.0)
R = flow_R(2, 0.0, half, Vf, zeros(2), Df, breaks=(0.2, 0.4))
out['A0_note_N1'] = dict(norm_W=float(np.linalg.norm(blocks(R, 2)[0], 2)), sv_V=sv(blocks(R, 2)[1]).tolist(),
                        note=dict(norm_W=4.957e-3, sv_V=0.9999877))
print('A0 note', out['A0_note_N1'], flush=True)

# ---------------- A1. symmetric island ----------------------------------------------------------------------
Es = np.logspace(-7, 1, 33)
A1 = {}
for N in (1, 2, 3):
    nf = 2 * N
    for L in (1.0, 2.0, 3.0):
        Df = lambda r, L=L, N=N: (L / 0.3) * bump(r, 0.4, 1.0) * Ypair(N)
        R0 = flow_R(nf, 0.0, tube, zeros(nf), zeros(nf), Df, breaks=(ra, 0.4))
        W0, V0 = blocks(R0, nf)
        svs = []
        for E in Es:
            RE = flow_R(nf, E, tube, zeros(nf), zeros(nf), Df, breaks=(ra, 0.4))
            svs.append(sorted(sv(blocks(RE, nf)[1]).tolist()))
        svs = np.array(svs); PA = svs ** 2
        # E_half of each singular value, and deviation from E^2/(E^2+E_half^2) below E = 0.05
        Eh, dev = [], []
        for c in range(nf):
            i = int(np.argmax(PA[:, c] > 0.5))
            eh = float(np.exp(np.interp(0.5, PA[i - 1:i + 1, c], np.log(Es[i - 1:i + 1]))))
            m = Es < 0.05
            Eh.append(eh); dev.append(float(np.abs(PA[m, c] - Es[m] ** 2 / (Es[m] ** 2 + eh ** 2)).max()))
        A1[f'N={N},L={L}'] = dict(N=N, int_Delta=L, norm_V_E0=float(np.abs(V0).max()),
                                  W_E0_plus_1=float(np.abs(W0 + np.eye(nf)).max()),
                                  n_resonances=int(np.sum(PA[0] < 1e-6)), E_half=Eh,
                                  E_half_exp2L=[e * np.exp(2 * L) for e in Eh], max_dev_form=max(dev),
                                  PA_vs_E=dict(E=Es.tolist(), PA_min=PA[:, 0].tolist(), PA_max=PA[:, -1].tolist()))
        print('A1', N, L, {k: v for k, v in A1[f'N={N},L={L}'].items() if k != 'PA_vs_E'}, time.time() - t0, flush=True)
# random SO(2N)-invariant cores at E = 0: tube profile, potential a0(r) 1, mass m(r) 1, |Delta|(r) and its phase
rand = []
for N in (2, 3):
    nf = 2 * N
    for k in range(10):
        c = rng.normal(size=5); D0 = rng.uniform(2, 12); rt = rng.uniform(0.1, 0.5)
        af = lambda r, rt=rt: 0.5 if r >= rt else 0.5 * np.sin(np.pi * r / (2 * rt)) ** 2
        Vf = lambda r, c=c, nf=nf: (3 * c[0] * bump(r, 0.0, 0.7) + 2 * c[1] * bump(r, 0.3, 1.0)) * np.eye(nf)
        Mf = lambda r, c=c, nf=nf: 3 * c[2] * bump(r, 0.1, 0.8) * np.eye(nf)
        Df = lambda r, c=c, D0=D0, N=N, rt=rt: D0 * bump(r, 0.2, 1.0) * min(1, r / rt) * np.exp(1j * c[3] * 3 * r) * Ypair(N)
        R0 = flow_R(nf, 0.0, af, Vf, Mf, Df, breaks=(rt,))
        W0, V0 = blocks(R0, nf)
        # W must be e^{i theta} times identity (SO(2N)) in the DNT basis up to the relabelling: check commutant
        evW = np.linalg.eigvals(W0)
        rand.append(dict(N=N, norm_V=float(np.abs(V0).max()), det_R_minus_1=float(abs(np.linalg.det(R0) - 1)),
                         spread_W_eigenphases=float(np.ptp(np.angle(evW * np.conj(evW[0])))),
                         W_minus_scalar=float(np.abs(W0 - np.trace(W0) / nf * np.eye(nf)).max())))
out['A1_symmetric'] = A1
out['A1_random_symmetric_E0'] = dict(max_norm_V=max(x['norm_V'] for x in rand),
                                     max_det_minus_1=max(x['det_R_minus_1'] for x in rand),
                                     max_W_minus_scalar=max(x['W_minus_scalar'] for x in rand), n=len(rand))
print('A1 random', out['A1_random_symmetric_E0'], time.time() - t0, flush=True)
json.dump(out, open(os.path.join(DATA, 'stage_a_islands.json'), 'w'), indent=1)

# ---------------- A2. split island --------------------------------------------------------------------------
A2 = {}
Ls = [0.0, 0.6, 1.0, 1.8, 2.0, 3.0, 4.0, 4.5, 5.0]
for N in (1, 2, 3):
    nf = 2 * N
    nW, svV, kap = [], [], []
    for L in Ls:
        Vf, Df = split_core(N, L)
        R0 = flow_R(nf, 0.0, half, Vf, zeros(nf), Df, breaks=(0.2, 0.4))
        W0, V0 = blocks(R0, nf)
        nW.append(float(np.linalg.norm(W0, 2))); svV.append(float(sv(V0).min()))
        kap.append([kappa_tilde(R0, N, j)[1] for j in range(N)])
    Ls_a = np.array(Ls); m = Ls_a >= 1.8
    slope = float(np.polyfit(Ls_a[m], np.log(np.array(nW)[m]), 1)[0])
    # finite energy at L = 3
    Vf, Df = split_core(N, 3.0)
    Efin = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    svE = [float(sv(blocks(flow_R(nf, E, half, Vf, zeros(nf), Df, breaks=(0.2, 0.4)), nf)[1]).min()) for E in Efin]
    A2[f'N={N}'] = dict(int_Delta=Ls, norm_W=nW, min_sv_V=svV, kappa_j_edge=kap, fit_exponent_L_ge_1p8=slope,
                        min_sv_V_vs_E_at_L3=dict(E=Efin, min_sv=svE))
    print('A2', N, A2[f'N={N}'], time.time() - t0, flush=True)
# without the split, same shell (L = 3): resonances
for N in (2, 3):
    nf = 2 * N
    Vf, Df = split_core(N, 3.0, beta=0.0)
    A2[f'N={N}_nosplit'] = dict(E=[0, 1e-6, 1e-4, 1e-2],
        sv_V=[sorted(sv(blocks(flow_R(nf, E, half, Vf, zeros(nf), Df, breaks=(0.2, 0.4)), nf)[1]).tolist()) for E in (0.0, 1e-6, 1e-4, 1e-2)])
# random U(N)-breaking perturbations that mix the pairs (N = 2, 3), L = 3 and 4.5
pert = []
for N in (2, 3):
    nf = 2 * N
    for k in range(6):
        H0 = herm(nf, 1.0); S0 = symm(nf, 1.0); eta = [0.1, 0.3][k % 2]
        for L in (3.0, 4.5):
            Vs, Ds = split_core(N, L)
            Vf = lambda r, Vs=Vs, H0=H0, eta=eta: Vs(r) + eta * H0 * bump(r, 0.15, 0.95)
            Df = lambda r, Ds=Ds, S0=S0, eta=eta, L=L: Ds(r) + eta * (L / 0.3) * bump(r, 0.4, 1.0) * S0
            R0 = flow_R(nf, 0.0, half, Vf, zeros(nf), Df, breaks=(0.2, 0.4))
            W0, V0 = blocks(R0, nf)
            svE = [float(sv(blocks(flow_R(nf, E, half, Vf, zeros(nf), Df, breaks=(0.2, 0.4)), nf)[1]).min())
                   for E in (1e-6, 1e-3)]
            pert.append(dict(N=N, eta=eta, int_Delta=L, norm_W=float(np.linalg.norm(W0, 2)),
                             min_sv_V_E0=float(sv(V0).min()), min_sv_V_E1em6=svE[0], min_sv_V_E1em3=svE[1]))
    print('A2 pert', N, pert[-4:], time.time() - t0, flush=True)
A2['random_UN_breaking'] = pert
out['A2_split'] = A2
json.dump(out, open(os.path.join(DATA, 'stage_a_islands.json'), 'w'), indent=1)

# ---------------- A3. zero modes and their bilinears -------------------------------------------------------
# weak split mu sigma_z inside the pairing shell 0.4<r<1 (constant over the shell), int|Delta| = 3
A3 = {}
Eg = np.logspace(-4, -0.5, 141)
for N in (1, 2, 3):
    nf = 2 * N
    for mu in (0.0, 0.002, 0.004, 0.008, 0.016):
        Df = lambda r, N=N: (3.0 / 0.3) * bump(r, 0.4, 1.0) * Ypair(N)
        Vf = lambda r, mu=mu, N=N: (mu if 0.4 < r < 1.0 else 0.0) * Spair(N)
        S = np.array([sorted(sv(blocks(flow_R(nf, E, half, Vf, zeros(nf), Df, breaks=(0.4,)), nf)[1]).tolist()) for E in Eg])
        R0 = flow_R(nf, 0.0, half, Vf, zeros(nf), Df, breaks=(0.4,))
        # resonance = minimum of the singular values of V away from E = 0 (normal reflection peaks)
        imin = [int(np.argmin(S[:, c])) for c in range(nf)]
        A3[f'N={N},mu={mu}'] = dict(N=N, mu=mu, E_dip=[float(Eg[i]) for i in imin], sv_at_dip=[float(S[i, c]) for c, i in enumerate(imin)],
                                    norm_W_E0=float(np.linalg.norm(blocks(R0, nf)[0], 2)), min_sv_V_E0=float(sv(blocks(R0, nf)[1]).min()))
        print('A3', A3[f'N={N},mu={mu}'], time.time() - t0, flush=True)
# U(N)-breaking: different mu per pair (N = 3): mu_j = 0.004, 0.008, 0.016
N = 3; nf = 6; mus = np.array([0.004, 0.008, 0.016])
Df = lambda r: (3.0 / 0.3) * bump(r, 0.4, 1.0) * Ypair(N)
Vf = lambda r: (1.0 if 0.4 < r < 1.0 else 0.0) * np.kron(s3, np.diag(mus))
S = np.array([sorted(sv(blocks(flow_R(nf, E, half, Vf, zeros(nf), Df, breaks=(0.4,)), nf)[1]).tolist()) for E in Eg])
A3['N=3,mu_j=(0.004,0.008,0.016)'] = dict(sv_vs_E=dict(E=Eg.tolist(), sv=S.tolist()))
out['A3_bilinears'] = A3
json.dump(out, open(os.path.join(DATA, 'stage_a_islands.json'), 'w'), indent=1)
print('done', time.time() - t0)

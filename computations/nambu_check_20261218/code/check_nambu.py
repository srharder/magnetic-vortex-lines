"""Check the Nambu basis of appendix C, eq. (C.1), against the fermion terms of the Higgs-Yukawa-QED3 Lagrangian (7.1).

Lagrangian (Euclidean, C = gamma^2, Y = sigma_x x 1_N):
    i psibar gamma^mu (d_mu - i a_mu) psi
    + (1/2) Phi^* Y_ij psi_i^T C psi_j + (1/2) Phi Y_ij psibar_i C psibar_j^T

Nambu form tested:  (i/2) PsiBar D Psi  with
    Psi    = (psi,    phase * Y gamma^2 psibar^T)
    PsiBar = (psibar, phase * Y psi^T gamma^2)
    D      = [[gamma^mu (d_mu - i a_mu), Phi], [Phi^*, gamma^mu (d_mu + i a_mu)]]

Method: the fields live on a few lattice sites. Derivatives are random antisymmetric matrices, so that
integration by parts is a transposition; the gauge field and Phi are random and site dependent.
A Grassmann bilinear u^T M v with u = P Xi and v = R Xi equals Xi^T (P^T M R) Xi, and only the
antisymmetric part of P^T M R counts. Both sides are compared through that antisymmetric part.

Result: phase = -i, as in eq. (C.1), reproduces the Lagrangian exactly; phase = 1 does not. With phase = 1 the Lagrangian needs the off-diagonal blocks -i Phi and i Phi^*
and the partner -Y psi^T gamma^2 instead.
"""
import numpy as np

rng = np.random.default_rng(1)
N, sites = 2, 3
flavors, spin = 2 * N, 2
GAMMA = [np.array([[1, 0], [0, -1]]), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]])]
C = GAMMA[2]
Y = np.kron(np.array([[0, 1], [1, 0]]), np.eye(N))
I_FLAVOR, I_SPIN, I_SITE = np.eye(flavors), np.eye(spin), np.eye(sites)


# Random real antisymmetric matrix: a lattice derivative
def antisymmetric(n):
    a = rng.normal(size=(n, n))
    return a - a.T


derivatives = [antisymmetric(sites) for _ in range(3)]
gauge_field = [np.diag(rng.normal(size=sites)) for _ in range(3)]
higgs = np.diag(rng.normal(size=sites) + 1j * rng.normal(size=sites))

dim = flavors * spin * sites  # ordering: flavor x spin x site
PSI = np.hstack([np.eye(dim), np.zeros((dim, dim))])  # psi = PSI @ Xi
PSIBAR_T = np.hstack([np.zeros((dim, dim)), np.eye(dim)])  # psibar^T = PSIBAR_T @ Xi


# Antisymmetric matrix of the Grassmann bilinear (P Xi)^T M (R Xi)
def bilinear(P, M, R):
    A = P.T @ M @ R
    return (A - A.T) / 2


# Operator acting on flavor x spin x site
def op(flavor, spinor, site):
    return np.kron(np.kron(flavor, spinor), site)


# Fermion terms of the Lagrangian (7.1)
def lagrangian_form():
    form = sum(1j * bilinear(PSIBAR_T, op(I_FLAVOR, GAMMA[m], derivatives[m] - 1j * gauge_field[m]), PSI) for m in range(3))
    form = form + 0.5 * bilinear(PSI, op(Y, C, higgs.conj()), PSI)
    form = form + 0.5 * bilinear(PSIBAR_T, op(Y, C, higgs), PSIBAR_T)
    return form


# (i/2) PsiBar D Psi for a given phase of the conjugate components and given off-diagonal blocks
def nambu_form(phase_chi, phase_chibar, upper_right, lower_left):
    chi = phase_chi * op(Y, GAMMA[2], I_SITE) @ PSIBAR_T
    chibar_T = phase_chibar * op(Y, GAMMA[2].T, I_SITE) @ PSI
    form = 0
    for m in range(3):
        form = form + bilinear(PSIBAR_T, op(I_FLAVOR, GAMMA[m], derivatives[m] - 1j * gauge_field[m]), PSI)
        form = form + bilinear(chibar_T, op(I_FLAVOR, GAMMA[m], derivatives[m] + 1j * gauge_field[m]), chi)
    form = form + bilinear(PSIBAR_T, op(I_FLAVOR, I_SPIN, upper_right), chi)
    form = form + bilinear(chibar_T, op(I_FLAVOR, I_SPIN, lower_left), PSI)
    return 0.5j * form


# Compare the Nambu forms with the Lagrangian and print the largest mismatch
def main():
    target = lagrangian_form()
    cases = {
        "basis with -i as in (C.1), D as printed": (-1j, -1j, higgs, higgs.conj()),
        "basis without -i, D as printed": (1, 1, higgs, higgs.conj()),
        "basis without -i, partner -Y psi^T g2, D as printed": (1, -1, higgs, higgs.conj()),
        "basis without -i, partner -Y psi^T g2, blocks -i Phi, i Phi^*": (1, -1, -1j * higgs, 1j * higgs.conj()),
    }
    print(f"size of the Lagrangian form: {np.abs(target).max():.3f}")
    for name, args in cases.items():
        print(f"{name}: max |difference| = {np.abs(nambu_form(*args) - target).max():.2e}")


if __name__ == "__main__":
    main()

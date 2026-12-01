"""Interacting-dipole mesoscale model (linear thermoelasticity + conduction).

Each spherical particle n (centre x_n, radius R_n, volume V_n) carries
    stress dipole   P_n = V_n (Mhat_n : e_n - That_n th_n)            (Mandel 6-vector)
    heat dipole     Q_n = V_n  mhat_n . g_n                            (3-vector)
where (e_n, th_n, g_n) are the effective (exciting) strain, temperature and temperature
gradient = averages over B_n of the field that would exist without particle n.

Self-consistent (Foldy-Lax / effective-field) system, infinite matrix:
    e_n  = e0(x_n)  - sum_m Gbar(x_n - x_m) P_m + sum_m Hbar(x_n - x_m) Q_m
    th_n = th0(x_n) + sum_m  dg(x_n - x_m) . Q_m
    g_n  = g0(x_n)  - sum_m  gam(x_n - x_m) Q_m
Gbar = Gam + (R_n^2 + R_m^2)/10 Lap Gam is the exact double ball-average of the Kelvin kernel
(Pizzetti mean-value formula; Gam is biharmonic). Laplace kernels are harmonic: no correction.

Conventions: Gam(x) = -sym grad grad G(x) (Kelvin G), so the strain of a point stress dipole P at 0 is
-Gam(x) P and the strain inside a uniformly polarised sphere is -P_hill p.
"""
import numpy as np
from tensors import iso_C, hill_P, hill_P_scalar, dipole_tensors, to_mandel4, IDX, W, sphere_quad

d3 = np.eye(3)


# ------------------------------------------------------------------ derivatives of r and 1/r
def _sym_dnn(n):
    """sum of the 6 terms delta_ab n_c n_d over the pairings of (ijkl). n: (...,3) -> (...,3,3,3,3)"""
    D = d3
    t = (np.einsum("ij,...k,...l->...ijkl", D, n, n) + np.einsum("ik,...j,...l->...ijkl", D, n, n)
         + np.einsum("il,...j,...k->...ijkl", D, n, n) + np.einsum("jk,...i,...l->...ijkl", D, n, n)
         + np.einsum("jl,...i,...k->...ijkl", D, n, n) + np.einsum("kl,...i,...j->...ijkl", D, n, n))
    return t


_DD = (np.einsum("ij,kl->ijkl", d3, d3) + np.einsum("ik,jl->ijkl", d3, d3) + np.einsum("il,jk->ijkl", d3, d3))


def d4_r(x):
    r = np.linalg.norm(x, axis=-1)[..., None, None, None, None]
    n = x / np.linalg.norm(x, axis=-1)[..., None]
    nnnn = np.einsum("...i,...j,...k,...l->...ijkl", n, n, n, n)
    return (-_DD + 3 * _sym_dnn(n) - 15 * nnnn) / r ** 3


def d4_inv(x):
    r = np.linalg.norm(x, axis=-1)[..., None, None, None, None]
    n = x / np.linalg.norm(x, axis=-1)[..., None]
    nnnn = np.einsum("...i,...j,...k,...l->...ijkl", n, n, n, n)
    return (3 * _DD - 15 * _sym_dnn(n) + 105 * nnnn) / r ** 5


def d2_inv(x):
    r = np.linalg.norm(x, axis=-1)[..., None, None]
    n = x / np.linalg.norm(x, axis=-1)[..., None]
    return (3 * np.einsum("...i,...j->...ij", n, n) - d3) / r ** 3


def d3_r(x):
    r = np.linalg.norm(x, axis=-1)[..., None, None, None]
    n = x / np.linalg.norm(x, axis=-1)[..., None]
    t = (np.einsum("ij,...k->...ijk", d3, n) + np.einsum("ik,...j->...ijk", d3, n) + np.einsum("jk,...i->...ijk", d3, n))
    return (-t + 3 * np.einsum("...i,...j,...k->...ijk", n, n, n)) / r ** 2


def d1_inv(x):
    r = np.linalg.norm(x, axis=-1)[..., None]
    return -x / r ** 3


def d3_inv(x):
    r = np.linalg.norm(x, axis=-1)[..., None, None, None]
    n = x / np.linalg.norm(x, axis=-1)[..., None]
    t = (np.einsum("ij,...k->...ijk", d3, n) + np.einsum("ik,...j->...ijk", d3, n) + np.einsum("jk,...i->...ijk", d3, n))
    return (3 * t - 15 * np.einsum("...i,...j,...k->...ijk", n, n, n)) / r ** 4


def mandel4_batch(T):
    """(...,3,3,3,3) -> (...,6,6) with minor symmetrisation."""
    out = np.empty(T.shape[:-4] + (6, 6))
    for a, (i, j) in enumerate(IDX):
        for b, (k, l) in enumerate(IDX):
            out[..., a, b] = W[a] * W[b] * 0.25 * (T[..., i, j, k, l] + T[..., j, i, k, l] + T[..., i, j, l, k] + T[..., j, i, l, k])
    return out


def mandel3_batch(T):
    """(...,3,3,k) symmetric in first two -> (...,6,3)"""
    out = np.empty(T.shape[:-3] + (6, 3))
    for a, (i, j) in enumerate(IDX):
        out[..., a, :] = W[a] * 0.5 * (T[..., i, j, :] + T[..., j, i, :])
    return out


# ------------------------------------------------------------------ kernels
class Matrix:
    """Isotropic matrix: elastic (E, nu), thermal expansion alpha, conductivity kappa."""

    def __init__(self, E, nu, alpha=0.0, kappa=1.0):
        self.E, self.nu, self.alpha, self.kappa = E, nu, alpha, kappa
        self.mu = E / (2 * (1 + nu))
        self.C = iso_C(E, nu)
        self.beta = self.C @ np.r_[alpha, alpha, alpha, 0, 0, 0]
        self.P = hill_P(self.C)
        self.PL = hill_P_scalar(kappa * d3)
        self.A = 1 / (16 * np.pi * self.mu * (1 - nu))
        self.mth = (1 + nu) / (1 - nu) * alpha          # thermoelastic potential factor

    def Gam(self, x):
        """Gam(x) = -sym grad grad G  (Mandel 6x6), x: (...,3)"""
        T = -self.A * ((4 - 4 * self.nu) * np.einsum("ik,...jl->...ijkl", d3, d2_inv(x)) - d4_r(x))
        return mandel4_batch(T)

    def LapGam(self, x):
        return mandel4_batch(-self.A * (-2.0) * d4_inv(x))   # Lap(-A[..- d4 r]) = -A(-d4(2/r))

    def Gbar(self, x, Rn, Rm):
        return self.Gam(x) + ((Rn ** 2 + Rm ** 2) / 10.0)[..., None, None] * self.LapGam(x)

    # conduction: theta'(x) = dg(x).Q, g = 1/(4 pi kappa r);  grad theta' = -gam Q, gam = -grad grad g
    def dg(self, x):
        return d1_inv(x) / (4 * np.pi * self.kappa)

    def gam(self, x):
        return -d2_inv(x) / (4 * np.pi * self.kappa)

    # thermoelastic coupling: strain of the matrix thermal expansion caused by the temperature disturbance
    # theta'(x) = grad g(x).Q of a heat dipole. Goodier potential: Lap psi = mth theta' ->
    # psi = mth/(8 pi kappa) Q.grad r,  eps = grad grad psi = mth/(8 pi kappa) d_ijk r Q_k.
    # Source size (interior temperature of the polarised sphere) and receiver averaging both add
    # R^2/10 Lap (Lap d_ijk r = 2 d_ijk (1/r), harmonic).
    def H(self, x, Rn, Rm=None):
        Rm = Rn if Rm is None else Rm
        c = self.mth / (8 * np.pi * self.kappa)
        T = c * d3_r(x) + ((Rn ** 2 + Rm ** 2) / 10.0)[..., None, None, None] * c * 2 * d3_inv(x)
        return mandel3_batch(T)


class Particle:
    def __init__(self, mat: Matrix, E, nu, alpha=0.0, kappa=1.0, Ci=None):
        Ci = iso_C(E, nu) if Ci is None else Ci
        bi = Ci @ np.r_[alpha, alpha, alpha, 0, 0, 0]
        self.M, self.T, _ = dipole_tensors(mat.C, Ci, mat.beta, bi, P=mat.P)
        dk = (kappa - mat.kappa) * d3
        self.m = np.linalg.solve(d3 + dk @ mat.PL, dk)
        self.Ci, self.bi, self.kappa = Ci, bi, kappa


# ------------------------------------------------------------------ self-consistent system (infinite matrix)
def solve_cluster(mat, X, R, parts, e0, th0=None, g0=None, mode="avg", thermal=True):
    """X (N,3) centres, R (N,) radii, parts list of Particle; e0(X)->(N,6), th0(X)->(N,), g0(X)->(N,3).
    mode: 'none' (dilute), 'point' (point dipoles), 'avg' (ball-averaged kernel).
    Returns P (N,6), Q (N,3), e (N,6), th (N,), g (N,3)."""
    N = len(X)
    V = 4 / 3 * np.pi * R ** 3
    E0 = e0(X); T0 = th0(X) if th0 is not None else np.zeros(N); G0 = g0(X) if g0 is not None else np.zeros((N, 3))
    M = np.stack([p.M for p in parts]); Th = np.stack([p.T for p in parts]); mm = np.stack([p.m for p in parts])
    # unknown vector z = [e (6N), th (N), g (3N)]
    nE, nT, nG = 6 * N, N, 3 * N
    Atot = np.zeros((nE + nT + nG, nE + nT + nG))
    if mode != "none":
        i, j = np.where(~np.eye(N, dtype=bool))
        dx = X[i] - X[j]
        Rn = R[i] * (mode == "avg"); Rm = R[j] * (mode == "avg")
        G = mat.Gbar(dx, Rn, Rm)                                     # (pairs,6,6)
        # e_i += -G (V_j M_j e_j - V_j T_j th_j)
        KM = -np.einsum("pab,pbc->pac", G, V[j, None, None] * M[j])
        KT = np.einsum("pab,pb->pa", G, V[j, None] * Th[j])
        for p_, (a, b) in enumerate(zip(i, j)):
            Atot[6 * a:6 * a + 6, 6 * b:6 * b + 6] += KM[p_]
            if thermal:
                Atot[6 * a:6 * a + 6, nE + b] += KT[p_]
        if thermal:
            dg = mat.dg(dx); ga = mat.gam(dx); Hk = mat.H(dx, Rn, Rm)
            Qm = V[j, None, None] * mm[j]                               # Q_j = Qm g_j
            for p_, (a, b) in enumerate(zip(i, j)):
                Atot[nE + a, nE + nT + 3 * b:nE + nT + 3 * b + 3] += dg[p_] @ Qm[p_]
                Atot[nE + nT + 3 * a:nE + nT + 3 * a + 3, nE + nT + 3 * b:nE + nT + 3 * b + 3] += -ga[p_] @ Qm[p_]
                Atot[6 * a:6 * a + 6, nE + nT + 3 * b:nE + nT + 3 * b + 3] += Hk[p_] @ Qm[p_]
    rhs = np.r_[E0.ravel(), T0, G0.ravel()]
    z = np.linalg.solve(np.eye(len(rhs)) - Atot, rhs)
    e = z[:nE].reshape(N, 6); th = z[nE:nE + nT]; g = z[nE + nT:].reshape(N, 3)
    P = V[:, None] * (np.einsum("nab,nb->na", M, e) - Th * th[:, None])
    Q = V[:, None] * np.einsum("nab,nb->na", mm, g)
    return dict(P=P, Q=Q, e=e, th=th, g=g, A=Atot)


# ------------------------------------------------------------------ smeared-cell (Lorentz) form for lattices
def cube_ball_J(mat, rho, nang=96, which="elastic"):
    """J = int_{cube[-1/2,1/2]^3 \\ ball(rho)} (Gam + rho^2/10 LapGam)(y) dy  (cube side 1).
    Radial integrals done analytically: Gam ~ f(n)/r^3, LapGam ~ h(n)/r^5."""
    xi, wt = sphere_quad(nang)
    rho_c = 0.5 / np.abs(xi).max(1)                                   # distance to cube boundary
    if which == "elastic":
        f = mat.Gam(xi); h = mat.LapGam(xi)
        J = np.einsum("q,qab->ab", wt * np.log(rho_c / rho), f) + rho ** 2 / 10 * np.einsum("q,qab->ab", wt * 0.5 * (rho ** -2 - rho_c ** -2), h)
    else:
        f = mat.gam(xi)
        J = np.einsum("q,qab->ab", wt * np.log(rho_c / rho), f)
    return J


def cube_avg(fun, x, n=6):
    """average over the unit cube centred at 0 of fun(x - y), Gauss n^3 (x: (...,3))."""
    g, w = np.polynomial.legendre.leggauss(n)
    g = 0.5 * g; w = 0.5 * w
    Y = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    Wt = np.einsum("i,j,k->ijk", w, w, w).ravel()
    vals = fun(x[..., None, :] - Y)
    return np.einsum("q,...qab->...ab", Wt, vals)


def lattice_Q(mat, rho, kmax=6, which="elastic"):
    """Interaction tensor of a simple-cubic lattice (spacing 1, sphere radius rho):
    e* = ebar + phi * Q p  (elastic), with Q = P + J - sum_{k != 0} (Gbar - <G>_cube)(k)."""
    rng = np.arange(-kmax, kmax + 1)
    K = np.stack(np.meshgrid(rng, rng, rng, indexing="ij"), -1).reshape(-1, 3).astype(float)
    K = K[np.abs(K).sum(1) > 0]
    near = np.abs(K).max(1) <= 2
    if which == "elastic":
        explicit = mat.Gbar(K, np.full(len(K), rho), np.full(len(K), rho))
        sm = np.empty_like(explicit)
        f = lambda y: mat.Gam(y) + rho ** 2 / 10 * mat.LapGam(y)
        sm[near] = cube_avg(f, K[near], n=10)
        sm[~near] = cube_avg(f, K[~near], n=4)
        S = (explicit - sm).sum(0)
        return mat.P + cube_ball_J(mat, rho) - S
    else:
        explicit = mat.gam(K)
        sm = np.empty_like(explicit)
        sm[near] = cube_avg(mat.gam, K[near], n=10)
        sm[~near] = cube_avg(mat.gam, K[~near], n=4)
        S = (explicit - sm).sum(0)
        return mat.PL + cube_ball_J(mat, rho, which="cond") - S


def lattice_effective(mat, part, phi, Q=None, QL=None):
    """Effective stiffness, thermal stress tensor and conductivity of a simple-cubic array.
    Q = mat.P gives Mori-Tanaka (Lorentz cavity with no lattice correction)."""
    rho = (3 * phi / (4 * np.pi)) ** (1 / 3)
    if Q is None:
        Q = lattice_Q(mat, rho)
    if QL is None:
        QL = lattice_Q(mat, rho, which="cond")
    Ainv = np.linalg.inv(np.eye(6) - phi * part.M @ Q)
    Cs = mat.C + phi * Ainv @ part.M
    bs = mat.beta + phi * Ainv @ part.T             # sigma = C e - beta th ; p = A^-1 (M e - T th)
    ks = mat.kappa * d3 + phi * np.linalg.inv(d3 - phi * part.m @ QL) @ part.m
    return Cs, bs, ks


if __name__ == "__main__":
    mat = Matrix(3.5, 0.35, 60e-6, 0.2)
    # 1) finite-difference check of d4_r, d4_inv
    x = np.array([0.3, -0.7, 1.1]); h = 1e-3
    def fd4(f):
        out = np.zeros((3, 3, 3, 3))
        E = np.eye(3) * h
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    for l in range(3):
                        s = 0
                        for si in (1, -1):
                            for sj in (1, -1):
                                for sk in (1, -1):
                                    for sl in (1, -1):
                                        s += si * sj * sk * sl * f(x + si * E[i] + sj * E[j] + sk * E[k] + sl * E[l])
                        out[i, j, k, l] = s / (16 * h ** 4)
        return out
    print("d4 r err", np.abs(fd4(lambda y: np.linalg.norm(y)) - d4_r(x)).max(), np.abs(d4_r(x)).max())
    h = 2e-3
    print("d4 1/r err", np.abs(fd4(lambda y: 1 / np.linalg.norm(y)) - d4_inv(x)).max(), np.abs(d4_inv(x)).max())
    # 2) angular mean of Gam must vanish; LapGam consistent with FD Laplacian
    xi, wt = sphere_quad(48)
    print("angular mean Gam", np.abs(np.einsum("q,qab->ab", wt, mat.Gam(xi))).max())
    hh = 1e-3
    lap = sum(mat.Gam(x + hh * e) + mat.Gam(x - hh * e) - 2 * mat.Gam(x) for e in np.eye(3)) / hh ** 2
    print("LapGam err", np.abs(lap - mat.LapGam(x)).max(), np.abs(mat.LapGam(x)).max())
    # 3) Laplace lattice -> Maxwell; elastic MT check
    for part_args, phi in [((411, 0.28, 4.5e-6, 170), 0.303), ((88, 0.30, -9e-6, 0.6), 0.2)]:
        part = Particle(mat, *part_args)
        Cs, bs, ks = lattice_effective(mat, part, phi)
        Cm, bm, km = lattice_effective(mat, part, phi, Q=mat.P, QL=mat.PL)
        C11, C12 = Cs[0, 0], Cs[0, 1]; E = (C11 - C12) * (C11 + 2 * C12) / (C11 + C12)
        Em = (Cm[0, 0] - Cm[0, 1]) * (Cm[0, 0] + 2 * Cm[0, 1]) / (Cm[0, 0] + Cm[0, 1])
        print(part_args[0], phi, "lattice C11 C12 C44(Mandel/2)", Cs[0, 0], Cs[0, 1], Cs[3, 3] / 2, "E", E, "| MT E", Em,
              "alpha", bs[0] / (C11 + 2 * C12), "MT alpha", bm[0] / (Cm[0, 0] + 2 * Cm[0, 1]), "kappa", ks[0, 0], km[0, 0])

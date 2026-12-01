"""Smeared-cell form of the interaction system for heat conduction (heat dipoles only):
    g_n = gbar_n + (P_T + J_T)/|Y| Q_n + sum_{m != n} Kd_T(x_n - x_m) Q_m,   Q_n = V mhat g_n,
    Kd_T = -(gam(x_n - x_m) - <gam>_{Y_m}(x_n))      (Laplace kernels are harmonic: no R^2 terms).
Cell conductivity contribution of particle n: dk_n = (dQ_n / d gbar) / |Y|."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from interact import sphere_quad


def box_J_T(mat, R, a, nang=160):
    xi, wt = sphere_quad(nang)
    rc = np.min(0.5 * np.asarray(a)[None] / np.maximum(np.abs(xi), 1e-300), axis=1)
    return np.einsum("q,qab->ab", wt * np.log(rc / R), mat.gam(xi))


def box_avg_gam(mat, x, a, n=6):
    g, w = np.polynomial.legendre.leggauss(n)
    pts = [0.5 * a_ * g for a_ in a]; wts = [0.5 * w for _ in a]
    Y = np.stack(np.meshgrid(*pts, indexing="ij"), -1).reshape(-1, 3)
    Wt = np.einsum("i,j,k->ijk", *wts).ravel()
    out = np.zeros((len(x), 3, 3))
    for q in range(len(Y)):
        out += Wt[q] * mat.gam(x - Y[q])
    return out


def kd_T(mat, dx, a):
    key = np.round(dx / np.max(a), 9)
    u, inv = np.unique(key, axis=0, return_inverse=True)
    u = u * np.max(a)
    expl = mat.gam(u)
    dist = np.abs(u / np.asarray(a)).max(1)
    sm = np.empty_like(expl)
    near = dist <= 2.01
    if near.any():
        sm[near] = box_avg_gam(mat, u[near], a, n=10)
    if (~near).any():
        sm[~near] = box_avg_gam(mat, u[~near], a, n=4)
    return (-(expl - sm))[inv.ravel()]


def cell_conductivity(mat, parts, X, R, a, interact=True, rcut=4.0):
    """per-particle conductivity contributions dk_n (N,3,3) (already divided by |Y|)."""
    X = np.asarray(X, float); N = len(X); V = 4 / 3 * np.pi * R ** 3; cell = np.prod(a)
    m = np.stack([p.m for p in parts]) if isinstance(parts, (list, tuple)) else np.broadcast_to(parts.m, (N, 3, 3))
    Vm = V * m
    if not interact:
        return Vm / cell
    Kself = (mat.PL + box_J_T(mat, R, a)) / cell
    r, c, v = [], [], []
    def add(I, J, Bk):
        ii = (3 * I[:, None, None] + np.arange(3)[None, :, None]) * np.ones((1, 1, 3), int)
        jj = (3 * J[:, None, None] + np.arange(3)[None, None, :]) * np.ones((1, 3, 1), int)
        r.append(ii.ravel()); c.append(jj.ravel()); v.append(Bk.ravel())
    n_ = np.arange(N)
    add(n_, n_, np.eye(3)[None] - np.einsum("ab,nbc->nac", Kself, Vm))
    tree = cKDTree(X)
    pairs = tree.query_ball_tree(tree, rcut * np.max(a))
    I = np.repeat(np.arange(N), [len(p) for p in pairs]); J = np.concatenate([np.array(p, int) for p in pairs])
    k = I != J; I, J = I[k], J[k]
    K = kd_T(mat, X[I] - X[J], a)
    add(I, J, -np.einsum("pab,pbc->pac", K, Vm[J]))
    L = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(3 * N, 3 * N)).tocsc()
    lu = spla.splu(L)
    out = np.zeros((N, 3, 3))
    for d in range(3):
        rhs = np.zeros((N, 3)); rhs[:, d] = 1.0
        g = lu.solve(rhs.ravel()).reshape(N, 3)
        out[:, :, d] = np.einsum("nab,nb->na", Vm, g) / cell
    return out


if __name__ == "__main__":
    from interact import Matrix, Particle, lattice_effective, lattice_Q
    mat = Matrix(3.5, 0.35, 60e-6, 0.2)
    W = Particle(mat, 411, 0.28, 4.5e-6, 170)
    # infinite simple-cubic array via a 9^3 block: centre particle vs lattice (Maxwell-Garnett) formula
    phi = 0.303; R = (3 * phi / 4 / np.pi) ** (1 / 3)
    g = np.arange(-4, 5); X = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3).astype(float)
    dk = cell_conductivity(mat, W, X, R, (1, 1, 1), rcut=3.0)
    c = np.argmin(np.linalg.norm(X, axis=1))
    _, _, ks = lattice_effective(mat, W, phi, Q=mat.P)
    print("block centre k:", 0.2 + dk[c, 0, 0], " lattice/MG:", ks[0, 0], " dilute:", 0.2 + phi * W.m[0, 0])

"""Effective Young's modulus and Poisson's ratio of glass-sphere/epoxy composites:
non-interacting (first-order Dirac) model, Mori-Tanaka (statistically isotropic limit of the
interacting model) and the interacting model solved on explicit random configurations."""
import sys, numpy as np, time
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), ".."))
from interact import Matrix, Particle
from scipy.spatial import cKDTree

def iso_EN(C):
    """isotropic projection of a Mandel 6x6 stiffness -> (E, nu)."""
    K3 = C[:3, :3].sum() / 3.0                     # 3K
    G2 = (np.trace(C) - C[:3, :3].sum() / 3.0) / 5.0   # 2G
    K, G = K3 / 3, G2 / 2
    return 9 * K * G / (3 * K + G), (3 * K - 2 * G) / (2 * (3 * K + G))

def model_dilute(mat, part, phi):
    return mat.C + phi * part.M

def model_MT(mat, part, phi):
    return mat.C + phi * np.linalg.solve(np.eye(6) - phi * part.M @ mat.P, part.M)

def packing(N, phi, gap, rng, iters=20000):
    """N equal spheres (R = 1) in a periodic cube at volume fraction phi; centre distances >= 2 + gap."""
    L = (N * 4 / 3 * np.pi / phi) ** (1 / 3)
    X = rng.uniform(0, L, (N, 3)); dmin = 2.0 + gap
    for it in range(iters):
        tree = cKDTree(X, boxsize=L)
        pr = tree.query_pairs(dmin, output_type="ndarray")
        if len(pr) == 0:
            return X, L
        d = X[pr[:, 1]] - X[pr[:, 0]]; d -= L * np.round(d / L)
        r = np.linalg.norm(d, axis=1); n = d / r[:, None]
        s = 0.5 * (1.002 * dmin - r)[:, None] * n
        np.add.at(X, pr[:, 0], -s); np.add.at(X, pr[:, 1], s)
        X %= L
    raise RuntimeError("packing did not converge")

def equilibrate(X, L, dmin, rng, sweeps=60, step=0.3):
    """hard-sphere Monte Carlo (centre distance >= dmin) to remove the contact network left by relaxation."""
    N = len(X); acc_tot = 0
    for sw in range(sweeps):
        acc = 0
        for i in rng.permutation(N):
            xn = (X[i] + rng.uniform(-step, step, 3)) % L
            d = X - xn; d -= L * np.round(d / L)
            r2 = np.einsum("ij,ij->i", d, d); r2[i] = np.inf
            if r2.min() >= dmin ** 2:
                X[i] = xn; acc += 1
        step *= np.clip((acc / N) / 0.3, 0.5, 1.5)            # aim at 30% acceptance
        acc_tot += acc
    return X, acc_tot / (sweeps * N)

def cluster_effective(mat, part, X, R=1.0, chunk=200, point=False):
    """Solve the interacting system for a cluster in an infinite matrix under uniform remote strains
    and return the effective stiffness by the Lorentz (Clausius-Mossotti) inversion."""
    N = len(X); V = 4 / 3 * np.pi * R ** 3
    VM = V * part.M
    A = np.zeros((6 * N, 6 * N))
    Rv = np.full(N, 0.0 if point else R)
    for a0 in range(0, N, chunk):
        a1 = min(N, a0 + chunk)
        dx = X[a0:a1, None, :] - X[None, :, :]
        same = np.zeros(dx.shape[:2], bool); same[np.arange(a1 - a0), np.arange(a0, a1)] = True
        dx[same] = 1.0                                           # dummy, removed below
        G = mat.Gbar(dx, np.broadcast_to(Rv[a0:a1, None], dx.shape[:2]), np.broadcast_to(Rv[None, :], dx.shape[:2]))
        K = -np.einsum("abij,jk->abik", G, VM)
        K[same] = 0.0
        A[6 * a0:6 * a1] = K.transpose(0, 2, 1, 3).reshape(6 * (a1 - a0), 6 * N)
    B = np.tile(np.eye(6), (N, 1))                              # unit remote strains (Mandel)
    e = np.linalg.solve(np.eye(6 * N) - A, B)                   # (6N, 6)
    e = e.reshape(N, 6, 6)
    Pn = np.einsum("ij,njk->nik", VM, e)                        # dipoles per particle, per load
    return Pn

def random_effective(mat, part, phi, Nbox, gap, seed, Rs_frac=0.5, point=False):
    rng = np.random.default_rng(seed)
    X, L = packing(Nbox, phi, gap, rng)
    X, random_effective.acc = equilibrate(X, L, 2.0 + gap, rng)
    c = np.full(3, L / 2); Rs = Rs_frac * L
    inside = np.linalg.norm(X - c, axis=1) < Rs
    Xc = X[inside]
    Pn = cluster_effective(mat, part, Xc, point=point)
    gaps = cKDTree(X, boxsize=L).query(Xc, k=2)[0][:, 1] - 2.0
    random_effective.gap_mean = float(gaps.mean())
    Vs = len(Xc) * 4 / 3 * np.pi / phi                         # volume represented by the cluster particles
    phic = phi
    Mc = Pn.sum(0) / Vs                                         # mean dipole density per unit remote strain
    dC = Mc @ np.linalg.inv(np.eye(6) - mat.P @ Mc)
    return mat.C + dC, phic, len(Xc)

if __name__ == "__main__":
    mat = Matrix(3.01, 0.394); part = Particle(mat, 76.0, 0.23)
    for phi in (0.1, 0.3, 0.5):
        print(phi, "dilute", iso_EN(model_dilute(mat, part, phi)), "MT", iso_EN(model_MT(mat, part, phi)))
    # sanity: simple-cubic cluster vs. lattice formula
    from interact import lattice_effective
    phi = 0.3; a = (4 / 3 * np.pi / phi) ** (1 / 3)
    for n in (8, 11, 14):
        g = (np.arange(n) - (n - 1) / 2) * a
        X = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        Rs = n * a / 2; X = X[np.linalg.norm(X, axis=1) < Rs]
        t = time.time(); Pn = cluster_effective(mat, part, X)
        Vs = 4 / 3 * np.pi * Rs ** 3; Mc = Pn.sum(0) / Vs
        C = mat.C + Mc @ np.linalg.inv(np.eye(6) - mat.P @ Mc)
        print("SC cluster N", len(X), "phi_c %.3f" % (len(X) * 4 / 3 * np.pi / Vs), "C11 C12 C44", C[0, 0], C[0, 1], C[3, 3] / 2, "%.1fs" % (time.time() - t))
    Cl, _, _ = lattice_effective(mat, part, phi)
    print("lattice formula  C11 C12 C44", Cl[0, 0], Cl[0, 1], Cl[3, 3] / 2)

"""Spherical pores on SC/BCC/FCC lattices (Kowalczyk-Gajewska et al. 2024): interaction model on
spherical samples cut from the lattice, Lorentz (Clausius-Mossotti) inversion, directional Young's moduli."""
import sys, numpy as np, time
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
from interact import Matrix, Particle, lattice_effective
from smith_model import cluster_effective, model_MT, model_dilute

BASIS = {"RC": [[0, 0, 0]], "BCC": [[0, 0, 0], [.5, .5, .5]],
         "FCC": [[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]}

def lattice_points(kind, Le, Rs):
    n = int(np.ceil(Rs / Le)) + 1
    g = np.arange(-n, n + 1)
    cells = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    X = (cells[:, None, :] + np.array(BASIS[kind])[None]).reshape(-1, 3) * Le
    X = X + 1e-7                                   # break ties on the sample surface
    return X[np.linalg.norm(X, axis=1) < Rs]

def sample_C(mat, part, kind, Dp, Le, Rs):
    X = lattice_points(kind, Le, Rs); R = Dp / 2
    Pn = cluster_effective(mat, part, X, R=R)
    phi = len(BASIS[kind]) * np.pi / 6 * (Dp / Le) ** 3
    Vs = len(X) * 4 / 3 * np.pi * R ** 3 / phi
    Mc = Pn.sum(0) / Vs
    return mat.C + Mc @ np.linalg.inv(np.eye(6) - mat.P @ Mc), len(X), phi

def E_dir(C, n):
    n = np.asarray(n, float); n /= np.linalg.norm(n)
    v = np.array([n[0]**2, n[1]**2, n[2]**2, np.sqrt(2)*n[1]*n[2], np.sqrt(2)*n[0]*n[2], np.sqrt(2)*n[0]*n[1]])
    return 1.0 / (v @ np.linalg.solve(C, v))

if __name__ == "__main__":
    mat = Matrix(2.34, 0.35); pore = Particle(mat, 2.34e-6, 0.3)
    # convergence of the sample radius against the simple-cubic lattice formula
    for Dp in (2.39, 3.39):
        phi = np.pi / 6 * (Dp / 4) ** 3
        Cl, _, _ = lattice_effective(mat, pore, phi)
        print("Dp", Dp, "phi %.3f" % phi, "lattice formula E100 %.4f" % E_dir(Cl, [1, 0, 0]), "E111 %.4f" % E_dir(Cl, [1, 1, 1]))
        for Rs in (16, 20, 25):
            t = time.time(); C, N, _ = sample_C(mat, pore, "RC", Dp, 4.0, Rs)
            print("   Rs", Rs, "N", N, "E100 %.4f E111 %.4f" % (E_dir(C, [1, 0, 0]), E_dir(C, [1, 1, 1])), "%.0fs" % (time.time() - t), flush=True)

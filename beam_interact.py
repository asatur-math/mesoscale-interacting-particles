"""Structural (beam) form of the interacting-dipole model.
Smeared-cell (Lorentz) formulation: every lattice site carries a box cell (ax, ay, az) around the
particle. The beam model supplies the macroscopic strain ebar of the matrix + smeared particles; the
local system adds the difference between explicit dipoles and their smeared cells:
    e_n = ebar_n + Kself P_n + sum_{m != n} Kd(x_n - x_m) P_m
    Kself = (P_hill + J_box)/|cell|,   Kd = -(Gbar - <Gam + R^2/10 LapGam>_cell_m)
Kd decays like r^-5, so a short cut-off suffices (sparse system)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
from interact import Matrix, Particle, sphere_quad
from tensors import IDX

EHAT = lambda nu: np.array([1.0, -nu, -nu, 0, 0, 0])
FHAT = np.array([0.0, 1, 1, 0, 0, 0])


def box_J(mat, R, a, nang=160):
    """int_{box(a) \\ ball(R)} (Gam + R^2/10 LapGam)(y) dy, box centred at 0 with sides a=(ax,ay,az)."""
    xi, wt = sphere_quad(nang)
    rc = np.min(0.5 * np.asarray(a)[None] / np.maximum(np.abs(xi), 1e-300), axis=1)
    f = mat.Gam(xi); h = mat.LapGam(xi)
    return (np.einsum("q,qab->ab", wt * np.log(rc / R), f)
            + R ** 2 / 10 * np.einsum("q,qab->ab", wt * 0.5 * (R ** -2 - rc ** -2), h))


def box_avg_kernel(mat, x, R, a, n=6):
    """<Gam + R^2/10 LapGam>(x - y), y uniform over box(a) centred at 0. x: (k,3)."""
    g, w = np.polynomial.legendre.leggauss(n)
    pts = [0.5 * a_ * g for a_ in a]; wts = [0.5 * w for _ in a]
    Y = np.stack(np.meshgrid(*pts, indexing="ij"), -1).reshape(-1, 3)
    Wt = np.einsum("i,j,k->ijk", *wts).ravel()
    out = np.zeros((len(x), 6, 6))
    for q in range(len(Y)):
        y = x - Y[q]
        out += Wt[q] * (mat.Gam(y) + R ** 2 / 10 * mat.LapGam(y))
    return out


def kd_kernel(mat, dx, R, a):
    """explicit minus smeared interaction, sphere-averaged; dx: (k,3) = x_n - x_m (m != n).
    Evaluated once per distinct separation vector (lattice layouts repeat them)."""
    key = np.round(dx / np.asarray(a).max(), 9)
    u, inv = np.unique(key, axis=0, return_inverse=True)
    return _kd(mat, u * np.asarray(a).max(), R, a)[inv.ravel()]


def _kd(mat, dx, R, a):
    expl = mat.Gbar(dx, np.full(len(dx), R), np.full(len(dx), R))
    dist = np.abs(dx / np.asarray(a)).max(1)
    sm = np.empty_like(expl)
    near = dist <= 2.01
    if near.any():
        sm[near] = box_avg_kernel(mat, dx[near], R, a, n=10)
    if (~near).any():
        sm[~near] = box_avg_kernel(mat, dx[~near], R, a, n=4)
    return -(expl - sm)


class LocalSystem:
    """Particles at X (N,3) (all same type and radius), cell box a; optional periodicity in x
    with period px (images |k|<=kx). Interactions with cut-off rcut (in units of max(a))."""

    def __init__(self, mat, part, X, R, a, px=None, kx=6, rcut=5.0, interact=True, lateral=None):
        self.mat, self.part, self.X, self.R, self.a = mat, part, np.asarray(X, float), R, np.asarray(a, float)
        N = len(X); self.N = N
        self.V = 4 / 3 * np.pi * R ** 3
        cell = np.prod(a)
        Kself = (mat.P + box_J(mat, R, a)) / cell if interact else np.zeros((6, 6))
        if interact and lateral is not None:
            # macroscopic lateral stress-free condition in the smeared cell (beam: sigma_yy = sigma_zz = 0,
            # 'z': only sigma_zz = 0): d(ebar) = -S P/|Y|, S = lateral compliance at fixed eps_xx
            lam_, mu_ = mat.C[0, 1], mat.mu
            S = np.zeros((6, 6))
            if lateral == "yz":
                Cl = np.array([[lam_ + 2 * mu_, lam_], [lam_, lam_ + 2 * mu_]])
                S[1:3, 1:3] = np.linalg.inv(Cl)
            elif lateral == "z":
                S[2, 2] = 1 / (lam_ + 2 * mu_)
            Kself = Kself - S / cell
        rows, cols, vals = [], [], []
        # explicit pairs (with periodic images)
        shifts = [0.0] if px is None else [k * px for k in range(-kx, kx + 1)]
        if interact:
            from scipy.spatial import cKDTree
            rc = rcut * self.a.max()
            for s in shifts:
                Xs = self.X + np.array([s, 0, 0])
                tree = cKDTree(Xs)
                pairs = cKDTree(self.X).query_ball_tree(tree, rc)
                I = np.repeat(np.arange(N), [len(p) for p in pairs]); J = np.concatenate([np.array(p, int) for p in pairs]) if N else np.zeros(0, int)
                keep = ~((I == J) & (s == 0.0))
                I, J = I[keep], J[keep]
                if len(I) == 0:
                    continue
                dx = self.X[I] - Xs[J]
                K = kd_kernel(mat, dx, R, a)
                rows.append(I); cols.append(J); vals.append(K)
        # assemble operator  L = I - K V M  acting on e (6N); part may be one Particle or a list (one per particle)
        if isinstance(part, (list, tuple)):
            Ms = np.stack([p.M for p in part]); self.Ms = Ms
        else:
            Ms = np.broadcast_to(part.M, (N, 6, 6)); self.Ms = Ms
        VMs = self.V * Ms
        VM = VMs[0]
        blocks_r, blocks_c, blocks_v = [], [], []
        def add(I, J, B):
            ii = (6 * I[:, None, None] + np.arange(6)[None, :, None]) * np.ones((1, 1, 6), int)
            jj = (6 * J[:, None, None] + np.arange(6)[None, None, :]) * np.ones((1, 6, 1), int)
            blocks_r.append(ii.ravel()); blocks_c.append(jj.ravel()); blocks_v.append(B.ravel())
        n_ = np.arange(N)
        add(n_, n_, np.eye(6)[None] - np.einsum("ab,nbc->nac", Kself, VMs))
        for I, J, K in zip(rows, cols, vals):
            add(I, J, -np.einsum("pab,pbc->pac", K, VMs[J]))
        self.L = sp.csr_matrix((np.concatenate(blocks_v), (np.concatenate(blocks_r), np.concatenate(blocks_c))), shape=(6 * N, 6 * N))
        # thermal source term: e = ebar - K V T th  -> rhs contribution  -K V T th
        self.KVT_self = Kself @ (self.V * part.T) if not isinstance(part, (list, tuple)) and part.T is not None else None
        self.pairs = list(zip(rows, cols, vals))
        self.lu = spla.splu(self.L.tocsc())

    def solve(self, ebar, th=None):
        """ebar (N,6), th (N,) or None -> P (N,6), e (N,6).
        e_n = ebar_n + Kself V(M e_n - T th_n) + sum_m Kd_nm V(M e_m - T th_m)."""
        rhs = np.array(ebar, dtype=np.result_type(ebar, self.Ms)).copy()
        VT = self.V * self.part.T if th is not None else None
        if th is not None:
            rhs -= th[:, None] * (self.KVT_self)[None]
            for I, J, K in self.pairs:
                np.add.at(rhs, I, -th[J, None] * np.einsum("pab,b->pa", K, VT))
        e = self.lu.solve(rhs.ravel()).reshape(self.N, 6)
        P = self.V * np.einsum("nab,nb->na", self.Ms, e)
        if th is not None:
            P = P - th[:, None] * VT[None]
        return P, e


# ------------------------------------------------------------------ beam section with an x-periodic pattern
def section(mat, part, yz, R, a, interact=True, kx=6, lateral=None):
    """Increments of the section stiffnesses per unit length for particles at (y,z) in one x-period
    of length a[0]: dA (axial), dB (coupling), dD (bending), dNT, dMT (thermal, per unit temperature).
    Matrix strain field of the beam: ebar = (eps0 - z kappa) ehat + alpha_b th (1+nu) fhat."""
    yz = np.asarray(yz, float)
    X = np.c_[np.zeros(len(yz)), yz]
    ls = LocalSystem(mat, part, X, R, a, px=a[0], kx=kx, interact=interact, lateral=lateral)
    eh = EHAT(mat.nu); z = X[:, 2]
    P0, _ = ls.solve(np.tile(eh, (len(X), 1)))
    Pk, _ = ls.solve(-z[:, None] * eh[None])
    Pt, _ = ls.solve(np.tile(mat.alpha * (1 + mat.nu) * FHAT, (len(X), 1)), th=np.ones(len(X)))
    ax = a[0]
    out = dict(dA=(P0 @ eh).sum() / ax, dB=(z * (P0 @ eh)).sum() / ax,
               dD=-(z * (Pk @ eh)).sum() / ax, dNT=-(Pt @ eh).sum() / ax, dMT=-(z * (Pt @ eh)).sum() / ax)
    return out


def beam_yz(levels, ys=(-21, -15, -9, -3, 3, 9, 15, 21), zl=(21.5, 15.5, 9.5, 3.5)):
    """lattice sites of the paper-2 beam cross-section (mm) for a set of filled level pairs."""
    return [(y, s * zl[k]) for k in levels for s in (1, -1) for y in ys]


if __name__ == "__main__":
    import json
    mat = Matrix(3.5, 0.35, 60e-6, 0.2)        # GPa, mm
    mats = {"W": Particle(mat, 411, 0.28, 4.5e-6, 170), "SiC": Particle(mat, 410, 0.14, 4e-6, 120),
            "ZrW2O8": Particle(mat, 88, 0.30, -9e-6, 0.6)}
    b = H = 50.0; R = 2.5; a = (6.25, 6.0, 6.0)
    A0, D0, NT0 = mat.E * b * H, mat.E * b * H ** 3 / 12, mat.E * mat.alpha * b * H
    res = {}
    for name, p in mats.items():
        for lab, lev in [("L1", [0]), ("L2", [0, 1]), ("L4", [0, 1, 2, 3])]:
            yz = beam_yz(lev)
            r = {}
            for mode, it in [("dilute", False), ("interacting", True)]:
                s = section(mat, p, yz, R, a, interact=it)
                r[mode] = dict(A=(A0 + s["dA"]) / A0, D=(D0 + s["dD"]) / D0, NT=(NT0 + s["dNT"]) / NT0)
            res[f"{name}_{lab}"] = r
            print(name, lab, {k: {q: round(v, 4) for q, v in d.items()} for k, d in r.items()}, flush=True)
    json.dump(res, open("section_model.json", "w"), indent=1)

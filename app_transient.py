"""Transient thermoelastic response of a simply supported beam with dense tungsten layers, heated locally
on its top surface: temperature field Theta(x,z,t) and thermal deformation, without and with interactions.

Thermal model: 2D (x,z) finite volumes, y-homogeneous (particles smeared across the width per lattice
column and level), implicit Euler. Cell conductivity from the heat dipoles: non-interacting phi*mhat, or
the smeared-cell interaction system (anisotropic). Heat capacity: exact point capacities (same in both).
Mechanics: quasi-static, statically determinate (N = M = 0 in every section); section stiffnesses and
thermal resultants from the stress dipoles (local system with the particle temperatures)."""
import numpy as np, json, scipy.sparse as sp, scipy.sparse.linalg as spla
from interact import Matrix, Particle
from beam_interact import LocalSystem, EHAT, FHAT
from conduct_interact import cell_conductivity

# ---------------------------------------------------------------- data (SI unless noted)
L, b, H = 1.0, 0.05, 0.05
Eb, nub, ab, kb, rhob, cb = 3.5e9, 0.35, 60e-6, 0.2, 1200.0, 1100.0
rhoW, cW = 19300.0, 134.0
q0, s_q, hconv = 1000.0, 0.08, 10.0                  # heat flux W/m^2 (Gaussian, width s_q), convection
TIMES = [2, 10, 30, 90]                              # minutes (snapshots)
t_end, dt = 90 * 60.0, 15.0
mat = Matrix(3.5, 0.35, 60e-6, 0.2)                 # GPa, mm units for the local problems
W = Particle(mat, 411, 0.28, 4.5e-6, 170)
R, CELL = 2.5, (6.25, 6.0, 6.0)
Vp = 4 / 3 * np.pi * R ** 3; Ycell = np.prod(CELL); phi_c = Vp / Ycell
ZL = np.array([21.5, 15.5, 9.5, 3.5]) * 1e-3

d = json.load(open("designs/beam_W_all.json"))
X = np.array([p[:3] for p in d["particles"]], float); X[:, 1] -= 0.025
NP = len(X)

# ---------------------------------------------------------------- grid
nx, nz = 160, 100
dx, dz = L / nx, H / nz
xc = (np.arange(nx) + 0.5) * dx; zc = -H / 2 + (np.arange(nz) + 0.5) * dz
col = np.minimum((X[:, 0] / dx).astype(int), nx - 1)
lev_side = [(k, s) for k in range(4) for s in (1, -1)]


def band_cells(zl):
    return np.where(np.abs(zc - zl) < 3e-3)[0]


def properties(interact):
    """cell conductivities kxx, kzz (nx,nz) and heat capacity rc (nx,nz)."""
    kxx = np.full((nx, nz), kb); kzz = np.full((nx, nz), kb); rc = np.full((nx, nz), rhob * cb)
    dk = cell_conductivity(mat, W, X * 1e3, R, CELL, interact=interact)   # (NP,3,3), W/(m K) (k in W/mK)
    nsite = 8                                                              # sites across the width
    for n in range(NP):
        zb = band_cells(X[n, 2])
        i = col[n]
        kxx[i, zb] += dk[n, 0, 0] / nsite; kzz[i, zb] += dk[n, 2, 2] / nsite
        rc[i, zb] += phi_c * (rhoW * cW - rhob * cb) / nsite
    return kxx, kzz, rc


def thermal(kxx, kzz, rc):
    N = nx * nz; idx = lambda i, k: i * nz + k
    rows, cols, vals = [], [], []
    diag = rc.ravel() / dt * 1.0
    diag = diag.copy()
    def face(k1, k2, h1, h2):
        return 1.0 / (h1 / (2 * k1) + h2 / (2 * k2))
    # x faces
    kx = face(kxx[:-1], kxx[1:], dx, dx)                   # (nx-1,nz) conductance per unit area
    for i in range(nx - 1):
        a = idx(i, np.arange(nz)); c_ = idx(i + 1, np.arange(nz)); g = kx[i] / dx
        rows += [a, c_, a, c_]; cols += [c_, a, a, c_]; vals += [-g, -g, g, g]
    kz = face(kzz[:, :-1], kzz[:, 1:], dz, dz)
    for k in range(nz - 1):
        a = idx(np.arange(nx), k); c_ = idx(np.arange(nx), k + 1); g = kz[:, k] / dz
        rows += [a, c_, a, c_]; cols += [c_, a, a, c_]; vals += [-g, -g, g, g]
    # convection top and bottom (through half cell)
    for k in (0, nz - 1):
        a = idx(np.arange(nx), k)
        g = 1.0 / (1.0 / hconv + dz / (2 * kzz[:, k])) / dz
        rows.append(a); cols.append(a); vals.append(g)
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    A = (A + sp.diags(diag)).tocsc()
    lu = spla.splu(A)
    f = np.zeros(N); top = idx(np.arange(nx), nz - 1)
    f[top] = q0 * np.exp(-((xc - L / 2) / s_q) ** 2) / dz
    T = np.zeros(N); snaps = {}; hist = []
    nsteps = int(round(t_end / dt))
    for s in range(1, nsteps + 1):
        T = lu.solve(diag * T + f)
        t = s * dt
        hist.append((t, T.reshape(nx, nz)))
        if any(abs(t - 60 * tm) < 1e-6 for tm in TIMES):
            snaps[int(round(t / 60))] = T.reshape(nx, nz).copy()
    return snaps, hist


def interp_T(Tg, pts):
    """bilinear interpolation of the cell field at points (x,z) (m)."""
    fx = np.clip(pts[:, 0] / dx - 0.5, 0, nx - 1.000001); fz = np.clip((pts[:, 1] + H / 2) / dz - 0.5, 0, nz - 1.000001)
    i0 = fx.astype(int); k0 = fz.astype(int); tx = fx - i0; tz = fz - k0
    return ((1 - tx) * (1 - tz) * Tg[i0, k0] + tx * (1 - tz) * Tg[i0 + 1, k0] + (1 - tx) * tz * Tg[i0, k0 + 1] + tx * tz * Tg[i0 + 1, k0 + 1])


class Mech:
    """section response per lattice column; local system shared by all snapshots."""

    def __init__(self, interact):
        self.interact = interact
        self.ls = LocalSystem(mat, W, X * 1e3, R, CELL, interact=interact, rcut=4.0, lateral="yz" if interact else None)
        eh = EHAT(mat.nu); z = X[:, 2] * 1e3; self.eh = eh; self.z = z
        P0, _ = self.ls.solve(np.tile(eh, (NP, 1)))
        Pk, _ = self.ls.solve(-z[:, None] * eh[None])
        # per column (length dx) section stiffness increments, SI: GPa mm^3 -> N m (x1e0), etc.
        self.dA = np.bincount(col, (P0 @ eh) * 1e9 * 1e-9, nx) / dx
        self.dB = np.bincount(col, (z * (P0 @ eh)) * 1e9 * 1e-12, nx) / dx
        self.dD = np.bincount(col, (-z * (Pk @ eh)) * 1e9 * 1e-15, nx) / dx
        self.P0, self.Pk = P0, Pk

    def solve(self, Tg):
        """thermal resultants, (eps0, kappa) per column, deflection and smeared stress for temperature Tg."""
        Th = interp_T(Tg, X[:, [0, 2]])
        Pt, _ = self.ls.solve(np.outer(Th, mat.alpha * (1 + mat.nu) * FHAT), th=Th)
        eh, z = self.eh, self.z
        NTp = np.bincount(col, -(Pt @ eh) * 1e9 * 1e-9, nx) / dx
        MTp = np.bincount(col, -(z * (Pt @ eh)) * 1e9 * 1e-12, nx) / dx
        NT = Eb * ab * b * (Tg.sum(1) * dz) + NTp
        MT = Eb * ab * b * ((Tg * zc[None]).sum(1) * dz) + MTp
        A = Eb * b * H + self.dA; Bc = self.dB; D = Eb * b * H ** 3 / 12 + self.dD
        det = -A * D + Bc * Bc
        # [A -B; B -D][e0; k] = [NT; MT]
        e0 = (-D * NT + Bc * MT) / det; kap = (A * MT - Bc * NT) / det
        # deflection: w'' = kappa, w(0) = w(L) = 0  (trapezoidal double integration)
        xs = np.r_[0, xc, L]; kk = np.r_[kap[0], kap, kap[-1]]
        wp = np.r_[0, np.cumsum(0.5 * (kk[1:] + kk[:-1]) * np.diff(xs))]
        w = np.r_[0, np.cumsum(0.5 * (wp[1:] + wp[:-1]) * np.diff(xs))]
        w = w - xs / L * w[-1]
        # smeared axial stress of the composite: matrix part + particle dipoles per cell
        exx = e0[:, None] - zc[None] * kap[:, None]
        sig = Eb * (exx - ab * Tg)
        e0p, kp = e0[col], kap[col]
        P = e0p[:, None] * self.P0 + (kp * 1e-3)[:, None] * self.Pk + Pt        # kappa per mm in local units
        add = (P @ eh) * 1e9 * 1e-9 / (Ycell * 1e-9)                              # Pa
        for n in range(NP):
            zb = band_cells(X[n, 2])
            sig[col[n], zb] += add[n] / 8
        return dict(w=w, xs=xs, kap=kap, e0=e0, sig=sig, NT=NT, MT=MT, D=D)


if __name__ == "__main__":
    res = {}
    th, me = {}, {}
    for mode, it in [("non-interacting", False), ("interacting", True)]:
        kxx, kzz, rc = properties(it)
        th[mode] = thermal(kxx, kzz, rc) + ((kxx, kzz),)
        me[mode] = Mech(it)
    for mode in th:
        snaps, hist, (kxx, kzz) = th[mode]; mech = me[mode]
        out = {"kxx": kxx.tolist(), "kzz": kzz.tolist()}
        sub = hist[::4]
        hw = [mech.solve(Tg) for (t, Tg) in sub]
        out["hist"] = dict(t=[h[0] for h in sub], wmid=[float(np.interp(L / 2, m["xs"], m["w"])) for m in hw],
                           Tmax=[float(Tg.max()) for (t, Tg) in sub], Tbot=[float(Tg[nx // 2, 0]) for (t, Tg) in sub],
                           Tlay=[float(Tg[nx // 2, band_cells(ZL[0])].mean()) for (t, Tg) in sub],
                           smax=[float(m["sig"].max()) for m in hw], smin=[float(m["sig"].min()) for m in hw])
        out["snaps"] = {}
        for tm, Tg in snaps.items():
            m = mech.solve(Tg)
            out["snaps"][tm] = dict(T=Tg.tolist(), w=m["w"].tolist(), sig=m["sig"].tolist(), kap=m["kap"].tolist())
            print(mode, tm, "min: Tmax %.2f K, T(top layer, mid) %.2f, w_mid %.1f um, sig %.2f..%.2f MPa" %
                  (Tg.max(), Tg[nx // 2, band_cells(ZL[0])].mean(), 1e6 * np.interp(L / 2, m["xs"], m["w"]), m["sig"].min() / 1e6, m["sig"].max() / 1e6), flush=True)
        res[mode] = out
    # attribution at the snapshots: thermal model of one kind, mechanics of the other
    res["hybrid"] = {}
    for tlab, mlab in [("interacting", "non-interacting"), ("non-interacting", "interacting")]:
        r = {}
        for tm, Tg in th[tlab][0].items():
            m = me[mlab].solve(Tg); r[tm] = float(np.interp(L / 2, m["xs"], m["w"]))
        res["hybrid"][f"thermal {tlab}, mechanics {mlab}"] = r
        print("thermal", tlab, "/ mechanics", mlab, {k: round(1e6 * v, 1) for k, v in r.items()})
    res["xc"] = xc.tolist(); res["zc"] = zc.tolist(); res["xs"] = np.r_[0, xc, L].tolist()
    res["design"] = dict(col=col.tolist(), z=X[:, 2].tolist())
    res["params"] = dict(q0=q0, s_q=s_q, h=hconv, dt=dt, nx=nx, nz=nz)
    json.dump(res, open("results/transient.json", "w"))

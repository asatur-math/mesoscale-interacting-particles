"""Resolved FE of one x-period of the particle-filled beam (quarter cross-section, symmetry).
Units mm, GPa. Slice [0,ax]x[0,b/2]x[0,H/2], spheres d=5 at x=ax/2, y in {3,9,15,21}, z in filled levels.
Cases: pure bending (antisymmetry at z=0), axial stretching and constrained heating (symmetry at z=0).
Returns full-section D (bending), A (axial), N_T (thermal force per unit temperature)."""
import numpy as np, gmsh, json, sys, time
from skfem import MeshTet, Basis, ElementTetP2, ElementVector
from skfem.helpers import grad
from fe3d import make_forms, eps_mandel
from cell import amg_solve
from interact import Matrix, Particle

AX, B2, H2, R = 6.25, 25.0, 25.0, 2.5
YS = [3.0, 9.0, 15.0, 21.0]; ZL = [21.5, 15.5, 9.5, 3.5]


def slice_mesh(levels, hmin=0.45, hmax=2.0):
    cen = [(AX / 2, y, ZL[k]) for k in levels for y in YS]
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ
    bx = occ.addBox(0, 0, 0, AX, B2, H2)
    sp = [occ.addSphere(*c, R) for c in cen]
    if sp:
        occ.fragment([(3, bx)], [(3, s) for s in sp])
    occ.synchronize()
    Vs = 4 / 3 * np.pi * R ** 3
    surf = []
    for (dim, tag) in gmsh.model.getEntities(3):
        if abs(occ.getMass(dim, tag) - Vs) < 1e-3 * Vs:
            surf += [t for (_, t) in gmsh.model.getBoundary([(dim, tag)], oriented=False)]
    if surf:
        f1 = gmsh.model.mesh.field.add("Distance"); gmsh.model.mesh.field.setNumbers(f1, "SurfacesList", surf)
        gmsh.model.mesh.field.setNumber(f1, "Sampling", 60)
        f2 = gmsh.model.mesh.field.add("Threshold"); gmsh.model.mesh.field.setNumber(f2, "InField", f1)
        gmsh.model.mesh.field.setNumber(f2, "SizeMin", hmin); gmsh.model.mesh.field.setNumber(f2, "SizeMax", hmax)
        gmsh.model.mesh.field.setNumber(f2, "DistMin", 0.2); gmsh.model.mesh.field.setNumber(f2, "DistMax", 4.0)
        gmsh.model.mesh.field.setAsBackgroundMesh(f2)
        for o in ["Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"]:
            gmsh.option.setNumber(o, 0)
    else:
        gmsh.option.setNumber("Mesh.MeshSizeMax", hmax)
    gmsh.option.setNumber("Mesh.Algorithm3D", 10)
    gmsh.model.mesh.generate(3)
    nt, xyz, _ = gmsh.model.mesh.getNodes(); X = xyz.reshape(-1, 3)
    mp = np.zeros(nt.max() + 1, int); mp[nt] = np.arange(nt.size)
    T, inc = [], []
    for (dim, tag) in gmsh.model.getEntities(3):
        _, _, en = gmsh.model.mesh.getElements(dim, tag)
        t = mp[en[0].reshape(-1, 4)]; T.append(t)
        inc.append(np.full(len(t), abs(occ.getMass(dim, tag) - Vs) < 1e-3 * Vs))
    gmsh.finalize()
    T = np.vstack(T); inc = np.concatenate(inc)
    used = np.unique(T); rm = -np.ones(len(X), int); rm[used] = np.arange(used.size)
    return MeshTet(X[used].T.copy(), rm[T].T.copy()), inc


def complex_solve(A, b, x, D):
    """(KR + i KI) u = b with Dirichlet data: GMRES, AMG of Re(A) on real and imaginary parts."""
    import pyamg, scipy.sparse.linalg as spla
    I = np.setdiff1d(np.arange(A.shape[0]), D)
    rhs = b[I] - A[I][:, D] @ x[D]
    Ar = A[I][:, I].tocsr()
    import scipy.sparse as sps
    Are = sps.csr_matrix((np.ascontiguousarray(Ar.data.real), Ar.indices.copy(), Ar.indptr.copy()), shape=Ar.shape)
    ml = pyamg.smoothed_aggregation_solver(Are, max_coarse=1000)
    Mr = ml.aspreconditioner(cycle="V")
    M = spla.LinearOperator(Ar.shape, matvec=lambda v: Mr(np.ascontiguousarray(v.real)) + 1j * Mr(np.ascontiguousarray(v.imag)), dtype=complex)
    xi, info = spla.gmres(Ar, rhs.astype(complex), M=M, rtol=1e-10, restart=60, maxiter=40)
    r = np.linalg.norm(Ar @ xi - rhs) / np.linalg.norm(rhs)
    print("  gmres info", info, "rel. residual", r, flush=True)
    out = x.astype(complex); out[I] = xi
    return out


def run_ve(mesh, inc, mat, Ci):
    """complex bending stiffness D* (correspondence principle)."""
    e = ElementVector(ElementTetP2())
    full = Basis(mesh, e, intorder=1)
    bm = Basis(mesh, e, elements=np.where(~inc)[0], intorder=2)
    bi = Basis(mesh, e, elements=np.where(inc)[0], intorder=2)
    A = (make_forms(mat.C)[0].assemble(bm) + make_forms(Ci.real)[0].assemble(bi)
         + 1j * make_forms(Ci.imag)[0].assemble(bi)).tocsr()
    dl = full.doflocs; comp = np.zeros(full.N, int)
    for c, idx in enumerate(full.split_indices()):
        comp[idx] = c
    x0 = np.isclose(dl[0], 0); xa = np.isclose(dl[0], AX); y0 = np.isclose(dl[1], 0); z0 = np.isclose(dl[2], 0)
    kap = 1e-3
    D = np.where((x0 & (comp == 0)) | (xa & (comp == 0)) | (y0 & (comp == 1)) | (z0 & ((comp == 0) | (comp == 1))))[0]
    D = np.r_[D, np.where(x0 & y0 & z0 & (comp == 2))[0]]
    x = np.zeros(full.N); m = xa & (comp == 0); x[m] = -kap * AX * dl[2, m]
    u = complex_solve(A, np.zeros(full.N), x, D)
    return complex(4 * (u @ (A @ u)) / (kap ** 2 * AX))


def run(mesh, inc, mat, part):
    e = ElementVector(ElementTetP2())
    full = Basis(mesh, e, intorder=1)
    bm = Basis(mesh, e, elements=np.where(~inc)[0], intorder=2)
    parts = [(bm, mat.C, mat.beta)]
    if inc.any():
        parts.append((Basis(mesh, e, elements=np.where(inc)[0], intorder=2), part.Ci, part.bi))
    A = sum(make_forms(C)[0].assemble(b) for b, C, _ in parts).tocsr()
    dl = full.doflocs; comp = np.zeros(full.N, int)
    for c, idx in enumerate(full.split_indices()):
        comp[idx] = c
    x0 = np.isclose(dl[0], 0); xa = np.isclose(dl[0], AX); y0 = np.isclose(dl[1], 0); z0 = np.isclose(dl[2], 0)
    out = {}

    def sxx_int(u, th=0.0):
        s = 0.0
        for b, C, be in parts:
            E = eps_mandel(grad(b.interpolate(u)))
            sa = sum(C[0, j] * E[j] for j in range(6)) - be[0] * th
            s += (sa * b.dx).sum()
        return s
    # bending: kappa = 1e-3 1/mm
    kap = 1e-3
    D = np.where((x0 & (comp == 0)) | (xa & (comp == 0)) | (y0 & (comp == 1)) | (z0 & ((comp == 0) | (comp == 1))))[0]
    pin = np.where(x0 & y0 & z0 & (comp == 2))[0]
    D = np.r_[D, pin]
    x = np.zeros(full.N); m = xa & (comp == 0); x[m] = -kap * AX * dl[2, m]
    u = amg_solve(A, np.zeros(full.N), x, D)
    out["D"] = 4 * 2 * (0.5 * u @ (A @ u)) / (kap ** 2 * AX)
    # axial
    D = np.where((x0 & (comp == 0)) | (xa & (comp == 0)) | (y0 & (comp == 1)) | (z0 & (comp == 2)))[0]
    x = np.zeros(full.N); m = xa & (comp == 0); x[m] = 1e-3 * AX
    u = amg_solve(A, np.zeros(full.N), x, D)
    out["A"] = 4 * sxx_int(u) / AX / 1e-3
    # constrained heating (theta = 1)
    f = np.zeros(full.N)
    for b, C, be in parts:
        f += make_forms(C, be)[1].assemble(b, theta=1.0)
    u = amg_solve(A, f, np.zeros(full.N), D)
    out["NT"] = -4 * sxx_int(u, 1.0) / AX
    return out


if __name__ == "__main__":
    mat = Matrix(3.5, 0.35, 60e-6, 0.2)
    from tensors import iso_C
    P = {"W": Particle(mat, 411, 0.28, 4.5e-6, 170), "ZrW2O8": Particle(mat, 88, 0.30, -9e-6, 0.6)}
    Cve = iso_C(1.0, 0.45) * (1 + 1j)
    res = json.load(open("fe_slice.json")) if len(sys.argv) > 1 else {}
    for lab, lev in [("plain", []), ("L1", [0]), ("L2", [0, 1]), ("L4", [0, 1, 2, 3])]:
        t = time.time()
        mesh, inc = slice_mesh(lev)
        for name in (["W"] if lab == "plain" else ["W", "ZrW2O8", "VE"]):
            key = f"{name}_{lab}" if lab != "plain" else "plain"
            if key in res:
                continue
            if name == "VE":
                Dc = run_ve(mesh, inc, mat, Cve)
                r = dict(D_re=Dc.real, D_im=Dc.imag)
            else:
                r = run(mesh, inc, mat, P[name])
            r["tets"] = int(mesh.t.shape[1])
            res[key] = r
            print(lab, name, r, f"{time.time()-t:.0f}s", flush=True)
            json.dump(res, open("fe_slice.json", "w"), indent=1)

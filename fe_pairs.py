"""Resolved FE references for interacting particles: pairs and clusters of spheres in a large matrix box.
Units: particle diameter d = 1. Box [-B/2, B/2]^3, affine Dirichlet data (far field), P2 tets, AMG-CG.
Outputs per particle: stress dipole P_n = int_{B_n} (dC eps - dbeta theta) dV  and heat dipole
Q_n = int_{B_n} dkappa grad theta dV."""
import numpy as np, gmsh, json, sys, time
from skfem import MeshTet, Basis, ElementTetP2, ElementVector, BilinearForm, LinearForm
from skfem.helpers import grad, dot
from fe3d import make_forms, eps_mandel
from cell import amg_solve


def box_mesh(centers, R=0.5, B=12.0, hmin=0.07, hmax=1.2, hgap=None):
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ
    b = occ.addBox(-B / 2, -B / 2, -B / 2, B, B, B)
    sp = [occ.addSphere(*c, R) for c in centers]
    occ.fragment([(3, b)], [(3, s) for s in sp]); occ.synchronize()
    Vs = 4 / 3 * np.pi * R ** 3
    surf, vols = [], []
    for (dim, tag) in gmsh.model.getEntities(3):
        if abs(occ.getMass(dim, tag) - Vs) < 1e-3 * Vs:
            surf += [t for (_, t) in gmsh.model.getBoundary([(dim, tag)], oriented=False)]
    f1 = gmsh.model.mesh.field.add("Distance"); gmsh.model.mesh.field.setNumbers(f1, "SurfacesList", surf)
    gmsh.model.mesh.field.setNumber(f1, "Sampling", 60)
    f2 = gmsh.model.mesh.field.add("Threshold"); gmsh.model.mesh.field.setNumber(f2, "InField", f1)
    gmsh.model.mesh.field.setNumber(f2, "SizeMin", hmin); gmsh.model.mesh.field.setNumber(f2, "SizeMax", hmax)
    gmsh.model.mesh.field.setNumber(f2, "DistMin", 0.05); gmsh.model.mesh.field.setNumber(f2, "DistMax", 3.0)
    fields = [f2]
    if hgap is not None:  # extra refinement between close particles
        for a in range(len(centers)):
            for c in range(a + 1, len(centers)):
                ca, cc = np.array(centers[a]), np.array(centers[c])
                if np.linalg.norm(ca - cc) < 1.6:
                    m = 0.5 * (ca + cc)
                    fb = gmsh.model.mesh.field.add("Ball")
                    for k, v in zip(["XCenter", "YCenter", "ZCenter"], m):
                        gmsh.model.mesh.field.setNumber(fb, k, v)
                    gmsh.model.mesh.field.setNumber(fb, "Radius", 0.45); gmsh.model.mesh.field.setNumber(fb, "VIn", hgap)
                    gmsh.model.mesh.field.setNumber(fb, "VOut", hmax)
                    fields.append(fb)
    fm = gmsh.model.mesh.field.add("Min"); gmsh.model.mesh.field.setNumbers(fm, "FieldsList", fields)
    gmsh.model.mesh.field.setAsBackgroundMesh(fm)
    for o in ["Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"]:
        gmsh.option.setNumber(o, 0)
    gmsh.option.setNumber("Mesh.Algorithm3D", 10)
    gmsh.model.mesh.generate(3)
    nt, xyz, _ = gmsh.model.mesh.getNodes(); X = xyz.reshape(-1, 3)
    mp = np.zeros(nt.max() + 1, int); mp[nt] = np.arange(nt.size)
    T, lab = [], []
    for (dim, tag) in gmsh.model.getEntities(3):
        _, _, en = gmsh.model.mesh.getElements(dim, tag)
        t = mp[en[0].reshape(-1, 4)]; T.append(t)
        if abs(occ.getMass(dim, tag) - Vs) < 1e-3 * Vs:
            com = np.array(occ.getCenterOfMass(dim, tag))
            k = int(np.argmin(np.linalg.norm(np.array(centers) - com, axis=1)))
        else:
            k = -1
        lab.append(np.full(len(t), k))
    gmsh.finalize()
    T = np.vstack(T); lab = np.concatenate(lab)
    used = np.unique(T); rm = -np.ones(len(X), int); rm[used] = np.arange(used.size)
    return MeshTet(X[used].T.copy(), rm[T].T.copy()), lab


class Box:
    """One mesh, matrix assembled once; particle material set by set_particle()."""
    def __init__(self, centers, Cb, bb, kb, R=0.5, B=10.0, mesh=None, **kw):
        import gc
        self.centers = np.atleast_2d(centers)
        if mesh is None:
            mesh = box_mesh([tuple(c) for c in self.centers], R=R, B=B, **kw)
        self.mesh, self.lab = mesh
        self.B = B
        self.Cb, self.bb, self.kb = Cb, bb, kb
        e = ElementVector(ElementTetP2())
        self.full = Basis(self.mesh, e, intorder=1)
        self.mat_b = Basis(self.mesh, e, elements=np.where(self.lab < 0)[0], intorder=2)
        self.mat_i = Basis(self.mesh, e, elements=np.where(self.lab >= 0)[0], intorder=2)
        self.Ab = make_forms(Cb)[0].assemble(self.mat_b).tocsr()
        self.lt_b = make_forms(Cb, bb)[1]
        dl = self.full.doflocs
        self.onB = np.where(np.isclose(np.abs(dl).max(0), B / 2))[0]
        comp = np.zeros(self.full.N, int)
        for c, idx in enumerate(self.full.split_indices()):
            comp[idx] = c
        self.comp, self.dl = comp, dl
        self.pb = [Basis(self.mesh, e, elements=np.where(self.lab == k)[0], intorder=2) for k in range(len(self.centers))]
        es = ElementTetP2()
        self.sfull = Basis(self.mesh, es, intorder=1)
        self.spb = [Basis(self.mesh, es, elements=np.where(self.lab == k)[0], intorder=2) for k in range(len(self.centers))]
        self.smat_b = Basis(self.mesh, es, elements=np.where(self.lab < 0)[0], intorder=2)
        self.smat_i = Basis(self.mesh, es, elements=np.where(self.lab >= 0)[0], intorder=2)
        @BilinearForm
        def lap(u, v, w):
            return dot(grad(u), grad(v))
        self.Lb = lap.assemble(self.smat_b).tocsr(); self.Li = lap.assemble(self.smat_i).tocsr()
        gc.collect()

    def set_particle(self, Ci, bi, ki):
        self.Ci, self.bi, self.ki = Ci, bi, ki
        self.A = (self.Ab + make_forms(Ci)[0].assemble(self.mat_i)).tocsr()

    def elastic(self, E0, theta=None, Tfield=None, g0=None):
        """E0: far strain (Mandel). theta: uniform temperature; or Tfield (P2 scalar dof values, from
        conduction with far gradient g0). Boundary data: far strain + free thermal expansion of the matrix."""
        S2 = np.sqrt(2)
        Et = np.array([[E0[0], E0[5] / S2, E0[4] / S2], [E0[5] / S2, E0[1], E0[3] / S2], [E0[4] / S2, E0[3] / S2, E0[2]]])
        dl = self.dl
        u0 = Et @ dl
        ab = self.bb[0] / (self.Cb[0, 0] + 2 * self.Cb[0, 1])
        if theta is not None:
            u0 = u0 + ab * theta * dl
        if Tfield is not None:
            gx = g0 @ dl
            u0 = u0 + ab * (gx * dl - 0.5 * g0[:, None] * (dl ** 2).sum(0))
        x = np.zeros(self.full.N); x[self.onB] = u0[self.comp[self.onB], self.onB]
        f = np.zeros(self.full.N)
        if theta is not None or Tfield is not None:
            for b, sb, be in [(self.mat_b, self.smat_b, self.bb), (self.mat_i, self.smat_i, self.bi)]:
                lt = make_forms(self.Cb, be)[1]
                th = theta if Tfield is None else sb.interpolate(Tfield)
                f += lt.assemble(b, theta=th)
        u = amg_solve(self.A, f, x, self.onB)
        out = []
        dC, db = self.Ci - self.Cb, self.bi - self.bb
        for k, b in enumerate(self.pb):
            E = eps_mandel(grad(b.interpolate(u)))
            P = np.array([sum((dC[a, j] * E[j] * b.dx).sum() for j in range(6)) for a in range(6)])
            if theta is not None:
                P -= db * theta * b.dx.sum()
            if Tfield is not None:
                sb = self.spb[k]
                P -= db * (sb.interpolate(Tfield) * sb.dx).sum()
            out.append(P)
        return np.array(out), u

    def conduction(self, g0):
        A = (self.kb * self.Lb + self.ki * self.Li).tocsr()
        dl = self.sfull.doflocs
        D = np.where(np.isclose(np.abs(dl).max(0), self.B / 2))[0]
        x = np.zeros(self.sfull.N); x[D] = g0 @ dl[:, D]
        T = amg_solve(A, np.zeros(self.sfull.N), x, D)
        Q = []
        for b in self.spb:
            gT = grad(b.interpolate(T))
            Q.append([((self.ki - self.kb) * gT[i] * b.dx).sum() for i in range(3)])
        return np.array(Q), T

    def volumes(self):
        return np.array([b.dx.sum() for b in self.pb])

"""Resolved unit cells for spherical pores on RC/BCC/FCC lattices (cube cell [0,1]^3).
The cube faces are mirror planes of all three lattices, so symmetry conditions are exact for the
uniaxial-strain loadings that give C11, C12 and hence the Young's modulus along the cube edge.
Only the matrix is meshed; the pores are traction-free."""
import sys, os, json, numpy as np, gmsh
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from skfem import MeshTet
from cell import amg_solve
from fe3d import make_forms, eps_mandel
from skfem import Basis, ElementTetP2, ElementVector
from skfem.helpers import grad
from tensors import iso_C

BASIS = {"RC": [[0, 0, 0]], "BCC": [[0, 0, 0], [.5, .5, .5]],
         "FCC": [[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]}

def pore_mesh(kind, r, hmin=0.022, hmax=0.08):
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ
    box = occ.addBox(0, 0, 0, 1, 1, 1)
    sph = []
    for b in BASIS[kind]:
        for s in np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).reshape(3, -1).T:
            c = np.array(b) + s
            if np.all(c > -r) and np.all(c < 1 + r):
                sph.append((3, occ.addSphere(*c, r)))
    cut, _ = occ.intersect(sph, [(3, occ.addBox(0, 0, 0, 1, 1, 1))])
    occ.fragment([(3, box)], cut); occ.synchronize()
    vols = gmsh.model.getEntities(3)
    mass = {t: occ.getMass(3, t) for _, t in vols}
    mtag = max(mass, key=mass.get)                                   # matrix = largest volume
    surf = [t for (_, t) in gmsh.model.getBoundary([(3, t) for t in mass if t != mtag], oriented=False)]
    f1 = gmsh.model.mesh.field.add("Distance"); gmsh.model.mesh.field.setNumbers(f1, "SurfacesList", surf)
    f2 = gmsh.model.mesh.field.add("Threshold"); gmsh.model.mesh.field.setNumber(f2, "InField", f1)
    gmsh.model.mesh.field.setNumber(f2, "SizeMin", hmin); gmsh.model.mesh.field.setNumber(f2, "SizeMax", hmax)
    gmsh.model.mesh.field.setNumber(f2, "DistMin", 0.02); gmsh.model.mesh.field.setNumber(f2, "DistMax", 0.2)
    gmsh.model.mesh.field.setAsBackgroundMesh(f2)
    for o in ["Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"]:
        gmsh.option.setNumber(o, 0)
    gmsh.model.mesh.generate(3)
    nt, xyz, _ = gmsh.model.mesh.getNodes(); X = xyz.reshape(-1, 3)
    mp = np.zeros(nt.max() + 1, int); mp[nt] = np.arange(nt.size)
    T, inc = [], []
    for (dim, tag) in vols:
        if tag != mtag: continue                                     # matrix only
        _, _, en = gmsh.model.mesh.getElements(dim, tag)
        t = mp[en[0].reshape(-1, 4)]; T.append(t); inc.append(np.full(len(t), False))
    gmsh.finalize()
    T = np.vstack(T); inc = np.concatenate(inc)
    used = np.unique(T); rm = -np.ones(len(X), int); rm[used] = np.arange(used.size)
    return MeshTet(X[used].T.copy(), rm[T].T.copy()), inc

def uniaxial(mesh, Cb):
    """symmetry conditions, mean strain e11 = 1: returns the mean stresses S11 = C11*, S22 = C12* and the matrix volume."""
    b = Basis(mesh, ElementVector(ElementTetP2()), intorder=2)
    A = make_forms(Cb)[0].assemble(b).tocsr()
    dl = b.doflocs; comp = np.zeros(b.N, int)
    for c, idx in enumerate(b.split_indices()):
        comp[idx] = c
    on0 = [np.isclose(dl[k], 0) & (comp == k) for k in range(3)]
    on1 = [np.isclose(dl[k], 1) & (comp == k) for k in range(3)]
    D = np.where(on0[0] | on0[1] | on0[2] | on1[0] | on1[1] | on1[2])[0]
    x = np.zeros(b.N); x[np.where(on1[0])[0]] = 1.0
    u = amg_solve(A, np.zeros(b.N), x, D)
    E = eps_mandel(grad(b.interpolate(u)))
    S = [(sum(Cb[a, j] * E[j] for j in range(6)) * b.dx).sum() for a in (0, 1)]
    return S[0], S[1], b.dx.sum()

if __name__ == "__main__":
    Em, nu = 2.34, 0.35
    Cb = iso_C(Em, nu); Ci = iso_C(Em * 1e-6, 0.3)
    cases = [("RC", 1.59), ("RC", 2.04), ("RC", 2.39), ("RC", 2.99), ("RC", 3.39), ("BCC", 1.59), ("BCC", 2.04),
             ("BCC", 2.39), ("BCC", 2.99), ("FCC", 1.59), ("FCC", 2.04), ("FCC", 2.39)]
    if len(sys.argv) > 1:
        cases = [c for c in cases if c[0] == sys.argv[1]]
    res = json.load(open("pores_fe.json")) if os.path.exists("pores_fe.json") else {}
    for kind, Dp in cases:
        key = f"{kind}_{Dp}"
        if key in res: continue
        r = Dp / 4 / 2
        mesh, inc = pore_mesh(kind, r, **({"hmin": 0.03, "hmax": 0.1} if (kind, Dp) == ("FCC", 2.39) else {}))
        C11, C12, vol = uniaxial(mesh, Cb)
        E100 = (C11 - C12) * (C11 + 2 * C12) / (C11 + C12)
        res[key] = dict(kind=kind, Dp=Dp, C11=C11, C12=C12, E100=E100, nel=int(mesh.t.shape[1]), porosity=1 - vol)
        print(key, "elements", mesh.t.shape[1], "porosity %.4f" % (1 - vol), "E100 %.4f" % E100, flush=True)
        json.dump(res, open("pores_fe.json", "w"), indent=1)

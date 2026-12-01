"""FE reference data: pairs (separation, orientation) and clusters. Writes fe_pairs.json."""
import numpy as np, json, time, sys, os
from fe_pairs import Box, box_mesh
from interact import Matrix, Particle
mat = Matrix(3.5, 0.35, 60e-6, 0.2)
MATS = {"W": (411, 0.28, 4.5e-6, 170), "soft": (0.035, 0.45, 60e-6, 0.2), "ZrW2O8": (88, 0.30, -9e-6, 0.6), "Cu": (120, 0.34, 17e-6, 400)}
P = {k: Particle(mat, *v) for k, v in MATS.items()}
out = json.load(open("fe_pairs.json")) if os.path.exists("fe_pairs.json") else {}
e11 = np.r_[1, 0, 0, 0, 0, 0.]


def run(name, centers, hmin=0.07, hgap=0.04):
    if name in out:
        return
    t = time.time()
    bx = Box(centers, mat.C, mat.beta, mat.kappa, B=10.0, hmin=hmin, hgap=hgap)
    rec = dict(centers=np.asarray(centers).tolist(), tets=int(bx.mesh.t.shape[1]))
    for key, case in [("W", "e"), ("soft", "e"), ("ZrW2O8", "th"), ("Cu", "cond")]:
        p = P[key]
        bx.set_particle(p.Ci, p.bi, p.kappa)
        rec["V"] = bx.volumes().tolist()
        if case == "e":
            rec[key] = bx.elastic(e11)[0].tolist()
        elif case == "th":
            rec[key] = bx.elastic(0 * e11, theta=1.0)[0].tolist()
        else:
            g0 = np.r_[1, 0, 0.]
            Q, T = bx.conduction(g0)
            rec["Cu_Q"] = Q.tolist()
            rec["Cu_thermo"] = bx.elastic(0 * e11, Tfield=T, g0=g0)[0].tolist()
    out[name] = rec
    json.dump(out, open("fe_pairs.json", "w"))
    print(name, rec["tets"], f"{time.time()-t:.0f}s", flush=True)


run("single", [[0, 0, 0]])
for s in [1.1, 1.25, 1.5, 2.0, 3.0]:
    for ax, e in [("x", 0), ("z", 2)]:
        c = np.zeros((2, 3)); c[0, e] = -s / 2; c[1, e] = s / 2
        run(f"pair_{ax}_{s}", c)
# clusters: 2x2x2 cubic block at spacing 1.2 ; random cluster of 10 (min distance 1.15)
g = np.array([[i, j, k] for i in (-0.6, 0.6) for j in (-0.6, 0.6) for k in (-0.6, 0.6)])
run("cube8_1.2", g, hmin=0.09, hgap=0.06)
rng = np.random.default_rng(3); pts = []
while len(pts) < 10:
    c = rng.uniform(-1.6, 1.6, 3)
    if all(np.linalg.norm(c - q) > 1.15 for q in pts):
        pts.append(c)
run("random10", np.array(pts), hmin=0.09, hgap=0.06)

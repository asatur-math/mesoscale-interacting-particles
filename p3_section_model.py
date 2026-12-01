import numpy as np, json
from interact import Matrix, Particle
from beam_interact import section, beam_yz
from tensors import iso_C
mat = Matrix(3.5, 0.35, 60e-6, 0.2)
P = {"W": Particle(mat, 411, 0.28, 4.5e-6, 170), "ZrW2O8": Particle(mat, 88, 0.30, -9e-6, 0.6),
     "VE": Particle(mat, 1.0, 0.45, Ci=iso_C(1.0, 0.45) * (1 + 1j))}
b = H = 50.0; R = 2.5; a = (6.25, 6.0, 6.0)
A0, D0, NT0 = mat.E * b * H, mat.E * b * H ** 3 / 12, mat.E * mat.alpha * b * H
res = {}
for name, p in P.items():
    for lab, lev in [("L1", [0]), ("L2", [0, 1]), ("L4", [0, 1, 2, 3])]:
        r = {}
        for mode, it in [("dilute", False), ("interacting", True)]:
            s = section(mat, p, beam_yz(lev), R, a, interact=it, lateral="yz" if it else None)
            r[mode] = dict(A=complex((A0 + s["dA"]) / A0).real, D_re=complex((D0 + s["dD"]) / D0).real,
                           D_im=complex(s["dD"] / D0).imag, NT=complex((NT0 + s["dNT"]) / NT0).real)
        res[f"{name}_{lab}"] = r
        print(name, lab, r, flush=True)
json.dump(res, open("results/section_model.json", "w"), indent=1)

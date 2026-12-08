"""Model curves E(porosity) for RC (edge, diagonal), BCC and FCC (edge) and Mori-Tanaka."""
import json, numpy as np
from pores_model import *
mat = Matrix(2.34, 0.35); pore = Particle(mat, 2.34e-6, 0.3)
out = {}
for kind, dmax in [("RC", 3.5), ("BCC", 3.1), ("FCC", 2.5)]:
    Ds = np.linspace(0.6, dmax, 8)
    rows = []
    for Dp in Ds:
        phi = len(BASIS[kind]) * np.pi / 6 * (Dp / 4) ** 3
        C = lattice_effective(mat, pore, phi)[0] if kind == "RC" else sample_C(mat, pore, kind, Dp, 4.0, 18.0 if kind == "FCC" else 21.0)[0]
        rows.append(dict(Dp=float(Dp), phi=float(phi), E100=float(E_dir(C, [1, 0, 0])), E111=float(E_dir(C, [1, 1, 1]))))
        print(kind, rows[-1], flush=True)
    out[kind] = rows
ph = np.linspace(0, 0.47, 48)
out["MT"] = [dict(phi=float(p), E=float(E_dir(model_MT(mat, pore, p), [1, 0, 0]))) for p in ph]
out["dilute"] = [dict(phi=float(p), E=float(E_dir(model_dilute(mat, pore, p), [1, 0, 0]))) for p in ph]
json.dump(out, open("pores_curves.json", "w"), indent=1)

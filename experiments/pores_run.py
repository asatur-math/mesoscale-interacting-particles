import json, numpy as np, time
from pores_model import *
# measured (Table 3): kind, direction, Dp_actual, porosity %, E GPa, sd
DATA = [("RC","edge",1.59,3.3,2.098,None),("RC","edge",2.04,7.1,1.950,None),("RC","edge",2.39,11.3,1.852,0.073),
        ("RC","edge",2.99,22.2,1.721,0.029),("RC","edge",3.39,32.4,1.103,None),("RC","diag",2.99,22.2,1.372,None),
        ("RC","diag",3.39,32.4,0.922,None),("BCC","edge",1.59,6.7,2.013,None),("BCC","edge",2.04,14.1,1.659,None),
        ("BCC","edge",2.39,22.7,1.428,None),("BCC","edge",2.99,44.4,0.500,0.006),("FCC","edge",1.59,13.4,1.555,None),
        ("FCC","edge",2.04,28.2,1.032,None),("FCC","edge",2.39,45.4,0.562,None)]
E_SOLID = 2.34
mat = Matrix(E_SOLID, 0.35); pore = Particle(mat, E_SOLID * 1e-6, 0.3)
out = []
for kind, d, Dp, por, Eexp, sd in DATA:
    phi = len(BASIS[kind]) * np.pi / 6 * (Dp / 4) ** 3
    n = [1, 0, 0] if d == "edge" else [1, 1, 1]
    if kind == "RC":
        C, _, _ = lattice_effective(mat, pore, phi); N = None
    else:
        t = time.time(); C, N, _ = sample_C(mat, pore, kind, Dp, 4.0, 18.0 if kind == "FCC" else 21.0)
    Ei = E_dir(C, n); Emt = E_dir(model_MT(mat, pore, phi), n); Ed = E_dir(model_dilute(mat, pore, phi), n)
    gap = {"RC": 4.0, "BCC": 4 * np.sqrt(3) / 2, "FCC": 4 * np.sqrt(2) / 2}[kind] - Dp
    out.append(dict(kind=kind, dir=d, Dp=Dp, phi=phi, por_paper=por, E_exp=Eexp, sd=sd, E_int=Ei, E_MT=Emt, E_dil=Ed, wall=gap, N=N))
    print(f"{kind:4s} {d:5s} Dp {Dp:.2f} phi {phi:.3f} ({por}) wall {gap:.2f} mm | exp {Eexp:.3f} int {Ei:.3f} MT {Emt:.3f} dil {Ed:.3f} | err int {100*(Ei/Eexp-1):+.0f}% MT {100*(Emt/Eexp-1):+.0f}%", flush=True)
json.dump(out, open("pores_results.json", "w"), indent=1)

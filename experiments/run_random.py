"""Interaction model on random packings for the glass/epoxy data of Smith (1976).
usage: python run_random.py GAP NBOX SEEDS [EM] [point]
  GAP   minimum surface gap / R (0.05 in the paper), NBOX particles in the periodic cube (1500),
  SEEDS realizations, EM matrix modulus in GPa (3.01 aged, 2.68 fresh), 'point' for point dipoles."""
import json, time, sys
from smith_model import *
gap = float(sys.argv[1]); Nbox = int(sys.argv[2]); seeds = int(sys.argv[3])
Em = float(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "point" else 3.01
point = "point" in sys.argv[4:]
mat = Matrix(Em, 0.394); part = Particle(mat, 76.0, 0.23)
out = []
for phi in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]:
    for s in range(seeds):
        t = time.time()
        C, phic, n = random_effective(mat, part, phi, Nbox, gap, seed=100 + s, point=point)
        E, nu = iso_EN(C)
        out.append(dict(phi=phi, seed=s, N=int(n), E=float(E), nu=float(nu), C=C.tolist(), nn_gap=random_effective.gap_mean))
        print(phi, s, n, "E %.3f nu %.3f" % (E, nu), "%.0fs" % (time.time() - t), flush=True)
pre = "random_" + ("" if Em == 3.01 else f"Em{Em}_")
json.dump(out, open(f"{pre}gap{gap}_N{Nbox}{'_point' if point else ''}.json", "w"))

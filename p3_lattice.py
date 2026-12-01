"""Table: simple-cubic arrays, resolved cells vs dilute, Mori-Tanaka, lattice (point dipoles), lattice (averaged)."""
import numpy as np, json
from interact import *
mat = Matrix(3.5, 0.35, 60e-6, 0.2)
cell = json.load(open("cell_results.json"))
def lattice_Q_point(rho, kmax=8):
    rng = np.arange(-kmax, kmax + 1); K = np.stack(np.meshgrid(rng, rng, rng, indexing="ij"), -1).reshape(-1, 3).astype(float); K = K[np.abs(K).sum(1) > 0]
    near = np.abs(K).max(1) <= 2; ex = mat.Gam(K); sm = np.empty_like(ex)
    sm[near] = cube_avg(mat.Gam, K[near], n=10); sm[~near] = cube_avg(mat.Gam, K[~near], n=4)
    xi, wt = sphere_quad(160); rc = 0.5 / np.abs(xi).max(1)
    return mat.P + np.einsum("q,qab->ab", wt * np.log(rc / rho), mat.Gam(xi)) - (ex - sm).sum(0)
def props(Cs, bs, ks):
    C11, C12 = Cs[0, 0], Cs[0, 1]
    return dict(E=(C11 - C12) * (C11 + 2 * C12) / (C11 + C12), C11=C11, C12=C12, C44=Cs[3, 3] / 2, alpha=bs[0] / (C11 + 2 * C12), kappa=ks[0, 0])
out = {}
for part, phi, args in [("W", 0.303, (411, 0.28, 4.5e-6, 170)), ("SiC", 0.303, (410, 0.14, 4e-6, 120)),
                        ("ZrW2O8", 0.2, (88, 0.30, -9e-6, 0.6)), ("Cu", 0.2, (120, 0.34, 17e-6, 400))]:
    p = Particle(mat, *args); rho = (3 * phi / 4 / np.pi) ** (1 / 3); r = cell[f"{part}_{phi}"]
    Q = lattice_Q(mat, rho, kmax=8); QL = lattice_Q(mat, rho, kmax=8, which="cond")
    rec = dict(FE=dict(E=r["E"], C11=r["C11"], C12=r["C12"], alpha=r["alpha"], kappa=r["kappa"]),
               dilute=props(*lattice_effective(mat, p, phi, Q=0 * mat.P, QL=0 * mat.PL)),
               MT=props(*lattice_effective(mat, p, phi, Q=mat.P, QL=mat.PL)),
               point=props(*lattice_effective(mat, p, phi, Q=lattice_Q_point(rho), QL=QL)),
               lattice=props(*lattice_effective(mat, p, phi, Q=Q, QL=QL)))
    out[f"{part}_{phi}"] = rec
    print(part, {k: (round(v["E"], 3), round(v["alpha"] * 1e6, 2), round(v["kappa"], 4)) for k, v in rec.items()})
json.dump(out, open("results/lattice.json", "w"), indent=1)
Eb, ab, kb = 3.5, 60e-6, 0.2
rows = []
names = {"W": "W", "SiC": "SiC", "ZrW2O8": "ZrW$_2$O$_8$", "Cu": "Cu"}
for key, rec in out.items():
    part, phi = key.split("_"); 
    def cellv(m, q, s):
        v = rec[m][q] / s
        return f"{v:.3f}"
    for q, s, lab in [("E", Eb, "$E^*_{\\rm axis}/E_b$"), ("alpha", ab, "$\\alpha^*/\\alpha_b$"), ("kappa", kb, "$\\kappa^*/\\kappa_b$")]:
        rows.append(f"{names[part] if q=='E' else ''} & {('%.1f' % (100*float(phi))) + '\\%' if q=='E' else ''} & {lab} & " +
                    " & ".join(cellv(m, q, s) for m in ["dilute", "MT", "point", "lattice", "FE"]) + " \\\\")
    rows.append("\\addlinespace")
tab = r"""\begin{table}[h]\centering\small
\caption{Simple-cubic arrays of spheres in epoxy: effective axial Young modulus, thermal expansion and conductivity. Interacting-dipole lattice formula \eqref{eq:lattice} with point kernels and with ball-averaged kernels, against the non-interacting (dilute) model, Mori--Tanaka and resolved unit cells (FE).}\label{tab:lattice}
\begin{tabular}{llcccccc}\toprule
particles & $\varphi$ & & dilute & Mori--Tanaka & point dipoles & averaged (this work) & FE \\\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule\end{tabular}\end{table}"""
open("tables/tab_lattice.tex", "w").write(tab)

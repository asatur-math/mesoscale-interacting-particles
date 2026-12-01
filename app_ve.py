"""Viscoelastic + SiC particle designs of Paper 2 (train of 8 loads) re-evaluated with interacting dipoles.
Complex local system (correspondence principle), modal strain-energy loss factors."""
import numpy as np, json
from scipy.linalg import eigh
import beam_opt as B
import beam_ve as BV
from interact import Matrix, Particle
from beam_interact import LocalSystem, EHAT
from tensors import iso_C

mat = Matrix(3.5, 0.35, 60e-6, 0.2)
SiC = Particle(mat, 410, 0.14, 4e-6, 120)
VE = Particle(mat, 1.0, 0.45, Ci=iso_C(1.0, 0.45) * (1 + 1j))
RHO = {"SiC": 3210.0, "VE": 1100.0}
R, CELL = 2.5, (6.25, 6.0, 6.0)


def load(name):
    d = json.load(open(f"designs/{name}.json"))
    X = np.array([p[:3] for p in d["particles"]], float); X[:, 1] -= 0.025
    return X, [p[3] for p in d["particles"]]


def evaluate(X, types, interact):
    parts = [SiC if t == "SiC" else VE for t in types]
    Xmm = X * 1e3; z = Xmm[:, 2]; eh = EHAT(mat.nu)
    ls = LocalSystem(mat, parts, Xmm, R, CELL, interact=interact, rcut=4.0, lateral="yz" if interact else None)
    Pk, _ = ls.solve(-z[:, None] * eh[None])
    sD = -z * (Pk @ eh) * 1e-6                              # complex, N m^3
    rho = np.array([RHO[t] for t in types])
    Sx = np.sin(np.outer(X[:, 0], B.kk) * np.pi / B.L); S2x = -(B.kk * np.pi / B.L) ** 2 * Sx
    Mm = B.M0 + ((rho - B.rhob) * B.Vp * Sx.T) @ Sx
    KR = B.K0 + (S2x * sD.real[:, None]).T @ S2x
    KI = (S2x * sD.imag[:, None]).T @ S2x
    lam, V = eigh(KR, Mm); V = V[:, :B.nmod]
    eta = np.einsum("km,kl,lm->m", V, KI, V) / lam[:B.nmod]
    om = np.sqrt(lam[:B.nmod]); zt = B.zeta + eta / 2
    sp = np.linspace(0.3, 0.7, 21) * B.vcr0
    J = BV.daf_train(om, V, zt, sp)
    return dict(J=float(J.max()), f1=float(om[0] / 2 / np.pi), zeta1=float(zt[0]), daf=J.tolist())


if __name__ == "__main__":
    out = {}
    for name in ["beam_SiC_VE_train", "beam_VE_train", "beam_SiC_train"]:
        X, types = load(name)
        out[name] = {m: evaluate(X, types, it) for m, it in [("dilute", False), ("interacting", True)]}
        print(name, {m: {k: round(v, 4) for k, v in r.items() if k != "daf"} for m, r in out[name].items()}, flush=True)
    json.dump(out, open("app_ve.json", "w"), indent=1)

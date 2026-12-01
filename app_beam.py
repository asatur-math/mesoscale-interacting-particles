"""Applications on the Paper-2 beam (L = 1 m, 50 x 50 mm epoxy, d = 5 mm particles).
(1) Linear: worst-case DAF of the optimal designs with interacting dipoles (discrete particles).
(2) von Karman beam with immovable ends: backbone (single-mode Galerkin) and thermal buckling /
    postbuckling under a uniform temperature rise (exact within the Galerkin basis for symmetric designs).
Per-particle stiffness coefficients from the local (smeared-cell) system with all particles of the beam."""
import numpy as np, json, sys
from scipy.linalg import eigh
import beam_opt as B
from interact import Matrix, Particle
from beam_interact import LocalSystem, EHAT, FHAT

mat = Matrix(3.5, 0.35, 60e-6, 0.2)                    # GPa, mm (local problems)
PART = {"W": (Particle(mat, 411, 0.28, 4.5e-6, 170), 19300.0), "SiC": (Particle(mat, 410, 0.14, 4e-6, 120), 3210.0),
        "ZrW2O8": (Particle(mat, 88, 0.30, -9e-6, 0.6), 5090.0)}
R, CELL = 2.5, (6.25, 6.0, 6.0)
Eb, alb, nub = 3.5e9, 60e-6, 0.35
A0, D0 = Eb * B.A, Eb * B.I0


def load(name):
    d = json.load(open(f"designs/{name}.json"))
    X = np.array([p[:3] for p in d["particles"]], float)
    X[:, 1] -= 0.025                                    # y from the centre line
    return X


def coefficients(X, part, interact=True):
    """per-particle s_D (N m^2 * m), s_A (N * m), s_T (N/K * m): contributions to the integrals
    int D w''^2, int A eps^2, int N_T ... (sum over particles replaces the cell smearing)."""
    Xmm = X * 1e3
    ls = LocalSystem(mat, part, Xmm, R, CELL, px=None, interact=interact, rcut=4.0, lateral="yz" if interact else None)
    eh = EHAT(mat.nu); z = Xmm[:, 2]; N = len(X)
    Pk, _ = ls.solve(-z[:, None] * eh[None])
    P0, _ = ls.solve(np.tile(eh, (N, 1)))
    Pt, _ = ls.solve(np.tile(mat.alpha * (1 + mat.nu) * FHAT, (N, 1)), th=np.ones(N))
    sD = -z * (Pk @ eh) * 1e9 * 1e-15                   # GPa mm^5 -> N m^3   (energy/kappa^2 per particle)
    sA = (P0 @ eh) * 1e9 * 1e-9                         # GPa mm^3 -> N m
    sT = -(Pt @ eh) * 1e9 * 1e-9                        # thermal force * length per K
    return sD, sA, sT


def beam_matrices(X=None, rho=None, sD=None):
    Mm, Kk = B.M0.copy(), B.K0.copy()
    if X is not None:
        Sx = np.sin(np.outer(X[:, 0], B.kk) * np.pi / B.L); S2x = -(B.kk * np.pi / B.L) ** 2 * Sx
        Mm += (rho - B.rhob) * B.Vp * Sx.T @ Sx
        Kk += (S2x * sD[:, None]).T @ S2x
    return Mm, Kk


def axial(X=None, sA=None, sT=None, ncell=200):
    """c_A = int dx / A(x), c_T = int N_T/A dx (per K), smearing particle contributions over x-cells."""
    xe = np.linspace(0, B.L, ncell + 1); h = B.L / ncell
    A = np.full(ncell, A0); NT = np.full(ncell, Eb * alb * B.A)
    if X is not None:
        ic = np.minimum((X[:, 0] / h).astype(int), ncell - 1)
        np.add.at(A, ic, sA / h); np.add.at(NT, ic, sT / h)
    return (h / A).sum(), (h * NT / A).sum()


def vk(Mm, Kk, cA, cT, amps):
    lam, V = eigh(Kk, Mm); om1 = np.sqrt(lam[0]); v = V[:, 0]
    k = B.kk * np.pi / B.L
    G = np.diag(k ** 2 * B.L / 2)                        # int S_i' S_j' dx (sines)
    g1 = v @ G @ v
    xs = np.linspace(0, B.L, 401); phi = np.sin(np.outer(xs, B.kk) * np.pi / B.L) @ v; pm = np.abs(phi).max()
    c3 = g1 ** 2 / (2 * cA)
    q = amps / pm
    ratio = np.sqrt(1 + 3 * c3 * q ** 2 / (4 * lam[0]))
    # thermal buckling: K q = lambda G q, lowest
    lb, Vb = eigh(Kk, G); vb = Vb[:, 0]
    phib = np.sin(np.outer(xs, B.kk) * np.pi / B.L) @ vb; pb = np.abs(phib).max()
    gb = vb @ G @ vb
    dTcr = lb[0] * cA / cT                                # N_cr = lambda; N = -cT th / cA
    return dict(f1=om1 / 2 / np.pi, ratio=ratio, dTcr=dTcr, lam_b=lb[0], gb=gb, pb=pb, cA=cA, cT=cT)


def postbuckling(r, th):
    """w_max(theta) for theta > dTcr (exact for symmetric designs within the Galerkin basis)."""
    a2 = 2 * (r["cT"] * th - r["cA"] * r["lam_b"]) / r["gb"]
    return np.sqrt(np.maximum(a2, 0)) * r["pb"]


if __name__ == "__main__":
    out = {}
    sp = np.linspace(0.05, 1.6, 32) * B.vcr0
    amps = np.linspace(0, 2.0, 41) * B.H
    ths = np.linspace(0, 80, 81)
    Mm, Kk = beam_matrices(); cA, cT = axial()
    lam, V = eigh(Kk, Mm)
    r = vk(Mm, Kk, cA, cT, amps)
    out["plain"] = dict(J=float(B.daf(np.sqrt(lam[:B.nmod]), V[:, :B.nmod], sp).max()), f1=r["f1"],
                        ratio=r["ratio"].tolist(), dTcr=r["dTcr"], wpb=postbuckling(r, ths).tolist())
    print("plain", out["plain"]["J"], r["f1"], r["dTcr"], flush=True)
    cases = [("beam_W_all", "W", "W"), ("beam_SiC_all", "SiC", "SiC"), ("beam_W_all", "ZrW2O8", "ZrW_at_W_all")]
    for design, pname, lab in cases:
        X = load(design); part, rho = PART[pname]
        rec = {}
        for mode, it in [("dilute", False), ("interacting", True)]:
            sD, sA, sT = coefficients(X, part, interact=it)
            Mm, Kk = beam_matrices(X, rho, sD); cA, cT = axial(X, sA, sT)
            lam, V = eigh(Kk, Mm)
            J = float(B.daf(np.sqrt(lam[:B.nmod]), V[:, :B.nmod], sp).max())
            r = vk(Mm, Kk, cA, cT, amps)
            rec[mode] = dict(J=J, f1=r["f1"], ratio=r["ratio"].tolist(), dTcr=r["dTcr"], wpb=postbuckling(r, ths).tolist(),
                             EA_mean=B.L / cA / A0, sD_sum=float(sD.sum()), daf_sweep=B.daf(np.sqrt(lam[:B.nmod]), V[:, :B.nmod], sp).tolist())
            print(lab, mode, "J", round(J, 4), "f1", round(r["f1"], 2), "dTcr", round(r["dTcr"], 2),
                  "NL ratio at a=H", round(float(np.interp(B.H, amps, r["ratio"])), 4), "EA/EA0", round(B.L / cA / A0, 4), flush=True)
        out[lab] = rec
    out["amps_over_H"] = (amps / B.H).tolist(); out["theta"] = ths.tolist(); out["speeds"] = (sp / B.vcr0).tolist()
    json.dump(out, open("app_beam.json", "w"), indent=1)

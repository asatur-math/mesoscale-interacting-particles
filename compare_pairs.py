"""Compare the interaction models (dilute / point dipoles / ball-averaged) with resolved FE for pairs and
clusters. Ratios to the single-particle FE result cancel box and discretisation effects."""
import numpy as np, json
from interact import Matrix, Particle, solve_cluster
mat = Matrix(3.5, 0.35, 60e-6, 0.2)
MATS = {"W": (411, 0.28, 4.5e-6, 170), "soft": (0.035, 0.45, 60e-6, 0.2), "ZrW2O8": (88, 0.30, -9e-6, 0.6), "Cu": (120, 0.34, 17e-6, 400)}
P = {k: Particle(mat, *v) for k, v in MATS.items()}
fe = json.load(open("fe_pairs.json"))
e11 = np.r_[1, 0, 0, 0, 0, 0.]
ab = mat.alpha
ones = np.r_[1, 1, 1, 0, 0, 0.]


def model(case, X, mode):
    N = len(X); R = np.full(N, 0.5)
    if case in ("W", "soft"):
        r = solve_cluster(mat, X, R, [P[case]] * N, lambda X: np.tile(e11, (len(X), 1)), mode=mode, thermal=False)
        return r["P"]
    if case == "ZrW2O8":
        r = solve_cluster(mat, X, R, [P[case]] * N, lambda X: np.tile(ab * ones, (len(X), 1)), th0=lambda X: np.ones(len(X)), mode=mode)
        return r["P"]
    if case == "Cu_Q":
        r = solve_cluster(mat, X, R, [P["Cu"]] * N, lambda X: np.zeros((len(X), 6)), g0=lambda X: np.tile([1, 0, 0.], (len(X), 1)), mode=mode)
        return r["Q"]
    if case == "Cu_thermo":
        # far field: theta0 = x, matrix free expansion: eps0 = alpha_b x I
        r = solve_cluster(mat, X, R, [P["Cu"]] * N, lambda X: ab * X[:, :1] * ones[None], th0=lambda X: X[:, 0],
                          g0=lambda X: np.tile([1, 0, 0.], (len(X), 1)), mode=mode)
        return r["P"]


def scalar(case, v):
    v = np.atleast_2d(v)
    if case in ("W", "soft"):
        return v[:, 0]
    if case == "ZrW2O8":
        return v[:, :3].sum(1)
    if case == "Cu_Q":
        return v[:, 0]
    if case == "Cu_thermo":
        return v[:, :3].sum(1)


rows = {}
single = fe["single"]
for name, rec in fe.items():
    if name == "single":
        continue
    X = np.array(rec["centers"], float)
    out = {}
    for case in ["W", "soft", "ZrW2O8", "Cu_Q"]:
        f_single = scalar(case, single[case])[0]
        fe_r = scalar(case, rec[case]) / f_single                      # FE interaction ratio per particle
        m_dil = scalar(case, model(case, X, "none"))
        res = {"FE": fe_r.tolist()}
        for mode in ["point", "avg"]:
            res[mode] = (scalar(case, model(case, X, mode)) / m_dil).tolist()
        out[case] = res
    # coupled thermoelastic (gradient): compare deviation from the dilute prediction, scaled by |dilute|
    dil = scalar("Cu_thermo", model("Cu_thermo", X, "none"))
    Vfe = np.array(rec["V"]); Vm = np.pi / 6
    fe_v = scalar("Cu_thermo", rec["Cu_thermo"]) * Vm / Vfe
    res = {"FE": (fe_v / dil).tolist()}
    for mode in ["point", "avg"]:
        res[mode] = (scalar("Cu_thermo", model("Cu_thermo", X, mode)) / dil).tolist()
    out["Cu_thermo"] = res
    rows[name] = out
json.dump(rows, open("compare_pairs.json", "w"), indent=1)
for name, out in rows.items():
    print(name, " | ".join(f"{c}: FE {np.mean(o['FE']):.4f} pt {np.mean(o['point']):.4f} avg {np.mean(o['avg']):.4f}" for c, o in out.items()))

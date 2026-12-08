import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from smith_model import Matrix, Particle, iso_EN, model_dilute, model_MT
from smith_data import TABLE1, TABLE2
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.titlesize": 9, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False})
runs = {3.01: json.load(open("random_gap0.05_N1500.json")), 2.68: json.load(open("random_Em2.68_gap0.05_N1500.json"))}
pts = json.load(open("random_gap0.05_N1500_point.json"))
ph = np.linspace(0, 0.5, 101)
res = {}
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
for k, (Em, tab, title) in enumerate([(3.01, TABLE2, "(a) aged, 200 days"), (2.68, TABLE1, "(b) fresh, 1-2 weeks")]):
    mat = Matrix(Em, 0.394); part = Particle(mat, 76.0, 0.23)
    Ed = np.array([iso_EN(model_dilute(mat, part, p)) for p in ph]); Emt = np.array([iso_EN(model_MT(mat, part, p)) for p in ph])
    r = runs[Em]; phis = sorted(set(d["phi"] for d in r))
    Er = np.array([np.mean([d["E"] for d in r if d["phi"] == p]) for p in phis]); nur = np.array([np.mean([d["nu"] for d in r if d["phi"] == p]) for p in phis])
    phis = np.r_[0.0, phis]; Er = np.r_[Em, Er]; nur = np.r_[0.394, nur]
    a = axs[k]
    a.plot(ph, Ed[:, 0], color="C1", lw=1.4, ls="--", label="non-interacting")
    a.plot(ph, Emt[:, 0], color="0.5", lw=1.0, ls=":", label="Mori–Tanaka")
    a.plot(phis, Er, color="C0", lw=1.6, label="interacting, random")
    T = np.array(tab)
    a.errorbar(T[:, 0], T[:, 1], yerr=T[:, 2], fmt="o", ms=3.5, color="k", mfc="w", capsize=1.5, lw=0.7, label="experiment")
    a.set_title(title); a.set_xlabel(r"volume fraction $\varphi$"); a.set_xlim(0, 0.52)
    if k == 0: a.set_ylabel("Young's modulus, GPa"); a.legend(frameon=False, loc="upper left")
    # errors
    m = T[:, 0] > 0
    f = lambda xs, ys: np.interp(T[m, 0], xs, ys)
    pred = {"dilute": f(ph, Ed[:, 0]), "MT": f(ph, Emt[:, 0]), "interacting": f(phis, Er)}
    res[title] = {}
    for name, p in pred.items():
        rel = (p - T[m, 1]) / T[m, 1]
        lo = T[m, 0] <= 0.36
        res[title][name] = dict(rms_le035=float(np.sqrt(np.mean(rel[lo] ** 2))), max_le035=float(np.abs(rel[lo]).max()),
                                rel_hi={f"{x:.3f}": round(float(v), 3) for x, v in zip(T[m, 0][~lo], rel[~lo])})
    # Poisson
    axs[2].plot(ph, Ed[:, 1], color="C1", lw=1.4, ls="--") if k == 0 else None
    axs[2].plot(phis, nur, color="C0", lw=1.6) if k == 0 else None
    axs[2].plot(T[:, 0], T[:, 3], "o" if k == 0 else "s", ms=3.2, color="k", mfc="w" if k == 0 else "0.6", label=["aged", "fresh"][k])
axs[2].set_title(r"(c) Poisson's ratio"); axs[2].set_xlabel(r"volume fraction $\varphi$"); axs[2].legend(frameon=False, loc="lower left"); axs[2].set_xlim(0, 0.52)
fig.tight_layout(); fig.savefig("../figures/experiments_smith.pdf")
json.dump(res, open("smith_errors.json", "w"), indent=1); print(json.dumps(res, indent=1))
print("point dipoles", [(d["phi"], round(d["E"], 2)) for d in pts])
print("nn gaps", [(d["phi"], round(d["nn_gap"], 3)) for d in runs[3.01] if d["seed"] == 0] if "nn_gap" in runs[3.01][0] else "n/a")

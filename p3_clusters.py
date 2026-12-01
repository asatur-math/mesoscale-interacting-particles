import numpy as np, json, io, contextlib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
with contextlib.redirect_stdout(io.StringIO()):
    from compare_pairs import model, scalar, fe
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.titlesize": 9, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False})
single = fe["single"]; out = {}
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
for k, (case, title) in enumerate([("W", "tungsten, $P_{11}$"), ("soft", "soft particle, $P_{11}$"), ("Cu_Q", "copper, $Q_1$")]):
    a = axs[k]; lo, hi = 1, 1
    for name, mk in [("cube8_1.2", "s"), ("random10", "o")]:
        rec = fe[name]; X = np.array(rec["centers"])
        F = scalar(case, rec[case]) / scalar(case, single[case])[0]
        d = scalar(case, model(case, X, "none"))
        pt = scalar(case, model(case, X, "point")) / d; av = scalar(case, model(case, X, "avg")) / d
        a.plot(F, pt, mk, mfc="none", color="C1", ms=4); a.plot(F, av, mk, color="C0", ms=3.5)
        lo = min(lo, F.min(), pt.min(), av.min()); hi = max(hi, F.max(), pt.max(), av.max())
        out[f"{name}_{case}"] = dict(FE=F.tolist(), point=pt.tolist(), avg=av.tolist(),
                                     err_avg=float(np.abs(av - F).max()), err_pt=float(np.abs(pt - F).max()), err_dil=float(np.abs(1 - F).max()))
    a.plot([lo, hi], [lo, hi], "k-", lw=0.6); a.set_title(title); a.set_xlabel("FE (normalised)")
    if k == 0: a.set_ylabel("model (normalised)")
axs[0].plot([], [], "s", color="k", mfc="none", label="2x2x2 block"); axs[0].plot([], [], "o", color="k", mfc="none", label="random 10")
axs[0].plot([], [], "o", color="C1", mfc="none", label="point dipoles"); axs[0].plot([], [], "o", color="C0", label="averaged")
axs[0].legend(frameon=False)
fig.tight_layout(); fig.savefig("figures/clusters.pdf")
json.dump(out, open("results/clusters.json", "w"), indent=1)
for k, v in out.items():
    print(k, "max|err| dilute %.3f point %.3f avg %.3f" % (v["err_dil"], v["err_pt"], v["err_avg"]), "FE range", round(min(v["FE"]), 3), round(max(v["FE"]), 3))
X = np.array(fe["random10"]["centers"]); from scipy.spatial.distance import pdist; print("random10 min dist", pdist(X).min())

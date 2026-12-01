import numpy as np, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from compare_pairs import model, scalar, fe, mat, P
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.titlesize": 9, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False})
ss = np.linspace(1.05, 3.2, 44)
def curve(case, ax_, mode):
    e = {"x": 0, "z": 2}[ax_]; out = []
    for s in ss:
        X = np.zeros((2, 3)); X[0, e] = -s / 2; X[1, e] = s / 2
        if case == "Cu_thermo":
            out.append(scalar(case, model(case, X, mode))[1] / scalar(case, model(case, X, "none"))[1])
        else:
            out.append(scalar(case, model(case, X, mode))[0] / scalar(case, model(case, X, "none"))[0])
    return np.array(out)
def fe_pts(case, ax_):
    S, Y = [], []
    single = fe["single"]
    for name, rec in fe.items():
        if not name.startswith(f"pair_{ax_}_"):
            continue
        s = float(name.split("_")[2]); X = np.array(rec["centers"])
        if case == "Cu_thermo":
            Vfe = np.array(rec["V"]); v = scalar(case, rec[case]) * (np.pi / 6) / Vfe
            Y.append(v[1] / scalar(case, model(case, X, "none"))[1])
        else:
            Y.append(scalar(case, rec[case])[0] / scalar(case, single[case])[0])
        S.append(s)
    o = np.argsort(S); return np.array(S)[o], np.array(Y)[o]
panels = [("W", "(a) tungsten, $\\varepsilon^0_{11}$: $P_{11}$"), ("soft", "(b) soft particle ($E_i=E_b/100$): $P_{11}$"),
          ("Cu_Q", "(c) copper, $\\nabla\\Theta^0=\\mathbf{e}_1$: heat dipole $Q_1$"), ("ZrW2O8", "(d) ZrW$_2$O$_8$, uniform heating: tr $\\mathbf{P}$"),
          ("Cu_thermo", "(e) copper, $\\Theta^0=x_1$: tr $\\mathbf{P}$ (coupled)")]
fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.8)); axs = axs.ravel()
data = {}
for k, (case, title) in enumerate(panels):
    a = axs[k]
    for ax_, c in [("x", "C0"), ("z", "C3")]:
        if case == "Cu_thermo" and ax_ == "z":
            continue
        pt, av = curve(case, ax_, "point"), curve(case, ax_, "avg")
        S, Y = fe_pts(case, ax_)
        a.plot(ss, pt, ":", color=c, lw=1.1); a.plot(ss, av, "-", color=c, lw=1.2)
        a.plot(S, Y, "o", color=c, ms=3.5, label=f"pair along $x_{1 if ax_=='x' else 3}$")
        data[f"{case}_{ax_}"] = dict(s=S.tolist(), FE=Y.tolist())
    a.axhline(1, color="0.6", lw=0.6)
    a.set_title(title, fontsize=8); a.set_xlabel("centre distance $r/d$")
    if k % 3 == 0:
        a.set_ylabel("dipole / non-interacting")
axs[0].plot([], [], "k:", label="point dipoles"); axs[0].plot([], [], "k-", label="averaged kernels"); axs[0].plot([], [], "ko", ms=3.5, label="FE")
axs[0].legend(frameon=False)
axs[5].axis("off")
fig.tight_layout(); fig.savefig("figures/pairs.pdf")
json.dump(data, open("results/pairs_fe.json", "w"), indent=1)
print("ok")

import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "font.family": "serif", "legend.fontsize": 7, "axes.titlesize": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
cur = json.load(open("pores_curves.json")); res = json.load(open("pores_results.json")); fe = json.load(open("pores_fe.json"))
col = {"RC": "C0", "BCC": "C2", "FCC": "C3"}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
a = axs[0]
mt = cur["MT"]; a.plot([d["phi"] for d in mt], [d["E"] for d in mt], color="0.5", ls=":", lw=1.2, label="Mori–Tanaka (all)")
for k in ("RC", "BCC", "FCC"):
    c = cur[k]; a.plot([d["phi"] for d in c], [d["E100"] for d in c], color=col[k], lw=1.5, label=f"interacting, {k}")
    f = [v for v in fe.values() if v["kind"] == k]
    a.plot([v["porosity"] for v in f], [v["E100"] for v in f], "x", color=col[k], ms=5, mew=1.0)
    e = [r for r in res if r["kind"] == k and r["dir"] == "edge"]
    a.plot([r["phi"] for r in e], [r["E_exp"] for r in e], "o", color=col[k], mfc="w", ms=4.5, mew=1.0)
a.plot([], [], "x", color="k", label="resolved FE"); a.plot([], [], "o", color="k", mfc="w", label="experiment")
a.set_xlabel("porosity"); a.set_ylabel("Young's modulus along the edge, GPa"); a.set_title("(a) cube-edge loading"); a.set_xlim(0, 0.5); a.set_ylim(0, 2.5)
a.legend(frameon=False, loc="lower left")
b = axs[1]
c = cur["RC"]
b.plot([d["phi"] for d in c], [d["E100"] for d in c], color="C0", lw=1.5, label="interacting, edge")
b.plot([d["phi"] for d in c], [d["E111"] for d in c], color="C0", lw=1.5, ls="--", label="interacting, diagonal")
b.plot([d["phi"] for d in mt], [d["E"] for d in mt], color="0.5", ls=":", lw=1.2, label="Mori–Tanaka (both)")
for dname, m in (("edge", "o"), ("diag", "s")):
    e = [r for r in res if r["kind"] == "RC" and r["dir"] == dname and r["phi"] > 0.2]
    b.plot([r["phi"] for r in e], [r["E_exp"] for r in e], m, color="C0", mfc="w", ms=4.5, mew=1.0, label=f"experiment, {'edge' if dname == 'edge' else 'diagonal'}")
b.set_xlabel("porosity"); b.set_title("(b) simple cubic: edge and diagonal"); b.set_xlim(0, 0.35); b.set_ylim(0, 2.5)
b.legend(frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig("../figures/experiments_pores.pdf"); fig.savefig("/tmp/pores.png", dpi=150)

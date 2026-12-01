import numpy as np, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import eigh
import beam_opt as B, beam_ve as BV
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.titlesize": 9, "legend.fontsize": 7.5})
A = json.load(open("app_beam.json")); V = json.load(open("app_ve.json"))
fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.0))
sp = np.array(A["speeds"])
a = ax[0, 0]
a.plot(sp, B.daf(*[np.sqrt(eigh(B.K0, B.M0)[0][:B.nmod]), eigh(B.K0, B.M0)[1][:, :B.nmod]], sp * B.vcr0), "k-", lw=1, label="plain beam")
for lab, c in [("W", "C0"), ("SiC", "C2")]:
    a.plot(sp, A[lab]["dilute"]["daf_sweep"], "--", color=c, lw=1, label=f"{lab} design, non-interacting")
    a.plot(sp, A[lab]["interacting"]["daf_sweep"], "-", color=c, lw=1.4, label=f"{lab} design, interacting")
a.set_xlabel("$v/v_{\\rm cr}$"); a.set_ylabel("DAF"); a.set_title("(a) single moving force")
a.legend(frameon=False, fontsize=6.3, loc="upper right"); a.set_ylim(0.6, 2.6)
a = ax[0, 1]
am = np.array(A["amps_over_H"])
a.plot(am, A["plain"]["ratio"], "k-", lw=1, label="plain beam")
for lab, c, nm in [("W", "C0", "W"), ("ZrW_at_W_all", "C3", "ZrW$_2$O$_8$")]:
    a.plot(am, A[lab]["dilute"]["ratio"], "--", color=c, lw=1, label=f"{nm}, non-interacting")
    a.plot(am, A[lab]["interacting"]["ratio"], "-", color=c, lw=1.4, label=f"{nm}, interacting")
a.set_xlabel("amplitude $\\max|w|/H$"); a.set_ylabel("$\\omega_{\\rm NL}/\\omega_1$"); a.set_title("(b) immovable ends: backbone")
a.legend(frameon=False)
a = ax[1, 0]
th = np.array(A["theta"])
a.plot(th, np.array(A["plain"]["wpb"]) * 1e3, "k-", lw=1, label=f"plain ($\\Theta_{{\\rm cr}}$ = {A['plain']['dTcr']:.1f} K)")
for lab, c, nm in [("W", "C0", "W"), ("ZrW_at_W_all", "C3", "ZrW$_2$O$_8$")]:
    for mode, ls in [("dilute", "--"), ("interacting", "-")]:
        r = A[lab][mode]
        a.plot(th, np.array(r["wpb"]) * 1e3, ls, color=c, lw=1 if mode == "dilute" else 1.4,
               label=f"{nm}, {'non-int.' if mode=='dilute' else 'interacting'} ({r['dTcr']:.1f} K)")
a.set_xlabel("temperature rise $\\Theta$ (K)"); a.set_ylabel("postbuckling $\\max|w|$ (mm)"); a.set_title("(c) immovable ends: thermal buckling")
a.legend(frameon=False, loc="upper left")
a = ax[1, 1]
spt = np.linspace(0.3, 0.7, 21)
lam, Vv = eigh(B.K0, B.M0)
a.plot(spt, BV.daf_train(np.sqrt(lam[:B.nmod]), Vv[:, :B.nmod], np.full(B.nmod, B.zeta), spt * B.vcr0), "k-", lw=1, label="plain beam")
for nm, c, lab in [("beam_SiC_VE_train", "C4", "SiC+VE"), ("beam_SiC_train", "C2", "SiC only")]:
    for mode, ls in [("dilute", "--"), ("interacting", "-")]:
        r = V[nm][mode]
        a.plot(spt, r["daf"], ls, color=c, lw=1 if mode == "dilute" else 1.4,
               label=f"{lab}, {'non-int.' if mode=='dilute' else 'interacting'} ($\\zeta_1$={100*r['zeta1']:.1f}%)")
a.set_xlabel("$v/v_{\\rm cr}$"); a.set_ylabel("DAF (train of 8 loads)"); a.set_title("(d) train of 8 loads, damping designs")
a.legend(frameon=False, fontsize=6.0, loc="upper left"); a.set_ylim(0, 13)
fig.tight_layout()
fig.savefig("figures/applications.pdf")
print("ok")

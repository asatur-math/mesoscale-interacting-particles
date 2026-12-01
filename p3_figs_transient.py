import numpy as np, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.titlesize": 8, "legend.fontsize": 7})
R = json.load(open("results/transient.json"))
xc = np.array(R["xc"]); zc = np.array(R["zc"]) * 1e3; xs = np.array(R["xs"])
dx = xc[1] - xc[0]; dz = zc[1] - zc[0]
xe = np.r_[xc - dx / 2, xc[-1] + dx / 2]; ze = np.r_[zc - dz / 2, zc[-1] + dz / 2]
modes = ["non-interacting", "interacting"]
times = sorted(int(k) for k in R["interacting"]["snaps"])
col = np.array(R["design"]["col"]); zp = np.array(R["design"]["z"]) * 1e3
OUT = "figures/"


def layers(ax, xlim):
    """outline of the occupied lattice cells (particle layers)."""
    occ = {}
    for c, z in zip(col, zp):
        occ.setdefault((round(z, 1)), set()).add(c)
    for z, cs in occ.items():
        cs = sorted(cs)
        runs = []; start = cs[0]; prev = cs[0]
        for c in cs[1:] + [None]:
            if c is None or c != prev + 1:
                runs.append((start, prev)); start = c
            prev = c if c is not None else prev
        for a, b in runs:
            x0, x1 = xe[a], xe[b + 1]
            ax.plot([x0, x1, x1, x0, x0], [z - 3, z - 3, z + 3, z + 3, z - 3], color="w", lw=0.4, alpha=0.8)


# ------------------------------------------------------------ temperature
xlim = (0.25, 0.75)
fig, axs = plt.subplots(3, len(times), figsize=(7.4, 4.6), sharex=True, sharey=True)
Tm = max(np.max(R[m]["snaps"][str(t)]["T"]) for m in modes for t in times)
dmax = max(np.abs(np.array(R["interacting"]["snaps"][str(t)]["T"]) - np.array(R["non-interacting"]["snaps"][str(t)]["T"])).max() for t in times)
for j, t in enumerate(times):
    T0 = np.array(R["non-interacting"]["snaps"][str(t)]["T"]); T1 = np.array(R["interacting"]["snaps"][str(t)]["T"])
    for i, (F, cm, kw) in enumerate([(T0, "inferno", dict(vmin=0, vmax=Tm)), (T1, "inferno", dict(vmin=0, vmax=Tm)),
                                     (T1 - T0, "RdBu_r", dict(norm=TwoSlopeNorm(0, -dmax, dmax)))]):
        a = axs[i, j]
        im = a.pcolormesh(xe, ze, F.T, cmap=cm, shading="flat", rasterized=True, **kw)
        layers(a, xlim)
        a.set_xlim(*xlim)
        if j == 0:
            a.set_ylabel(["non-interacting", "interacting", "difference"][i] + "\n$z$ (mm)")
        if i == 0:
            a.set_title(f"$t$ = {t} min")
        if i == 2:
            a.set_xlabel("$x$ (m)")
        if j == len(times) - 1:
            cb = fig.colorbar(im, ax=axs[i, :], shrink=0.9, pad=0.01)
            cb.set_label("$\\Theta$ (K)" if i < 2 else "$\\Delta\\Theta$ (K)")
fig.savefig(OUT + "transient_temperature.pdf", dpi=250, bbox_inches="tight")

# ------------------------------------------------------------ deformation and stress
fig, axs = plt.subplots(3, len(times), figsize=(7.4, 4.8), gridspec_kw=dict(height_ratios=[1, 1, 1.1]))
scale = 10.0
for j, t in enumerate(times):
    smax = max(np.abs(np.array(R[m]["snaps"][str(t)]["sig"])).max() for m in modes) / 1e6
    for i, m in enumerate(modes):
        S = np.array(R[m]["snaps"][str(t)]["sig"]) / 1e6
        w = np.interp(xe, xs, np.array(R[m]["snaps"][str(t)]["w"])) * 1e3 * scale      # mm, exaggerated
        Xg, Zg = np.meshgrid(xe, ze, indexing="ij"); Zd = Zg + w[:, None]
        a = axs[i, j]
        im = a.pcolormesh(Xg, Zd, S, cmap="RdBu_r", norm=TwoSlopeNorm(0, -smax, smax), shading="flat", rasterized=True)
        a.plot([0, 1, 1, 0, 0], [-25, -25, 25, 25, -25], "k--", lw=0.4)
        a.plot(xe, 25 + w, "k-", lw=0.6); a.plot(xe, -25 + w, "k-", lw=0.6)
        a.set_xlim(0, 1); a.set_ylim(-30, 50)
        if j == 0:
            a.set_ylabel(f"{m}\n$z$ (mm)")
        else:
            a.set_yticklabels([])
        a.set_xticklabels([])
        if i == 0:
            a.set_title(f"$t$ = {t} min")
        if i == 0 and j == 0:
            a.text(0.02, 0.97, f"$w \\times {scale:.0f}$", transform=a.transAxes, va="top", fontsize=6)
        if i == 1:
            cb = fig.colorbar(im, ax=axs[:2, j], orientation="horizontal", pad=0.04, shrink=0.9, aspect=25)
            cb.set_label("$\\bar\\sigma_{xx}$ (MPa)"); cb.ax.tick_params(labelsize=6)
    a = axs[2, j]
    for m, ls in zip(modes, ["--", "-"]):
        a.plot(xs, np.array(R[m]["snaps"][str(t)]["w"]) * 1e3, ls, color="k", lw=1, label=m)
    a.set_xlabel("$x$ (m)"); a.set_xlim(0, 1)
    if j == 0:
        a.set_ylabel("$w$ (mm)"); a.legend(frameon=False, fontsize=6)
fig.savefig(OUT + "transient_deformation.pdf", dpi=250, bbox_inches="tight")

# ------------------------------------------------------------ histories
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.3))
for m, ls in zip(modes, ["--", "-"]):
    h = R[m]["hist"]; t = np.array(h["t"]) / 60
    axs[0].plot(t, np.array(h["wmid"]) * 1e3, ls, color="k", lw=1, label=m)
    axs[1].plot(t, h["Tmax"], ls, color="C3", lw=1, label=f"top surface, {m}")
    axs[1].plot(t, h["Tlay"], ls, color="C0", lw=1, label=f"outer layer, {m}")
    axs[2].plot(t, np.array(h["smax"]) / 1e6, ls, color="C3", lw=1)
    axs[2].plot(t, np.array(h["smin"]) / 1e6, ls, color="C0", lw=1)
axs[0].set_ylabel("$w(l/2)$ (mm)"); axs[0].legend(frameon=False)
axs[1].set_ylabel("$\\Theta$ at $x = l/2$ (K)"); axs[1].legend(frameon=False, fontsize=5.5)
axs[2].set_ylabel("max / min $\\bar\\sigma_{xx}$ (MPa)")
for a, lab in zip(axs, "abc"):
    a.set_xlabel("$t$ (min)"); a.set_title(f"({lab})")
fig.tight_layout(); fig.savefig(OUT + "transient_history.pdf")
print("ok")

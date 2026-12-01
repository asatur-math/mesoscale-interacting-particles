import json
f = json.load(open("fe_slice.json")); m = json.load(open("results/section_model.json"))
D0, A0, N0 = f["plain"]["D"], f["plain"]["A"], f["plain"]["NT"]
names = {"W": "W", "ZrW2O8": "ZrW$_2$O$_8$", "VE": "VE"}
labs = {"L1": "1", "L2": "2", "L4": "4"}
rows = []
for p in ["W", "ZrW2O8", "VE"]:
    for L in ["L1", "L2", "L4"]:
        k = f"{p}_{L}"
        if k not in f:
            continue
        r = f[k]; md = m[k]
        if p == "VE":
            cells = [("$D'$", r["D_re"] / D0, md["dilute"]["D_re"], md["interacting"]["D_re"]),
                     ("$D''$", r["D_im"] / D0, md["dilute"]["D_im"], md["interacting"]["D_im"])]
        else:
            cells = [("$D$", r["D"] / D0, md["dilute"]["D_re"], md["interacting"]["D_re"]),
                     ("$A$", r["A"] / A0, md["dilute"]["A"], md["interacting"]["A"]),
                     ("$N_T$", r["NT"] / N0, md["dilute"]["NT"], md["interacting"]["NT"])]
        for i, (q, fe, dil, it) in enumerate(cells):
            first = f"{names[p]} & {labs[L]}" if i == 0 else " & "
            rows.append(f"{first} & {q} & {dil:.3f} & {it:.3f} & {fe:.3f} \\\\")
        rows.append("\\addlinespace[2pt]")
tab = r"""\begin{table}[h]\centering\small
\caption{Beam section ($50\times50$\,mm, $d=5$\,mm) with $1$, $2$ or $4$ filled level pairs: bending stiffness $D$, membrane stiffness $A$ and thermal force $N_T$ (per unit temperature), relative to the plain section. For the viscoelastic particles, the storage and loss parts $D'$, $D''$ of the complex bending stiffness. Non-interacting model, interacting model and resolved FE of one lattice period.}\label{tab:slice}
\begin{tabular}{lcrccc}\toprule
particles & levels & & non-interacting & interacting & FE \\\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule\end{tabular}\end{table}"""
open("tables/tab_slice.tex", "w").write(tab)
print("\n".join(rows))

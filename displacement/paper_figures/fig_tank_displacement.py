"""Figure 7 of the paper: displaced electrodes in the saline tank. Data: part_F_tankshift/results. Printed width 6.03 in."""
from pathlib import Path
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.patches import Circle
W = Path(__file__).resolve().parent.parent; F = W / "paper_figures/out"; F.mkdir(exist_ok=True); D = W / "part_F_tankshift"
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans", "axes.linewidth": .8, "axes.spines.top": False, "axes.spines.right": False})
B, N, K, R, Y = "#0B5CAD", "#6B7280", "#172033", "#B64040", "#B7791F"
fig = plt.figure(figsize=(6.03, 2.45)); a = fig.add_axes([.0, .13, .33, .74]); b = fig.add_axes([.405, .18, .25, .68]); c = fig.add_axes([.745, .18, .25, .68])
# (a) layout, to scale; electrode 1 at the top, clockwise numbering
th = np.deg2rad(90 - 22.5 * np.arange(16)); a.add_patch(Circle((0, 0), 81.5, fc="#EEF3F8", ec=K, lw=.8))
for e in range(16): x, y = 80 * np.cos(th[e]), 80 * np.sin(th[e]); a.add_patch(Circle((x, y), 2.2, fc=N, ec="none", zorder=3)); a.text(96 * np.cos(th[e]), 96 * np.sin(th[e]), str(e + 1), ha="center", va="center", size=7, color=K)
g = pd.read_csv(D / "stated_angles.csv", encoding="utf-8-sig")
for r in g.itertuples(): t = th[int(r.electrode[1:]) - 1] - np.deg2rad(r.angle_deg); a.plot(80 * np.cos(t), 80 * np.sin(t), marker="o" if r.batch == "A" else "^", ms=4, color=Y if r.batch == "A" else B, ls="none", zorder=4)
a.add_patch(Circle((45, 0), 10, fc="#C98B5A", ec=K, lw=.6)); a.text(45, -18, "Cu", ha="center", va="center", size=7)
h = [plt.Line2D([], [], marker=m, color=q, ls="none", ms=4, label=l) for m, q, l in (("o", N, "slot"), ("o", Y, "batch A"), ("^", B, "batch B"))]; a.legend(handles=h, loc="center", bbox_to_anchor=(.40, .5), frameon=False, handletextpad=.1, labelspacing=.25); a.set(xlim=(-106, 106), ylim=(-106, 106), aspect="equal"); a.axis("off"); fig.text(.012, .925, "(a) Rod positions", weight="bold")
# (b) estimate against stated displacement; positive = clockwise (towards the higher electrode number)
L = pd.read_csv(D / "results/per_electrode.csv"); L = L[L.est == "ridge"]; b.plot([-7, 7], [-7, 7], color=R, lw=1, zorder=1); b.axhline(0, color="#D7DEE8", lw=.6, zorder=0); b.axvline(0, color="#D7DEE8", lw=.6, zorder=0)
for s, m, q, l in ((("E2", "E7", "E11", "E15"), "o", Y, "one"), (("E2_E11",), "s", B, "two"), (("all4",), "^", K, "four")):
    u = L[L.state.isin(s)]; b.errorbar(-u.true, -u.estimate, xerr=np.where(u.true.abs() < 4, .36, .57), fmt=m, ms=3, mfc="w", mew=.8, color=q, elinewidth=.5, label=l)
b.legend(title="displaced", title_fontsize=7, frameon=False, loc="upper left", handletextpad=.1, borderaxespad=.0, labelspacing=.2); b.set(xlim=(-7.5, 7.5), ylim=(-7.5, 7.5), xticks=[-6, -3, 0, 3, 6], yticks=[-6, -3, 0, 3, 6], xlabel="Stated displacement (deg)", ylabel="Ridge estimate (deg)"); fig.text(.355, .925, "(b) Displaced electrodes", weight="bold")
# (c) RMS error over the 16 electrodes
p = pd.read_csv(D / "results/primary.csv"); p = p[p["mode"] == "change"]; X = {1: 0, 2: 1, 4: 2}; off = {"nominal": -.24, "model": 0, "ridge": .24}
for n, q, m, l in (("nominal", N, "v", "Nominal angles"), ("model", B, "o", "Model-based"), ("ridge", Y, "s", "Ridge")):
    u = p[p.est == ("ridge" if n == "nominal" else n)]; v = u.nominal if n == "nominal" else u.err; x = u.n.map(X) + off[n]; c.plot(x, v, m, ms=3, mfc="none", mew=.7, color=q); w = v.groupby(u.n).mean(); c.plot([X[i] + off[n] for i in w.index], w.values, "_", ms=9, mew=1.8, color=q); c.plot([], [], m, ms=3.6, color=q, label=l)
c.set(xticks=[0, 1, 2], xticklabels=["1", "2", "4"], xlim=(-.5, 2.5), ylim=(0, 3.4), xlabel="Displaced electrodes", ylabel="Angle error (deg RMS)"); c.legend(frameon=False, loc="upper left", handletextpad=.1, borderaxespad=.0, labelspacing=.2); fig.text(.695, .925, "(c) Error", weight="bold")
for e in ("pdf", "png"): fig.savefig(F / f"Fig7_tank_displacement.{e}", dpi=600)

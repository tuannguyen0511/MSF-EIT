"""Figures 1 to 5 and S13 of the paper from the stored results: python figures.py fig1 fig2 fig3 fig4 fig5 examples"""
import sys, glob
from pathlib import Path
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.patches import FancyBboxPatch, Circle
W = Path(__file__).resolve().parent.parent; ROOT = W; F = W / "paper_figures/out"; F.mkdir(exist_ok=True)
E, FT, G7, H, I = (ROOT / p for p in ("part_E_selfcal/results", "part_F_tankshift", "part_G_corrshift/results", "part_H_checks/results", "part_I_refnets"))
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans", "axes.linewidth": .8, "axes.spines.top": False, "axes.spines.right": False})
B, G, N, K, R, Y = "#0B5CAD", "#0F766E", "#6B7280", "#172033", "#B64040", "#B7791F"; D = [0, 2, 4, 7]
def save(fig, n, d=F):
    for e in ("pdf", "png"): fig.savefig(d / f"{n}.{e}", dpi=600)
    plt.close(fig)
def title(a, t): a.set_title(t, size=7.5, loc="left", weight="bold")
def fig1():
    fig = plt.figure(figsize=(6.03, 3.95)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 716), ylim=(469, 0)); ax.axis("off")
    def box(x, y, w, h, t, ec, fc, ls="-"): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=4", ec=ec, fc=fc, lw=1.1, ls=ls)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", color=K, size=7.5, linespacing=1.35)
    def arr(*p, c=K, ls="-"):
        for a, b in zip(p[:-2], p[1:-1]): ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=1.1, ls=ls, solid_capstyle="butt")
        ax.annotate("", p[-1], p[-2], arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=8))
    def head(y, l, t, c, x=10): ax.text(x, y, l, weight="bold", size=8, va="center", color=K); ax.text(x + 20, y, t, weight="bold", size=8, va="center", color=c)
    head(12, "(a)", "Electrode angles from the reference frame", Y)
    for i, (x, w, t, c, f) in enumerate([(10, 150, "Reference frame $\\mathbf{v}_{\\mathrm{ref}}$,\ndetached electrodes $S$", N, "#F3F4F6"), (196, 158, "Log magnitudes of the\navailable channels,\nmedian removed", Y, "#F8F0E2"), (390, 140, "Linear map $\\mathbf{W}_S$,\none per fault set", Y, "#F8F0E2"), (566, 140, "Estimated angles\n$\\hat{\\boldsymbol{\\theta}}=\\boldsymbol{\\theta}^0+\\hat{\\boldsymbol{\\delta}}$", Y, "#F3E2C4")]):
        box(x, 26, w, 58, t, c, f)
        if i: arr((x - 36, 55), (x, 55))
    head(112, "(b)", "Displacements that the voltages of a homogeneous disk do not reveal", R)
    th = np.pi / 2 - 2 * np.pi * np.arange(16) / 16
    for x, f, t in ((95, lambda a: 0 * a + 1, "rotation"), (270, lambda a: np.cos(a), "crowding,\n$\\cos\\theta$"), (445, lambda a: np.sin(a), "crowding,\n$\\sin\\theta$")):
        ax.add_patch(Circle((x, 185), 50, fc="#F7F8FA", ec=K, lw=.8)); d = .19 * f(th)
        for a, b in zip(th, th + d): ax.plot(x + 50 * np.cos(a), 185 - 50 * np.sin(a), "o", ms=3, mfc="w", mec=N, mew=.7); ax.plot(x + 50 * np.cos(b), 185 - 50 * np.sin(b), "o", ms=3, color=R)
        ax.text(x, 185, t, ha="center", va="center", size=7.5, color=K)
    ax.plot(548, 160, "o", ms=3, mfc="w", mec=N, mew=.7); ax.text(560, 160, "nominal position", va="center"); ax.plot(548, 180, "o", ms=3, color=R); ax.text(560, 180, "displaced position", va="center"); ax.text(541, 212, "3 of 16 modes, 3/16 of the\nvariance if independent", va="center", color=K, linespacing=1.35)
    head(262, "(c)", "Use of the angles in the image reconstruction (B2-geo-ref)", G)
    box(10, 280, 126, 58, "Difference $\\Delta\\mathbf{v}$,\nestimated angles $\\hat{\\boldsymbol{\\theta}}$,\nfault set $S$", N, "#F3F4F6"); box(172, 280, 150, 58, "Jacobian $\\mathbf{J}(\\hat{\\boldsymbol{\\theta}})$ and\nGN operator $\\mathbf{R}_S(\\hat{\\boldsymbol{\\theta}})$", G, "#F1F7F7"); box(358, 280, 110, 58, "GN image,\n$64\\times64$", G, "#F1F7F7"); box(570, 280, 136, 112, "U-Net:\nimage $\\hat{y}$ and\nsupport $\\hat{s}$", G, "#E3EFEE")
    arr((136, 309), (172, 309)); arr((322, 309), (358, 309)); arr((468, 309), (570, 309))
    box(10, 356, 126, 58, "$\\Delta\\mathbf{v}$, mask of $S$,\n$\\log|\\mathbf{v}_{\\mathrm{ref}}|$", N, "#F3F4F6"); box(172, 356, 296, 58, "Zero-filled network trunk without angles (ZF-ref):\n32 maps of $64\\times64$", B, "#F0F5FB"); arr((136, 385), (172, 385)); arr((468, 372), (570, 372))
    ax.text(358, 447, "All fits and all training use simulated data. The comparison network B2-nom-ref differs only in the angles,\nwhich are nominal in $\\mathbf{J}$ and $\\mathbf{R}_S$.", ha="center", va="center", color=N, linespacing=1.35); save(fig, "Fig1_overview")
def fig2():
    z = np.load(E / "example.npz"); s = pd.read_csv(E / "shift_modes.csv"); h = pd.read_csv(H / "angle_errors.csv"); g = pd.read_csv(G7 / "angle_errors.csv")
    fig, ax = plt.subplots(2, 2, figsize=(6.03, 4.5)); fig.subplots_adjust(left=.075, right=.985, bottom=.095, top=.95, wspace=.24, hspace=.42); ax = ax.ravel()
    sv = z["sv"]; a = ax[0]; a.bar(np.arange(1, 17), sv, color=Y, width=.7); a.plot([14, 15, 16], [.6] * 3, "x", color=R, ms=4, mew=1.2); a.text(16.6, 8, "3 modes with\nno effect", ha="right", va="bottom", color=R, size=7); a.set(xlabel="Mode of electrode displacement", ylabel="Singular value (rad$^{-1}$)", xticks=[1, 4, 7, 10, 13, 16]); title(a, "(a) Homogeneous disk")
    a = ax[1]; t = s[s.faults == 1]
    for n, l, c, m, ls in (("none", "Nominal angles", N, "v", ":"), ("model", "Model-based", B, "o", "--"), ("ridge", "Ridge", Y, "s", "-")): u = t[t.est == n]; a.plot(u.D, u.total, color=c, marker=m, ls=ls, ms=4, lw=1.4, label=l)
    u = h[(h.group == "circ") & (h.faults == 1) & (h.estimate == "joint")].set_index("set"); a.plot(D, [u.error[f"circle_D{d}"] for d in D], ls="none", marker="D", ms=4.5, mfc="none", mec=G, mew=1, label="Joint (second test set)")
    u = t[t.est == "none"]; a.plot(u.D, u.invisible, color=R, lw=1.1, ls=(0, (1, 1)), label="Invisible part"); a.set(xlabel="Displacement limit $D$ (deg)", ylabel="Angle error (deg RMS)", xticks=D, ylim=(0, 5.2)); a.legend(frameon=False, loc="upper left", handlelength=2.4, borderaxespad=.1, labelspacing=.3); title(a, "(b) One detached electrode")
    sys.path.insert(0, str(ROOT / "part_D_geometry/code")); import cfg; from msf_runtime import SETS
    if not glob.glob(str(E / "part_*.npz")): ax[2].text(.5, .5, "per-case scores\nnot included", ha="center", transform=ax[2].transAxes)
    else:
        Q = [np.load(f) for f in sorted(glob.glob(str(E / "part_*.npz")))]; FA, SH = (np.concatenate([q[k] for q in Q]) for k in ("faults", "shift")); ok = np.ones((len(FA), 16), bool)
        for i, k in enumerate(FA[:, 1]): ok[i, list(SETS[k])] = False
        x, y = SH[:, 3, 1, 0][ok], SH[:, 3, 1, 1][ok]; a = ax[2]; a.hexbin(x, y, gridsize=34, extent=(-8, 8, -8, 8), cmap="Greys", bins="log", mincnt=1, linewidths=0); a.plot([-7, 7], [-7, 7], color=R, lw=1); sl = np.polyfit(x, y, 1)[0]; rr = np.corrcoef(x, y)[0, 1]; a.text(-7.6, 7.4, f"slope {sl:.2f}\n$r$ = {rr:.2f}", va="top", size=7); print("slope", sl, "r", rr, len(x)); a.set(xlabel="True displacement (deg)", ylabel="Ridge estimate (deg)", xlim=(-8, 8), ylim=(-8, 8), xticks=[-7, 0, 7], yticks=[-7, 0, 7]); title(a, "(c) One detached electrode, $D=7^\\circ$")
    a = ax[3]; P = ("independent", "correlated", "strong")
    for j, (n, l, c) in enumerate((("none", "Nominal angles", "#B9BEC7"), ("ridge", "Ridge", Y), ("model", "Model-based", B))): a.bar(np.arange(3) + .26 * (j - 1), [g[(g.pattern == p) & (g.D == 7) & (g.faults == 1) & (g.estimate == n)].total.iloc[0] for p in P], width=.24, color=c, label=l)
    for i, p in enumerate(P): v = g[(g.pattern == p) & (g.D == 7) & (g.faults == 1) & (g.estimate == "none")].invisible.iloc[0]; a.plot([i - .42, i + .42], [v, v], color=R, lw=1.3, ls=(0, (2, 1)), label="Invisible part" if not i else None)
    a.set(xticks=range(3), xticklabels=["Independent", "Correlated", "Strongly\ncorrelated"], ylabel="Angle error (deg RMS)", ylim=(0, 6)); a.legend(frameon=False, loc="upper left", ncol=2, borderaxespad=.1, handlelength=1.6, columnspacing=1.2, labelspacing=.3); title(a, "(d) One detached electrode, $D=7^\\circ$"); save(fig, "Fig2_angle_error")
def fig3():
    h = pd.read_csv(H / "angle_errors.csv"); h = h[h.faults == 1]; c = pd.read_csv(H / "comparisons.csv"); q = pd.read_csv(I / "results/comparisons.csv"); f = lambda t, a, b: t[(t.a == a) & (t.b == b) & (t.seed == 42) & (t.faults == 1) & (t.metric == "D_mask")].set_index("set")
    rows = [("Circle, 50 dB", "circle"), ("SNR 40 dB", "snr40"), ("SNR 30 dB", "snr30"), ("Ellipse, ratio 1.1", "ellipse1.1"), ("Ellipse, ratio 1.2", "ellipse1.2"), ("Ellipse, ratio 1.3", "ellipse1.3"), ("Fat layer 5%", "fat0.05"), ("Fat layer 10%", "fat0.10"), ("Ratio 1.2, fat 5%", "limb")]
    fig, ax = plt.subplots(1, 3, figsize=(6.03, 2.95), sharey=True); fig.subplots_adjust(left=.165, right=.985, bottom=.245, top=.92, wspace=.1); y = np.arange(len(rows))
    for a, d in zip(ax[:2], (0, 4)):
        for e, l, k, m in (("nominal", "Nominal angles", N, "v"), ("model", "Model-based", B, "o"), ("ridge", "Ridge", Y, "s")): u = h[h.estimate == e].set_index("set").error; a.plot([u[f"{s}_D{d}"] for _, s in rows], y, m, color=k, ms=4, mfc="none" if e != "ridge" else k, mew=1, label=l)
        a.set(xlabel="Angle error (deg RMS)", xlim=(-.4, 8.8), xticks=[0, 2, 4, 6, 8])
    title(ax[0], "(a) No displacement"); title(ax[1], "(b) $D=4^\\circ$"); a = ax[2]; u, w = f(c, "B2-geo ridge", "B2-nom"), f(q, "B2-geo-ref ridge", "B2-nom-ref")
    for t, k, m, o, l, R0 in ((u, N, "o", -.14, "Without the reference voltages", rows), (w, G, "s", .14, "Both read the reference voltages", [r for r in rows if r[1] in ("circle", "limb")])):
        yy = np.array([[r[1] for r in rows].index(s) for _, s in R0]) + o; v = t.loc[[f"{s}_D4" for _, s in R0]]; a.errorbar(v["diff"], yy, xerr=[v["diff"] - v.lo90, v.hi90 - v["diff"]], fmt=m, color=k, ms=3.6, elinewidth=1, mfc="none" if m == "o" else k, label=l)
    a.axvline(0, color=K, lw=.7); a.set(xlabel="Gain in $D_{\\mathrm{mask}}$", xticks=[-.04, 0, .04, .08]); title(a, "(c) Gain in images, $D=4^\\circ$"); ax[0].set(yticks=y, yticklabels=[r[0] for r in rows], ylim=(len(rows) - .5, -.5))
    for a in ax: a.grid(axis="y", color="#E3E8EF", lw=.5); a.set_axisbelow(True)
    h1, l1 = ax[0].get_legend_handles_labels(); fig.legend(h1, l1, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.42, -.01), handletextpad=.1, columnspacing=1); h2, l2 = a.get_legend_handles_labels(); fig.legend(h2, l2, loc="lower right", frameon=False, bbox_to_anchor=(1.0, -.02), handletextpad=.2, labelspacing=.2); save(fig, "Fig3_assumptions")
def fig4():
    fig = plt.figure(figsize=(6.03, 2.45)); a = fig.add_axes([.0, .13, .33, .74]); b = fig.add_axes([.405, .225, .23, .645]); c = fig.add_axes([.715, .225, .28, .645]); th = np.deg2rad(90 - 22.5 * np.arange(16)); a.add_patch(Circle((0, 0), 81.5, fc="#EEF3F8", ec=K, lw=.8))
    for e in range(16): x, y = 80 * np.cos(th[e]), 80 * np.sin(th[e]); a.add_patch(Circle((x, y), 2.2, fc=N, ec="none", zorder=3)); a.text(96 * np.cos(th[e]), 96 * np.sin(th[e]), str(e + 1), ha="center", va="center", size=7, color=K)
    for r in pd.read_csv(FT / "stated_angles.csv", encoding="utf-8-sig").itertuples(): t = th[int(r.electrode[1:]) - 1] - np.deg2rad(r.angle_deg); a.plot(80 * np.cos(t), 80 * np.sin(t), marker="o" if r.batch == "A" else "^", ms=4, color=Y if r.batch == "A" else B, ls="none", zorder=4)
    a.add_patch(Circle((45, 0), 10, fc="#C98B5A", ec=K, lw=.6)); a.text(45, -18, "Cu", ha="center", va="center", size=7); a.legend(handles=[plt.Line2D([], [], marker=m, color=q, ls="none", ms=4, label=l) for m, q, l in (("o", N, "slot"), ("o", Y, "batch A"), ("^", B, "batch B"))], loc="center", bbox_to_anchor=(.40, .5), frameon=False, handletextpad=.1, labelspacing=.25); a.set(xlim=(-106, 106), ylim=(-106, 106), aspect="equal"); a.axis("off"); fig.text(.012, .925, "(a) Rod positions", weight="bold")
    L = pd.read_csv(FT / "results/per_electrode.csv"); L = L[L.est == "ridge"]; b.plot([-7, 7], [-7, 7], color=R, lw=1, zorder=1); b.axhline(0, color="#D7DEE8", lw=.6, zorder=0); b.axvline(0, color="#D7DEE8", lw=.6, zorder=0); n = 0
    for s, m, q, l in ((("E2", "E7", "E11", "E15"), "o", Y, "one"), (("E2_E11",), "s", B, "two"), (("all4",), "^", K, "four")): u = L[L.state.isin(s)]; n += len(u); b.errorbar(-u.true, -u.estimate, xerr=np.where(u.true.abs() < 4, .36, .57), fmt=m, ms=3, mfc="w", mew=.8, color=q, elinewidth=.5, label=l)
    print("values in panel b", n); b.legend(title="displaced", title_fontsize=7, frameon=False, loc="upper left", handletextpad=.1, borderaxespad=.0, labelspacing=.2); b.set(xlim=(-7.5, 7.5), ylim=(-7.5, 7.5), xticks=[-6, -3, 0, 3, 6], yticks=[-6, -3, 0, 3, 6], xlabel="Stated displacement (deg)", ylabel="Ridge estimate (deg)"); fig.text(.355, .925, "(b) Displaced electrodes", weight="bold")
    p = pd.read_csv(FT / "results/primary.csv"); p = p[p["mode"] == "change"]; X = {1: 0, 2: 1, 4: 2}; d = pd.read_csv(FT / "results/secondary.csv")
    for e, q, m, l, o in (("nominal", N, "v", "Nominal angles", -.24), ("model", B, "o", "Model-based", 0), ("ridge", Y, "s", "Ridge", .24)):
        u = p[p.est == ("ridge" if e == "nominal" else e)]; v = u.nominal if e == "nominal" else u.err; c.plot(u.n.map(X) + o, v, m, ms=3, mfc="none", mew=.7, color=q); w = v.groupby(u.n).mean(); c.plot([X[i] + o for i in w.index], w.values, "_", ms=8, mew=1.8, color=q); u = d[d.est == ("ridge" if e == "nominal" else e)]; v = u.det13_nominal if e == "nominal" else u.det13_err; c.plot([3 + o] * len(v), v, m, ms=3, mfc="none", mew=.7, color=q); c.plot([3 + o], [v.mean()], "_", ms=8, mew=1.8, color=q); c.plot([], [], m, ms=3.6, mfc="none", color=q, label=l)
    c.set(xticks=range(4), xticklabels=["1", "2", "4", "4, E13\noff"], xlim=(-.5, 3.5), ylim=(0, 3.7), xlabel="Displaced electrodes", ylabel="Angle error (deg RMS)"); c.xaxis.set_label_coords(.5, -.21); b.xaxis.set_label_coords(.5, -.21); c.legend(frameon=False, loc="upper left", handletextpad=.1, borderaxespad=.0, labelspacing=.2); fig.text(.665, .925, "(c) Error", weight="bold"); save(fig, "Fig4_tank_displacement")
def fig5():
    m = pd.read_csv(I / "results/means.csv"); m = m[(m.faults == 1) & (m.metric == "D_mask")].groupby(["arm", "set"])["mean"].mean(); q = pd.read_csv(I / "results/comparisons.csv"); q = q[(q.a == "B2-geo-ref ridge") & (q.b == "B2-nom-ref") & (q.seed == 42) & (q.faults == 1) & (q.metric == "D_mask")].set_index("set")
    fig, ax = plt.subplots(1, 3, figsize=(6.03, 2.85), gridspec_kw=dict(width_ratios=[1.25, 1, 1])); fig.subplots_adjust(left=.095, right=.985, bottom=.35, top=.92, wspace=.45); a = ax[0]
    for n, l, c, k, ls in (("B2-geo-ref true", "B2-geo-ref, true angles", G, "D", ":"), ("B2-geo-ref ridge", "B2-geo-ref, estimated angles", G, "s", "-"), ("B2-nom-ref", "B2-nom-ref, nominal angles", R, "x", "-"), ("ZF-ref", "ZF-ref, no angles", B, "o", "-"), ("B2-geo ridge", "B2-geo, estimated angles", G, "s", "--"), ("MSF-nom", "MSF-nom, nominal angles", N, "^", "--"), ("B2-nom", "B2-nom, nominal angles", R, "x", "--")): a.plot(D, [m[n, f"circle_D{d}"] for d in D], color=c, marker=k, ls=ls, ms=3.6, lw=1.2, mfc="w" if ls != "-" and k != "x" else c, label=l)
    a.set(xlabel="Displacement limit $D$ (deg)", ylabel="$D_{\\mathrm{mask}}$", xticks=D); title(a, "(a) Circle, one detached"); fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, handlelength=3, bbox_to_anchor=(.5, -.01), columnspacing=1.2, labelspacing=.3)
    a = ax[1]; S = [f"circle_D{d}" for d in D] + ["limb_D0", "limb_D4"]; v = q.loc[S]; x = np.array([0, 1, 2, 3, 4.6, 5.6]); a.axhline(0, color=K, lw=.7)
    for i, c in ((slice(0, 4), G), (slice(4, 6), Y)): w = v.iloc[i]; a.errorbar(x[i], w["diff"], yerr=[w["diff"] - w.lo90, w.hi90 - w["diff"]], fmt="s", color=c, ms=3.6, elinewidth=1)
    a.set(xticks=x, xticklabels=["0", "2", "4", "7", "0", "4"], xlabel="$D$ (deg)", ylabel="Gain in $D_{\\mathrm{mask}}$", ylim=(-.012, .034)); a.text(1.5, .0305, "circle", ha="center", color=G, size=7); a.text(5.1, .0095, "ellipse,\nthin fat", ha="center", color=Y, size=7); title(a, "(b) Gain from the angles")
    d = pd.read_csv(I / "tank_results/tank_images.csv"); d = d[(d.exp == "F") & (d.k == 0) & (d.seed == "mean") & d.state.isin(["E7", "E2_E11", "all4"])]; t = d.groupby(["batch", "state", "method", "angles"]).pe_mm.mean(); a = ax[2]; O = [(b, s) for b in "AB" for s in ("E7", "E2_E11", "all4")]
    for j, (b, s) in enumerate(O): p0, p1 = t[b, s, "B2-nom-ref", "nominal"], t[b, s, "B2-geo-ref", "ridge"]; a.plot([j + (j > 2) * .5] * 2, [p0, p1], color="#C3CAD5", lw=1, zorder=1); a.plot(j + (j > 2) * .5, p0, "x", color=R, ms=4.5, mew=1.2); a.plot(j + (j > 2) * .5, p1, "s", color=G, ms=4); print(b, s, round(p0, 2), round(p1, 2))
    a.set(xticks=[0, 1, 2, 3.5, 4.5, 5.5], xticklabels=["1", "2", "4", "1", "2", "4"], xlabel="Displaced electrodes", ylabel="Position error (mm)", ylim=(0, 3.4)); a.text(1, 3.1, "batch A", ha="center", size=7); a.text(4.5, 3.1, "batch B", ha="center", size=7); title(a, "(c) Saline tank"); save(fig, "Fig5_images")
def examples():
    """Figure S13."""
    sys.path.insert(0, str(ROOT / "part_D_geometry/code")); import cfg
    from msf_runtime import Runtime
    z = np.load(E / "example.npz"); rt = Runtime(ROOT / "part_B_tank/checkpoints", device="cpu", threads=4); th0 = rt.angles; disk = z["DISK"].astype(bool); n = 64; xy = (np.arange(n) + .5) * 2 / n - 1
    # orientation check: a channel next to one pair of electrodes must have its largest sensitivity at that pair
    c = int(np.flatnonzero((rt.inj[:, 0] == 4) & (rt.meas.min(1) == 6))[0]); im = np.zeros(4096); im[rt.idx] = rt.R[:, c]; im = np.abs(im.reshape(64, 64).T); best = {}
    for nm, yy in (("top", xy[::-1]), ("bottom", xy)): X, Yv = np.meshgrid(xy, yy); p = np.arctan2((im**2 * Yv).sum(), (im**2 * X).sum()); best[nm] = abs(np.angle(np.exp(1j * (p - np.angle(np.exp(1j * th0[4:8]).mean())))))
    print("orientation", {k: round(float(np.degrees(v)), 1) for k, v in best.items()}); top = best["top"] < best["bottom"]
    cols = (("L", "Reference"), ("nom", "B2-nom,\nnominal angles"), ("msf", "MSF-nom,\nnominal angles"), ("ridge", "B2-geo,\nestimated angles"), ("true", "B2-geo,\ntrue angles")); fig, axs = plt.subplots(3, 5, figsize=(6.0, 4.05)); fig.subplots_adjust(left=.05, right=.99, top=.9, bottom=.1, wspace=.04, hspace=.12)
    for r, p in enumerate((25, 50, 75)):
        t, e = z[f"{p}_shift"]; k = z[f"{p}_fault"]
        for j, (m, l) in enumerate(cols):
            a = axs[r, j]; im = np.where(disk, z[f"{p}_{m}"].astype(float), np.nan); mx = np.nanmax(np.abs(im)); h = a.imshow(im / mx, extent=(-1, 1, -1, 1), origin="upper" if top else "lower", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest"); a.add_patch(Circle((0, 0), 1, fill=False, lw=.7, ec="k")); a.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2)); a.axis("off")
            if m != "L": sp = np.abs(z[f"{p}_L"]) > .05; a.contour(xy, xy[::-1] if top else xy, sp, levels=[.5], colors="k", linewidths=.6); d = z[f"{p}_dice"][{"nom": 0, "msf": 1, "ridge": 2, "true": 3}[m]]; a.text(1.2, -1.3, f"{d:.2f}", ha="right", va="bottom", size=7, clip_on=False)
            q = th0 + np.radians({"L": t, "true": t, "ridge": e}.get(m, 0 * t))
            for i in range(16):
                if i in k: a.plot(1.1 * np.cos(q[i]), 1.1 * np.sin(q[i]), "x", color=R, ms=4, mew=1.1)
                else: a.plot(1.07 * np.cos(q[i]), 1.07 * np.sin(q[i]), "o", color=K, ms=1.6)
            if r == 0: a.set_title(l, size=7.5, pad=2)
            if j == 0: a.text(-1.33, 0, ("Lower quartile", "Median", "Upper quartile")[r], rotation=90, ha="center", va="center", size=7.5)
    cax = fig.add_axes([.42, .06, .28, .014]); cb = fig.colorbar(h, cax=cax, orientation="horizontal", ticks=[-1, 0, 1]); cb.ax.tick_params(labelsize=7, length=2); cb.outline.set_linewidth(.6); fig.text(.41, .066, "Normalized conductivity change", ha="right", va="center"); save(fig, "FigS13_examples")
for f in sys.argv[1:]: globals()[f]()

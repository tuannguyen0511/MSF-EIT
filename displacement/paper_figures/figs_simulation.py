"""Figures 1, 4, 5 and 6 of the paper. Data: part_D_geometry/results, part_E_selfcal/results. No scoring here."""
import sys, glob
from pathlib import Path
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.patches import FancyBboxPatch, Circle
W = Path(__file__).resolve().parent.parent; ROOT = W; F = W / "paper_figures/out"; F.mkdir(exist_ok=True); E = ROOT / "part_E_selfcal/results"
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans", "axes.linewidth": .8, "axes.spines.top": False, "axes.spines.right": False})
B, G, N, K, R, Y = "#0B5CAD", "#0F766E", "#6B7280", "#172033", "#B64040", "#B7791F"
def save(fig, n):
    for e in ("pdf", "png"): fig.savefig(F / f"{n}.{e}", dpi=600)
    plt.close(fig)
# ---------------- Fig 1: overview
def fig1():
    fig = plt.figure(figsize=(6.03, 3.9)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 716), ylim=(400, 0)); ax.axis("off")
    def box(x, y, w, h, t, ec, fc, lw=1.1, ls="-"): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=4", ec=ec, fc=fc, lw=lw, ls=ls)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", color=K, size=7.5, linespacing=1.35)
    def arr(*p, c=K, ls="-"):
        for a, b in zip(p[:-2], p[1:-1]): ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=1.1, ls=ls, solid_capstyle="butt")
        ax.annotate("", p[-1], p[-2], arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=8))
    def head(y, l, t, c, x=10): ax.text(x, y, l, weight="bold", size=8, va="center", color=K); ax.text(x + 20, y, t, weight="bold", size=8, va="center", color=c)
    head(12, "(a)", "Inputs", N)
    box(10, 24, 170, 46, "Reference frame $\\mathbf{v}_{\\mathrm{ref}}$\n(208 channels)", N, "#F3F4F6"); box(273, 24, 170, 46, "Difference $\\Delta\\mathbf{v}=\\mathbf{v}_{\\mathrm{obj}}-\\mathbf{v}_{\\mathrm{ref}}$", N, "#F3F4F6"); box(536, 24, 170, 46, "Detached electrodes $S$:\neach removes 52 channels", R, "#FBF1F0", ls="--")
    head(93, "(b)", "B2 with angles estimated from the reference", G, 84)
    X = [(10, 128, "Log magnitudes,\navailable channels,\nmedian removed", Y, "#F8F0E2"), (157, 110, "One linear map\nper fault set:\nangles $\\hat{\\boldsymbol{\\theta}}$", Y, "#F8F0E2"), (296, 130, "Jacobian $\\mathbf{J}(\\hat{\\boldsymbol{\\theta}})$\nand GN operator\n$\\mathbf{R}_S(\\hat{\\boldsymbol{\\theta}})$", G, "#F1F7F7"), (455, 105, "GN image,\n$64\\times64$", G, "#F1F7F7"), (589, 117, "U-Net:\nimage $\\hat{y}$ and\nsupport $\\hat{s}$", G, "#E3EFEE")]
    for i, (x, w, t, c, f) in enumerate(X):
        box(x, 120, w, 62, t, c, f)
        if i: arr((X[i - 1][0] + X[i - 1][1], 151), (x, 151))
    arr((50, 70), (50, 120), c=N); arr((437, 70), (437, 97), (507, 97), (507, 120), c=N); arr((621, 70), (621, 108), (361, 108), (361, 120), c=R, ls="--")
    head(207, "(c)", "MSF: channel tokens tagged with electrode angles, no Jacobian", B)
    X = [(10, 175, "One token per channel:\nscaled voltage, sin/cos of\nits 4 electrode angles", "#F0F5FB"), (214, 160, "Cross-attention to\n128 latents, detached\nchannels masked", "#C5D9EC"), (403, 130, "6 self-attention\nblocks, $128\\times256$", "#F0F5FB"), (562, 144, "Coordinate decoder:\nimage $\\hat{y}$ and\nsupport $\\hat{s}$", "#E3EAF6")]
    for i, (x, w, t, f) in enumerate(X):
        box(x, 222, w, 50, t, B, f)
        if i: arr((X[i - 1][0] + X[i - 1][1], 247), (x, 247))
    head(297, "(d)", "Training stages on simulated data", N)
    X = [(10, 158, "Base: 160,000 cases,\nall electrodes attached"), (196, 158, "Support head,\n20 epochs"), (382, 146, "Random detachment,\n8 epochs:\nMSF-FA, B2-FA"), (556, 150, "Random displacement\nand detachment:\nMSF- and B2-geo, -nom")]
    for i, (x, w, t) in enumerate(X):
        box(x, 312, w, 52, t, N if i < 3 else K, "#F5F7F7" if i < 3 else "#E8ECF2")
        if i: arr((X[i - 1][0] + X[i - 1][1], 338), (x, 338))
    ax.text(358, 384, "The angle estimator is fitted on simulated reference frames; no measured data are used in any fit.", ha="center", va="center", color=N, size=7.5); save(fig, "Fig1_overview")
# ---------------- shared scores
Q = [np.load(f) for f in sorted(glob.glob(str(E / "part_*.npz")))]; g = lambda k: np.concatenate([q[k] for q in Q]); D = [0, 2, 4, 7]; SL = {0: slice(0, 1), 1: slice(1, 5), 2: slice(5, 7)}; FA, SH = (g("faults"), g("shift")) if Q else (None, None)   # per-case scores, needed for figures 4 and 5
sys.path.insert(0, str(ROOT / "part_D_geometry/code"))
import cfg
from msf_runtime import SETS
def att(k): a = np.ones(16, bool); a[list(SETS[k])] = False; return a
# ---------------- Fig 4: estimation
def fig4():
    z = np.load(E / "example.npz"); s = pd.read_csv(E.parent / "results/shift_modes.csv"); fig, ax = plt.subplots(1, 3, figsize=(6.03, 2.3)); fig.subplots_adjust(left=.075, right=.985, bottom=.18, top=.86, wspace=.36)
    sv = z["sv"]; a = ax[0]; a.bar(np.arange(1, 17), sv, color=[Y if v > 1e-6 else R for v in sv], width=.7); a.plot([14, 15, 16], [.6] * 3, "x", color=R, ms=4, mew=1.2); a.text(16.7, 11, "3 modes\nwith no\neffect", ha="right", va="bottom", color=R, size=7); a.set(xlabel="Mode of electrode displacement", ylabel="Singular value (rad$^{-1}$)", xticks=[1, 4, 7, 10, 13, 16]); a.set_title("(a) Homogeneous disk", size=7.5, loc="left", weight="bold")
    a = ax[1]; t = s[s.faults == 1]
    for n, l, c, m, ls in (("none", "Nominal angles", N, "v", ":"), ("model", "Model-based estimate", B, "o", "--"), ("ridge", "Ridge estimate", Y, "s", "-")): u = t[t.est == n]; a.plot(u.D, u.total, color=c, marker=m, ls=ls, ms=4, lw=1.4, label=l)
    u = t[t.est == "none"]; a.plot(u.D, u.invisible, color=R, lw=1.1, ls=(0, (1, 1)), label="Invisible modes only"); a.set(xlabel="Displacement limit $D$ (deg)", ylabel="Angle error (deg RMS)", xticks=D, ylim=(0, 5.6)); a.legend(frameon=False, loc="upper left", handlelength=2.4, borderaxespad=.1); a.set_title("(b) One detached", size=7.5, loc="left", weight="bold")
    a = ax[2]; x = SH[:, 3, 1, 0]; y = SH[:, 3, 1, 1]; ok = np.array([att(k) for k in FA[:, 1]]); x, y = x[ok], y[ok]; h = a.hexbin(x, y, gridsize=34, extent=(-8, 8, -8, 8), cmap="Greys", bins="log", mincnt=1, linewidths=0); a.plot([-7, 7], [-7, 7], color=R, lw=1); sl = np.polyfit(x, y, 1)[0]; a.text(-7.6, 7.4, f"slope {sl:.2f}\n$r$ = {np.corrcoef(x, y)[0, 1]:.2f}", va="top", size=7); a.set(xlabel="True displacement (deg)", ylabel="Ridge estimate (deg)", xlim=(-8, 8), ylim=(-8, 8), xticks=[-7, 0, 7], yticks=[-7, 0, 7]); a.set_title("(c) One detached, $D=7^\\circ$", size=7.5, loc="left", weight="bold"); print("scatter slope", sl, "r", np.corrcoef(x, y)[0, 1], len(x)); save(fig, "Fig4_angle_estimation")
# ---------------- Fig 5: Dice versus displacement
ST = (("B2-geo true", "B2, true angles", G, "D", ":"), ("B2-geo ridge", "B2, estimated angles", G, "s", "-"), ("MSF-geo true", "MSF, true angles", B, "^", ":"), ("MSF-nom", "MSF, no angles", B, "o", "-"), ("ZF", "Zero-filled network, no angles", N, "v", "--"), ("B2-nom", "B2, no angles", R, "x", "-"))
def fig5():
    fig, ax = plt.subplots(1, 3, figsize=(6.03, 2.65), sharey=True); fig.subplots_adjust(left=.085, right=.99, bottom=.29, top=.9, wspace=.08)
    for f, a in enumerate(ax):
        for n, l, c, m, ls in ST: v = np.mean([np.nanmean(g(f"{n}_s{s}")[:, :, SL[f], 0].mean(2), 0) for s in (42, 43, 44)], 0); a.plot(D, v, color=c, marker=m, ls=ls, ms=4, lw=1.4, mfc="w" if ls == ":" else c, label=l)
        a.set(xlabel="Displacement limit $D$ (deg)", xticks=D); a.set_title(f"({'abc'[f]}) " + ("All electrodes attached", "One electrode detached", "Two electrodes detached")[f], size=7.5, loc="left", weight="bold"); a.grid(axis="y", color="#D7DEE8", lw=.6)
    ax[0].set_ylabel("$D_{\\mathrm{mask}}$"); fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, handlelength=3, bbox_to_anchor=(.53, -.01)); save(fig, "Fig5_displacement")
# ---------------- Fig 6: examples
def fig6():
    from msf_runtime import Runtime
    z = np.load(E / "example.npz"); rt = Runtime(ROOT / "part_B_tank/checkpoints", device="cpu", threads=4); th0 = rt.angles; disk = z["DISK"].astype(bool); n = 64; xy = (np.arange(n) + .5) * 2 / n - 1
    # orientation check: a channel next to one pair of electrodes must have its largest sensitivity at that pair
    c = int(np.flatnonzero((rt.inj[:, 0] == 4) & (rt.meas.min(1) == 6))[0]); im = np.zeros(4096); im[rt.idx] = rt.R[:, c]; im = np.abs(im.reshape(64, 64).T); best = {}
    for nm, yy in (("top", xy[::-1]), ("bottom", xy)): X, Yv = np.meshgrid(xy, yy); p = np.arctan2((im**2 * Yv).sum(), (im**2 * X).sum()); best[nm] = abs(np.angle(np.exp(1j * (p - np.angle(np.exp(1j * th0[4:8]).mean())))))
    print("orientation", {k: round(float(np.degrees(v)), 1) for k, v in best.items()}); top = best["top"] < best["bottom"]
    cols = (("L", "Reference"), ("nom", "B2,\nno angles"), ("msf", "MSF,\nno angles"), ("ridge", "B2,\nestimated angles"), ("true", "B2,\ntrue angles")); fig, axs = plt.subplots(3, 5, figsize=(6.0, 4.05)); fig.subplots_adjust(left=.05, right=.99, top=.9, bottom=.1, wspace=.04, hspace=.12)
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
    cax = fig.add_axes([.42, .06, .28, .014]); cb = fig.colorbar(h, cax=cax, orientation="horizontal", ticks=[-1, 0, 1]); cb.ax.tick_params(labelsize=7, length=2); cb.outline.set_linewidth(.6); fig.text(.41, .066, "Normalized conductivity change", ha="right", va="center"); save(fig, "Fig6_examples")
def modes():
    th = np.linspace(0, 2 * np.pi, 16, endpoint=False); rows = []
    import re
    for l in open(E / "SUMMARY_E.md"):
        m = re.match(r"- \|S\|=(\d), D=(\d): (.*)", l)
        if m:
            for q in m[3].split(";"): n, v = q.split(maxsplit=1); a = [float(x) for x in v.split("/")]; rows.append((int(m[1]), int(m[2]), n, *a))
    pd.DataFrame(rows, columns=["faults", "D", "est", "total", "visible", "invisible"]).to_csv(E / "shift_modes.csv", index=False)
modes()
for f in sys.argv[1:] or ("fig1", "fig4", "fig5", "fig6"): globals()[f]()

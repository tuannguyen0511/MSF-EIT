"""Figures for the saline-tank detachment experiment (IEEE style, 7.5 pt sans serif, colour-blind safe).

fig_tank_voltage: relative change of the available channels (%) for object, drift and detachment.
fig_tank_images : reconstructions (seed 42) for P3 and P1: full, physical and emulated detachment.
Run after run_tank.py:  python fig_tank.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
OUT = H / "out"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42, "savefig.dpi": 600})
C = {"object": "#0072B2", "drift": "#999999", "detach": "#D55E00"}

# ---- voltage-level figure
vt = pd.read_csv(OUT / "tank_voltage_level.csv")
fig, ax = plt.subplots(figsize=(3.4, 2.3), constrained_layout=True)
order = {"object": 0, "drift": 1, "detach": 2}
vt = vt.assign(o=vt.kind.map(order)).sort_values(["o", "a"]).reset_index(drop=True)
y = np.arange(len(vt))
ax.barh(y, vt.rel_pct, color=[C[k] for k in vt.kind], height=0.7)
ax.set_yticks(y)
ax.set_yticklabels([f"{a} vs {b}" for a, b in zip(vt.a, vt.b)], fontsize=6)
ax.invert_yaxis()
ax.set_xscale("log")
ax.set_xlabel("Relative change of the available channels (%)")
ax.grid(axis="x", lw=0.4, alpha=0.5)
for k, c in C.items():
    ax.barh([], [], color=c, label={"object": "object vs background", "drift": "drift (full vs full)",
                                     "detach": "detached vs full"}[k])
ax.legend(loc="lower right", fontsize=6, frameon=False)
fig.savefig(OUT / "fig_tank_voltage.pdf")
fig.savefig(OUT / "fig_tank_voltage.png")

# ---- image figure
z = np.load(OUT / "tank_images.npz")
n = 64
xy = (np.arange(n) + 0.5) * 2 / n - 1
X, Y = np.meshgrid(xy, xy[::-1])
disk = X ** 2 + Y ** 2 <= 1
cols = [("full_a", "Full"), ("det5_physical", "E5 off\nphysical"), ("det5_emulated", "E5 off\nemulated"),
        ("det13_physical", "E13 off\nphysical"), ("det5_13_physical", "E5+E13 off\nphysical"),
        ("det5_13_emulated", "E5+E13 off\nemulated")]
rows = [("GN", "None", "GN"), ("B2-FA", "42", "B2-FA"), ("MSF-FA", "42", "MSF-FA")]
POS = {"P3": 45 / 80, "P1": 65 / 80}
lost = {"full_a": (), "det5_physical": (5,), "det5_emulated": (5,), "det13_physical": (13,),
        "det5_13_physical": (5, 13), "det5_13_emulated": (5, 13)}
fig, axes = plt.subplots(6, 6, figsize=(6.6, 6.9), constrained_layout=True)
for bi, p in enumerate(("P3", "P1")):
    for ri, (m, s, lab) in enumerate(rows):
        r = bi * 3 + ri
        for ci, (st, title) in enumerate(cols):
            ax = axes[r, ci]
            im = z[f"{p}__{st}__{m}__{s}"].astype(float)
            im = np.where(disk, im, np.nan)
            im = im / np.nanmax(np.abs(im))
            ax.imshow(np.ma.masked_invalid(im), cmap="RdBu_r", vmin=-1, vmax=1, extent=(-1, 1, -1, 1))
            t = np.linspace(0, 2 * np.pi, 200)
            ax.plot(np.cos(t), np.sin(t), "k", lw=0.5)
            ax.plot(POS[p] + 0.125 * np.cos(t), 0.125 * np.sin(t), "k", lw=0.6)
            for e in lost[st]:
                a = np.pi / 2 - (e - 1) * np.pi / 8
                ax.plot(1.12 * np.cos(a), 1.12 * np.sin(a), "kx", ms=3.5, mew=1)
            ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_aspect("equal"); ax.axis("off")
            if r == 0:
                ax.set_title(title, fontsize=7)
        axes[r, 0].text(-1.55, 0, f"{p}  {lab}", rotation=90, ha="center", va="center", fontsize=7)
fig.savefig(OUT / "fig_tank_images.pdf")
fig.savefig(OUT / "fig_tank_images.png")
print("FIG_TANK=DONE")

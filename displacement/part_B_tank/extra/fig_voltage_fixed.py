"""Voltage figure of fig_tank.py with a correct legend (patch handles). Same data, order and style."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.patches import Patch
H = Path(__file__).resolve().parent.parent
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42, "savefig.dpi": 600})
C = {"object": "#0072B2", "drift": "#999999", "detach": "#D55E00"}; N = {"object": "object vs background", "drift": "drift (full vs full)", "detach": "detached vs full"}
v = pd.read_csv(H / "out/tank_voltage_level.csv"); v = v.assign(o=v.kind.map({k: i for i, k in enumerate(C)})).sort_values(["o", "a"]).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(3.4, 2.3), constrained_layout=True); y = np.arange(len(v))
ax.barh(y, v.rel_pct, color=[C[k] for k in v.kind], height=.7); ax.set_yticks(y); ax.set_yticklabels([f"{a} vs {b}" for a, b in zip(v.a, v.b)], fontsize=6)
ax.invert_yaxis(); ax.set_xscale("log"); ax.set_xlabel("Relative change of the available channels (%)"); ax.grid(axis="x", lw=.4, alpha=.5); ax.set_axisbelow(True)
ax.legend(handles=[Patch(color=C[k], label=N[k]) for k in C], loc="lower right", fontsize=6, frameon=False)
for e in ("pdf", "png"): fig.savefig(H / f"out_extra/fig_tank_voltage_fixed.{e}")
print("FIG_FIXED=DONE")

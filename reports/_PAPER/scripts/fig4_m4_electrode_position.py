"""Fig4: M4, D_mask vs the position of the single failed electrode (|S| = 1).

Source: reports/_FINAL/EVAL/E1/aggregate/M4_electrode_curves.csv.
Lines are the mean over seeds 42/43/44; the band is +/- 1 SD across seeds.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402

import paper_common as pc  # noqa: E402

P = pc.paths(pc.parse_root())
pc.apply_style()
m = pc.read_csv(P["e1"] / "M4_electrode_curves.csv")
g = (m.groupby(["domain", "arm", "electrode_1based"])["D_mask"]
     .agg(["mean", "std", "count"]).reset_index())
# Learned arms: three seeds. GN (B0-rows) is deterministic: one row, no band.
assert (g[g.arm != "B0-rows"]["count"] == 3).all() and (g[g.arm == "B0-rows"]["count"] == 1).all()
g["std"] = g["std"].fillna(0.0)
arms = pc.ARM_ORDER
fig, axes = plt.subplots(1, 2, figsize=(pc.IEEE_TWO_COL_IN, 2.45), constrained_layout=True)
for k, (ax, dom) in enumerate(zip(axes, ["F1", "F2"])):
    for arm in arms:
        st = pc.ARM_STYLE[arm]
        d = g[(g.domain == dom) & (g.arm == arm)].sort_values("electrode_1based")
        ax.fill_between(d.electrode_1based, d["mean"] - d["std"], d["mean"] + d["std"],
                        color=st["color"], alpha=0.18, lw=0)
        ax.plot(d.electrode_1based, d["mean"], color=st["color"], marker=st["marker"], ls=st["linestyle"],
                mfc=st["mfc"], mec=st["color"], lw=st["lw"], ms=3.2)
    ax.set_xticks(range(1, 17))
    ax.set_xlim(0.5, 16.5)
    ax.set_xlabel("Failed electrode index (|S| = 1)")
    ax.set_title(pc.DOMAIN_LABEL[dom], loc="left")
    ax.grid(axis="y")
    pc.panel_label(ax, "ab"[k])
axes[0].set_ylabel(r"$D_\mathrm{mask}$ (higher is better)")
fig.legend(handles=pc.arm_handles(arms), loc="outside lower center", ncol=5, handlelength=2.6)
pc.save_figure(fig, P, "Fig4_M4_electrode_position", g)
print("Fig4 done")

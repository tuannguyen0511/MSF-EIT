"""Fig5: E2 real data with emulated detached electrodes (descriptive).

Sources: reports/_FINAL/EVAL/E2/aggregate/seed_mean_sd.csv (learned arms,
mean +/- SD over seeds 42/43/44) and summary.csv (GN rows; deterministic, no
seed). Panels: KIT4 half-max Dice, Deng half-max Dice, lymph target Hit,
lymph decoy Hit (lower is better). At |S| = 0 fault-naive arms use their
intact aliases.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import paper_common as pc  # noqa: E402

P = pc.paths(pc.parse_root())
pc.apply_style()
sm = pc.read_csv(P["e2"] / "seed_mean_sd.csv")
su = pc.read_csv(P["e2"] / "summary.csv")
gn = su[su.seed.isna()]

panels = [("kit4", "D_half", "KIT4 (22 frames)", "Half-max Dice"),
          ("deng", "D_half", "Deng (79 frames)", "Half-max Dice"),
          ("lymph", "hit", "Lymph: 92 targets", "Target Hit rate"),
          ("lymph", "decoy_hit", "Lymph: 92 decoys", "Decoy Hit rate (lower is better)")]
offs = dict(zip(pc.ARM_ORDER, [-0.16, -0.08, 0.0, 0.08, 0.16]))
recs = []
fig, axes = plt.subplots(1, 4, figsize=(pc.IEEE_TWO_COL_IN, 2.35), constrained_layout=True)
for k, (ax, (dom, met, title, ylab)) in enumerate(zip(axes, panels)):
    for arm in pc.ARM_ORDER:
        st = pc.ARM_STYLE[arm]
        xs, ys, es = [], [], []
        for fc in (0, 1, 2):
            a = pc.ALIAS_AT_ZERO.get(arm, arm) if fc == 0 else arm
            if arm == "B0-rows":
                r = gn[(gn.arm == a) & (gn.domain == dom) & (gn.fault_count == fc)]
                if r.empty:
                    continue
                v, e = r.iloc[0][met], 0.0
            else:
                r = sm[(sm.arm == a) & (sm.domain == dom) & (sm.fault_count == fc)]
                if r.empty:
                    continue
                v, e = r.iloc[0][f"{met}_mean"], r.iloc[0][f"{met}_sd"]
            xs.append(fc + offs[arm]); ys.append(v); es.append(e)
            recs.append(dict(domain=dom, metric=met, arm=arm, source_arm=a, fault_count=fc, mean=v, sd_over_seeds=e))
        ax.errorbar(xs, ys, yerr=es, color=st["color"], marker=st["marker"], ls=st["linestyle"],
                    mfc=st["mfc"], mec=st["color"], lw=st["lw"], elinewidth=0.8, capsize=1.6, ms=3.6)
    ax.set_xticks([0, 1, 2])
    ax.set_xlim(-0.4, 2.4)
    ax.set_xlabel("Failed electrodes |S|")
    ax.set_title(title, loc="left", fontsize=7.5)
    ax.set_ylabel(ylab)
    ax.grid(axis="y")
    if met in ("hit", "decoy_hit"):
        ax.set_ylim(0, 0.55)
    pc.panel_label(ax, "abcd"[k], x=-0.30)
fig.legend(handles=pc.arm_handles(pc.ARM_ORDER), loc="outside lower center", ncol=5, handlelength=2.6)
pc.save_figure(fig, P, "Fig5_E2_real_data", pd.DataFrame(recs))
print("Fig5 done")

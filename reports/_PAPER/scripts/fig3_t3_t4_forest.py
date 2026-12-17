"""Fig3: forest plot of the paired difference MSF-FA - B2-FA in D_mask.

Source: reports/_FINAL/EVAL/E1/aggregate/T1_T4_paired.csv (noisy, 50 dB).
T3 (|S| = 1) is drawn with its pre-declared 90 % interval and the +/-0.02 TOST
margin. T4 (|S| = 2) is descriptive and uses the 95 % interval. Seed 42 is
primary; seeds 43 and 44 are shown for repeatability.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402

import paper_common as pc  # noqa: E402

P = pc.paths(pc.parse_root())
pc.apply_style()
t = pc.read_csv(P["e1"] / "T1_T4_paired.csv")
t = t[(t.claim.isin(["T3", "T4"])) & (t.metric == "D_mask") & (t.view == "noisy")
      & (t.arm == "MSF-FA") & (t.comparator == "B2-FA")]

fig, ax = plt.subplots(figsize=(pc.IEEE_ONE_COL_IN, 3.0), constrained_layout=True)
rows, labels, y = [], [], 0
seed_marker = {42: "o", 43: "s", 44: "D"}
for claim, fc in (("T3", 1), ("T4", 2)):
    for dom in ("F1", "F2"):
        for seed in (42, 43, 44):
            r = t[(t.claim == claim) & (t.domain == dom) & (t.seed == seed)]
            assert len(r) == 1, (claim, dom, seed, len(r))
            r = r.iloc[0]
            col = pc.PALETTE["proposed"] if seed == 42 else pc.PALETTE["neutral"]
            ax.plot([r.ci_low, r.ci_high], [y, y], color=col, lw=1.4 if seed == 42 else 1.0,
                    solid_capstyle="butt")
            ax.plot(r.mean_delta, y, marker=seed_marker[seed], color=col,
                    mfc=col if seed == 42 else "white", ms=4 if seed == 42 else 3.2, ls="none")
            labels.append(f"{dom}, seed {seed}")
            rows.append(dict(claim=claim, fault_count=fc, domain=dom, seed=seed, mean_delta=r.mean_delta,
                             ci_low=r.ci_low, ci_high=r.ci_high, confidence=r.confidence,
                             criterion=r.criterion, criterion_met=r.criterion_met, y=y))
            y -= 1
        y -= 0.5
    y -= 0.6
ys = [r["y"] for r in rows]
ax.set_yticks(ys)
ax.set_yticklabels(labels)
ax.axvline(0, color=pc.PALETTE["text"], lw=0.7)
for m in (-0.02, 0.02):
    ax.axvline(m, color=pc.PALETTE["traditional"], lw=0.9, ls="--")
ax.set_xlim(-0.03, 0.03)
ax.set_xlabel(r"$\Delta D_\mathrm{mask}$ = MSF-FA $-$ B2-FA")
ax.grid(axis="x")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
# Group captions on the right edge.
t3_mid = (rows[0]["y"] + rows[5]["y"]) / 2
t4_mid = (rows[6]["y"] + rows[11]["y"]) / 2
ax.text(1.02, t3_mid, "|S| = 1\nT3, 90% CI\nTOST ±0.02", transform=ax.get_yaxis_transform(),
        va="center", ha="left", fontsize=7)
ax.text(1.02, t4_mid, "|S| = 2\nT4, 95% CI\ndescriptive", transform=ax.get_yaxis_transform(),
        va="center", ha="left", fontsize=7)
ax.text(0.02, ax.get_ylim()[1], "margin", color=pc.PALETTE["traditional"], fontsize=6.5,
        ha="center", va="bottom")
import pandas as pd  # noqa: E402
pc.save_figure(fig, P, "Fig3_T3_T4_forest", pd.DataFrame(rows))
print("Fig3 done")

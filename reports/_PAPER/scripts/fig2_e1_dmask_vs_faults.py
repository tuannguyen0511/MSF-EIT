"""Fig2: E1 simulation test, D_mask vs number of failed electrodes |S|.

Source: reports/_FINAL/EVAL/E1/aggregate/summary.csv (noisy view, 50 dB).
Seed 42 (primary) is drawn with its case-bootstrap CI95; seeds 43 and 44 are
overlaid as small points. At |S| = 0 the fault-naive arms use their intact
aliases (B2-zero = B2, MSF-intact = MSF, B0-rows = B0), as pre-declared.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import paper_common as pc  # noqa: E402

P = pc.paths(pc.parse_root())
pc.apply_style()
s = pc.read_csv(P["e1"] / "summary.csv")
s = s[(s.analysis == "E1") & (s.view == "noisy") & (s.snr_db == 50)]


def rows_for(arm, fc):
    a = pc.ALIAS_AT_ZERO.get(arm, arm) if fc == 0 else arm
    return s[(s.arm == a) & (s.fault_count == fc)]


recs = []
fig, axes = plt.subplots(1, 2, figsize=(pc.IEEE_TWO_COL_IN, 2.55), sharey=False, constrained_layout=True)
offs = dict(zip(pc.ARM_ORDER, [-0.16, -0.08, 0.0, 0.08, 0.16]))
for k, (ax, dom) in enumerate(zip(axes, ["F1", "F2"])):
    for arm in pc.ARM_ORDER:
        st = pc.ARM_STYLE[arm]
        xs, ys, lo, hi = [], [], [], []
        for fc in (0, 1, 2):
            r = rows_for(arm, fc)
            r = r[r.domain == dom]
            prim = r[(r.seed == 42) | r.seed.isna()]
            if prim.empty:
                continue
            p = prim.iloc[0]
            x = fc + offs[arm]
            xs.append(x); ys.append(p.D_mask)
            lo.append(p.D_mask - p.D_mask_ci95_low); hi.append(p.D_mask_ci95_high - p.D_mask)
            recs.append(dict(domain=dom, arm=arm, fault_count=fc, seed=p.seed, D_mask=p.D_mask,
                             ci95_low=p.D_mask_ci95_low, ci95_high=p.D_mask_ci95_high, role="primary"))
            for _, q in r[r.seed.isin([43, 44])].iterrows():
                ax.plot(x, q.D_mask, marker=st["marker"], ms=2.6, mfc="none", mec=st["color"],
                        mew=0.6, ls="none", zorder=2)
                recs.append(dict(domain=dom, arm=arm, fault_count=fc, seed=q.seed, D_mask=q.D_mask,
                                 ci95_low=q.D_mask_ci95_low, ci95_high=q.D_mask_ci95_high, role="seed_overlay"))
        ax.errorbar(xs, ys, yerr=[lo, hi], color=st["color"], marker=st["marker"], ls=st["linestyle"],
                    mfc=st["mfc"], mec=st["color"], lw=st["lw"], elinewidth=0.8, capsize=1.8, zorder=3)
    ax.set_xticks([0, 1, 2])
    ax.set_xlabel("Failed electrodes |S|")
    ax.set_title(pc.DOMAIN_LABEL[dom], loc="left")
    ax.grid(axis="y")
    ax.set_xlim(-0.4, 2.4)
    pc.panel_label(ax, "ab"[k])
axes[0].set_ylabel(r"$D_\mathrm{mask}$ (higher is better)")
fig.legend(handles=pc.arm_handles(pc.ARM_ORDER), loc="outside lower center", ncol=5, handlelength=2.6)
pc.save_figure(fig, P, "Fig2_E1_Dmask_vs_faults", pd.DataFrame(recs))
print("Fig2 done")

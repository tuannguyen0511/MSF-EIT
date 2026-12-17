"""Fig7: M3, D_mask vs measurement SNR (40/50/60/70 dB), seed 42.

Source: reports/_FINAL/EVAL/E1/aggregate/M3_snr.csv (the 50 dB points are the
E1 runs reused, as pre-declared). Error bars are case-bootstrap CI95.
Top row |S| = 0, bottom row |S| = 1.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402

import paper_common as pc  # noqa: E402

P = pc.paths(pc.parse_root())
pc.apply_style()
m = pc.read_csv(P["e1"] / "M3_snr.csv")
m = m[m.seed == 42]
arm_at = {0: {"B2-zero": "B2", "MSF-intact": "MSF", "B2-FA": "B2-FA", "MSF-FA": "MSF-FA"},
          1: {"B2-zero": "B2-zero", "MSF-intact": "MSF-intact", "B2-FA": "B2-FA", "MSF-FA": "MSF-FA"}}
fig, axes = plt.subplots(2, 2, figsize=(pc.IEEE_TWO_COL_IN, 3.9), constrained_layout=True, sharex=True)
recs = []
for i, fc in enumerate((0, 1)):
    for j, dom in enumerate(("F1", "F2")):
        ax = axes[i, j]
        for style_arm, data_arm in arm_at[fc].items():
            st = pc.ARM_STYLE[style_arm]
            d = m[(m.arm == data_arm) & (m.fault_count == fc) & (m.domain == dom)].sort_values("snr_db")
            assert list(d.snr_db) == [40, 50, 60, 70], (data_arm, fc, dom, list(d.snr_db))
            ax.errorbar(d.snr_db, d.D_mask, yerr=[d.D_mask - d.D_mask_ci95_low, d.D_mask_ci95_high - d.D_mask],
                        color=st["color"], marker=st["marker"], ls=st["linestyle"], mfc=st["mfc"],
                        mec=st["color"], lw=st["lw"], elinewidth=0.8, capsize=1.6, ms=3.6)
            recs.append(d.assign(style_arm=style_arm))
        ax.set_xticks([40, 50, 60, 70])
        ax.grid(axis="y")
        ax.set_title(f"{pc.DOMAIN_LABEL[dom]}, |S| = {fc}", loc="left")
        pc.panel_label(ax, "abcd"[2 * i + j])
        if j == 0:
            ax.set_ylabel(r"$D_\mathrm{mask}$")
        if i == 1:
            ax.set_xlabel("Measurement SNR (dB)")
fig.legend(handles=pc.arm_handles(["B2-zero", "MSF-intact", "B2-FA", "MSF-FA"]), loc="outside lower center",
           ncol=4, handlelength=2.6)
import pandas as pd  # noqa: E402
pc.save_figure(fig, P, "Fig7_M3_snr", pd.concat(recs))
print("Fig7 done")

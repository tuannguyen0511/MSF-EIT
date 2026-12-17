"""Fig1: which of the 208 adjacent-drive channels are removed by a fault set.

Source: ref/protocol_adj208.npz (inj, meas: 0-based electrode pairs per
channel). A channel is removed when its drive pair or its measurement pair
touches a failed electrode. Panel (a): |S| = 1, electrode 1 (the pre-declared
example). Panel (b): |S| = 2, electrodes 1 and 9, an illustrative pair.
The 208-entry mask is the only fault input that MSF-FA receives.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

import paper_common as pc  # noqa: E402

P = pc.paths(pc.parse_root())
pc.apply_style()
proto_p = P["root"] / "ref" / "protocol_adj208.npz"
pc.SOURCES.add(proto_p)
pr = np.load(proto_p)
inj, meas = pr["inj"], pr["meas"]
assert inj.shape == meas.shape == (208, 2)


def removed(S):
    S = np.array(sorted(S))
    return np.isin(inj, S).any(1) | np.isin(meas, S).any(1)


# Arrange the 208 channels as 16 drives x 13 measurements, in protocol order.
drive_id = np.array([int(min(p)) if abs(p[0] - p[1]) == 1 else int(max(p)) for p in inj])
order = np.lexsort((np.arange(208), drive_id))
assert np.all(np.bincount(drive_id, minlength=16) == 13)

cmap = ListedColormap(["#E8EEF6", pc.PALETTE["traditional"]])
fig, axes = plt.subplots(1, 2, figsize=(pc.IEEE_TWO_COL_IN, 2.6), constrained_layout=True)
recs = []
for k, (ax, S, title) in enumerate(zip(axes, [(0,), (0, 8)],
                                        ["|S| = 1, electrode 1", "|S| = 2, electrodes 1 and 9 (example)"])):
    r = removed(S)
    grid = r[order].reshape(16, 13)
    ax.imshow(grid.T, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(16))
    ax.set_xticklabels([f"{d + 1}-{(d + 1) % 16 + 1}" for d in range(16)], rotation=90, fontsize=6)
    ax.set_yticks(range(13))
    ax.set_yticklabels(range(1, 14), fontsize=6)
    ax.set_xticks(np.arange(-0.5, 16, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 13, 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.6)
    ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Drive pair (electrodes)")
    ax.set_ylabel("Measurement index within drive")
    ax.set_title(f"{title}: {int(r.sum())} of 208 removed, {208 - int(r.sum())} kept", loc="left")
    pc.panel_label(ax, "ab"[k], x=-0.12)
    for ch in range(208):
        recs.append(dict(fault_set="+".join(str(e + 1) for e in S), channel=ch, inj_a=inj[ch, 0] + 1,
                         inj_b=inj[ch, 1] + 1, meas_a=meas[ch, 0] + 1, meas_b=meas[ch, 1] + 1,
                         removed=bool(r[ch])))
assert int(removed((0,)).sum()) == 52, int(removed((0,)).sum())
from matplotlib.patches import Patch  # noqa: E402
fig.legend(handles=[Patch(color="#E8EEF6", label="channel kept (mask = 1)"),
                    Patch(color=pc.PALETTE["traditional"], label="channel removed (mask = 0)")],
           loc="outside lower center", ncol=2)
pc.save_figure(fig, P, "Fig1_fault_channel_masks", pd.DataFrame(recs))
print("Fig1 done")

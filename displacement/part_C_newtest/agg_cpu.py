"""Reduced C2 (CPU): 300 cases, seed 42, intact and electrodes 1, 5, 9, 13 detached."""
import numpy as np, pandas as pd
from evalc import H, boot
o = np.load(H / "shard_c2_0.npz" if False else H / "cpu_c2_0.npz")["out"][:, :, :, 0]; arms = ("MSF nominal", "MSF true angles", "B2 nominal", "B2 updated J"); R = []
for h, D in enumerate((2, 4, 7)):
    for fc, sl in ((0, slice(0, 1)), (1, slice(1, 5))):
        for j, mt in enumerate(("D_mask", "D_inclusion")):
            q = o[:, h, :, sl, j].mean(-1); w = dict(D=D, faults=fc, metric=mt, **{a: round(float(np.nanmean(q[:, i])), 4) for i, a in enumerate(arms)})
            for n, a, b in (("MSFtrue-MSFnom", 1, 0), ("MSFnom-B2nom", 0, 2), ("MSFtrue-B2nom", 1, 2), ("B2upd-B2nom", 3, 2)): v = boot(q[:, a] - q[:, b]); w[n] = f"{v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]"
            R.append(w)
d = pd.DataFrame(R); d.to_csv(H / "c2_cpu_summary.csv", index=False); print(d.T.to_string())

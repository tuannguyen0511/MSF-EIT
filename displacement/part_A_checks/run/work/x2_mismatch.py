"""Inspect any registered row whose recomputed 45-degree decoy hit differs."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
B = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(B / "code"))
import lymph_score as ls
d = pd.read_pickle(B / "work/x2_scores.pkl"); reg = pd.read_csv(B / "lymph/lymph_rows_registered.csv")
reg["seed"] = reg.seed.map(lambda v: "None" if pd.isna(v) else str(int(v)))
ix = ["model", "seed", "case_id", "fault_id", "cavity"]
m = reg.merge(d[d.theta == 45][ix + ["case_idx", "hit"]].rename(columns={"hit": "dh"}), on=ix); m = m[m.decoy_hit != m.dh]
z = np.load(B / "lymph/lymph_images.npz"); G = ls.geometry_at(np.load(B / "lymph/lymph_mask.npz")["mask"], 45.0)
print("image dtype", z["B0__None"].dtype)
for r in m.itertuples():
    h = np.flatnonzero((z["flat"][:, 0] == r.case_idx) & (z["flat"][:, 1] == r.fault_id))[0]
    im = z[f"{r.model}__{r.seed}"][h].astype(float); t = G.target[int(r.cavity)]
    v = t["decoy_valid"]; a = np.where(v, abs(im - im[t["decoy_bg"]].mean()), -1).ravel(); o = np.argsort(-a)[:3]
    print(r.model, r.seed, r.case_id, "fault", r.fault_id, "cav", r.cavity, "registered", r.decoy_hit, "recomputed", r.dh)
    print(" top |dev|:", [(float(a[i]), bool(t["decoy_gt"].ravel()[i])) for i in o], "rel gap %.2e" % ((a[o[0]] - a[o[1]]) / a[o[0]]))

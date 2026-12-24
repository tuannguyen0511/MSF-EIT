"""Tables and the two registered comparisons of part D."""
import csv, json
import numpy as np, pandas as pd
from cfg import *
from evalc import boot
fs = sorted(RES.glob("test_*.npz")); q = [np.load(f) for f in fs]; Z = {k: np.concatenate([x[k] for x in q]) for k in q[0].files}; n = SPLIT["test"][0]; assert all(len(v) == n for v in Z.values()), "INCOMPLETE_TEST"
np.savez_compressed(RES / "test_cases.npz", **Z); FC = {0: slice(0, 1), 1: slice(1, 17), 2: slice(17, 25)}; MT = ("D_mask", "D_inclusion"); rows = []; cmp_ = []
m = lambda k, h, fc, j: Z[k][:, h, FC[fc], j].mean(-1)            # per case
for k in Z:
    if k.endswith("_err"): rows += [dict(model=k[:-4], D=4, angle_error=e, faults=f, metric=t, mean=np.nanmean(m(k, h, f, j))) for h, e in enumerate(ERR) for f in (0, 1) for j, t in enumerate(MT)]
    else: rows += [dict(model=k, D=D_, angle_error=0, faults=f, metric=t, mean=np.nanmean(m(k, h, f, j))) for h, D_ in enumerate(DTEST[:Z[k].shape[1]]) for f in FC for j, t in enumerate(MT)]
pd.DataFrame(rows).to_csv(RES / "means.csv", index=False)
def add(a, b, s, label, x, y, f, t): v = boot(x - y); cmp_.append(dict(a=a, b=b, seed=s, D=label, faults=f, metric=t, diff=v[0], lo90=v[1], hi90=v[2], n=v[3])); return v
PR = (("MSF-geo", "MSF-nom"), ("MSF-geo", "B2-geo"), ("B2-geo", "B2-nom"), ("MSF-geo", "ZF"), ("B2-nom", "ZF"), ("MSF-nom", "B2-nom")); main = {}
for s in SEEDS:
    for a, b in PR:
        x, y = f"{a}_s{s}", f"{b}_s{s}"
        for j, t in enumerate(MT):
            for f in FC:
                v = add(a, b, s, "mean 2,4,7", np.mean([m(x, h, f, j) for h in (1, 2, 3)], 0), np.mean([m(y, h, f, j) for h in (1, 2, 3)], 0), f, t)
                if f == 1 and j == 0: main[a, b, s] = v
                for h, D_ in enumerate(DTEST): add(a, b, s, D_, m(x, h, f, j), m(y, h, f, j), f, t)
    for a, b in (("MSF-geo", "MSF-FA"), ("B2-geo", "B2-FA")):
        for f in FC: add(a, b, s, 0, m(f"{a}_s{s}", 0, f, 0), m(f"{b}_s{s}", 0, f, 0), f, "D_mask")
    for h, e in enumerate(ERR): add("MSF-geo", "B2-geo", s, f"4, angle error {e:g}", m(f"MSF-geo_s{s}_err", h, 1, 0), m(f"B2-geo_s{s}_err", h, 1, 0), 1, "D_mask")
pd.DataFrame(cmp_).to_csv(RES / "comparisons.csv", index=False); L = ["# Part D: registered comparisons", "", "D_mask, one failed electrode, mean over 16 electrodes and D = 2, 4, 7 degrees; difference [90% CI].", ""]
for s in SEEDS:
    a, b = main["MSF-geo", "MSF-nom", s], main["MSF-geo", "B2-geo", s]; h1 = a[1] > 0; h2 = "better" if b[1] > 0 else "equivalent (+-0.02)" if b[1] > -.02 and b[2] < .02 else "non-inferior" if b[1] > -.02 else "not shown non-inferior"
    L += [f"- Seed {s}{' (primary)' if s == 42 else ''}: H1 MSF-geo minus MSF-nom {a[0]:+.4f} [{a[1]:+.4f}, {a[2]:+.4f}]: {'met' if h1 else 'NOT met'}. H2 MSF-geo minus B2-geo {b[0]:+.4f} [{b[1]:+.4f}, {b[2]:+.4f}]: {h2}{'' if h1 else ' (descriptive, H1 not met)'}."]
for s in SEEDS:                                                      # every arm of a seed must have seen the same inputs
    H = {a: [r[6] for r in csv.reader((CK / f"{a}_s{s}/steps.csv").open())][1:] for a in ARMS}; k = min(map(len, H.values())); L += [f"- Seed {s}: identical training inputs in all arms: {'yes' if len({tuple(v[:k]) for v in H.values()}) == 1 else 'NO'}."]
t = pd.DataFrame(rows); t = t[(t.metric == "D_mask") & (t.angle_error == 0)]; L += ["", "D_mask means (|S| = 0, 1, 2 by displacement):", "", "```", t.pivot_table(index="model", columns=["faults", "D"], values="mean").round(3).to_string(), "```", ""]
if TINY: L.insert(0, "TINY TRIAL: numbers have no meaning.\n")
(RES / "SUMMARY_D.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L)); print("AGG=DONE")

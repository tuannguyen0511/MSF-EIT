from base_paths import *
import numpy as np, pandas as pd
import cfg
from evalc import boot
q = [np.load(f) for f in sorted(RES.glob("part_*.npz"))]; Z = {k: np.concatenate([x[k] for x in q]) for k in q[0].files}; n = len(Z["faults"]); assert n == 5000; FC = {0: slice(0, 1), 1: slice(1, 5), 2: slice(5, 7)}; DT = {0: 0, 2: 1, 4: 2, 7: 3, "2,4,7": [1, 2, 3]}
m = lambda k, D, f, j: (lambda x: x[:, [x_ for x_ in np.atleast_1d(DT[D])]][:, :, FC[f], j].mean((1, 2)))(Z[k]); arms = sorted({k.rsplit("_s", 1)[0] for k in Z if "_s" in k}); T = ("D_mask", "D_inclusion")
M = pd.DataFrame([dict(arm=a, seed=s, D=D, faults=f, metric=t, mean=np.nanmean(m(f"{a}_s{s}", D, f, j))) for a in arms for s in (42, 43, 44) for D in DT for f in FC for j, t in enumerate(T)]); M.to_csv(RES / "means.csv", index=False)
PR = [("B2-geo ridge", x) for x in ("B2-nom", "MSF-nom", "B2-geo true", "B2-geo model", "B2-geo visible", "ZF", "MSF-geo ridge")] + [("B2-geo model", "B2-nom"), ("B2-geo visible", "B2-geo true"), ("MSF-geo ridge", "MSF-nom")]; C = []
for a, b in PR:
    for s in (42, 43, 44):
        for D in DT:
            for f in FC:
                for j, t in enumerate(T): v = boot(m(f"{a}_s{s}", D, f, j) - m(f"{b}_s{s}", D, f, j)); C.append(dict(a=a, b=b, seed=s, D=D, faults=f, metric=t, diff=v[0], lo90=v[1], hi90=v[2], n=v[3]))
C = pd.DataFrame(C); C.to_csv(RES / "comparisons.csv", index=False); L = ["# Part E: registered comparisons", "", "D_mask, one detached electrode, mean over D = 2, 4, 7 degrees; difference [90% CI].", ""]
for s in (42, 43, 44):
    ok = True
    for h, b, lim in (("H1", "B2-nom", 0), ("H2", "MSF-nom", 0), ("H3", "B2-geo true", -.02)):
        r = C[(C.a == "B2-geo ridge") & (C.b == b) & (C.seed == s) & (C.D == "2,4,7") & (C.faults == 1) & (C.metric == "D_mask")].iloc[0]; ok &= bool(r.lo90 > lim); L.append(f"- Seed {s}{' (primary)' if s == 42 else ''} {h} B2-geo (ridge) minus {b}: {r['diff']:+.4f} [{r.lo90:+.4f}, {r.hi90:+.4f}] {'met' if ok else 'NOT met'}")
X = Z["shift"].astype(float); th = 2 * np.pi * np.arange(16) / 16; import sys; from msf_runtime import SETS; Q = np.stack([np.ones(16), np.cos(th), np.sin(th)], 1); L += ["", "Shift error (deg RMS over the attached electrodes): total / visible modes / invisible modes", ""]
for f in FC:
    for D, h in list(DT.items())[:4]:
        r = {g: [0., 0., 0.] for g in ("none", "ridge", "model")}; c = 0
        for i in range(n):
            for w in range(*FC[f].indices(7)):
                al = [e for e in range(16) if e not in SETS[Z["faults"][i, w]]]; u = np.linalg.qr(Q[al])[0]; t = X[i, h, w, 0, al]; c += len(al)
                for g, p in (("none", 0 * t), ("ridge", X[i, h, w, 1, al]), ("model", X[i, h, w, 2, al])): e = p - t; v = u.T @ e; r[g][0] += e @ e; r[g][2] += v @ v; r[g][1] += e @ e - v @ v
        L.append(f"- |S|={f}, D={D}: " + "; ".join(f"{g} " + " / ".join(f"{np.sqrt(x / c):.2f}" for x in v) for g, v in r.items()))
for t in T: P = M[M.metric == t].pivot_table(index="arm", columns=["faults", "D"], values="mean", sort=False).round(3); L += ["", f"{t}, mean of three seeds", "", "```", P.to_string(), "```"]
(RES / "SUMMARY_E.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L)); print("AGG=DONE")

"""Summary of part G: registered comparisons, means, angle errors. python agg_g.py [smoke]"""
import sys
from pathlib import Path
G = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(G.parent / "part_E_selfcal/code"))
from base_paths import *
import cfg, numpy as np, pandas as pd
from evalc import boot
from msf_runtime import SETS
SM = sys.argv[1:] == ["smoke"]; RES = G / ("smoke" if SM else "results")
q = [np.load(f) for f in sorted(RES.glob("part_*.npz"))]; Z = {k: np.concatenate([x[k] for x in q]) for k in q[0].files}; n = len(Z["faults"]); assert n == (40 if SM else 2000)
PAT = ("independent", "correlated", "strong"); FC = {0: slice(0, 1), 1: slice(1, 5), 2: slice(5, 7)}; DT = {2: [0], 4: [1], 7: [2], "2,4,7": [0, 1, 2]}; T = ("D_mask", "D_inclusion"); SEEDS = (42, 43, 44)
def m(k, p, D, f, j): return Z[k][:, [3 * PAT.index(p) + h for h in DT[D]]][:, :, FC[f], j].mean((1, 2))
arms = sorted({k.rsplit("_s", 1)[0] for k in Z if "_s" in k})
M = pd.DataFrame([dict(pattern=p, arm=a, seed=s, D=D, faults=f, metric=t, mean=np.nanmean(m(f"{a}_s{s}", p, D, f, j))) for p in PAT for a in arms for s in SEEDS for D in DT for f in FC for j, t in enumerate(T)]); M.to_csv(RES / "means.csv", index=False)
PR = [("B2-geo ridge", x) for x in ("B2-nom", "MSF-nom", "B2-geo true", "B2-geo model", "B2-geo visible", "ZF", "MSF-geo ridge")] + [("B2-geo model", "B2-nom"), ("MSF-geo ridge", "MSF-nom")]; C = []
for p in PAT:
    for a, b in PR:
        for s in SEEDS:
            for D in DT:
                for f in FC:
                    for j, t in enumerate(T): v = boot(m(f"{a}_s{s}", p, D, f, j) - m(f"{b}_s{s}", p, D, f, j)); C.append(dict(pattern=p, a=a, b=b, seed=s, D=D, faults=f, metric=t, diff=v[0], lo90=v[1], hi90=v[2], n=v[3]))
C = pd.DataFrame(C); C.to_csv(RES / "comparisons.csv", index=False); L = ["# Part G: electrodes displaced together", "", "D_mask, one detached electrode, mean over D = 2, 4, 7 degrees; difference [90% CI]. Primary: correlated pattern, seed 42.", ""]
for p in PAT:
    for s in SEEDS:
        ok = True
        for h, b, lim in (("H1", "B2-nom", 0), ("H2", "MSF-nom", 0), ("H3", "B2-geo true", -.02)):
            r = C[(C.pattern == p) & (C.a == "B2-geo ridge") & (C.b == b) & (C.seed == s) & (C.D == "2,4,7") & (C.faults == 1) & (C.metric == "D_mask")].iloc[0]; ok &= bool(r.lo90 > lim)
            L.append(f"- {p}, seed {s}{' (PRIMARY)' if s == 42 and p == 'correlated' else ''} {h} B2-geo (ridge) minus {b}: {r['diff']:+.4f} [{r.lo90:+.4f}, {r.hi90:+.4f}] {'met' if ok else 'NOT met'}")
L += ["", "Change of the gain, B2-geo (ridge) minus B2-nom, relative to the independent pattern (paired, seed 42, one detached, D = 2, 4, 7)", ""]; g = lambda p, s: m(f"B2-geo ridge_s{s}", p, "2,4,7", 1, 0) - m(f"B2-nom_s{s}", p, "2,4,7", 1, 0)
for p in PAT[1:]: v = boot(g(p, 42) - g("independent", 42)); L.append(f"- {p}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]")
X = Z["shift"].astype(float); th = 2 * np.pi * np.arange(16) / 16; Q = np.stack([np.ones(16), np.cos(th), np.sin(th)], 1); R = []
for f in FC:
    acc = {}
    for i in range(n):
        for w in range(*FC[f].indices(7)):
            al = [e for e in range(16) if e not in SETS[Z["faults"][i, w]]]; u = np.linalg.qr(Q[al])[0]; t = X[i, :, w, 0][:, al]
            for gname, x in (("none", 0 * t), ("ridge", X[i, :, w, 1][:, al]), ("model", X[i, :, w, 2][:, al])): e = x - t; v = e @ u; tot, inv = (e**2).sum(1), (v**2).sum(1); acc[gname] = acc.get(gname, 0) + np.stack([tot, tot - inv, inv, np.full(9, len(al))])
    for gname, a in acc.items(): R += [dict(pattern=PAT[h // 3], D=(2, 4, 7)[h % 3], faults=f, estimate=gname, total=np.sqrt(a[0, h] / a[3, h]), visible=np.sqrt(a[1, h] / a[3, h]), invisible=np.sqrt(a[2, h] / a[3, h])) for h in range(9)]
R = pd.DataFrame(R); R.to_csv(RES / "angle_errors.csv", index=False); L += ["", "Angle error (deg RMS over the attached electrodes): total, visible modes, invisible modes", "", "```", R.set_index(["faults", "pattern", "D", "estimate"]).unstack("estimate").round(2).to_string(), "```"]
for t in T:
    for p in PAT: P = M[(M.metric == t) & (M.pattern == p)].pivot_table(index="arm", columns=["faults", "D"], values="mean", sort=False).round(3); L += ["", f"{t}, {p}, mean of three seeds", "", "```", P.to_string(), "```"]
(RES / "SUMMARY_G.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L)); print("AGG=DONE")

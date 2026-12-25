"""Summary of part H: python agg_h.py [smoke]"""
import sys, json
from pathlib import Path
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H.parent / "part_E_selfcal/code"))
from base_paths import *
import cfg, numpy as np, pandas as pd
from evalc import boot
from msf_runtime import SETS
SM = sys.argv[1:] == ["smoke"]; RES = H / ("smoke" if SM else "results"); FC = {0: slice(0, 1), 1: slice(1, 5), 2: slice(5, 7)}; T = ("D_mask", "D_inclusion"); SEEDS = (42, 43, 44); GE = ("true", "ridge", "model", "joint"); Z, NM = {}, {}
for g in ("circ", "limb", "snr"):
    q = [np.load(f) for f in sorted(RES.glob(f"{g}_part_*.npz"))]; Z[g] = {k: np.concatenate([x[k] for x in q]) for k in q[0].files}; NM[g] = json.loads((RES / f"sets_{g}.json").read_text()); assert len(Z[g]["faults"]) == (40 if SM else 2000 if g == "circ" else 1000)
def m(g, arm, s, names, f=1, j=0): return Z[g][f"{arm}_s{s}"][:, [NM[g].index(x) for x in names]][:, :, FC[f], j].mean((1, 2))
C3 = ("circle_D2", "circle_D4", "circle_D7"); C = []; M = []; ang = []
UN = {g: [(x, (x,)) for x in NM[g]] + ([("circle_D2,4,7", C3)] if g == "circ" else []) for g in Z}
for g in Z:
    arms = sorted({k.rsplit("_s", 1)[0] for k in Z[g] if "_s" in k})
    for lab, names in UN[g]:
        for f in FC:
            for j, t in enumerate(T):
                for s in SEEDS:
                    for a in arms:
                        x = m(g, a, s, names, f, j)
                        if np.isfinite(x).any(): M.append(dict(group=g, set=lab, arm=a, seed=s, faults=f, metric=t, mean=np.nanmean(x)))
                    for a, b in (("B2-geo ridge", "ZF-ref"), ("B2-geo ridge", "B2-geo joint"), ("B2-geo ridge", "B2-nom"), ("B2-geo ridge", "B2-geo true"), ("B2-geo ridge", "MSF-nom"), ("ZF-ref", "ZF"), ("ZF-ref", "MSF-nom"), ("B2-geo joint", "B2-nom"), ("B2-geo true", "B2-nom"), ("ZF-ref", "B2-nom")):
                        if a not in arms or b not in arms: continue
                        x = m(g, a, s, names, f, j) - m(g, b, s, names, f, j)
                        if np.isfinite(x).any() and (f == 1 or s == 42): v = boot(x); C.append(dict(group=g, set=lab, a=a, b=b, seed=s, faults=f, metric=t, diff=v[0], lo90=v[1], hi90=v[2], n=v[3]))
    X = Z[g]["shift"].astype(float); th = 2 * np.pi * np.arange(16) / 16; Q = np.stack([np.ones(16), np.cos(th), np.sin(th)], 1); FK = Z[g]["faults"]
    for f in FC:
        A = {}
        for i in range(len(X)):
            for w in range(*FC[f].indices(7)):
                al = [e for e in range(16) if e not in SETS[FK[i, w]]]; u = np.linalg.qr(Q[al])[0]; tr = X[i, :, w, 0][:, al]
                for k, x in [("nominal", 0 * tr)] + [(e, X[i, :, w, q][:, al]) for q, e in enumerate(GE) if q]: e = x - tr; tot, inv = (e**2).sum(1), ((e @ u)**2).sum(1); A[k] = A.get(k, 0) + np.stack([tot, tot - inv, inv, np.full(len(tr), len(al)), (x**2).sum(1)])
        for k, a in A.items():
            for h, x in enumerate(NM[g]):
                if np.isfinite(a[0, h]): r = np.sqrt(a[[0, 1, 2, 4], h] / a[3, h]); ang.append(dict(group=g, set=x, faults=f, estimate=k, error=r[0], visible=r[1], invisible=r[2], reported=r[3]))
C, M, A = pd.DataFrame(C), pd.DataFrame(M), pd.DataFrame(ang); C.to_csv(RES / "comparisons.csv", index=False); M.to_csv(RES / "means.csv", index=False); A.to_csv(RES / "angle_errors.csv", index=False)
L = ["# Part H: further checks", "", "D_mask, one detached electrode, difference [90% CI]; seed 42 is primary", ""]
for h, b, st, lim in (("A", "ZF-ref", "circle_D2,4,7", 0), ("B", "B2-geo joint", "circle_D2,4,7", -.01), ("C1", "B2-nom", "limb_D4", 0), ("C2", "B2-nom", "limb_D0", -.02)):
    for s in SEEDS: r = C[(C.a == "B2-geo ridge") & (C.b == b) & (C.set == st) & (C.seed == s) & (C.faults == 1) & (C.metric == "D_mask")].iloc[0]; L.append(f"- {h}, seed {s}: B2-geo (ridge) minus {b}, {st}: {r['diff']:+.4f} [{r.lo90:+.4f}, {r.hi90:+.4f}] {'met' if r.lo90 > lim else 'NOT met'}")
L += ["", "Differences, seed 42, one detached, D_mask", "", "```", C[(C.seed == 42) & (C.faults == 1) & (C.metric == "D_mask")].assign(v=lambda q: [f"{a:+.4f} [{b:+.4f},{c:+.4f}]" for a, b, c in zip(q["diff"], q.lo90, q.hi90)], pair=lambda q: q.a + " - " + q.b).pivot_table(index=["group", "set"], columns="pair", values="v", aggfunc="first", sort=False).fillna("").to_string(), "```"]
for t in T: L += ["", f"{t}, mean of three seeds, one detached", "", "```", M[(M.metric == t) & (M.faults == 1)].pivot_table(index=["group", "set"], columns="arm", values="mean", sort=False).round(3).to_string(), "```"]
L += ["", "Angles, one detached (deg RMS over the attached electrodes): error against the true disk angles; reported = size of the estimate", "", "```", A[A.faults == 1].pivot_table(index=["group", "set"], columns="estimate", values=["error", "visible", "reported"], sort=False).round(2).to_string(), "```"]
(RES / "SUMMARY_H.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L)); print("AGG=DONE")

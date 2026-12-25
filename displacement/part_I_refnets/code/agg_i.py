"""Summary of part I: python agg_i.py [smoke]"""
import sys, json; from pathlib import Path
I = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(I.parent / "part_E_selfcal/code"))
from base_paths import *
import cfg, numpy as np, pandas as pd; from evalc import boot
SM = sys.argv[1:] == ["smoke"]; RES = I / ("smoke" if SM else "results"); FC = {0: slice(0, 1), 1: slice(1, 5), 2: slice(5, 7)}; T = ("D_mask", "D_inclusion"); SEEDS = (42, 43, 44); Z, NM, C, M = {}, {}, [], []
for g, n in (("circ", 2000), ("limb", 1000)): q = [np.load(f) for f in sorted(RES.glob(f"{g}_part_*.npz"))]; Z[g] = {k: np.concatenate([x[k] for x in q]) for k in q[0].files}; NM[g] = json.loads((RES / f"sets_{g}.json").read_text()); assert len(Z[g]["faults"]) == (40 if SM else n)
m = lambda g, a, s, names, f, j: Z[g][f"{a}_s{s}"][:, [NM[g].index(x) for x in names]][:, :, FC[f], j].mean((1, 2)); PR = [("B2-geo-ref ridge", x) for x in ("B2-nom-ref", "ZF-ref", "B2-geo-ref true", "B2-geo ridge")] + [("B2-nom-ref", "ZF-ref"), ("ZF-ref", "B2-geo ridge"), ("B2-geo ridge", "B2-nom"), ("B2-geo ridge", "MSF-nom")]
for g in Z:
    arms = sorted({k.rsplit("_s", 1)[0] for k in Z[g] if "_s" in k})
    for lab, names in [(x, (x,)) for x in NM[g]] + ([("circle_D2,4,7", ("circle_D2", "circle_D4", "circle_D7"))] if g == "circ" else []):
        for f in FC:
            for j, t in enumerate(T):
                for s in SEEDS:
                    M += [dict(set=lab, arm=a, seed=s, faults=f, metric=t, mean=np.nanmean(m(g, a, s, names, f, j))) for a in arms]
                    for a, b in PR: v = boot(m(g, a, s, names, f, j) - m(g, b, s, names, f, j)); C.append(dict(set=lab, a=a, b=b, seed=s, faults=f, metric=t, diff=v[0], lo90=v[1], hi90=v[2], n=v[3]))
C, M = pd.DataFrame(C), pd.DataFrame(M); C.to_csv(RES / "comparisons.csv", index=False); M.to_csv(RES / "means.csv", index=False); L = ["# Part I: networks that read the reference frame", "", "D_mask, one detached electrode, mean over D = 2, 4, 7, difference [90% CI]; seed 42 is primary", ""]
for h, b in (("P1", "B2-nom-ref"), ("P2", "ZF-ref")):
    for s in SEEDS: r = C[(C.a == "B2-geo-ref ridge") & (C.b == b) & (C.set == "circle_D2,4,7") & (C.seed == s) & (C.faults == 1) & (C.metric == "D_mask")].iloc[0]; L.append(f"- {h}, seed {s}: B2-geo-ref (ridge) minus {b}: {r['diff']:+.4f} [{r.lo90:+.4f}, {r.hi90:+.4f}] {'met' if r.lo90 > 0 else 'NOT met'}")
for t in T: L += ["", f"Differences, {t}, seed 42, one detached", "", "```", C[(C.seed == 42) & (C.faults == 1) & (C.metric == t)].assign(v=lambda q: [f"{a:+.4f} [{b:+.4f},{c:+.4f}]" for a, b, c in zip(q["diff"], q.lo90, q.hi90)], pair=lambda q: q.a + " - " + q.b).pivot_table(index="set", columns="pair", values="v", aggfunc="first", sort=False).to_string(), "```", "", f"{t}, mean of three seeds", "", "```", M[M.metric == t].pivot_table(index=["faults", "set"], columns="arm", values="mean", sort=False).round(3).to_string(), "```"]
(RES / "SUMMARY_I.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L)); print("AGG=DONE")

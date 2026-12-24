"""X2 analysis: angle null, signed hit, discrimination with cluster bootstrap, per cavity / phantom tables."""
from pathlib import Path
import numpy as np, pandas as pd
B = Path(__file__).resolve().parent.parent; R = B / "results"; SEED, NB = 20261222, 10000
d = pd.read_pickle(B / "work/x2_scores.pkl")
d["phantom"] = d.case_id.str.extract(r"lymph_(\d)pct", expand=False).astype(int); d["shit"] = d.hit * d.neg
arm = {("B0", 0): "B0", ("B0", 1): "B0-rows", ("B2", 0): "B2", ("B2", 1): "B2-zero", ("MSF", 0): "MSF", ("MSF", 1): "MSF-intact"}
def add_arm(t):
    t["arm"] = [arm.get((m, int(f > 0)), m) for m, f in zip(t.model, t.fault_count)]
    return t
ix = ["model", "seed", "case_id", "phantom", "fault_id", "fault_count", "cavity"]
W = d[d.theta == 0].set_index(ix)[["hit", "shit"]]
W[["d45", "sd45"]] = d[d.theta == 45].set_index(ix)[["hit", "shit"]]
E, U = d[d.eligible == True], d[d.theta > 0]
W["null"] = E.groupby(ix).hit.mean(); W["null_usable"] = U.groupby(ix).hit.mean(); W["snull"] = E.groupby(ix).shit.mean()
W = W.reset_index(); assert not W.isna().any().any() and len(W) == 29900
k = ["model", "fault_count", "seed"]
# 1 angle null; 3 signed: per-seed means then mean +- SD over seeds
S = W.groupby(k)[["hit", "d45", "null", "null_usable", "shit", "sd45", "snull"]].mean()
S["null_pooled_angles"] = E.groupby(k).hit.mean()
S = add_arm(S.reset_index()); S.to_csv(R / "x2_rates_per_seed.csv", index=False)
v = ["hit", "d45", "null", "null_pooled_angles", "null_usable", "shit", "sd45", "snull"]
T = S.groupby(["arm", "model", "fault_count"])[v].agg(["mean", "std"]); T.columns = ["_".join(c) for c in T.columns]
T = T.reset_index(); T.to_csv(R / "x2_rates_summary.csv", index=False)
print(T[["arm", "fault_count"] + [c for c in T if c.endswith("_mean")]].round(3).to_string(index=False))
n = E.groupby(["model", "fault_count", "seed", "cavity"]).hit.mean().groupby(level=[0, 1, 3]).mean().unstack(); n.columns = [f"cav{c}" for c in n]
add_arm(n.reset_index()).to_csv(R / "x2_angle_null_by_cavity.csv", index=False)
# 4 cluster bootstrap: same resamples for every model; ratio of sums, so the estimate equals the row mean
rng = np.random.default_rng(SEED); P = [3, 5, 7, 9]
ph = rng.integers(0, 4, (NB, 4)); cv = rng.integers(0, 4, (NB, 4, 4)); wt = np.zeros((NB, 16))
np.add.at(wt, (np.arange(NB)[:, None, None], 4 * ph[:, :, None] + cv), 1)
rows = []
def boot(g):
    out = {}
    for name, c in (("hit_minus_decoy45", "d45"), ("hit_minus_anglenull", "null"), ("hit_minus_usablenull", "null_usable")):
        x = (g.hit - g[c]); a = x.groupby([g.phantom, g.cavity]).agg(["sum", "count"]).reindex(pd.MultiIndex.from_product([P, range(1, 5)]))
        b = wt @ a["sum"].to_numpy() / (wt @ a["count"].to_numpy()); out[name] = x.mean(); out[name + "_lo"], out[name + "_hi"] = np.percentile(b, [2.5, 97.5])
    return out
for (m, f), g in W.groupby(["model", "fault_count"]):
    for s, q in g.groupby("seed"): rows.append(dict(model=m, fault_count=f, seed=s, **boot(q)))
    if g.seed.nunique() > 1: rows.append(dict(model=m, fault_count=f, seed="mean", **boot(g)))
D = add_arm(pd.DataFrame(rows)); D.to_csv(R / "x2_discrimination.csv", index=False)
print(D[D.seed.isin(["None", "mean"])].drop(columns="model").round(3).to_string(index=False))
sig = D[D.seed.isin(["None", "mean"])]; print("CI above 0: decoy45", (sig.hit_minus_decoy45_lo > 0).sum(), "anglenull", (sig.hit_minus_anglenull_lo > 0).sum(), "usable-angle null", (sig.hit_minus_usablenull_lo > 0).sum(), "of", len(sig))
se = D[~D.seed.isin(["None", "mean"])]; print("single-seed CIs above 0 (of 3 seeds):"); print(se.assign(a=se.hit_minus_decoy45_lo > 0, b=se.hit_minus_anglenull_lo > 0, c=se.hit_minus_usablenull_lo > 0).groupby(["arm", "fault_count"])[["a", "b", "c"]].sum().rename(columns=dict(a="decoy45", b="anglenull", c="usablenull")).to_string())
# 5 per cavity, phantom
Q = W[W.model.isin(["B0", "B2-FA", "MSF-FA"])]
for by in ("cavity", "phantom"):
    t = Q.groupby(["model", "fault_count", "seed", by])[["hit", "d45", "null"]].mean().groupby(level=[0, 1, 3]).mean().reset_index()
    add_arm(t).to_csv(R / f"x2_by_{by}.csv", index=False)
    print(t.pivot(index=["model", "fault_count"], columns=by, values=["hit", "null"]).round(3).to_string())
t = Q.groupby(["model", "fault_count", "seed", "phantom", "cavity"])[["hit", "d45", "null"]].mean().groupby(level=[0, 1, 3, 4]).mean().reset_index()
add_arm(t).to_csv(R / "x2_by_phantom_cavity.csv", index=False); print("X2_ANALYSIS=DONE")

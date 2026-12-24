"""POST HOC: signed hits (peak is a decrease) against the signed 45-degree decoy, signed angle null and signed position null.
Same two-stage cluster bootstrap and seed as x2_analysis.py / x2b_position_null.py."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from x2b_position_null import B, KEYS, setup
ARM = {("B0", 1): "B0-rows", ("B2", 1): "B2-zero", ("MSF", 1): "MSF-intact"}
def job(a):
    key, c = a; s = setup()[c]; ims = np.load(B / "lymph/lymph_images.npz")[key].astype(float); H = []
    for dr, dc in s["L"]:
        v = ims[:, s["rr"] + dr, s["cc"] + dc]; d = v - v[:, ~s["tg"]].mean(1, keepdims=True); k = np.abs(d).argmax(1)
        H.append(s["tg"][k] & (d[np.arange(len(d)), k] < 0))
    return key, c, np.mean(H, 0)
if __name__ == "__main__":
    d = pd.read_pickle(B / "work/x2_scores.pkl"); d["s"] = d.hit * d.neg; ix = ["key", "case_idx", "fault_id", "cavity"]
    W = d[d.theta == 0].set_index(ix)[["model", "seed", "case_id", "fault_count", "s"]].rename(columns={"s": "hit"})
    W["decoy45"] = d[d.theta == 45].set_index(ix).s; W["angle_null"] = d[d.eligible == True].groupby(ix).s.mean(); W = W.reset_index()
    flat = np.load(B / "lymph/lymph_images.npz")["flat"]
    with ProcessPoolExecutor(13) as ex: P = pd.concat([pd.DataFrame(dict(key=k, cavity=c, case_idx=flat[:, 0], fault_id=flat[:, 1], position_null=h)) for k, c, h in ex.map(job, [(k, c) for c in (3, 2, 1) for k in KEYS])])
    W = W.merge(P, on=ix, how="left"); W["phantom"] = W.case_id.str.extract(r"lymph_(\d)pct", expand=False).astype(int)
    W["arm"] = [ARM.get((m, int(f > 0)), m) for m, f in zip(W.model, W.fault_count)]; R = []; NB = 10000
    def boot(u, null, cavs):
        k = len(cavs); rng = np.random.default_rng(20261222); ph = rng.integers(0, 4, (NB, 4)); cv = rng.integers(0, k, (NB, 4, k)); w = np.zeros((NB, 4 * k))
        np.add.at(w, (np.arange(NB)[:, None, None], k * ph[:, :, None] + cv), 1); u = u[u.cavity.isin(cavs)]
        z = (u.hit - u[null]).groupby([u.phantom, u.cavity]).agg(["sum", "count"]).reindex(pd.MultiIndex.from_product([[3, 5, 7, 9], cavs]))
        b = w @ z["sum"].to_numpy() / (w @ z["count"].to_numpy()); return u.hit.mean(), u[null].mean(), (u.hit - u[null]).mean(), *np.percentile(b, [2.5, 97.5])
    for (a, f), q in W.groupby(["arm", "fault_count"]):
        for s, u in list(q.groupby("seed")) + ([("mean", q)] if q.seed.nunique() > 1 else []):
            for n, cavs in (("decoy45", [1, 2, 3, 4]), ("angle_null", [1, 2, 3, 4]), ("position_null", [1, 2, 3])):
                h, m, e, lo, hi = boot(u, n, cavs); R.append(dict(arm=a, fault_count=f, seed=s, null=n, signed_hit=h, signed_null=m, diff=e, lo=lo, hi=hi))
    R = pd.DataFrame(R); R.to_csv(B / "results/x2c_signed_discrimination.csv", index=False); print(R[R.seed.isin(["None", "mean"])].round(3).to_string(index=False))
    c = W.groupby(["arm", "fault_count", "cavity"])[["hit", "decoy45", "angle_null", "position_null"]].mean().reset_index(); c.to_csv(B / "results/x2c_signed_by_cavity.csv", index=False)
    # paired model contrast on the decoy, unsigned and signed
    print("X2C=DONE")

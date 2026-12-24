"""POST HOC addition to X2: translation null. The cavity ROI and target are shifted by whole pixels to every position whose
full ROI lies in the disk and touches neither a true cavity nor bone. Hit rule identical to metrics.evaluate_roi."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
B = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(B / "code"))
import lymph_score as ls
KEYS = ["B0__None"] + [f"{m}__{s}" for m in ("B2-FA", "MSF-FA", "B2", "MSF") for s in (42, 43, 44)]
def setup():
    mask = np.load(B / "lymph/lymph_mask.npz")["mask"]; g = ls.geometry_at(mask, 45.0); out = {}
    for c in range(1, 5):
        t = g.target[c]; rr, cc = np.nonzero(t["roi"]); tg = t["gt"][rr, cc]; L = []
        bad = (mask > 0) | ~g.disk
        for dr in range(-63, 64):
            for dc in range(-63, 64):
                r, q = rr + dr, cc + dc
                if r.min() >= 0 and q.min() >= 0 and r.max() < 64 and q.max() < 64 and not bad[r, q].any(): L.append((dr, dc))
        ctr = np.array([rr[tg].mean(), cc[tg].mean()]); rad = lambda s: np.hypot(*(ctr + s - 31.5)) / 32
        cov = np.zeros((64, 64), bool)
        for a, b in L: cov[rr + a, cc + b] = True
        out[c] = dict(rr=rr, cc=cc, tg=tg, L=L, rad=np.array([rad(np.array(s)) for s in L]), r0=rad(np.zeros(2)), cov=cov.sum() / len(rr), ang=mask, g=g)
    return out
def hits(v, tg):
    dev = np.abs(v - v[:, ~tg].mean(1, keepdims=True)); return tg[dev.argmax(1)]
def job(a):
    key, c = a; s = setup()[c]; ims = np.load(B / "lymph/lymph_images.npz")[key].astype(float)
    if not s["L"]: return key, c, None, None
    H = np.stack([hits(ims[:, s["rr"] + dr, s["cc"] + dc], s["tg"]) for dr, dc in s["L"]], 1)
    near = np.abs(s["rad"] - s["r0"]) <= .15
    for h in range(0, 575, 97):   # check against the bundled scorer at one shifted position
        dr, dc = s["L"][len(s["L"]) // 2]; m = ls.m; g = s["g"]; sh = lambda x: np.roll(x, (dr, dc), (0, 1)); t = g.target[c]
        d = dict(t, valid=sh(t["roi"]), bg=sh(t["roi"] & ~t["gt"]), gt=sh(t["gt"]))
        assert m.evaluate_roi(np.where(g.disk, ims[h], np.nan), m.Geometry(g.mask, g.disk, g.x, g.y, {c: d}), c)["hit"] == H[h, len(s["L"]) // 2]
    return key, c, H.mean(1), H[:, near].mean(1) if near.any() else None
if __name__ == "__main__":
    S = setup(); e = pd.DataFrame([dict(cavity=c, n_positions=len(s["L"]), covered_area_in_ROI_units=s["cov"], radius_true=s["r0"],
        radius_min=s["rad"].min() if len(s["L"]) else np.nan, radius_max=s["rad"].max() if len(s["L"]) else np.nan, n_within_0p15_radius=int((abs(s["rad"] - s["r0"]) <= .15).sum())) for c, s in S.items()])
    e.to_csv(B / "results/x2b_positions.csv", index=False); print(e.round(3).to_string(index=False))
    with ProcessPoolExecutor(13) as ex: res = list(ex.map(job, [(k, c) for c in (4, 3, 2, 1) for k in KEYS]))
    flat = np.load(B / "lymph/lymph_images.npz")["flat"]; T = []
    for k, c, a, n in res:
        if a is not None: T.append(pd.DataFrame(dict(key=k, cavity=c, case_idx=flat[:, 0], fault_id=flat[:, 1], pos=a, pos_near=np.nan if n is None else n)))
    d = pd.read_pickle(B / "work/x2_scores.pkl"); d = d[d.theta == 0].merge(pd.concat(T), on=["key", "cavity", "case_idx", "fault_id"], how="left")
    d["phantom"] = d.case_id.str.extract(r"lymph_(\d)pct", expand=False).astype(int); d.to_csv(B / "results/x2b_rows.csv", index=False)
    arms = {("B0", 1): "B0-rows", ("B2", 1): "B2-zero", ("MSF", 1): "MSF-intact"}; d["arm"] = [arms.get((m, int(f > 0)), m) for m, f in zip(d.model, d.fault_count)]
    cavs = sorted(d[d.pos.notna()].cavity.unique()); print("cavities with a position null:", cavs)
    rng = np.random.default_rng(20261222); NB = 10000; k = len(cavs); ph = rng.integers(0, 4, (NB, 4)); cv = rng.integers(0, k, (NB, 4, k)); w = np.zeros((NB, 4 * k))
    np.add.at(w, (np.arange(NB)[:, None, None], k * ph[:, :, None] + cv), 1); mi = pd.MultiIndex.from_product([[3, 5, 7, 9], cavs]); R = []
    for (a, f), q in d[d.pos.notna()].groupby(["arm", "fault_count"]):
        for s, u in [(s, u) for s, u in q.groupby("seed")] + ([("mean", q)] if q.seed.nunique() > 1 else []):
            z = (u.hit - u.pos).groupby([u.phantom, u.cavity]).agg(["sum", "count"]).reindex(mi); b = w @ z["sum"].to_numpy() / (w @ z["count"].to_numpy())
            R.append(dict(arm=a, fault_count=f, seed=s, hit=u.hit.mean(), position_null=u.pos.mean(), diff=(u.hit - u.pos).mean(), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
    R = pd.DataFrame(R); R.to_csv(B / "results/x2b_discrimination.csv", index=False); print(R[R.seed.isin(["None", "mean"])].round(3).to_string(index=False))
    c = d.groupby(["arm", "fault_count", "cavity"])[["hit", "pos", "pos_near"]].mean().reset_index(); c.to_csv(B / "results/x2b_by_cavity.csv", index=False)
    print(c.pivot(index=["arm", "fault_count"], columns="cavity", values=["hit", "pos", "pos_near"]).round(2).to_string()); print("X2B=DONE")

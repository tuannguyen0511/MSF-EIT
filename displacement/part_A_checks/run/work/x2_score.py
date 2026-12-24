"""X2 scoring: target, all decoy angles (5..355 step 5), synthetic smooth-noise null. Uses code/lymph_score.py unchanged."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter
B = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(B / "code"))
import lymph_score as ls
ANG = list(range(5, 360, 5)); SEED = 20261222; NSYN = 2000; PAD = 48
KEYS = ["B0__None"] + [f"{m}__{s}" for m in ("B2-FA", "MSF-FA", "B2", "MSF") for s in (42, 43, 44)]
_c = {}
def geoms():
    if not _c:
        mask = np.load(B / "lymph/lymph_mask.npz")["mask"]
        _c["mask"] = mask; _c["g"] = {t: ls.geometry_at(mask, float(t)) for t in ANG}
    return _c["mask"], _c["g"]

def job(a):
    key, h0, h1 = a
    mask, G = geoms()
    z = np.load(B / "lymph/lymph_images.npz"); ims, flat = z[key][h0:h1], z["flat"][h0:h1]
    us = {(t, c): ls.usable(G[t], c) for t in ANG for c in range(1, 5)}
    out = []
    for im, (ci, fid) in zip(ims, flat):
        for c in range(1, 5):
            r = ls.score(im, G[45], c, False)
            out.append((key, int(ci), int(fid), c, 0, int(r["hit"]), int(r["peak_sign"] < 0)))
            for t in ANG:
                if us[t, c]:
                    r = ls.score(im, G[t], c, True)
                    out.append((key, int(ci), int(fid), c, t, int(r["hit"]), int(r["peak_sign"] < 0)))
    return out

def synth(a):
    sig, k, n = a
    _, G = geoms(); rng = np.random.default_rng([SEED, sig, k]); out = []
    for _ in range(n):
        im = gaussian_filter(rng.standard_normal((64 + 2 * PAD,) * 2), sig)[PAD:-PAD, PAD:-PAD]
        out.append([[r["hit"], r["peak_sign"] < 0] for r in (ls.score(im, G[45], c, False) for c in range(1, 5))])
    return sig, np.array(out, int)

if __name__ == "__main__":
    mask, G = geoms(); real = (mask >= 1) & (mask <= 4); rows = []
    for c in range(1, 5):
        for t in ANG:
            d = G[t].target[c]
            rows.append(dict(cavity=c, theta=t, usable=ls.usable(G[t], c), overlap_cavity_px=int((d["decoy_roi"] & real).sum()),
                             overlap_bone_px=int((d["decoy_roi"] & (mask == 5)).sum()), n_target=int(d["decoy_target"].sum()), n_valid=int(d["decoy_valid"].sum())))
    g = pd.DataFrame(rows); g["eligible"] = g.usable & (g.overlap_cavity_px == 0); g["area_fraction"] = g.n_target / g.n_valid
    g.to_csv(B / "results/x2_angle_eligibility.csv", index=False)
    print(g.groupby("cavity").agg(usable=("usable", "sum"), eligible=("eligible", "sum")).to_string())
    for c in range(1, 5): print("cavity", c, "eligible angles:", g[(g.cavity == c) & g.eligible].theta.tolist())
    print("theta=45 eligible:", g[g.theta == 45][["cavity", "eligible", "overlap_cavity_px"]].to_dict("records"))
    with ProcessPoolExecutor(14) as ex:
        res = ex.map(job, [(k, h, min(h + 115, 575)) for k in KEYS for h in range(0, 575, 115)])
        syn = ex.map(synth, [(s, k, 200) for s in (2, 4, 8) for k in range(NSYN // 200)])
        d = pd.DataFrame([r for x in res for r in x], columns=["key", "case_idx", "fault_id", "cavity", "theta", "hit", "neg"])
        syn = list(syn)
    d[["model", "seed"]] = d.key.str.split("__", expand=True)
    d["fault_count"] = np.select([d.fault_id == 0, d.fault_id <= 16], [0, 1], 2)
    d = d.merge(g[["cavity", "theta", "eligible"]], how="left", on=["cavity", "theta"])
    names = json.loads((B / "lymph/lymph_case_order.json").read_text()); d["case_id"] = d.case_idx.map(dict(enumerate(names)))
    d.to_pickle(B / "work/x2_scores.pkl")
    # parity against every registered row (all 13 model-seed keys)
    reg = pd.read_csv(B / "lymph/lymph_rows_registered.csv"); reg["seed"] = reg.seed.map(lambda v: "None" if pd.isna(v) else str(int(v)))
    ix = ["model", "seed", "case_id", "fault_id", "cavity"]
    m = reg.merge(d[d.theta == 0][ix + ["hit"]].rename(columns={"hit": "h"}), on=ix).merge(d[d.theta == 45][ix + ["hit"]].rename(columns={"hit": "dh"}), on=ix)
    print(f"PARITY rows={len(m)}/{len(reg)} hit_mismatch={(m.hit != m.h).sum()} decoy_mismatch={(m.decoy_hit != m.dh).sum()}")
    rr = []
    for s in (2, 4, 8):
        a = np.concatenate([x for q, x in syn if q == s]); assert len(a) == NSYN
        for c in range(4):
            t = G[45].target[c + 1]; h = a[:, c, 0]
            rr.append(dict(sigma_px=s, cavity=c + 1, n=NSYN, hit_rate=h.mean(), mc_se=h.std(ddof=1) / NSYN**.5, signed_hit_rate=(h & a[:, c, 1]).mean(), target_area_fraction=t["gt"].sum() / t["valid"].sum()))
        rr.append(dict(sigma_px=s, cavity="mean", n=NSYN, hit_rate=a[:, :, 0].mean(), mc_se=a[:, :, 0].mean(1).std(ddof=1) / NSYN**.5, signed_hit_rate=(a[:, :, 0] & a[:, :, 1]).mean(), target_area_fraction=np.nan))
    r = pd.DataFrame(rr); r.to_csv(B / "results/x2_synthetic_null.csv", index=False); print(r.round(4).to_string(index=False)); print("X2_SCORE=DONE")

"""C3: phantom results by frequency band (50-70 vs 80-100 kHz) and per phantom, from the existing scores (angle null, 45-degree decoy)."""
from pathlib import Path
import pandas as pd
H = Path(__file__).resolve().parent; d = pd.read_pickle(H.parent / "part_A_checks/run/work/x2_scores.pkl"); d = d[d.model.isin(["B0", "B2-FA", "MSF-FA"])]; d["s"] = d.hit * d.neg
ix = ["key", "case_idx", "fault_id", "cavity"]; W = d[d.theta == 0].set_index(ix)[["model", "seed", "case_id", "fault_count", "hit", "s"]]
for c in ("hit", "s"): W[c + "_dec"] = d[d.theta == 45].set_index(ix)[c]; W[c + "_null"] = d[d.eligible == True].groupby(ix)[c].mean()
W = W.reset_index(); W["bsa"] = W.case_id.str.extract(r"_(\d)pct", expand=False); W["f"] = W.case_id.str.extract(r"_(\d+)k_", expand=False).astype(int); W["band"] = W.f.map(lambda f: "50-70" if f <= 70 else "80-100")
col = ["hit", "hit_dec", "hit_null", "s", "s_dec", "s_null"]
a = W.groupby(["band", "fault_count", "model"])[col].mean().round(3); a.to_csv(H / "c3_band.csv"); print(a)
W["du"] = W.hit - W.hit_null; W["ds"] = W.s - W.s_null
p = W[W.fault_count < 2].groupby(["fault_count", "model", "bsa"])[["du", "ds"]].mean().unstack().round(3); p.to_csv(H / "c3_phantom.csv"); print(p.to_string())
p = W[(W.fault_count < 2) & (W.band == "50-70")].groupby(["fault_count", "model", "bsa"])[["ds"]].mean().unstack().round(3); print("50-70 kHz only"); print(p.to_string())

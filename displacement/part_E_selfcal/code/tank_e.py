"""Existing tank recordings of 2026-12-22; electrodes in fixed slots (true shift taken as 0)."""
from base import *
import pandas as pd
P = ROOT / "part_B_tank/data/MSF_thucnghiem_bosung"; st = {}
for js in sorted(P.glob("*.json")): q = pd.read_csv(P / ("_".join(js.stem.split("_")[:3]) + ".csv")); st[js.stem.split("_", 4)[4]] = np.mean([-(g.sort_values("idx")).pipe(lambda g: g.real_ohm[g.touches_drive == 0]).values for _, g in q.groupby("sweep")], 0)
F = Fast(); o = F.o; est = Est(F, 1e-3, .4); from msf_runtime import SETS; FK = {"det5": SETS.index((4,)) if (4,) in SETS else [tuple(x) for x in SETS].index((4,)), "det13": [tuple(x) for x in SETS].index((12,)), "det5_13": [tuple(x) for x in SETS].index((4, 12))}; rows = []; k_of = lambda s: next((FK[t] for t in ("det5_13", "det13", "det5") if s.endswith(t)), 0)
A = {}
for s, v in st.items():
    k = k_of(s); al = np.setdiff1d(np.arange(16), list(SETS[k])); r = dict(state=s)
    for g in ("ridge", "model"): p = getattr(est, g)(k, o.T(v[None], F64))[0].cpu().numpy(); A[s, g] = p; r.update({g + " RMS deg": rms(p[al]), g + " max deg": np.abs(p[al]).max()})
    rows.append(r)
T = pd.DataFrame(rows); T.to_csv(RES / "tank_shift.csv", index=False); print(T.round(2).to_string())
N = nets(F, ("B2-geo", "B2-nom", "MSF-geo"), (42, 43, 44)); xy = np.stack(np.meshgrid(np.linspace(-1 + 1/64, 1 - 1/64, 64), np.linspace(-1 + 1/64, 1 - 1/64, 64)), -1); rows = []
for s, v in st.items():
    if not s.startswith("P"): continue
    k = k_of(s); b0 = st["bg_full"]; c, b = o.cal(o.T((v - b0)[None], F64), o.T(b0[None], F64), torch.tensor([k], device="cuda")); 
    for ref in ("ridge", "model"):
        ang = est.ridge(k, o.T(b0[None], F64)) if ref == "ridge" else est.model(k, o.T(b0[None], F64)); g0 = F.gn(c, b, F.th0[None]); g1 = F.gn(c, b, F.th0 + torch.deg2rad(ang)); cc = lambda x, y: float(np.corrcoef(x[DISK], y[DISK])[0, 1]); im = {"GN": (g0[0].cpu().numpy(), g1[0].cpu().numpy())}
        with torch.inference_mode():
            for sd in (42, 43, 44): im[f"B2-geo_s{sd}"] = tuple(N["B2-geo", sd](g)[0][0].cpu().numpy() * DISK for g in (g0, g1))
        for m, (x, y) in im.items(): rows.append(dict(state=s, estimator=ref, model=m, corr=cc(x, y), rel_change=np.linalg.norm(y - x) / np.linalg.norm(x)))
T = pd.DataFrame(rows); T["model"] = T.model.str[:6]; T = T.groupby(["estimator", "state", "model"])[["corr", "rel_change"]].mean().unstack().round(3); T.to_csv(RES / "tank_image_change.csv"); print(T.to_string()); print("TANK=DONE")

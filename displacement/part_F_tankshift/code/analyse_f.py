"""Part F: displaced electrodes in the saline tank, locked estimators of part E, analysis fixed before any angle was estimated."""
import sys; from pathlib import Path
F_ = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(F_.parent / "part_E_selfcal/code"))
from base import *
import pandas as pd
from msf_runtime import SETS
OUT = F_ / "results"; OUT.mkdir(exist_ok=True); pd.set_option("display.width", 250, "display.max_columns", 40)
P = {"A": F_ / "data/A2/A2", "B": F_ / "data/B2/B"}; st, sw = {}, {}
for d in P.values():
    for js in sorted(d.glob("*.json")):
        q = pd.read_csv(d / ("_".join(js.stem.split("_")[:3]) + ".csv")); k = js.stem.split("_", 3)[3]
        sw[k] = np.array([-(g.sort_values("idx")).pipe(lambda g: g.real_ohm[g.touches_drive == 0]).values for _, g in q.groupby("sweep")]); st[k] = sw[k].mean(0)
F = Fast(); o = F.o; est = Est(F, 1e-3, .4); T = lambda v: o.T(np.atleast_2d(v), F64); K13 = [tuple(x) for x in SETS].index((12,)); EST = ("ridge", "model")
E = lambda g, s, k=0: getattr(est, g)(k, T(st[s])).cpu().numpy()[0]
tr = pd.read_csv(F_ / "stated_angles.csv", encoding="utf-8-sig"); A1 = {b: np.zeros(16) for b in "AB"}; SD = {b: np.zeros(16) for b in "AB"}
# stated_angles.csv: + = toward the higher electrode number; the code numbers the electrodes with decreasing angle, so the sign follows th0
_d = (F.th0[2] - F.th0[1]); STEP = float(torch.sign(torch.atan2(_d.sin(), _d.cos())))
for r in tr.itertuples(): i = int(r.electrode[1:]) - 1; A1[r.batch][i] = STEP * r.angle_deg; SD[r.batch][i] = r.assumed_sd_deg
ix = {"N": [], "E2": [1], "E7": [6], "E11": [10], "E15": [14], "E2_E11": [1, 10], "all4": [1, 6, 10, 14]}
def truth(b, c, a=None): a = A1[b] if a is None else a; d = np.zeros(16); d[ix[c]] = a[ix[c]]; return d
t = 2 * np.pi * np.arange(16) / 16; Q = np.linalg.qr(np.c_[np.ones(16), np.cos(t), np.sin(t)])[0]; vis = lambda d: d - Q @ (Q.T @ d)
rng = np.random.default_rng(20261224); MC = {b: A1[b] + SD[b] * rng.normal(size=(2000, 16)) for b in "AB"}; f1 = lambda x: np.round(x, 1).tolist()
rows, el = [], []
for mode in ("change", "absolute"):
    for g in EST:
        for b in "AB":
            for c in list(ix)[1:]:
                for r in ("r1", "r2"):
                    x = E(g, f"{b}_bg_{c}_{r}") - (E(g, f"{b}_bg_N_{r}") if mode == "change" else 0); d = truth(b, c); v = vis(d); e = [rms(x - truth(b, c, m)) for m in MC[b]]; nn = [rms(truth(b, c, m)) for m in MC[b]]
                    rows.append(dict(mode=mode, est=g, batch=b, state=c, rnd=r, n=len(ix[c]), err=rms(x - d), err_lo=np.percentile(e, 2.5), err_hi=np.percentile(e, 97.5), nominal=rms(d), p_better=np.mean(np.array(e) < nn), err_visible=rms(x - v), floor=rms(d - v), true=f1(d[ix[c]]), visible=f1(v[ix[c]]), estimate=f1(x[ix[c]]), largest=f"E{np.abs(x).argmax()+1}", sign_ok=bool((np.sign(x[ix[c]]) == np.sign(d[ix[c]])).all())))
                    if mode == "change": el += [dict(est=g, batch=b, state=c, rnd=r, el=i + 1, true=d[i], visible=v[i], estimate=x[i]) for i in ix[c]]
R = pd.DataFrame(rows); R.to_csv(OUT / "primary.csv", index=False); L = pd.DataFrame(el); L.to_csv(OUT / "per_electrode.csv", index=False)
for m in ("change", "absolute"):
    for g in EST: print(f"\n== {m} / {g}"); print(R[(R["mode"] == m) & (R.est == g)].drop(columns=["mode", "est", "n"]).round(2).to_string(index=False))
print("\nmean over states"); print(R.groupby(["mode", "est", "n"])[["err", "nominal", "err_visible", "floor"]].mean().round(2).to_string())
for g in EST: q = L[L.est == g]; s = q[~q.state.isin(["E2_E11", "all4"])]; print(g, "slope on visible part: all", round((q.visible @ q.estimate) / (q.visible @ q.visible), 2), "single", round((s.visible @ s.estimate) / (s.visible @ s.visible), 2), "corr", round(np.corrcoef(q.visible, q.estimate)[0, 1], 3), "| without A-E15:", round((lambda u: (u.visible @ u.estimate) / (u.visible @ u.visible))(q[~((q.batch == "A") & (q.el == 15))]), 2))
print("\nsecondary, RMS deg over 16 electrodes"); rows = []
for g in EST:
    for b in "AB":
        d = lambda a, c, k=0: rms(E(g, f"{b}_bg_{a}", k) - E(g, f"{b}_bg_{c}", k)); z = dict(est=g, batch=b, norods_abs=rms(E(g, f"{b}_bg_N_norods")), N_r1_abs=rms(E(g, f"{b}_bg_N_r1")), N_r2_abs=rms(E(g, f"{b}_bg_N_r2")), norods_Nr1=d("N_norods", "N_r1"), Nr1_Nr2=d("N_r1", "N_r2"), Nr2_end=d("N_r2", "N_end"), rep_shift=np.mean([d(c + "_r1", c + "_r2") for c in list(ix)[1:]]), E2_single=d("E2_r2", "E2_single"), E7_single=d("E7_r2", "E7_single"), sweep_SD=float(np.mean([getattr(est, g)(0, T(sw[s])).cpu().numpy().std(0, ddof=1).mean() for s in sw if s.startswith(b) and "det" not in s])))
        x = E(g, f"{b}_bg_all4_det13", K13) - E(g, f"{b}_bg_N_r2", K13); al = np.setdiff1d(np.arange(16), [12]); tv = truth(b, "all4"); z.update(det13_err=rms((x - tv)[al]), det13_nominal=rms(tv[al]), det13_est=f1(x[ix["all4"]])); rows.append(z)
S = pd.DataFrame(rows); S.to_csv(OUT / "secondary.csv", index=False); print(S.round(2).T.to_string())
N = nets(F, ("B2-geo", "MSF-geo"), (42, 43, 44)); import inspect; cc = lambda x, y: float(np.corrcoef(x[DISK], y[DISK])[0, 1]); rows = []; IM = {}
def recon(b, c, ang):
    ref = st[f"{b}_bg_{c}_r2"]; v = st[f"{b}_P3_{c}"]; ca, bd = o.cal(T(v - ref), T(ref), torch.tensor([0], device="cuda")); th = F.th0[None] + torch.deg2rad(torch.tensor(ang, device="cuda", dtype=F64))[None]; gn = F.gn(ca, bd, th); im = {"GN": gn[0].cpu().numpy()}
    with torch.inference_mode(): im["B2-geo"] = np.mean([N["B2-geo", s](gn)[0][0].cpu().numpy() * DISK for s in (42, 43, 44)], 0)
    return im
for b in "AB":
    base = recon(b, "N", np.zeros(16))
    for c in ("E7", "E2_E11", "all4"):
        for n, a in dict(nominal=np.zeros(16), ridge=E("ridge", f"{b}_bg_{c}_r2"), model=E("model", f"{b}_bg_{c}_r2"), stated=truth(b, c)).items():
            im = recon(b, c, a); IM[f"{b}_{c}_{n}_GN"], IM[f"{b}_{c}_{n}_B2"] = im["GN"], im["B2-geo"]
            for m in im: rows.append(dict(batch=b, state=c, angles=n, method=m, corr=cc(im[m], base[m]), rel_change=np.linalg.norm((im[m] - base[m])[DISK]) / np.linalg.norm(base[m][DISK])))
    IM[f"{b}_N_GN"], IM[f"{b}_N_B2"] = base["GN"], base["B2-geo"]
I = pd.DataFrame(rows); I.to_csv(OUT / "images.csv", index=False); np.savez_compressed(OUT / "images.npz", **IM); print("\nP3 images against P3_N"); print(I.pivot_table(index=["method", "batch", "state"], columns="angles", values=["corr", "rel_change"]).round(3).to_string())

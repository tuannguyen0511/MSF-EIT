"""P3 images of MSF-geo with nominal, estimated and stated angles (completes the image part of the plan)."""
import re; from pathlib import Path
src = (Path(__file__).with_name("analyse_f.py")).read_text(encoding="utf8"); __file__ = str(Path(__file__).with_name("analyse_f.py"))
a = src.index("rng = np.random.default_rng(20261224)"); b = src.index("N = nets(F"); exec(compile(src[:a], "analyse_f", "exec")); N = nets(F, ("MSF-geo",), (42, 43, 44)); cc = lambda x, y: float(np.corrcoef(x[DISK], y[DISK])[0, 1]); rows = []
def rec(b, c, ang):
    ref = st[f"{b}_bg_{c}_r2"]; ca, bd = o.cal(T(st[f"{b}_P3_{c}"] - ref), T(ref), torch.tensor([0], device="cuda")); tg = o.T(o.trig(F.th0.cpu().numpy() + np.deg2rad(ang)))[None]
    with torch.inference_mode(): return np.mean([o.forward("MSF-geo", N["MSF-geo", s], ca, bd, tg)[0].reshape(64, 64).cpu().numpy() * DISK for s in (42, 43, 44)], 0)
for b in "AB":
    base = rec(b, "N", np.zeros(16))
    for c in ("E7", "E2_E11", "all4"):
        for n, an in dict(nominal=np.zeros(16), ridge=E("ridge", f"{b}_bg_{c}_r2"), model=E("model", f"{b}_bg_{c}_r2"), stated=truth(b, c)).items(): im = rec(b, c, an); rows.append(dict(batch=b, state=c, angles=n, method="MSF-geo", corr=cc(im, base), rel_change=np.linalg.norm((im - base)[DISK]) / np.linalg.norm(base[DISK])))
I = pd.DataFrame(rows); I.to_csv(OUT / "images_msf.csv", index=False); A = pd.concat([pd.read_csv(OUT / "images.csv"), I]); print(A.groupby(["method", "batch", "angles"])[["corr", "rel_change"]].mean().unstack().round(3).to_string()); print(A.groupby(["method", "angles"])[["corr", "rel_change"]].agg(["min", "max", "mean"]).round(3).to_string())

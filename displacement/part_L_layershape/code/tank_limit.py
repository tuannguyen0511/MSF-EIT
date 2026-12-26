"""Hidden and visible part of the ridge error of the tank recordings (part F) for table 3. Reads part_F_tankshift/results/primary.csv and estimates the two frames with electrode 13 disconnected again."""
import sys; from pathlib import Path
import pandas as pd
LL = Path(__file__).resolve().parents[1]; P = LL.parent / "part_F_tankshift/code/analyse_f.py"; sys.path[:0] = [str(LL.parent / "part_E_selfcal/code")]
src = P.read_text(encoding="utf8"); a = src.index("rng = np.random.default_rng(20261224)"); __file__ = str(P); exec(compile(src[:a], "analyse_f", "exec"))
al = np.setdiff1d(np.arange(16), [12]); u = np.linalg.qr(np.c_[np.ones(16), np.cos(t), np.sin(t)][al])[0]; hid = lambda x: u @ (u.T @ x); R = []
for e in ("ridge", "model"):
    for b in "AB":
        x = (E(e, f"{b}_bg_all4_det13", K13) - E(e, f"{b}_bg_N_r2", K13))[al]; d = truth(b, "all4")[al]; r = lambda v: float(np.sqrt((v**2).mean())); R.append(dict(est=e, batch=b, nominal=r(d), error=r(x - d), hidden=r(hid(d)), visible=r((x - d) - hid(x - d))))
D = pd.DataFrame(R); q = pd.read_csv(LL.parent / "part_F_tankshift/results/primary.csv"); q = q[q["mode"] == "change"].groupby(["est", "n"])[["nominal", "err", "floor", "err_visible"]].mean().reset_index()
D.to_csv(LL / "results/tank_det13_limit.csv", index=False); q.to_csv(LL / "results/tank_limit.csv", index=False); print(D.round(3)); print(D.groupby("est")[["nominal", "error", "hidden", "visible"]].mean().round(3)); print(q.round(3))

"""Post hoc: tank errors of part F with the rotation and the crowding modes removed from the estimated change. Writes results/tank_visible.csv."""
import json, sys; from pathlib import Path
J = Path(__file__).resolve().parents[1]; P = J.parent / "part_F_tankshift/code/analyse_f.py"; sys.path[:0] = [str(J / "code"), str(J.parent / "part_E_selfcal/code")]
src = P.read_text(encoding="utf8"); a = src.index("rng = np.random.default_rng(20261224)"); __file__ = str(P); exec(compile(src[:a], "analyse_f", "exec"))
import est_j; fat = est_j.EstFat(F, json.loads((J / "ridge_constant.json").read_text())["lam"], None); R = []; al = np.setdiff1d(np.arange(16), [12])
def G(e, s, k=0): return E(e, s, k) if e != "ridge-fat" else fat.ridge(k, T(st[s])).cpu().numpy()[0]
B_ = np.c_[np.ones(16), np.cos(t), np.sin(t)]
def pr(x, i=np.arange(16)): u = np.linalg.qr(B_[i])[0]; y = x.copy(); y[i] = x[i] - u @ (u.T @ x[i]); return y
for e in ("ridge", "ridge-fat", "model"):
    for b in "AB":
        for c in list(ix)[1:]:
            for r in ("r1", "r2"): x = G(e, f"{b}_bg_{c}_{r}") - G(e, f"{b}_bg_N_{r}"); d = truth(b, c); y = pr(x); k = ix[c]; R.append(dict(est=e, batch=b, state=c, rnd=r, n=str(len(k)), err=rms(x - d), err_modes_removed=rms(y - d), nominal=rms(d), sign_ok=bool((np.sign(y[k]) == np.sign(d[k])).all())))
        x = G(e, f"{b}_bg_all4_det13", K13) - G(e, f"{b}_bg_N_r2", K13); d = truth(b, "all4"); R.append(dict(est=e, batch=b, state="all4_det13", rnd="r2", n="4+E13", err=rms((x - d)[al]), err_modes_removed=rms((pr(x, al) - d)[al]), nominal=rms(d[al])))
R = pd.DataFrame(R); R.to_csv(J / "results/tank_visible.csv", index=False); print(R.groupby(["est", "n"])[["err", "err_modes_removed", "nominal"]].mean().round(3)); print(R[R.n != "4+E13"].groupby("est").sign_ok.sum())

"""ridge-fat on the tank frames of part F (post hoc). Reads part F, writes results/tank_ridge_fat.csv."""
import json, sys; from pathlib import Path
J = Path(__file__).resolve().parents[1]; P = J.parent / "part_F_tankshift/code/analyse_f.py"; sys.path[:0] = [str(J / "code"), str(J.parent / "part_E_selfcal/code")]
src = P.read_text(encoding="utf8"); a = src.index("rng = np.random.default_rng(20261224)"); __file__ = str(P); exec(compile(src[:a], "analyse_f", "exec"))
import est_j; fat = est_j.EstFat(F, json.loads((J / "ridge_constant.json").read_text())["lam"], None); R = []; al = np.setdiff1d(np.arange(16), [12])
def G(e, s, k=0): return E(e, s, k) if e != "ridge-fat" else fat.ridge(k, T(st[s])).cpu().numpy()[0]
for e in ("ridge", "ridge-fat"):
    for b in "AB":
        for c in list(ix)[1:]:
            for r in ("r1", "r2"): x = G(e, f"{b}_bg_{c}_{r}"); n = G(e, f"{b}_bg_N_{r}"); d = truth(b, c); v = vis(d); R.append(dict(est=e, batch=b, state=c, rnd=r, n=str(len(ix[c])), err=rms(x - n - d), err_absolute=rms(x - d), nominal=rms(d), N_reported=rms(n), sign_ok=bool((np.sign((x - n)[ix[c]]) == np.sign(d[ix[c]])).all()), xy=float((x - n)[ix[c]] @ v[ix[c]]), vv=float(v[ix[c]] @ v[ix[c]])))
        x = G(e, f"{b}_bg_all4_det13", K13) - G(e, f"{b}_bg_N_r2", K13); d = truth(b, "all4"); R.append(dict(est=e, batch=b, state="all4_det13", rnd="r2", n="4+E13", err=rms((x - d)[al]), nominal=rms(d[al])))
R = pd.DataFrame(R); R.to_csv(J / "results/tank_ridge_fat.csv", index=False); print(R.groupby(["est", "n"])[["err", "err_absolute", "nominal", "N_reported"]].mean().round(3)); q = R[R.n != "4+E13"]; g = q.groupby("est"); print("sign ok", g.sign_ok.sum().to_dict(), "| better than nominal", (q.err < q.nominal).groupby(q.est).sum().to_dict(), "of 24 | slope", (g.xy.sum() / g.vv.sum()).round(2).to_dict()); print("TANK=DONE")

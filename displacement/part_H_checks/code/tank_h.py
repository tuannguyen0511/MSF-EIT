"""Joint estimator on the tank frames of part F (post hoc). Reads part F, writes results/tank_joint.csv."""
import json; from pathlib import Path
H = Path(__file__).resolve().parents[1]; P = H.parent / "part_F_tankshift/code/analyse_f.py"; import sys; sys.path[:0] = [str(H / "code"), str(H.parent / "part_E_selfcal/code")]
src = P.read_text(encoding="utf8"); a = src.index("rng = np.random.default_rng(20261224)"); __file__ = str(P); exec(compile(src[:a], "analyse_f", "exec"))
import joint; C = json.loads((H / "joint_constants.json").read_text()); J = joint.Joint(o.th0, o.rt.inj, o.rt.meas); R = []
def G(e, s): return E(e, s) if e != "joint" else J(T(st[s]), o.bad[:1], C["sn"], C["sq"]).cpu().numpy()[0]
for e in ("ridge", "model", "joint"):
    for b in "AB":
        for c in list(ix)[1:]:
            for r in ("r1", "r2"): x = G(e, f"{b}_bg_{c}_{r}"); n = G(e, f"{b}_bg_N_{r}"); d = truth(b, c); v = vis(d); R.append(dict(est=e, batch=b, state=c, rnd=r, n=len(ix[c]), err=rms(x - n - d), err_absolute=rms(x - d), nominal=rms(d), N_reported=rms(n), sign_ok=bool((np.sign((x - n)[ix[c]]) == np.sign(d[ix[c]])).all()), xy=float((x - n)[ix[c]] @ v[ix[c]]), vv=float(v[ix[c]] @ v[ix[c]])))
R = pd.DataFrame(R); R.to_csv(H / "results/tank_joint.csv", index=False); print(R.groupby(["est", "n"])[["err", "err_absolute", "nominal"]].mean().round(2)); g = R.groupby("est"); print("sign ok", g.sign_ok.sum().to_dict(), "| better than nominal", (R.err < R.nominal).groupby(R.est).sum().to_dict(), "| slope", (g.xy.sum() / g.vv.sum()).round(2).to_dict(), "| N reported", g.N_reported.mean().round(2).to_dict()); print("TANK=DONE")

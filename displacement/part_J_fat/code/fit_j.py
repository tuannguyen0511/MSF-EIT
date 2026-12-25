"""Choice of the ridge constant on validation cases; writes ridge_constant.json."""
from est_j import *; from msf_runtime import SETS
F = Fast(); o = F.o; q = EstFat(F, None, None, True); old = Est(F, 1e-3, .4); z = np.load(J / "data/val_000000.npz"); N = len(z["V"]); assert N == 500 and (q.n_fat > 75000)
ref = o.T(np.array([noise1(v, i, 20261704) for i, v in enumerate(z["V"])]), F64); d = z["disp"]; K = [[tuple(x) for x in SETS].index(k) for k in ((), (0,), (0, 8))]; on = z["layer"][:, 0] > 0
def err(f, w=slice(None)): return [rms((f(k).cpu().numpy() - d)[w][:, np.setdiff1d(np.arange(16), SETS[k])]) for k in K]
R = {l: err(lambda k: q.ridge(k, ref, l)) for l in (1e-5, 1e-4, 1e-3, 1e-2)}; b = min(R, key=lambda l: np.mean(R[l]))
for l in R: print("ridge-fat", l, np.round(R[l], 3), "mean %.4f" % np.mean(R[l]))
print("ridge (part E)", np.round(err(lambda k: old.ridge(k, ref)), 3)); print("chosen", b, "| without layer: ridge-fat", np.round(err(lambda k: q.ridge(k, ref, b), ~on), 3), "ridge", np.round(err(lambda k: old.ridge(k, ref), ~on), 3), "| with layer:", np.round(err(lambda k: q.ridge(k, ref, b), on), 3), np.round(err(lambda k: old.ridge(k, ref), on), 3), "| layers in training", q.n_fat)
(J / "ridge_constant.json").write_text(json.dumps(dict(lam=b, val={str(k): v for k, v in R.items()}, n_layer=q.n_fat)))

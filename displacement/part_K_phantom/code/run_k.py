"""Angles of the limb phantoms estimated with the unchanged estimators, and internal checks."""
import json, sys, time; from pathlib import Path
K = Path(__file__).resolve().parents[1]; (K / "results").mkdir(exist_ok=True); sys.path[:0] = [str(K / "code"), str(K.parent / "part_H_checks/code"), str(K.parent / "part_E_selfcal/code")]
from load_k import *; from base import *; import joint, pandas as pd
t = time.time(); F = Fast(); o = F.o; E = Est(F, 1e-3, .4); C = json.loads((K.parent / "part_H_checks/joint_constants.json").read_text()); JT = joint.Joint(o.th0, o.rt.inj, o.rt.meas); T = lambda x: o.T(np.atleast_2d(x), F64)
def est(e, k, x): x = T(x); return (E.ridge(k, x) if e == "ridge" else E.model(k, x) if e == "model" else JT(x, o.bad[[k] * len(x)], C["sn"], C["sq"])).cpu().numpy()
rk = {(a, b): i for i, (a, b) in enumerate(zip(di, mj))}; ex = np.array([rk[b, a] for a, b in zip(di, mj)]); assert (ex[ex] == np.arange(208)).all()
th = np.asarray(o.th0.cpu() if torch.is_tensor(o.th0) else o.th0); M = np.stack([np.ones(16), np.cos(th), np.sin(th)], 1); Q = np.linalg.qr(M)[0]; vis = lambda d: d - (d @ Q) @ Q.T
V = load(); FR = {b: [f for f in (50, 60, 70, 80, 90, 100) if (b, f) != (5, 100)] for b in (3, 5, 7, 9)}; R, A = [], {}
z = np.load(K.parent / "part_J_fat/data/test2/test_00000.npz"); S = np.array([noisy1 for noisy1 in z["V"][:200, 1]]); r = np.random.default_rng(20261901); S = S + r.normal(size=S.shape) * np.sqrt((S**2).mean(1, keepdims=True)) * 10**-2.5
for e in ("ridge", "model", "joint"):
    for b in (3, 5, 7, 9):
        v = V[b][0]; a, x = est(e, 0, v)[0], est(e, 0, v[ex])[0]; m = (a + x) / 2; A[f"{e}_{b}"] = np.stack([a, x]); f = {q: est(e, 0, V[b][FREQ.index(q)])[0] for q in FR[b]}
        dt = [rms(np.delete(est(e, 1 + k, v)[0] - a, k)) for k in range(16)]; W = E.cen(T(v).abs().log())[0].cpu().numpy(); res = W - E.cen(disk_log(T(th + np.deg2rad(a)), F.inj, F.meas))[0].cpu().numpy()
        R.append(dict(est=e, bsa=b, rms_est=rms(a), rms_best=rms(m), rms_best_visible=rms(vis(m)), max_abs=np.abs(a).max(), d_rec=rms(a - x), d_rec_visible=rms(vis(a - x)), f50=rms(f[50] - a), f_max=max(rms(q - a) for q in f.values()), det_median=np.median(dt), det_max=max(dt), log_misfit=rms(res)))
    a, x = est(e, 0, S), est(e, 0, S[:, ex]); dt = [np.sqrt(((np.delete(est(e, 1 + k, S) - a, k, 1))**2).mean(1)) for k in range(16)]; R.append(dict(est=e, bsa="simulated, D=4", rms_est=rms(a), rms_best=rms((a + x) / 2), rms_best_visible=rms(vis((a + x) / 2)), max_abs=np.median(np.abs(a).max(1)), d_rec=rms(a - x), d_rec_visible=rms(vis(a - x)), det_median=np.median(dt), det_max=np.median(np.max(dt, 0))))
    print(e, round(time.time() - t), "s", flush=True)
R = pd.DataFrame(R); R.to_csv(K / "results/phantom_angles.csv", index=False); np.savez(K / "results/estimates.npz", **A); print(R.round(2).to_string())
q = R[(R.est == "ridge") & R.bsa.isin([3, 5, 7, 9])]; h = q.rms_best / 2; print("A", (q.d_rec / 2 < h).tolist(), "B", (q.det_median < h).tolist(), "C", (q.f50 < h).tolist(), "D", (q.max_abs < 7).tolist())
for e in ("ridge", "model", "joint"):
    m = np.stack([A[f"{e}_{b}"].mean(0) for b in (3, 5, 7, 9)]); print(e, "correlation between phantoms", np.corrcoef(m)[np.triu_indices(4, 1)].round(2), "visible", np.corrcoef(vis(m))[np.triu_indices(4, 1)].round(2)); print(m.round(1))

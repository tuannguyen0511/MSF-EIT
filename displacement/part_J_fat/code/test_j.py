"""python test_j.py smoke | test [shard shards]. Angle errors of the locked estimators on the part J cases."""
import datetime, time; from est_j import *; import joint; from gen_j import SETS_J; from conformal import reference
if __name__ == "__main__":
    SM = sys.argv[1] == "smoke"; out = J / ("smoke" if SM else "results"); t = time.time(); C = json.loads((J.parent / "part_H_checks/joint_constants.json").read_text()); lam = json.loads((J / "ridge_constant.json").read_text())["lam"] if (J / "ridge_constant.json").exists() else 1e-3
    F = Fast(); o = F.o; old = Est(F, 1e-3, .4); fat = EstFat(F, lam, None, not SM or (J / "ridge_constant.json").exists()); JT = joint.Joint(o.th0, o.rt.inj, o.rt.meas); fs = [np.load(f) for f in sorted((out if SM else J / "data/test2").glob("test_0*.npz"))]; d = {k: np.concatenate([f[k] for f in fs]) for k in fs[0].files}; n = len(d["V"]); nS = len(SETS_J); assert SM or n == 1000; h0, hN = (int(x) for x in (sys.argv[2:4] or (0, 1))); keep = np.array_split(np.arange(n), hN)[h0]; ID = keep; d = {k: v[keep] for k, v in d.items()}; n = len(keep)
    if not SM:
        with (out / "TEST_OPENED.txt").open("a") as h: h.write(datetime.datetime.now().astimezone().isoformat() + "\n")
    dp = np.array([[reference(SETS_J[j][2], d["phi"][i, 0], d["disp"][i, j]) for j in range(nS)] for i in range(n)]); FK = np.array([(lambda r: np.r_[0, 1 + r.choice(16, 4, False), 17 + r.choice(120, 2, False)])(np.random.default_rng([20261806, i])) for i in ID])
    REF = np.array([[noise1(d["V"][i, j], ID[i], 20261807) for j in range(nS)] for i in range(n)]); REF7 = o.T(np.repeat(REF[:, :, None], 7, 2).reshape(-1, 208), F64); KA = np.repeat(FK[:, None], nS, 1).reshape(-1); A = torch.full((len(KA), 5, 16), float("nan"), dtype=F64, device="cuda"); A[:, 0] = o.T(np.repeat(dp[:, :, None], 7, 2).reshape(-1, 16), F64)
    for k in np.unique(KA):
        r = o.T(np.flatnonzero(KA == k), torch.long); A[r, 1] = old.ridge(k, REF7[r]); A[r, 2] = fat.ridge(k, REF7[r])
        for q in r.split(2000): A[q, 3] = old.model(k, REF7[q])
    print("ridge, ridge-fat, model", round(time.time() - t), "s", flush=True); KT = o.T(KA, torch.long); ix = torch.arange(len(KA), device="cuda").split(250)
    for h, r in enumerate(ix):
        A[r, 4] = JT(REF7[r], o.bad[KT[r]], C["sn"], C["sq"])
        if h % 40 == 0: print("joint", h + 1, "/", len(ix), round(time.time() - t), "s", flush=True)
    np.savez(out / (f"angles_{h0}.npz" if hN > 1 else "angles.npz"), angles=A.reshape(n, nS, 7, 5, 16).float().cpu().numpy(), faults=FK, lam=lam); print("TEST=DONE", round(time.time() - t), "s", flush=True)

"""python layershape.py gate | gen | test shard shards | agg. Uneven layers that are thick on one, two or three sides, for the locked estimators of part J."""
import sys, time, json
from pathlib import Path
L = Path(__file__).resolve().parents[1]; J = L.parent / "part_J_fat"; sys.path[:0] = [str(J / "code"), str(L.parent / "part_E_selfcal/code")]
import numpy as np
MS, DS, FAT, UN = (1, 2, 3), (0, 4, 7), .10, .5; SETS_L = [(m, D) for m in MS for D in DS]; SEED, SF, SN, SB = 20261811, 20261816, 20261817, 20262011; N = 1000
EST = ("nominal", "ridge", "ridge-fat", "model", "joint"); W = {0: [0], 1: [1, 2, 3, 4], 2: [5, 6]}
def job(a):
    import gen_j as g
    seed, i = a; bone, sh, u, wf, zr = g.draws(np.random.default_rng([seed, i])); r = np.random.default_rng([seed, 10**6, i]); r.uniform(0, np.pi); r.choice([-1, 1]); dr = r.uniform(0, 2 * np.pi); G = g.circle(); V, d = [], []
    for m, D in SETS_L:
        s = np.ones(len(g.E)); s[g.RAD_ >= 1 - FAT * (1 + UN * np.cos(m * (g.ANG - dr)))] = .1
        if bone["on"]: s[g.gen.inside(*g.gen.cen.T, bone)] = bone["s"]
        for x in sh: s[g.gen.inside(*g.gen.cen.T, x)] = x["con"]
        th = g.TH + np.deg2rad(D * u); V.append(G.solve(s, G.electrodes(th, g.W0 * wf), zr)); d.append(np.rad2deg(g.wrap(G.inv(th) - g.TH)))
    return np.array(V), np.array(d), dr
def gate():
    import gen_j as g; e = 0
    for i in range(3): V, d, _ = job((20261799, i)); v, q, _ = g.test_job((20261799, i), [("x", D, 1., FAT, UN) for D in DS]); e = max(e, np.abs(V[:3] - v).max() / np.abs(v).max(), np.abs(d[:3] - q).max())
    print("GATE_L m=1 equals the uneven layer of part J", f"{e:.1e}", "PASS" if e < 1e-10 else "FAIL"); sys.exit(e >= 1e-10)
def generate():
    from concurrent.futures import ProcessPoolExecutor
    t = time.time()
    with ProcessPoolExecutor(24) as ex: R = list(ex.map(job, [(SEED, i) for i in range(N)], chunksize=2))
    (L / "data").mkdir(exist_ok=True); np.savez(L / "data/test.npz", V=np.stack([r[0] for r in R]), disp=np.stack([r[1] for r in R]), side=np.array([r[2] for r in R])); print("GEN=DONE", round(time.time() - t), "s", flush=True)
def test(h0, hN):
    import datetime, est_j; from est_j import Fast, Est, EstFat, noise1, torch, F64; import joint
    t = time.time(); C = json.loads((L.parent / "part_H_checks/joint_constants.json").read_text()); lam = json.loads((J / "ridge_constant.json").read_text())["lam"]
    F = Fast(); o = F.o; old = Est(F, 1e-3, .4); fat = EstFat(F, lam, None); JT = joint.Joint(o.th0, o.rt.inj, o.rt.meas); z = np.load(L / "data/test.npz"); ID = np.array_split(np.arange(N), hN)[h0]; V, dp = z["V"][ID], z["disp"][ID]; n, nS = len(ID), len(SETS_L)
    with (L / "results/TEST_OPENED.txt").open("a") as h: h.write(datetime.datetime.now().astimezone().isoformat() + "\n")
    FK = np.array([(lambda r: np.r_[0, 1 + r.choice(16, 4, False), 17 + r.choice(120, 2, False)])(np.random.default_rng([SF, i])) for i in ID])
    REF = np.array([[noise1(V[k, j], ID[k], SN) for j in range(nS)] for k in range(n)]); REF7 = o.T(np.repeat(REF[:, :, None], 7, 2).reshape(-1, 208), F64); KA = np.repeat(FK[:, None], nS, 1).reshape(-1); A = torch.full((len(KA), 5, 16), float("nan"), dtype=F64, device="cuda"); A[:, 0] = o.T(np.repeat(dp[:, :, None], 7, 2).reshape(-1, 16), F64)
    for k in np.unique(KA):
        r = o.T(np.flatnonzero(KA == k), torch.long); A[r, 1] = old.ridge(k, REF7[r]); A[r, 2] = fat.ridge(k, REF7[r])
        for q in r.split(2000): A[q, 3] = old.model(k, REF7[q])
    print("ridge, ridge-fat, model", round(time.time() - t), "s", flush=True); KT = o.T(KA, torch.long); ix = torch.arange(len(KA), device="cuda").split(250)
    for h, r in enumerate(ix):
        A[r, 4] = JT(REF7[r], o.bad[KT[r]], C["sn"], C["sq"])
        if h % 20 == 0: print("joint", h + 1, "/", len(ix), round(time.time() - t), "s", flush=True)
    np.savez(L / f"results/angles_{h0}.npz", angles=A.reshape(n, nS, 7, 5, 16).float().cpu().numpy(), faults=FK); print("TEST=DONE", round(time.time() - t), "s", flush=True)
def agg():
    import pandas as pd, base_paths, cfg; from msf_runtime import SETS
    z = [np.load(f) for f in sorted((L / "results").glob("angles_?.npz"))]; X = np.concatenate([x["angles"] for x in z]).astype(float); FK = np.concatenate([x["faults"] for x in z]); assert len(X) == N and np.isfinite(X).all()
    th = 2 * np.pi * np.arange(16) / 16; Q = np.stack([np.ones(16), np.cos(th), np.sin(th)], 1); T = np.zeros((N, len(SETS_L), 7, 5, 4)); cnt = np.zeros((N, 7))
    for i in range(N):
        for w in range(7):
            al = [e for e in range(16) if e not in SETS[FK[i, w]]]; u = np.linalg.qr(Q[al])[0]; P = lambda x: x - (x @ u) @ u.T; tr = X[i, :, w, 0][:, al]; cnt[i, w] = len(al)
            for q in range(5): x = X[i, :, w, q][:, al] if q else 0 * tr; e = x - tr; T[i, :, w, q] = np.stack([(e**2).sum(1), ((P(x) - tr)**2).sum(1), (P(e)**2).sum(1), ((tr - P(tr))**2).sum(1)], 1)
    R = [dict(sides=m, D=D, faults=f, estimate=e, **{k: np.sqrt(T[:, j][:, w, q, c].sum() / cnt[:, w].sum()) for c, k in enumerate(("error", "error_modes_removed", "error_visible", "true_hidden"))}) for j, (m, D) in enumerate(SETS_L) for f, w in W.items() for q, e in enumerate(EST)]
    r = np.random.default_rng(SB); B = np.stack([np.bincount(r.integers(0, N, N), minlength=N) for _ in range(10000)]).astype(float); O1 = np.ones((1, N)); C = []
    for m in MS:
        for f, w in W.items():
            c = cnt[:, w].sum(1); g = lambda q, k, v: np.mean([np.sqrt(v @ T[:, SETS_L.index((m, D))][:, w, q, k].sum(1) / (v @ c)) for D in DS], 0)
            for b, q, k in (("model", 3, 0), ("model, modes removed", 3, 1), ("ridge-fat, all modes", 2, 0), ("ridge", 1, 0), ("joint", 4, 0), ("nominal", 0, 0)): d = g(2, 1, B) - g(q, k, B); C.append(dict(sides=m, faults=f, a="ridge-fat, modes removed", b=b, a_mean=g(2, 1, O1)[0], b_mean=g(q, k, O1)[0], diff=(g(2, 1, O1) - g(q, k, O1))[0], lo90=np.percentile(d, 5), hi90=np.percentile(d, 95)))
    R = pd.DataFrame(R); C = pd.DataFrame(C); R.to_csv(L / "results/angle_errors.csv", index=False); C.to_csv(L / "results/comparisons.csv", index=False); print(R[R.faults < 2].round(3).to_string()); print(C[C.faults < 2].round(3).to_string())
if __name__ == "__main__":
    m = sys.argv[1]
    if m == "gate": gate()
    elif m == "gen": generate()
    elif m == "test": test(int(sys.argv[2]), int(sys.argv[3]))
    elif m == "agg": agg()

"""Simulated F2 cases with displaced electrodes. Same distributions and solver as part_C_newtest/gen.py. python gen_d.py train|val|test|gate"""
import sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from cfg import *
import gen
def geo(split, g):
    n, seed, k = SPLIT[split]; r = np.random.default_rng([seed, 10**7 + g]); D_ = r.uniform(0, DMAX); return D_, r.uniform(-1, 1, 16)
def case(rng, disp):
    """disp: function of the drawn unit displacements, returns a list of displacement vectors in degrees."""
    z0, W0 = gen.z0, gen.W0; bone, g, sh = gen.scene(rng); d1 = rng.uniform(-1, 1, 16); wf = rng.uniform(.8, 1.2, 16); zr = z0 * np.exp(rng.uniform(np.log(.5), np.log(2), 16)); zo = zr * rng.uniform(.7, 1., 16)
    s1 = np.ones(len(gen.E)); s2 = np.full(len(gen.E), g)
    if bone["on"]: m = gen.inside(*gen.cen.T, bone); s1[m] = s2[m] = bone["s"]
    for s in sh: m = gen.inside(*gen.cen.T, s); s1[m] = s["con"]; s2[m] = s["con"] * g * s["dis"]
    dd = disp(d1); V = []
    for d in dd: EL = gen.electrodes(gen.TH + np.deg2rad(d), W0 * wf); V.append((gen.solve(s1, EL, zr), gen.solve(s2, EL, zo)))
    L, LI, BZ = gen.labels(bone, g, sh); return np.array(V), L.astype(np.float32), LI.astype(np.float32), BZ, np.array(dd)
def job(a):
    split, i = a; n, seed, k = SPLIT[split]; D_, u = geo(split, i // k)
    return case(np.random.default_rng([seed, i]), lambda d1: [D_ * u] if split != "test" else [q * u for q in DTEST])
def main(split):
    n = SPLIT[split][0]; t = time.time()
    with ProcessPoolExecutor(WORKERS if TINY else 22) as ex:
        for a in range(0, n, SHARD):
            f = DATA / f"{split}_{a:06d}.npz"
            if f.exists(): continue
            R = list(ex.map(job, [(split, i) for i in range(a, min(n, a + SHARD))], chunksize=8)); L = np.stack([r[1] for r in R]); q = dict(V=np.stack([r[0] for r in R]), disp=np.stack([r[4] for r in R]), L=L[:, gen.DISK])
            if split != "train": q.update(L=L, LI=np.stack([r[2] for r in R]), BZ=np.stack([r[3] for r in R]))
            tmp = f.with_name("tmp_" + f.name); np.savez(tmp, **q); os.replace(tmp, f); print(split, min(n, a + SHARD), "/", n, round(time.time() - t), "s", flush=True)
    print("GEN=DONE", split, flush=True)
def gate():
    z = np.load(C / "newF2.npz"); V, L = z["V"][:5], z["L"][:5]; e = 0
    for i in range(5):
        v, l, *_ = case(np.random.default_rng([gen.SEED, i]), lambda d1: [2 * d1]); e = max(e, np.linalg.norm(v[0] - V[i]) / np.linalg.norm(V[i]), np.abs(l - L[i]).max())
    ok = e <= 1e-9; print(f"GATE_D1={'PASS' if ok else 'FAIL'} {e:.1e}")
    G = {s: {tuple(np.round(geo(s, g)[1], 12)) for g in range(SPLIT[s][0] // SPLIT[s][2])} for s in SPLIT}; ok6 = len({v[1] for v in SPLIT.values()} | {gen.SEED}) == 4 and sum(map(len, G.values())) == len(set().union(*G.values())); print(f"GATE_D6={'PASS' if ok6 else 'FAIL'} geometries", {k: len(v) for k, v in G.items()}); sys.exit(0 if ok and ok6 else 1)
if __name__ == "__main__": gate() if sys.argv[1] == "gate" else main(sys.argv[1])

"""python gen_j.py gate | smoke | val | test | train. Reference frames with an outer layer of low conductivity for part J."""
import sys, time
from pathlib import Path
J = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(J.parent / "part_H_checks/code"), str(J.parent / "part_D_geometry/code")]
import gen_h, gen_d, numpy as np
from concurrent.futures import ProcessPoolExecutor
gen, Geom, TH, W0, E, wrap = gen_h.gen, gen_h.Geom, gen_h.TH, gen_h.W0, gen_h.E, gen_h.wrap; RAD_ = np.hypot(*gen.cen.T); ANG = np.arctan2(gen.cen[:, 1], gen.cen[:, 0])
KIND = [("circle", 1., 0., 0.), ("fat0.05", 1., .05, 0.), ("fat0.10", 1., .1, 0.), ("fat0.15", 1., .15, 0.), ("uneven0.10", 1., .1, .5), ("ellipse1.2_fat0.05", 1.2, .05, 0.), ("ellipse1.2_fat0.10", 1.2, .1, 0.)]; DS = (0, 4, 7)
SETS_J = [(f"{n}_D{D}", D, q, f, un) for n, q, f, un in KIND for D in DS]; CACHE = {}
def draws(rng):
    """Random numbers in the order of gen_d.case and gen_h.case."""
    bone, g, sh = gen.scene(rng); u = rng.uniform(-1, 1, 16); wf = rng.uniform(.8, 1.2, 16); zr = gen.z0 * np.exp(rng.uniform(np.log(.5), np.log(2), 16)); return bone, sh, u, wf, zr
def sigma(bone, sh, fat, val, un=0., dr=0.):
    s = np.ones(len(E)); 
    if fat: s[RAD_ >= 1 - fat * (1 + un * np.cos(ANG - dr))] = val
    if bone["on"]: s[gen.inside(*gen.cen.T, bone)] = bone["s"]
    for x in sh: s[gen.inside(*gen.cen.T, x)] = x["con"]
    return s
def circle():
    if 1 not in CACHE: CACHE[1] = Geom(1., 0.)
    return CACHE[1]
def layer(seed, i):
    r = np.random.default_rng([seed, 10**8, i]); on = r.random() < .5; t = r.uniform(0, .15); v = np.exp(r.uniform(np.log(.05), np.log(.2))); return on, t, v
def train_job(a):
    """Case i of the part D training set with a layer in half of the cases; without a layer the stored part D frame is used."""
    split, i = a; seed, k = gen_d.SPLIT["train"][1:] if split == "train" else (20261702, 1); on, t, v = layer(20261703 if split == "train" else seed, i)
    if split == "train" and not on: return None, None, (0., 0.)
    bone, sh, u, wf, zr = draws(np.random.default_rng([seed, i]))
    if split == "train": D_, u = gen_d.geo("train", i // k)
    else: D_ = np.random.default_rng([seed, 10**7, i]).uniform(0, 7)
    G = circle(); return G.solve(sigma(bone, sh, t if on else 0., v), G.electrodes(TH + np.deg2rad(D_ * u), W0 * wf), zr), D_ * u, (t, v) if on else (0., 0.)
def test_job(a, sets=None):
    seed, i = a; bone, sh, u, wf, zr = draws(np.random.default_rng([seed, i])); r = np.random.default_rng([seed, 10**6, i]); phi = r.uniform(0, np.pi); r.choice([-1, 1]); dr = r.uniform(0, 2 * np.pi); V, d, GE = [], [], {}
    for nm, D, q, f, un in sets or SETS_J:
        if q not in GE: GE[q] = circle() if q == 1 else Geom(q, phi)
        G = GE[q]; th = TH + np.deg2rad(D * u); V.append(G.solve(sigma(bone, sh, f, .1, un, dr), G.electrodes(th, W0 * wf), zr)); d.append(np.rad2deg(wrap(G.inv(th) - TH)))
    return np.array(V), np.array(d), np.array([phi, dr])
def dump(f, **q): f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_name("tmp_" + f.name); np.savez(tmp, **q); tmp.replace(f)
def gate():
    z = np.load(gen_h.H / "smoke/limb_00000.npz"); nm = [x[0] for x in gen_h.LIMB]; e = 0
    for i in range(3):
        for a, b in (("fat0.05", ("a", 0, 1., .05, 0.)), ("fat0.10", ("a", 4, 1., .1, 0.)), ("limb", ("a", 4, 1.2, .05, 0.))):
            v, d, _ = test_job((20261699, i), [b]); j = nm.index(f"{a}_D{b[1]}"); e = max(e, np.abs(v[0] - z["V"][i, j, 0]).max() / np.abs(v).max(), np.abs(d[0] - z["disp"][i, j]).max())
    y = np.load(gen_d.DATA / "train_000000.npz"); s, k = gen_d.SPLIT["train"][1:]; e2 = 0
    for i in range(6): bone, sh, u, wf, zr = draws(np.random.default_rng([s, i])); D_, u = gen_d.geo("train", i // k); G = circle(); v = G.solve(sigma(bone, sh, 0, 1), G.electrodes(TH + np.deg2rad(D_ * u), W0 * wf), zr); e2 = max(e2, np.abs(v - y["V"][i, 0, 0]).max() / np.abs(v).max(), np.abs(D_ * u - y["disp"][i, 0]).max())
    print("GATE_J1 part H layers", f"{e:.1e}", "GATE_J2 part D training frames", f"{e2:.1e}", "PASS" if max(e, e2) < 1e-8 else "FAIL"); sys.exit(max(e, e2) >= 1e-8)
if __name__ == "__main__":
    m = sys.argv[1]; t = time.time()
    if m == "gate": gate()
    with ProcessPoolExecutor(24) as ex:
        if m in ("smoke", "test"):
            seed, n, out = (20261799, 40, J / "smoke") if m == "smoke" else (20261801, 1000, J / "data/test2")
            out.mkdir(parents=True, exist_ok=True)
            for a in range(0, n, 250):
                f = out / f"test_{a:05d}.npz"
                if f.exists(): continue
                R = list(ex.map(test_job, [(seed, i) for i in range(a, min(n, a + 250))], chunksize=2)); dump(f, V=np.stack([r[0] for r in R]), disp=np.stack([r[1] for r in R]), phi=np.stack([r[2] for r in R])); print(m, min(n, a + 250), round(time.time() - t), "s", flush=True)
        else:
            n, sh_ = (500, 500) if m == "val" else (160000, 4000)
            for a in range(0, n, sh_):
                f = J / f"data/{m}_{a:06d}.npz"
                if f.exists(): continue
                R = list(ex.map(train_job, [(m, i) for i in range(a, a + sh_)], chunksize=16)); on = np.array([r[0] is not None for r in R]); dump(f, idx=a + np.flatnonzero(on), V=np.stack([r[0] for r in R if r[0] is not None]), disp=np.stack([r[1] for r in R if r[0] is not None]), layer=np.array([r[2] for r in R])[on]); print(m, a + sh_, "/", n, round(time.time() - t), "s", flush=True)
    print("GEN=DONE", m, flush=True)

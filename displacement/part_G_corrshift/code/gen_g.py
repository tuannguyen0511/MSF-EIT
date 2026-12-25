"""python gen_g.py gate | smoke | test. F2 cases with independent and correlated electrode displacements."""
import sys, time
from pathlib import Path
G = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(G.parent / "part_E_selfcal/code"))
from base_paths import DAT as EDAT
import gen_d, numpy as np
from scipy.stats import norm
from concurrent.futures import ProcessPoolExecutor
D = (2, 4, 7); PAT = ("independent", "correlated", "strong"); a_ = np.arange(16) * 22.5; dist = np.abs((a_[:, None] - a_ + 180) % 360 - 180)
def root(C): w, v = np.linalg.eigh(C); return v * np.sqrt(np.clip(w, 0, None)) @ v.T
S = (np.eye(16), root(np.exp(-dist / 45)), root(np.exp(-.5 * (dist / 45)**2)))
def shifts(d1): z = norm.ppf((d1 + 1) / 2); return [q * (2 * norm.cdf(s @ z) - 1) for s in S for q in D]
def job(a): seed, i = a; return gen_d.case(np.random.default_rng([seed, i]), shifts)
def save(ex, seed, lo, hi, f):
    R = list(ex.map(job, [(seed, i) for i in range(lo, hi)], chunksize=4)); tmp = f.with_name("tmp_" + f.name); np.savez(tmp, V=np.stack([r[0] for r in R]), disp=np.stack([r[4] for r in R]), L=np.stack([r[1] for r in R]), LI=np.stack([r[2] for r in R]), BZ=np.stack([r[3] for r in R])); tmp.replace(f)
def gate():
    z = np.load(EDAT / "test_00000.npz"); e = 0
    for i in range(3):
        u = z["disp"][i, 3] / 7; v, l, *_ = gen_d.case(np.random.default_rng([20261401, i]), lambda d1: [x for x in np.array(shifts(np.clip(u, -1 + 1e-12, 1 - 1e-12)))[:3]]); e = max(e, np.abs(v - z["V"][i, 1:4]).max() / np.abs(v).max(), np.abs(l - z["L"][i]).max())
    print("GATE_G1=" + ("PASS" if e < 1e-9 else "FAIL"), f"{e:.1e}"); r = np.random.default_rng(1); X = np.array([shifts(r.uniform(-1, 1, 16)) for _ in range(20000)])[:, 2::3]; Q = np.linalg.qr(np.c_[np.ones(16), np.cos(np.deg2rad(a_)), np.sin(np.deg2rad(a_))])[0]
    for j, p in enumerate(PAT): x = X[:, j]; print(p, "neighbour r %.3f" % np.mean([np.corrcoef(x[:, k], x[:, (k + 1) % 16])[0, 1] for k in range(16)]), "RMS %.3f (uniform 4.041)" % np.sqrt((x**2).mean()), "max %.3f" % np.abs(x).max(), "invisible share %.3f" % (((x @ Q)**2).sum() / (x**2).sum()))
    sys.exit(e >= 1e-9)
if __name__ == "__main__":
    if sys.argv[1] == "gate": gate()
    t = time.time(); n, seed, out = (40, 20261599, G / "smoke") if sys.argv[1] == "smoke" else (2000, 20261501, G / "data"); sh = min(n, 500); out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(22) as ex:
        for a in range(0, n, sh):
            f = out / f"cases_{a:05d}.npz"
            if not f.exists(): save(ex, seed, a, a + sh, f); print(a + sh, round(time.time() - t), "s", flush=True)
    print("GEN=DONE", flush=True)

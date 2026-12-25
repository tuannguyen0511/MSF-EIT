"""python gen_i.py smoke | test. New cases for part I with the generator of part H."""
import sys, time; from pathlib import Path
I = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(I.parent / "part_H_checks/code"))
import numpy as np, gen_h as g; from concurrent.futures import ProcessPoolExecutor
SETS_I = dict(circ=g.CIRC[:4], limb=g.LIMB[-2:])
def job(a): seed, i, S = a; r = np.random.default_rng([seed, 10**6, i]); return g.case(np.random.default_rng([seed, i]), SETS_I[S], (r.uniform(0, np.pi), r.choice([-1, 1])))
if __name__ == "__main__":
    SM = sys.argv[1] == "smoke"; seed, out = (20261799, I / "smoke") if SM else (20261701, I / "data"); out.mkdir(exist_ok=True); t = time.time()
    with ProcessPoolExecutor(16) as ex:
        for S, n in (("circ", 40 if SM else 2000), ("limb", 40 if SM else 1000)):
            for lo in range(0, n, 250):
                f = out / f"{S}_{lo:05d}.npz"
                if f.exists(): continue
                R = list(ex.map(job, [(seed, i, S) for i in range(lo, min(n, lo + 250))], chunksize=2)); tmp = f.with_name("tmp_" + f.name); np.savez(tmp, **{k: np.stack([r[j] for r in R]) for j, k in enumerate(("V", "L", "LI", "BZ", "disp", "phi"))}); tmp.replace(f); print(S, lo + len(R), round(time.time() - t), "s", flush=True)
    print("GEN=DONE", flush=True)

import sys, time
from base_paths import *
import gen_d, cfg, numpy as np
from concurrent.futures import ProcessPoolExecutor
cfg.SPLIT["test"] = (5000, 20261401, 1); job = gen_d.job
def j(i): cfg.SPLIT["test"] = (5000, 20261401, 1); return gen_d.job(("test", i))
if __name__ == "__main__":
    t = time.time()
    with ProcessPoolExecutor(22) as ex:
        for a in range(0, 5000, 1000):
            f = DAT / f"test_{a:05d}.npz"
            if f.exists(): continue
            R = list(ex.map(j, range(a, a + 1000), chunksize=8)); np.savez(DAT / f"tmp_{a}.npz", V=np.stack([r[0] for r in R]), disp=np.stack([r[4] for r in R]), L=np.stack([r[1] for r in R]), LI=np.stack([r[2] for r in R]), BZ=np.stack([r[3] for r in R])); (DAT / f"tmp_{a}.npz").replace(f); print(a + 1000, round(time.time() - t), "s", flush=True)
    print("GEN=DONE", flush=True)

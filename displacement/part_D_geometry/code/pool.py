"""Operators R and G for every training and validation geometry."""
import time
from ops import *
from gen_d import geo
o = Ops(); print("pool: J", o.erJ, flush=True)
for sp in ("train", "val"):
    n = SPLIT[sp][0] // SPLIT[sp][2]; fR, fG = DATA / f"{sp}_R.npy", DATA / f"{sp}_G.npy"; flag = DATA / f"{sp}_pool.done"
    if flag.exists(): continue
    R = np.lib.format.open_memmap(fR, "w+", np.float32, (n, 3228, 208)); G = np.zeros((n, 208, 208)); TR = np.zeros((n, 208, 8), np.float32); t = time.time()
    for g in range(n):
        D_, u = geo(sp, g); th = o.th0 + np.deg2rad(D_ * u); a, b = o.Rnew(th); R[g] = a.float().cpu().numpy(); G[g] = b.cpu().numpy(); TR[g] = o.trig(th)
        if g % 500 == 0: print(sp, g, "/", n, round(time.time() - t), "s", flush=True)
    R.flush(); del R; np.save(fG, G); np.save(DATA / f"{sp}_trig.npy", TR); flag.write_text("ok")
print("POOL=DONE", flush=True)

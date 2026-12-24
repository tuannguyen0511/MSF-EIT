"""Data for the example figure and the sensitivity spectrum. Case rule: at D = 7 deg and one detached electrode, the case whose gain in D_mask from the ridge estimate (B2-geo minus B2-nom, seed 42) is closest to the median, among cases with 2 to 3 inclusions' worth of support (inclusion Dice defined)."""
from base import *
from msf_runtime import SETS
t = time.time(); q = [np.load(f) for f in sorted(RES.glob("part_*.npz"))]; g = lambda k: np.concatenate([x[k] for x in q]); a, b, fa, sh = g("B2-geo ridge_s42"), g("B2-nom_s42"), g("faults"), g("shift"); gain = a[:, 3, 1, 0] - b[:, 3, 1, 0]; ok = np.isfinite(a[:, 3, 1, 1]); out = {}; F = Fast(); o = F.o; N = nets(F, ("B2-geo", "B2-nom", "MSF-nom"), (42,)); lst = []
for p in (25, 50, 75):
    i = int(np.flatnonzero(ok)[np.argmin(np.abs(gain[ok] - np.percentile(gain[ok], p)))]); lst.append(i); z = np.load(DAT / f"test_{i // 1000 * 1000:05d}.npz"); j = i % 1000; k = fa[i, 1]; x, y = noisy(*z["V"][j, 3], 20261407, i); c, bad = o.cal(o.T(x[None], F64), o.T(y[None], F64), torch.tensor([k], device="cuda")); th = {n: F.th0[None] + torch.deg2rad(o.T(sh[i, 3, 1, m][None], F64)) for m, n in enumerate(("true", "ridge"))}
    with torch.inference_mode():
        im = {"nom": N["B2-nom", 42](o.gn(c, bad, o.R0, o.G0))[0], "msf": o.forward("MSF-nom", N["MSF-nom", 42], c, bad)[0]} | {n: N["B2-geo", 42](F.gn(c, bad, th[n]))[0] for n in th}
    for n, v in im.items(): out[f"{p}_{n}"] = v[0].float().cpu().numpy()
    out[f"{p}_L"] = z["L"][j]; out[f"{p}_shift"] = sh[i, 3, 1, :2]; out[f"{p}_fault"] = np.array(SETS[k]); out[f"{p}_dice"] = np.array([g(n)[i, 3, 1, 0] for n in ("B2-nom_s42", "MSF-nom_s42", "B2-geo ridge_s42", "B2-geo true_s42")]); print(p, i, SETS[k], out[f"{p}_dice"].round(3))
h = 1e-6; b0 = disk_log(F.th0[None], F.inj, F.meas); A = torch.stack([(disk_log(F.th0[None] + h * torch.eye(16, device="cuda", dtype=F64)[e], F.inj, F.meas) - b0)[0] / h for e in range(16)], 1); out["sv"] = torch.linalg.svdvals(A).cpu().numpy(); out["cases"] = np.array(lst); out["DISK"] = DISK
np.savez_compressed(RES / "example.npz", **out); print(round(time.time() - t), "s")
W = np.random.randn(16, 208); x = np.random.randn(208); t = time.perf_counter()
for _ in range(1000): W @ (np.log(np.abs(x)) - np.median(np.log(np.abs(x))))
print("ridge apply %.3f ms" % (time.perf_counter() - t)); 

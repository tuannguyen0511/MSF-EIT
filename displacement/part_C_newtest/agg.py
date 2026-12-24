"""Merge the shards of evalc.py and write the C1 and C2 summaries."""
import glob, sys, time
import numpy as np, pandas as pd
from evalc import H, boot
ld = lambda p: [np.load(f) for f in sorted(glob.glob(str(H / f"shard_{p}_*.npz")), key=lambda f: int(f.split("_")[-1][:-4]))]
z = np.load(H / "newF2.npz"); t0 = time.time()
if sys.argv[1] == "c1":
    q = ld("c1"); res = {(a, s): np.concatenate([f[f"{a}_{s}"] for f in q]) for a in ("MSF-FA", "B2-FA") for s in (42, 43, 44)}; n = len(res["B2-FA", 42]); print("cases", n)
    FC = {0: slice(0, 1), 1: slice(1, 17), 2: slice(17, 25)}; M = {(k, fc): v[:, s].mean(1) for k, v in res.items() for fc, s in FC.items()}; rows = []
    np.savez_compressed(H / "c1_cases.npz", **{f"{k[0]}_{k[1]}_{fc}": v for (k, fc), v in M.items()})
    for s in (42, 43, 44):
        for fc in FC:
            for j, mt in enumerate(("D_mask", "D_inclusion")):
                a, c = M[("MSF-FA", s), fc][:, j], M[("B2-FA", s), fc][:, j]; d, lo, hi, nn = boot(a - c); rows.append(dict(seed=s, fault_count=fc, metric=mt, MSF_FA=np.nanmean(a), B2_FA=np.nanmean(c), diff=d, lo90=lo, hi90=hi, n=nn, eq02=lo > -.02 and hi < .02, eq01=lo > -.01 and hi < .01))
    d = pd.DataFrame(rows); d.to_csv(H / "c1_summary.csv", index=False); print(d.round(4).to_string(index=False), flush=True)
    st = []; r, rho = z["r"][:n], z["rho"][:n]
    for nm, v, cuts in (("radius", r, (.04, .1, .15, .26)), ("depth", rho, (0, .4, .6, .95))):
        for a, b_ in zip(cuts, cuts[1:]):
            q = (v >= a) & (v < b_); st.append(dict(stratum=nm, lo=a, hi=b_, n=int(q.sum()), **{f"{m_}_{fc}": np.nanmean(np.stack([M[(m_, s), fc][q, 1] for s in (42, 43, 44)])) for m_ in ("MSF-FA", "B2-FA") for fc in (0, 1)}))
    st = pd.DataFrame(st); st.to_csv(H / "c1_strata.csv", index=False); print(st.round(3).to_string(index=False), flush=True)
else:
    out = np.concatenate([f["out"] for f in ld("c2")]); assert len(out) == 2000; arms = ("MSF nominal", "MSF true angles", "B2 nominal", "B2 updated J")
    np.savez_compressed(H / "c2_cases.npz", out=out.mean(3)); rows = []
    for h, D in enumerate((2, 4, 7)):
        for fc, sl in ((0, slice(0, 1)), (1, slice(1, 17))):
            for j, mt in enumerate(("D_mask", "D_inclusion")):
                q = out[:, h, :, :, sl, j].mean(-1).mean(-1); rw = dict(D=D, fault_count=fc, metric=mt, **dict(zip(arms, np.nanmean(q, 0))))
                for nm, a, b_ in (("MSFtrue-MSFnom", 1, 0), ("MSFnom-B2nom", 0, 2), ("MSFtrue-B2nom", 1, 2), ("B2upd-B2nom", 3, 2), ("MSFnom-B2upd", 0, 3)): v = boot(q[:, a] - q[:, b_]); rw[nm] = f"{v[0]:+.4f} [{v[1]:+.4f},{v[2]:+.4f}]"
                rows.append(rw)
    d = pd.DataFrame(rows); d.to_csv(H / "c2_summary.csv", index=False); print(d.round(4).T.to_string()); print("EVAL=DONE", round(time.time() - t0), "s")

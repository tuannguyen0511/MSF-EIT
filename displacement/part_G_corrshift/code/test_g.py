"""python test_g.py smoke | test. Part E scoring on the part G cases (9 displacement sets per case). Smoke: 40 cases of another seed."""
import sys, ctypes
from pathlib import Path
G = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(G.parent / "part_E_selfcal/code"))
from base import *
import datetime
from concurrent.futures import ProcessPoolExecutor
from msf_runtime import SETS
SM = sys.argv[1] == "smoke" if __name__ == "__main__" else False
GE = ("true", "ridge", "model", "visible"); SEEDS = (42, 43, 44); CH = 20 if SM else 100; BC = 20 if SM else 25
def driver_error(t0):
    """True when Windows has logged a GPU driver error since t0 (UTC)."""
    import subprocess
    q = f"*[System[Provider[@Name='nvlddmkm'] and TimeCreated[@SystemTime>='{t0}']]]"; return bool(subprocess.run(["wevtutil", "qe", "System", "/q:" + q, "/c:1", "/f:text"], capture_output=True).stdout.strip())
T0 = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
def main():
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    F = Fast(); o = F.o; N = nets(F, ("B2-geo", "MSF-geo", "B2-nom", "MSF-nom", "ZF"), SEEDS); est = Est(F, 1e-3, .4)
    out = G / ("smoke" if SM else "results"); fs = [np.load(f) for f in sorted((out if SM else G / "data").glob("cases_*.npz"))]; d = {k: np.concatenate([f[k] for f in fs]) for k in fs[0].files}; assert d["V"].shape[:2] == ((40, 9) if SM else (2000, 9))
    if not SM:
        with (out / "TEST_OPENED.txt").open("a") as h: h.write(datetime.datetime.now().astimezone().isoformat() + "\n")
    n, nD = d["V"].shape[:2]; GT = (np.abs(d["L"]) > .05) & DISK; GI = (np.abs(d["LI"]) > .05) & DISK; t = time.time(); al = F.th0
    U = torch.stack([torch.ones_like(al), al.cos(), al.sin()], 1)
    FKA = np.array([(lambda r: np.r_[0, 1 + r.choice(16, 4, False), 17 + r.choice(120, 2, False)])(np.random.default_rng([20261506, i])) for i in range(n)]); KA = np.repeat(FKA[:, None], nD, 1).reshape(-1)
    NO = [noisy(*d["V"][i, h], 20261507, i) for i in range(n) for h in range(nD)]; RAW = np.repeat(np.array([x[0] for x in NO]), 7, 0); REF = np.repeat(np.array([x[1] for x in NO]), 7, 0); DT = np.repeat(d["disp"].reshape(-1, 16), 7, 0); SA = np.zeros((len(KA), 4, 16)); SA[:, 0] = DT
    for k in np.unique(KA):
        s_ = np.flatnonzero(KA == k); rf = o.T(REF[s_], F64); SA[s_, 1] = est.ridge(k, rf).cpu().numpy(); est.c.clear(); SA[s_, 2] = est.model(k, rf).cpu().numpy(); ok = np.setdiff1d(np.arange(16), list(SETS[k])); u = np.linalg.qr(U[ok].cpu().numpy())[0]; v = DT[s_].copy(); v[:, ok] -= v[:, ok] @ u @ u.T; SA[s_, 3] = v
    est.X = est.Y = None; torch.cuda.empty_cache(); print("shifts estimated", round(time.time() - t), "s", flush=True)
    with ProcessPoolExecutor(16) as ex:
        for a0 in range(0, n, CH):
            f = out / f"part_{a0:05d}.npz"
            if f.exists(): continue
            R = {}; SH = []
            for b0 in range(a0, min(n, a0 + CH), BC):
                jj = range(b0, min(n, b0 + BC)); sl = slice(jj[0] * nD * 7, (jj[-1] + 1) * nD * 7); c, b = o.cal(o.T(RAW[sl], F64), o.T(REF[sl], F64), o.T(KA[sl], torch.long)); A = {g: o.T(SA[sl, q], F64) for q, g in enumerate(GE)}
                SH.append(torch.stack([A[g] for g in GE], 1).float().cpu().numpy()); P = {}; G0 = o.gn(c, b, o.R0, o.G0)
                for g in GE:
                    th = al + torch.deg2rad(A[g]); im = torch.cat([F.gn(c[m:m+35], b[m:m+35], th[m:m+35]) for m in range(0, len(c), 35)])
                    for s in SEEDS:
                        P[f"B2-geo {g}_s{s}"] = o.masks("B2-geo", N["B2-geo", s], c, b, None, im)
                        if g in ("true", "ridge"): P[f"MSF-geo {g}_s{s}"] = o.masks("MSF-geo", N["MSF-geo", s], c, b, o.T(np.stack([o.trig(x) for x in th.cpu().numpy()])))
                for s in SEEDS:
                    P[f"B2-nom_s{s}"] = o.masks("B2-nom", N["B2-nom", s], c, b, None, G0); P[f"MSF-nom_s{s}"] = o.masks("MSF-nom", N["MSF-nom", s], c, b); P[f"ZF_s{s}"] = o.masks("ZF", N["ZF", s], c, b)
                key = [(k, h) for k in P for h in range(len(jj))]; w = nD * 7
                for (k, h), r in zip(key, ex.map(score, [(P[k][h * w:(h + 1) * w], GT[jj[h]], GI[jj[h]], d["BZ"][jj[h]]) for k, h in key], chunksize=4)): R.setdefault(k, []).append(r.reshape(nD, 7, 2))
            q = {k: np.stack(v) for k, v in R.items()}; q["shift"] = np.concatenate(SH).reshape(-1, nD, 7, 4, 16); q["faults"] = FKA[a0:min(n, a0 + CH)]; tmp = out / f"tmp_{a0}.npz"; np.savez(tmp, **q); tmp.replace(f); print(a0 + CH, "/", n, round(time.time() - t), "s", flush=True)
            if driver_error(T0): print("STOP: new GPU driver error (event 153)", flush=True); sys.exit(1)
            time.sleep(1)
    print("TEST=DONE", flush=True)
    if SM:
        q = [np.load(f) for f in sorted(out.glob("part_*.npz"))]
        for k in q[0].files[:-2]: x = np.concatenate([w[k] for w in q])[..., 0]; print(f"{k:22s} intact {x[:, 0, 0].mean():.3f} one {x[:, 0, 1:5].mean():.3f} two {x[:, 0, 5:].mean():.3f}")
if __name__ == "__main__": main()

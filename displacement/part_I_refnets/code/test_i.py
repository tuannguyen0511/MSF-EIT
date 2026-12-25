"""python test_i.py smoke | test. Scores the part I cases once."""
import sys, json, datetime, ctypes
from pathlib import Path
I = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(I.parent / "part_H_checks/code"), str(I.parent / "part_E_selfcal/code")]
from base import *
import ops; ops.URL = (I.parents[1] / "ref/j2c2_info.mat").as_uri()      # local copy of the published file, same SHA-256; part D downloads it at each start
from concurrent.futures import ProcessPoolExecutor
from msf_runtime import SETS
SEEDS = (42, 43, 44)
def noise(a, b, i): r = np.random.default_rng([20261707, i]); sa, sb = [np.sqrt((q * q).mean()) * 10**-2.5 for q in (a, b)]; na = r.normal(0, sa, 208); nb = r.normal(0, sb, 208); return (b + nb) - (a + na), a + na
def main(SM):
    from train_i import Hybrid, build, ZFref, feat; from gen_i import SETS_I; from conformal import reference
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001); F = Fast(); o = F.o; N = nets(F, ("B2-geo", "B2-nom", "MSF-nom"), SEEDS); est = Est(F, 1e-3, .4); hp = str(I / ("smoke/trial2" if SM else "checkpoints")); zp = str(I.parent / "part_H_checks/checkpoints")
    def ck(p): return torch.load(p + "/selected.pt", map_location="cpu", weights_only=False)
    for s in SEEDS:
        q = ck(f"{zp}/ZF-ref_s{s}"); n = ZFref(); n.load_state_dict(q["model"]); N["ZF-ref", s] = n.cuda().eval(); m_, s_ = q["m"].cuda(), q["sd"].cuda()
        for a in ("B2-nom-ref", "B2-geo-ref"): q = ck(f"{hp}/{a}_s{s}"); n = build(o, s); n.load_state_dict(q["model"]); N[a, s] = n.cuda().eval(); assert torch.equal(q["m"].cuda(), m_)
    out = I / ("smoke" if SM else "results"); t = time.time()
    if not SM:
        with (out / "TEST_OPENED.txt").open("a") as h: h.write(datetime.datetime.now().astimezone().isoformat() + "\n")
    pk = lambda x: np.packbits((x[1] > 0).reshape(len(x[1]), -1).cpu().numpy(), axis=1)
    with ProcessPoolExecutor(16) as ex:
        for g in ("circ", "limb"):
            fs = [np.load(f) for f in sorted((out if SM else I / "data").glob(f"{g}_0*.npz"))]; d = {k: np.concatenate([f[k] for f in fs]) for k in fs[0].files}; L_ = SETS_I[g]; n, nD = d["V"].shape[:2]; assert nD == len(L_) and (SM or n == (2000 if g == "circ" else 1000)); GT = (np.abs(d["L"]) > .05) & DISK; GI = (np.abs(d["LI"]) > .05) & DISK
            if g == "limb": d["disp"] = np.array([[reference(q[3], d["phi"][i, 0], d["disp"][i, j]) for j, q in enumerate(L_)] for i in range(n)])
            FK = np.array([(lambda r: np.r_[0, 1 + r.choice(16, 4, False), 17 + r.choice(120, 2, False)])(np.random.default_rng([20261706, i])) for i in range(n)]); BC = 20; (out / f"sets_{g}.json").write_text(json.dumps([q[0] for q in L_])); w = nD * 7
            for a0 in range(0, n, BC):
                f = out / f"{g}_part_{a0:05d}.npz"
                if f.exists(): continue
                jj = range(a0, min(n, a0 + BC)); nj = len(jj); NO = [noise(*d["V"][i, j], i) for i in jj for j in range(nD)]; RAW, REF = (o.T(np.repeat(np.array([x[k] for x in NO]), 7, 0), F64) for k in (0, 1)); KA = np.repeat(FK[a0:a0 + nj][:, None], nD, 1).reshape(-1); c, b = o.cal(RAW, REF, o.T(KA, torch.long)); A = torch.zeros((len(KA), 2, 16), dtype=F64, device="cuda"); A[:, 0] = o.T(np.repeat(d["disp"][a0:a0 + nj].reshape(-1, 16), 7, 0), F64)
                for k in np.unique(KA): r = o.T(np.flatnonzero(KA == k), torch.long); A[r, 1] = est.ridge(k, REF[r])
                G = {"nom": o.gn(c, b, o.R0, o.G0), **{e: torch.cat([F.gn(c[x], b[x], (F.th0 + torch.deg2rad(A[x, q]))) for x in torch.arange(len(c), device="cuda").split(35)]) for q, e in enumerate(("true", "ridge"))}}; P = {}; hy = lambda n, im: np.concatenate([pk(n(im[x], z[x], b[x], rf[x])) for x in torch.arange(len(c), device="cuda").split(280)])
                with torch.inference_mode():
                    z = o.z(c, b); rf = feat(REF, b, m_, s_)
                    for s in SEEDS:
                        P[f"B2-geo ridge_s{s}"] = o.masks("B2-geo", N["B2-geo", s], c, b, None, G["ridge"]); P[f"B2-nom_s{s}"] = o.masks("B2-nom", N["B2-nom", s], c, b, None, G["nom"]); P[f"MSF-nom_s{s}"] = o.masks("MSF-nom", N["MSF-nom", s], c, b); P[f"ZF-ref_s{s}"] = pk(N["ZF-ref", s](z, b, rf))
                        P[f"B2-nom-ref_s{s}"] = hy(N["B2-nom-ref", s], G["nom"]); P[f"B2-geo-ref ridge_s{s}"] = hy(N["B2-geo-ref", s], G["ridge"]); P[f"B2-geo-ref true_s{s}"] = hy(N["B2-geo-ref", s], G["true"])
                key = [(k, h) for k in P for h in range(nj)]; R = {}
                for (k, h), r in zip(key, ex.map(score, [(P[k][h * w:(h + 1) * w], GT[jj[h]], GI[jj[h]], d["BZ"][jj[h]]) for k, h in key], chunksize=4)): R.setdefault(k, []).append(r.reshape(nD, 7, 2))
                q = {k: np.stack(v) for k, v in R.items()}; q["shift"] = A.reshape(nj, nD, 7, 2, 16).float().cpu().numpy(); q["faults"] = FK[a0:a0 + nj]; tmp = out / f"tmp_{a0}.npz"; np.savez(tmp, **q); tmp.replace(f)
                if a0 % 200 == 0: print(g, a0 + nj, "/", n, round(time.time() - t), "s", flush=True)
    print("TEST=DONE", round(time.time() - t), "s", flush=True)
if __name__ == "__main__": main(sys.argv[1] == "smoke")

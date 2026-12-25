"""python test_h.py smoke | test [group ...]. Scores the part H cases once with locked networks and estimators."""
import sys, json, datetime, ctypes
from pathlib import Path
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H.parent / "part_E_selfcal/code"))
from base import *
from concurrent.futures import ProcessPoolExecutor
from msf_runtime import SETS
GE = ("true", "ridge", "model", "joint"); SEEDS = (42, 43, 44); GROUPS = ("circ", "limb", "snr")
def noise(a, b, i, snr):
    """Rule of ops.noisy with a free SNR; the same random numbers at every SNR."""
    r = np.random.default_rng([20261607, i]); sa, sb = [np.sqrt((q * q).mean()) * 10**(-snr / 20) for q in (a, b)]; na = r.normal(0, sa, 208); nb = r.normal(0, sb, 208); return (b + nb) - (a + na), a + na
def sets(g):
    from gen_h import CIRC, LIMB
    if g == "snr": return [(f"snr{s}_D{d}", s, 0 if d == 0 else 2) for s in (30, 40, 60) for d in (0, 4)]
    return [(q[0], 50, j) for j, q in enumerate(CIRC if g == "circ" else LIMB)]
def main(mode, groups):
    import joint; from train_h import ZFref, feat
    SM = mode == "smoke"; ctypes.windll.kernel32.SetThreadExecutionState(0x80000001); F = Fast(); o = F.o; N = nets(F, ("B2-geo", "MSF-geo", "B2-nom", "MSF-nom", "ZF"), SEEDS); est = Est(F, 1e-3, .4); JT = joint.Joint(o.th0, o.rt.inj, o.rt.meas); C = json.loads((H / "joint_constants.json").read_text())
    for s in SEEDS: q = torch.load(H / f"checkpoints/{''}ZF-ref_s{s}/selected.pt", map_location="cpu", weights_only=False); n = ZFref(); n.load_state_dict(q["model"]); N["ZF-ref", s] = n.to("cuda").eval(); m_, s_ = q["m"].cuda(), q["sd"].cuda()
    out = H / ("smoke" if SM else "results"); t = time.time()
    if not SM:
        with (out / "TEST_OPENED.txt").open("a") as h: h.write(datetime.datetime.now().astimezone().isoformat() + " " + " ".join(groups) + "\n")
    with ProcessPoolExecutor(20) as ex:
        for g in groups:
            fs = [np.load(f) for f in sorted((out if SM else H / "data").glob(f"{'limb' if g == 'limb' else 'circ'}_0*.npz"))]; d = {k: np.concatenate([f[k] for f in fs]) for k in fs[0].files}; S = sets(g); ix = [s[2] for s in S]; 
            if g == "limb":      # reference angles of an ellipse: conformal map
                from gen_h import LIMB; from conformal import reference; d["disp"] = np.array([[reference(L_[3], d["phi"][i, 0], d["disp"][i, j]) for j, L_ in enumerate(LIMB)] for i in range(len(d["disp"]))])
            n = min(len(d["V"]), 2000 if g == "circ" else 1000); nD = len(S); GT = (np.abs(d["L"]) > .05) & DISK; GI = (np.abs(d["LI"]) > .05) & DISK; assert SM or n == (2000 if g == "circ" else 1000)
            FK = np.array([(lambda r: np.r_[0, 1 + r.choice(16, 4, False), 17 + r.choice(120, 2, False)])(np.random.default_rng([20261606, i])) for i in range(n)]); BC = 175 // (7 * nD) * 4
            (out / f"sets_{g}.json").write_text(json.dumps([s[0] for s in S]))
            for a in range(0, n, BC):
                f = out / f"{g}_part_{a:05d}.npz"
                if f.exists(): continue
                jj = list(range(a, min(n, a + BC))); nj = len(jj); NO = [noise(*d["V"][i, j], i, s) for i in jj for _, s, j in S]; RAW, REF = (o.T(np.repeat(np.array([x[k] for x in NO]), 7, 0), F64) for k in (0, 1)); KA = np.repeat(FK[jj][:, None], nD, 1).reshape(-1); c, b = o.cal(RAW, REF, o.T(KA, torch.long)); A = torch.zeros((len(KA), 4, 16), dtype=F64, device="cuda"); A[:, 0] = o.T(np.repeat(d["disp"][jj][:, ix].reshape(-1, 16), 7, 0), F64)
                for k in np.unique(KA): r = o.T(np.flatnonzero(KA == k), torch.long); A[r, 1] = est.ridge(k, REF[r]); A[r, 2] = est.model(k, REF[r])
                wj = g != "snr" and np.array([g == "circ" or s[0].startswith("limb") for s in S]); uj = o.T(np.flatnonzero(np.tile(np.repeat(wj, 7), nj)), torch.long) if g != "snr" else None; A[:, 3] = float("nan")
                if uj is not None: A[uj, 3] = torch.cat([JT(REF[r], b[r], C["sn"], C["sq"]) for r in uj.split(250)])
                P = {}; G0 = o.gn(c, b, o.R0, o.G0)
                for q, e in enumerate(GE):
                    if e == "model" or (e == "joint" and uj is None): continue
                    r = uj if e == "joint" else torch.arange(len(c), device="cuda"); th = F.th0 + torch.deg2rad(A[r, q]); im = torch.cat([F.gn(c[x], b[x], th[x_]) for x, x_ in zip(r.split(35), torch.arange(len(r), device="cuda").split(35))])
                    for s in SEEDS:
                        w = o.masks("B2-geo", N["B2-geo", s], c[r], b[r], None, im); full = np.zeros((len(c), w.shape[1]), w.dtype); full[r.cpu().numpy()] = w; P[f"B2-geo {e}_s{s}"] = full
                        if e == "ridge" and g == "circ": P[f"MSF-geo {e}_s{s}"] = o.masks("MSF-geo", N["MSF-geo", s], c, b, o.T(np.stack([o.trig(x) for x in th.cpu().numpy()])))
                with torch.inference_mode(): z = o.z(c, b); rf = feat(REF, b, m_, s_)
                for s in SEEDS:
                    P[f"B2-nom_s{s}"] = o.masks("B2-nom", N["B2-nom", s], c, b, None, G0); P[f"MSF-nom_s{s}"] = o.masks("MSF-nom", N["MSF-nom", s], c, b); P[f"ZF_s{s}"] = o.masks("ZF", N["ZF", s], c, b)
                    with torch.inference_mode(): P[f"ZF-ref_s{s}"] = np.packbits((N["ZF-ref", s](z, b, rf)[1] > 0).reshape(len(z), -1).cpu().numpy(), axis=1)
                key = [(k, h) for k in P for h in range(nj)]; w = nD * 7; R = {}
                for (k, h), r in zip(key, ex.map(score, [(P[k][h * w:(h + 1) * w], GT[jj[h]], GI[jj[h]], d["BZ"][jj[h]]) for k, h in key], chunksize=2)): R.setdefault(k, []).append(r.reshape(nD, 7, 2))
                q = {k: np.stack(v) for k, v in R.items()}
                if uj is not None:
                    for s in SEEDS: q[f"B2-geo joint_s{s}"][:, ~wj] = np.nan
                q["shift"] = A.reshape(nj, nD, 7, 4, 16).float().cpu().numpy(); q["faults"] = FK[jj]; tmp = out / f"tmp_{a}.npz"; np.savez(tmp, **q); tmp.replace(f)
                if (a // BC) % 10 == 0: print(g, jj[-1] + 1, "/", n, round(time.time() - t), "s", flush=True)
    print("TEST=DONE", round(time.time() - t), "s", flush=True)
if __name__ == "__main__": main(sys.argv[1], sys.argv[2:] or GROUPS)

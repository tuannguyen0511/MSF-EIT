"""C1 (new test set, T3 + inclusion-only Dice) and C2 (displaced electrodes)."""
import os
for k_ in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k_] = "2"
import io, sys, time, urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, scipy.io as sio, scipy.ndimage as ndi
H = Path(__file__).resolve().parent; TB = H.parent / "part_B_tank"; FZ = TB / "runtime/frozen"; sys.path.insert(0, str(TB / "runtime"))
CROSS = ndi.generate_binary_structure(2, 1); DISK = np.load(FZ / "j2c2_info.npz")["disk_mask"].astype(bool); ROI = ndi.binary_erosion(DISK, CROSS, iterations=2)
def clean(m):
    l, n = ndi.label(m, CROSS); k = np.bincount(l.ravel(), minlength=n + 1) >= 4; k[0] = False; return k[l]
def dice(a, b):
    d = int(a.sum()) + int(b.sum()); return 1. if d == 0 else 2 * int((a & b).sum()) / d
def score(a):
    S, gt, gi, bz = a; S = np.unpackbits(S, axis=1).reshape(-1, 64, 64).astype(bool); out = np.empty((len(S), 2)); gm = gt & ROI; r2 = ROI & ~bz; g2 = gi & r2; ok = g2.any()
    for i, s in enumerate(S): out[i] = dice(clean(s & ROI), gm), (dice(clean(s & r2), g2) if ok else np.nan)
    return out
def boot(d, seed=0, n=10000):
    rng = np.random.default_rng(seed); d = d[np.isfinite(d)]; m = np.concatenate([d[rng.integers(0, len(d), (500, len(d)))].mean(1) for _ in range(n // 500)]); return d.mean(), *np.quantile(m, [.05, .95]), len(d)
if __name__ == "__main__":
    import torch
    from msf_runtime import Runtime, SETS
    dv = "cuda"; torch.cuda.set_per_process_memory_fraction(.5); rt = Runtime(TB / "checkpoints", device=dv); z = dict(np.load(H / "newF2.npz")); n = len(z["L"]); GT = (np.abs(z["L"]) > .05) & DISK; GI = (np.abs(z["LI"]) > .05) & DISK; BZ = z["BZ"]
    BAD = np.array([rt.bad_mask(s) for s in SETS]); T = lambda a, t=torch.float32: torch.as_tensor(np.asarray(a), dtype=t, device=dv); idx = T(rt.idx, torch.long); badT = T(BAD, torch.bool)
    RS = np.zeros((137, 3228, 208), np.float32)
    for k in range(137): RS[k][:, ~BAD[k]] = rt.R_S(BAD[k])
    RST = T(RS); del RS; PART, LO, HI = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); torch.set_num_threads(2); ex = ProcessPoolExecutor(20)
    # ---- Jacobian for displaced electrodes on the j2c2 mesh (mesh file read from the public repository, not stored)
    m = sio.loadmat(io.BytesIO(urllib.request.urlopen("https://raw.githubusercontent.com/tuannguyen0511/MSF-EIT/HEAD/ref/j2c2_info.mat").read()), squeeze_me=True, struct_as_record=False)["inv_tpl"].fwd_model
    X, E = m.nodes.astype(float), m.elems.astype(int) - 1; x, y = X[E, 0], X[E, 1]; B = np.stack([np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1), np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1)], 1)
    ar2 = B[:, 0, 0] * B[:, 1, 1] - B[:, 0, 1] * B[:, 1, 0]; ar = np.abs(ar2) / 2; G = B / ar2[:, None, None]; K = np.zeros((len(X),) * 2); np.add.at(K, (E[:, :, None], E[:, None, :]), np.einsum("eda,edb,e->eab", G, G, ar)); bn = np.unique(m.boundary) - 1; ba = np.arctan2(X[bn, 1], X[bn, 0]); o = np.argsort(ba); bn, ba = bn[o], ba[o]
    Ki = np.zeros((len(X), len(bn))); rhs = np.zeros((len(X), len(bn))); rhs[bn, np.arange(len(bn))] = 1; Ki[1:] = np.linalg.solve(K[1:, 1:], rhs[1:]); GU = np.einsum("eda,ean->edn", G, Ki[E])      # element gradients per boundary node source
    def Jac(th):
        W = np.zeros((len(bn), 16)); w = np.interp
        for e, t in enumerate(th):
            t = np.angle(np.exp(1j * t)); i = np.searchsorted(ba, t); i0, i1 = (i - 1) % len(bn), i % len(bn); a = np.angle(np.exp(1j * (t - ba[i0]))); s = np.angle(np.exp(1j * (ba[i1] - ba[i0]))); W[i0, e] += 1 - a / s; W[i1, e] += a / s
        gu = GU @ W; D = gu[:, :, rt.inj[:, 0]] - gu[:, :, rt.inj[:, 1]]; M = gu[:, :, rt.meas[:, 0]] - gu[:, :, rt.meas[:, 1]]; return -(np.einsum("edc,edc->ec", D, M) * ar[:, None]).T
    f = np.load(FZ / "gn_factors.npz"); J0 = f["J"]; Jn = Jac(rt.angles); al = (Jn * J0).sum() / (Jn * Jn).sum(); er = np.linalg.norm(al * Jn - J0) / np.linalg.norm(J0); print(f"GATE_J={'PASS' if er < 1e-3 else 'FAIL'} scale={al:.6f} rel={er:.2e}", flush=True); assert er < 1e-3
    Hi = T(np.linalg.inv(J0.T @ J0 + float(f["lambda"])**2 * f["RtR"]), torch.float64); PT = T(f["P"].astype(float), torch.float64); J0T = T(J0, torch.float64); HJ0 = Hi @ J0T.T
    pr = torch.linalg.norm(PT @ HJ0 - T(rt.R, torch.float64)) / np.linalg.norm(rt.R); print("GATE_P rel", float(pr), flush=True); assert pr < 1e-4
    def Rnew(th):
        J1 = T(al * Jac(th), torch.float64); U = torch.cat([J1.T, J0T.T], 1); HU = torch.cat([Hi @ J1.T, HJ0], 1); C = torch.diag(torch.cat([torch.ones(208), -torch.ones(208)]).to(dv).double())
        HJ = HU[:, :208] - HU @ torch.linalg.solve(C + U.T @ HU, U.T @ HU[:, :208]); return PT @ HJ, J1 @ HJ
    # ---- inputs and prediction
    def noisy(a, b, i):
        rng = np.random.default_rng([SEEDN, i]); sa, sb = [np.sqrt((q * q).mean()) * 10**-2.5 for q in (a, b)]; na = rng.normal(0, sa, 208); nb = rng.normal(0, sb, 208); return (b + nb) - (a + na), a + na
    SEEDN = 20261224
    def inputs(V, i, k):
        raw, ref = noisy(V[0], V[1], i); g = rt.R_sim[k] / np.linalg.norm(np.where(BAD[k], 0, ref[None]), axis=1); return np.where(BAD[k], 0, raw[None]) * g[:, None]
    mu, sd = rt.mean, rt.std; nets = {(a, s): rt.model(a, s) for a in ("MSF-FA", "B2-FA") for s in (42, 43, 44)}; trig0 = nets["MSF-FA", 42].channel_trig.clone()
    from msf import model_msf as mm
    def etok(self, sc, ids, typ): t = self.channel_trig; t = t[ids] if t.ndim == 2 else t; return self.token_mlp(torch.cat((sc.unsqueeze(-1), t), -1))
    for (a, s), q in nets.items():
        if a == "MSF-FA": q._embed_token = etok.__get__(q)
    @torch.inference_mode()
    def msf(net, cal, ks, trig=None):
        if len(cal) > 100: return np.concatenate([msf(net, cal[q:q + 100], ks[q:q + 100], None if trig is None else trig[q:q + 100]) for q in range(0, len(cal), 100)])
        zz = np.clip((cal - mu) / sd, -8, 8); zz[BAD[ks]] = 0; net.channel_trig = trig0 if trig is None else T(trig)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=False): r = net(T(zz), key_padding_mask=badT[T(ks, torch.long)])[1]
        net.channel_trig = trig0; return np.packbits((r > 0).cpu().numpy().reshape(len(cal), -1), axis=1)
    @torch.inference_mode()
    def b2(net, gn): return np.packbits((net(gn)[1] > 0).cpu().numpy().reshape(len(gn), -1), axis=1)
    def grid(inside): im = torch.zeros((len(inside), 4096), device=dv); im[:, idx] = inside; return im.reshape(-1, 64, 64).transpose(1, 2)
    # parity with the locked single-frame path
    q = z["V"][0]; raw, ref = noisy(q[0], q[1], 0); mx = 0
    for k in (0, 5, 40):
        cal = inputs(q, 0, np.array([k]))
        for a in ("MSF-FA", "B2-FA"):
            l0 = rt.predict(a, 42, raw, ref, SETS[k])[1] > 0; p = msf(nets[a, 42], cal, np.array([k])) if a == "MSF-FA" else b2(nets[a, 42], grid(torch.einsum("bpc,bc->bp", RST[[k]], T(cal)))); mx = max(mx, int((np.unpackbits(p[0]).reshape(64, 64).astype(bool) != l0).sum()))
    print("GATE_PATH differing support pixels:", mx, flush=True); assert mx <= 1
    t0 = time.time(); rngp = np.random.default_rng(20261225); KS = [np.r_[np.arange(17), 17 + rngp.choice(120, 8, False)] for _ in range(n)]; res = {k: np.zeros((n, 25, 2)) for k in nets}
    if PART == "c1":
        for i0 in range(LO, HI, 40):
            ii = range(i0, min(HI, i0 + 40)); cal = np.concatenate([inputs(z["V"][i], i, KS[i]) for i in ii]); ks = np.concatenate([KS[i] for i in ii]); gn = grid(torch.einsum("bpc,bc->bp", RST[T(ks, torch.long)], T(cal)))
            for key, net in nets.items():
                P = msf(net, cal, ks) if key[0] == "MSF-FA" else b2(net, gn); P = P.reshape(len(ii), 25, -1)
                for i, r in zip(ii, ex.map(score, [(P[h], GT[i], GI[i], BZ[i]) for h, i in enumerate(ii)], chunksize=2)): res[key][i] = r
            if (i0 - LO) % 400 == 0: print(i0, round(time.time() - t0), "s", flush=True)
        np.savez(H / f"shard_c1_{LO}.npz", **{f"{a}_{b}": v[LO:HI] for (a, b), v in res.items()}); print("SHARD=DONE", flush=True); sys.exit()
    # ---- C2
    nd = len(z["Vd"]); ks = np.arange(17); arms = ("MSF nominal", "MSF true angles", "B2 nominal", "B2 updated J"); out = np.zeros((nd, 3, 4, 3, 17, 2)); NB = 137
    for i in range(LO, HI):
        jobs = []
        for h, D in enumerate((2, 4, 7)):
            th = rt.angles + np.deg2rad(D * z["d1"][i]); cal = inputs(z["Vd"][i, h], i, ks); trig = np.broadcast_to(mm.channel_angles(rt.inj, rt.meas, th), (17, 208, 8)); R1, G1 = Rnew(th); R1S = torch.zeros((17, 3228, 208), device=dv)
            for k in range(17):
                F = T(np.flatnonzero(BAD[k]), torch.long); A = T(np.flatnonzero(~BAD[k]), torch.long); R1S[k][:, A] = (R1 if k == 0 else R1[:, A] + R1[:, F] @ torch.linalg.solve(torch.eye(len(F), device=dv).double() - G1[F][:, F], G1[F][:, A])).float()
            g0, g1 = grid(torch.einsum("bpc,bc->bp", RST[:17], T(cal))), grid(torch.einsum("bpc,bc->bp", R1S, T(cal)))
            for s_, s in enumerate((42, 43, 44)):
                for a, P in enumerate((msf(nets["MSF-FA", s], cal, ks), msf(nets["MSF-FA", s], cal, ks, trig), b2(nets["B2-FA", s], g0), b2(nets["B2-FA", s], g1))): jobs.append(((h, a, s_), P))
        for (q, _), r_ in zip(jobs, ex.map(score, [(P, GT[i], GI[i], BZ[i]) for _, P in jobs], chunksize=4)): out[(i,) + q] = r_
        if (i - LO) % 100 == 0: print("C2", i, round(time.time() - t0), "s", flush=True)
    np.savez(H / f"shard_c2_{LO}.npz", out=out[LO:HI]); print("SHARD=DONE", flush=True)

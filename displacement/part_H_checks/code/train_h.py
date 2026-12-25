"""ZF-ref: the ZF network of part D with the log reference voltages as a further input. python train_h.py [--smoke]
Same data, seeds, batches, faults, noise, loss, schedule and checkpoint rule as ZF in part_D_geometry/code/train_d.py.
The three seeds run in one process. Batches are not split into microbatches: ZF has no batch statistics, so the gradient is the same."""
import csv, hashlib, json, math, sys, time
from pathlib import Path
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H.parent / "part_D_geometry/code"))
from cfg import *
from ops import Ops, ZF, load, noisy, nn, torch
from evalc import score, DISK as DK
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch.nn.functional as F
class ZFref(ZF):
    def __init__(s): super().__init__(); s.fc[0] = nn.Linear(624, 1024)
    def forward(s, z, bad, r): x = s.up(s.fc(torch.cat([z.masked_fill(bad, 0), bad.float(), r], 1)).reshape(-1, 128, 8, 8)); return s.head(x)[:, 0] * s.disk, s.support_head(x)[:, 0] * s.disk
def feat(ref, bad, m, sd):
    """log|v_ref| minus its median over the available channels, standardised; zero at the failed channels."""
    x = (ref.abs() + 1e-12).log().masked_fill(bad, float("nan")); x = x - x.nanmedian(1, keepdim=True).values; return ((x - m) / sd).clamp(-8, 8).masked_fill(bad, 0).float()
def stats(V):
    out = []
    for a in range(0, len(V), 20000): x = (V[a:a + 20000].abs() + 1e-12).log(); out.append(x - x.median(1, keepdim=True).values)
    x = torch.cat(out); return x.mean(0), x.std(0)
def init(seed):
    with torch.random.fork_rng(devices=[]): torch.manual_seed(seed); return ZFref().to(DEV)
def val_pairs(): return 17 + np.random.default_rng(20261304).choice(120, 8, False)
def main(smoke):
    o = Ops(geometry=False); T = o.T; TOTAL, WARM, VAL, LB, _ = plan("ZF"); d = load("train", ["V", "L"]); V = T(d["V"][:, 0], torch.float64); Y = T(d["L"]); n = len(V); del d; m, sd = stats(V[:, 0]); per = n // BATCH; run = 400 if smoke else TOTAL
    S = {}
    for s in SEEDS:
        w = H / "checkpoints" / f"{'smoke_' if smoke else ''}ZF-ref_s{s}"; w.mkdir(parents=True, exist_ok=True); net = init(s).train(); S[s] = dict(w=w, net=net, opt=torch.optim.AdamW(net.parameters(), lr=LB, betas=(.9, .999), weight_decay=.01, fused=True), best=None, hist=[], perm=(None, None))
    step = 0; last = H / "checkpoints/last.pt"
    if last.exists() and not smoke:
        q = torch.load(last, map_location="cpu", weights_only=False); step = q["step"]
        for s in SEEDS: S[s]["net"].load_state_dict(q[s]["model"]); S[s]["opt"].load_state_dict(q[s]["opt"]); S[s]["best"], S[s]["hist"] = q[s]["best"], q[s]["hist"]
        print("resume at", step, flush=True)
    vd = load("val", ["V", "L", "LI", "BZ"]); nv = len(vd["L"]); vk = np.r_[np.arange(17), val_pairs()]; kt = T(np.tile(vk, nv), torch.long); GT = (np.abs(vd["L"]) > .05) & DK; GI = (np.abs(vd["LI"]) > .05) & DK
    vc = [noisy(*vd["V"][i, 0], 20261305, i) for i in range(nv)]; VR, VF = (T(np.repeat(np.array([x[j] for x in vc]), 25, 0), torch.float64) for j in (0, 1)); vcal, vbad = o.cal(VR, VF, kt); vz, vr = o.z(vcal, vbad), feat(VF, vbad, m, sd); del VR, VF, vcal
    def validate(net, ex):
        net.eval(); out = []
        with torch.inference_mode():
            for a in range(0, len(vz), 1000): q = slice(a, a + 1000); out.append(np.packbits((net(vz[q], vbad[q], vr[q])[1] > 0).reshape(-1, 4096).cpu().numpy(), axis=1))
        net.train(); P = np.concatenate(out).reshape(nv, 25, -1); R = np.stack(list(ex.map(score, [(P[i], GT[i], GI[i], vd["BZ"][i]) for i in range(nv)], chunksize=20))); k = [float(R[:, q, 0].mean()) for q in (slice(0, 1), slice(1, 17), slice(17, 25))]; return .5 * k[0] + .3 * k[1] + .2 * k[2], k
    ex = ProcessPoolExecutor(8); t0 = time.time(); s0 = step; rate = lambda: LB * step / WARM if step <= WARM else 1e-6 + (LB - 1e-6) * (1 + math.cos(math.pi * (step - WARM) / (TOTAL - WARM))) / 2
    if smoke: # agreement with the microbatched loop of part D on one batch
        ii = torch.arange(128, device=DEV); bad = o.bad[ii % 137]; v = V[ii]; cal, bad = o.cal(v[:, 1] - v[:, 0], v[:, 0], ii % 137); G = []
        for mb in (128, 32):
            net = init(1)
            for a in range(0, 128, mb): q = slice(a, a + mb); im, lg = net(o.z(cal[q], bad[q]), bad[q], feat(v[q, 0], bad[q], m, sd)); (((im[:, o.disk] - Y[ii[q]]).abs().mean() + lg.square().mean()) * mb / 128).backward()
            G.append(torch.cat([p.grad.flatten() for p in net.parameters()]))
        print("GATE_H1 microbatch gradient rel. diff %.1e" % float((G[0] - G[1]).norm() / G[1].norm())); x = feat(v[:, 0], bad, m, sd); w_ = v[:, 0].clone(); w_[bad] = 7.; print("GATE_H2 failed channels do not enter:", bool((feat(w_, bad, m, sd) == x).all()), "finite", bool(torch.isfinite(x).all()))
    while step < run:
        step += 1; ep, j = divmod(step - 1, per); LS = {}
        for s in SEEDS:
            q = S[s]
            if q["perm"][0] != ep: q["perm"] = (ep, np.random.default_rng([s, 1, ep]).permutation(n))
            ii = q["perm"][1][j * BATCH:(j + 1) * BATCH]; rf = np.random.default_rng([s, 2, step]); u = rf.random(BATCH); k = np.where(u < .5, 0, np.where(u < .8, rf.integers(1, 17, BATCH), rf.integers(17, 137, BATCH))); snr = rf.uniform(40, 70, (BATCH, 2)); nz = rf.standard_normal((BATCH, 2, 208))
            it = T(ii, torch.long); v = V[it]; v = v + T(nz, torch.float64) * (v.square().mean(2).sqrt() * T(10**(-snr / 20), torch.float64))[:, :, None]; cal, bad = o.cal(v[:, 1] - v[:, 0], v[:, 0], T(k, torch.long))
            for g in q["opt"].param_groups: g["lr"] = rate()
            q["opt"].zero_grad(set_to_none=True); im, lg = q["net"](o.z(cal, bad), bad, feat(v[:, 0], bad, m, sd)); y = Y[it]; e = im[:, o.disk] - y; l = lg[:, o.disk]; t = (y.abs() > .05).float(); p = l.sigmoid()
            tot = (e.abs().mean(1) / A_F2 + e.square().mean(1) / C_F2).mean() + F.binary_cross_entropy_with_logits(l, t) + 1 - ((2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)).mean(); tot.backward(); q["opt"].step(); LS[s] = tot.detach()
        if step % 100 == 0:
            z = [float(x) for x in LS.values()]; assert np.isfinite(z).all(), "NONFINITE"
            if step % 1000 == 0 or smoke: print(f"step {step}/{run} loss {np.round(z, 3)} {(step - s0) / (time.time() - t0):.1f} step/s", flush=True)
        if step % VAL == 0 or (smoke and step == run):
            for s in SEEDS:
                q = S[s]; sc, k = validate(q["net"], ex); q["hist"].append([step, sc, *k]); print(f"s{s} VAL {step} score {sc:.4f} {np.round(k, 4)}", flush=True)
                if q["best"] is None or sc > q["best"]["score"]: q["best"] = dict(step=step, score=sc, means=k); torch.save(dict(arm="ZF-ref", seed=s, step=step, model={a: b.cpu() for a, b in q["net"].state_dict().items()}, m=m.cpu(), sd=sd.cpu()), q["w"] / "selected.pt")
            if not smoke: tmp = last.with_suffix(".tmp"); torch.save({"step": step, **{s: dict(model=S[s]["net"].state_dict(), opt=S[s]["opt"].state_dict(), best=S[s]["best"], hist=S[s]["hist"]) for s in SEEDS}}, tmp); os.replace(tmp, last)
    for s in SEEDS:
        q = S[s]; csv.writer((q["w"] / "val.csv").open("w", newline="")).writerows([["step", "score", "D0", "D1", "D2"], *q["hist"]]); (q["w"] / "DONE").write_text(json.dumps(dict(best=q["best"], params=sum(p.numel() for p in q["net"].parameters()), sha256=hashlib.sha256((q["w"] / "selected.pt").read_bytes()).hexdigest())))
    ex.shutdown(); print("TRAIN=DONE", {s: S[s]["best"] for s in SEEDS}, round(time.time() - t0), "s", flush=True)
if __name__ == "__main__": main("--smoke" in sys.argv)

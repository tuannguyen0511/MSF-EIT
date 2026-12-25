"""B2-nom-ref and B2-geo-ref: the ZF-ref trunk (voltages, mask, log|v_ref|) joined to the GN image at the input of the B2 U-Net.
python train_i.py [--smoke STEPS]. Two arms and three seeds in one process; both arms of a seed see the same batches, which are those of ZF and ZF-ref."""
import csv, hashlib, json, math, sys, time
from pathlib import Path
I = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(I.parent / "part_H_checks/code"), str(I.parent / "part_D_geometry/code")]
from train_h import *
ARMS_I = ("B2-nom-ref", "B2-geo-ref"); LR = (3e-4, 1e-4, 1e-3)               # trunk (as ZF), U-Net body, support head (as B2 in part D)
class GhostBN(nn.BatchNorm2d):
    """Batch statistics per 32 cases, as in the microbatches of part D, so that a batch of 128 passes in one go."""
    def forward(s, x): return torch.cat([super(GhostBN, s).forward(q) for q in x.split(32)]) if s.training else super().forward(x)
class Hybrid(nn.Module):
    def __init__(s, unet, seed):
        super().__init__(); s.unet = unet; c = unet.down[0]; seq = next(m for m in c.modules() if isinstance(m, nn.Sequential)); old = seq[0]; assert isinstance(old, nn.Conv2d) and old.in_channels == 2
        new = nn.Conv2d(34, old.out_channels, old.kernel_size, padding=old.padding, bias=old.bias is not None).to(old.weight.device); new.weight.data.zero_(); new.weight.data[:, :2] = old.weight.data
        if old.bias is not None: new.bias.data.copy_(old.bias.data)
        seq[0] = new; t = init(seed); s.fc, s.up = t.fc, t.up; del t
        for m in list(unet.modules()):
            for n, k in list(m.named_children()):
                if isinstance(k, nn.BatchNorm2d): g = GhostBN(k.num_features, k.eps, k.momentum).to(k.weight.device); g.load_state_dict(k.state_dict()); setattr(m, n, g)
    def forward(s, gn, z, bad, r):
        u = s.unet; mk = u.disk_mask; x = s.up(s.fc(torch.cat([z.masked_fill(bad, 0), bad.float(), r], 1)).reshape(-1, 128, 8, 8)) * mk; x = torch.cat([(gn * mk / u.gn_std)[:, None], mk.expand(len(gn), 1, -1, -1).float(), x], 1); sk = []
        for b in u.down: x = b(x); sk.append(x); x = u.pool(x)
        x = u.middle(x)
        for t, b, k in zip(u.up_transpose, u.up, reversed(sk)): x = b(torch.cat((k, t(x)), 1))
        return u.head(x)[:, 0] * mk, u.support_head(x)[:, 0] * mk
    def groups(s): hd = list(s.unet.support_head.parameters()); h = {id(p) for p in hd}; return [dict(params=[*s.fc.parameters(), *s.up.parameters()], lr=LR[0]), dict(params=[p for p in s.unet.parameters() if id(p) not in h], lr=LR[1]), dict(params=hd, lr=LR[2])]
def build(o, seed): o.rt._models.clear(); u = o.rt.model("B2-FA", seed); o.rt._models.clear(); return Hybrid(u, seed)
def main():
    smoke = int(sys.argv[2]) if "--smoke" in sys.argv else 0; o = Ops(geometry=False); T = o.T; TOTAL, WARM, VAL = 40000, 2000, 5000; CKD = I / ("smoke/trial2" if smoke else "checkpoints"); CKD.mkdir(parents=True, exist_ok=True); torch.use_deterministic_algorithms(False); torch.backends.cudnn.deterministic = False; torch.backends.cudnn.benchmark = True      # about 25 % faster; repeats agree up to rounding
    d = load("train", ["V", "L"]); V = T(d["V"][:, 0], torch.float64); Y = T(d["L"]); n = len(V); del d; m, sd = stats(V[:, 0]); per = n // BATCH; cpg = SPLIT["train"][2]; RP = T(np.load(DATA / "train_R.npy", mmap_mode="r")[:]); GP = T(np.load(DATA / "train_G.npy"), torch.float64); KEY = [(a, s) for s in SEEDS for a in ARMS_I]; S = {}
    for k in KEY: w = CKD / f"{k[0]}_s{k[1]}"; w.mkdir(exist_ok=True); net = build(o, k[1]).train(); S[k] = dict(w=w, net=net, opt=torch.optim.AdamW(net.groups(), betas=(.9, .999), weight_decay=.01, fused=True), best=None, hist=[])
    step, last, run = 0, CKD / "last.pt", smoke or TOTAL
    if last.exists():
        q = torch.load(last, map_location="cpu", weights_only=False); step = q["step"]
        for k in KEY: S[k]["net"].load_state_dict(q[k]["model"]); S[k]["opt"].load_state_dict(q[k]["opt"]); S[k]["best"], S[k]["hist"] = q[k]["best"], q[k]["hist"]
        print("resume at", step, flush=True)
    vd = load("val", ["V", "L", "LI", "BZ"]); nv = len(vd["L"]) if not smoke else 100; vk = np.r_[np.arange(17), val_pairs()]; kt = T(np.tile(vk, nv), torch.long); GT = (np.abs(vd["L"]) > .05) & DK; GI = (np.abs(vd["LI"]) > .05) & DK; vc = [noisy(*vd["V"][i, 0], 20261305, i) for i in range(nv)]
    VR, VF = (T(np.repeat(np.array([x[j] for x in vc]), 25, 0), torch.float64) for j in (0, 1)); vcal, vbad = o.cal(VR, VF, kt); vz, vr = o.z(vcal, vbad), feat(VF, vbad, m, sd); R_, G_ = np.load(DATA / "val_R.npy", mmap_mode="r"), np.load(DATA / "val_G.npy"); vg = SPLIT["val"][2]
    with torch.inference_mode(): GNV = {"B2-nom-ref": torch.cat([o.gn(vcal[a:a + 1000], vbad[a:a + 1000], o.R0, o.G0) for a in range(0, len(vz), 1000)]), "B2-geo-ref": torch.cat([o.gn(vcal[a:a + 25], vbad[a:a + 25], T(R_[a // 25 // vg]), T(G_[a // 25 // vg], torch.float64)) for a in range(0, len(vz), 25)])}
    def validate(net, arm, ex):
        net.eval(); out = []
        with torch.inference_mode():
            for a in range(0, len(vz), 500): q = slice(a, a + 500); out.append(np.packbits((net(GNV[arm][q], vz[q], vbad[q], vr[q])[1] > 0).reshape(-1, 4096).cpu().numpy(), axis=1))
        net.train(); P = np.concatenate(out).reshape(nv, 25, -1); Z = np.stack(list(ex.map(score, [(P[i], GT[i], GI[i], vd["BZ"][i]) for i in range(nv)], chunksize=20))); k = [float(Z[:, q, 0].mean()) for q in (slice(0, 1), slice(1, 17), slice(17, 25))]; return .5 * k[0] + .3 * k[1] + .2 * k[2], k
    def save(): tmp = last.with_suffix(".tmp"); torch.save({"step": step, **{k: dict(model=S[k]["net"].state_dict(), opt=S[k]["opt"].state_dict(), best=S[k]["best"], hist=S[k]["hist"]) for k in KEY}}, tmp); os.replace(tmp, last)
    if smoke and step == 0: # start of training: the joined network must give the images of B2-FA
        x = GNV["B2-nom-ref"][:64]; w = S[KEY[0]]["net"].eval(); old = o.rt.model("B2-FA", 42)
        with torch.inference_mode(): print("GATE_I1 start equals B2-FA: %.1e" % float((w(x, vz[:64], vbad[:64], vr[:64])[0] - old(x)[0]).abs().max()))
        w.train(); o.rt._models.clear()
    ex = ProcessPoolExecutor(8); t0 = time.time(); s0 = step; perm = {s: (None, None) for s in SEEDS}; rate = lambda top: top * step / WARM if step <= WARM else 1e-6 + (top - 1e-6) * (1 + math.cos(math.pi * (step - WARM) / (TOTAL - WARM))) / 2
    while step < run:
        step += 1; ep, j = divmod(step - 1, per); LS = {}
        for s in SEEDS:
            if perm[s][0] != ep: perm[s] = (ep, np.random.default_rng([s, 1, ep]).permutation(n))
            ii = perm[s][1][j * BATCH:(j + 1) * BATCH]; rf = np.random.default_rng([s, 2, step]); u = rf.random(BATCH); k = np.where(u < .5, 0, np.where(u < .8, rf.integers(1, 17, BATCH), rf.integers(17, 137, BATCH))); snr = rf.uniform(40, 70, (BATCH, 2)); nz = rf.standard_normal((BATCH, 2, 208))
            it = T(ii, torch.long); v = V[it]; v = v + T(nz, torch.float64) * (v.square().mean(2).sqrt() * T(10**(-snr / 20), torch.float64))[:, :, None]; cal, bad = o.cal(v[:, 1] - v[:, 0], v[:, 0], T(k, torch.long)); z, r = o.z(cal, bad), feat(v[:, 0], bad, m, sd); gi = it // cpg; y = Y[it]; t = (y.abs() > .05).float()
            for a in ARMS_I:
                q = S[a, s]; gn = o.gn(cal, bad, RP[gi], GP[gi]) if a == "B2-geo-ref" else o.gn(cal, bad, o.R0, o.G0)
                for g, top in zip(q["opt"].param_groups, LR): g["lr"] = rate(top)
                q["opt"].zero_grad(set_to_none=True); im, lg = q["net"](gn, z, bad, r); e = im[:, o.disk] - y; l = lg[:, o.disk]; p = l.sigmoid()
                tot = (e.abs().mean(1) / A_F2 + e.square().mean(1) / C_F2).mean() + F.binary_cross_entropy_with_logits(l, t) + 1 - ((2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)).mean(); tot.backward(); q["opt"].step(); LS[a, s] = tot.detach()
        if step % (20 if smoke else 100) == 0:
            x = [float(q) for q in LS.values()]; assert np.isfinite(x).all(), "NONFINITE"
            if smoke or step % 1000 == 0: print(f"step {step}/{run} loss {np.round(x, 3)} {(step - s0) / (time.time() - t0):.2f} step/s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        if step % VAL == 0 or (smoke and step == run):
            for k in KEY:
                q = S[k]; sc, x = validate(q["net"], k[0], ex); q["hist"].append([step, sc, *x]); print(f"{k[0]}_s{k[1]} VAL {step} score {sc:.4f} {np.round(x, 4)}", flush=True)
                if q["best"] is None or sc > q["best"]["score"]: q["best"] = dict(step=step, score=sc, means=x); torch.save(dict(arm=k[0], seed=k[1], step=step, model={a: b.cpu() for a, b in q["net"].state_dict().items()}, m=m.cpu(), sd=sd.cpu()), q["w"] / "selected.pt")
        if step % 2500 == 0 or (smoke and step == run): save()
    for k in KEY: q = S[k]; csv.writer((q["w"] / "val.csv").open("w", newline="")).writerows([["step", "score", "D0", "D1", "D2"], *q["hist"]]); (q["w"] / "DONE").write_text(json.dumps(dict(best=q["best"], params=sum(p.numel() for p in q["net"].parameters()), sha256=hashlib.sha256((q["w"] / "selected.pt").read_bytes()).hexdigest())))
    ex.shutdown(); print("TRAIN=DONE", {f"{k[0]}_s{k[1]}": round(S[k]["best"]["score"], 4) for k in KEY}, round(time.time() - t0), "s", flush=True)
if __name__ == "__main__": main()

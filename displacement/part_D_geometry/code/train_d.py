"""One training run: python train_d.py ARM SEED [--smoke]. Resumes from the last saved step."""
import csv, hashlib, json, math, sys, time
from concurrent.futures import ProcessPoolExecutor
from cfg import *
from evalc import score, DISK as DK
import numpy as np
def val_pairs(): return 17 + np.random.default_rng(20261304).choice(120, 8, False)
def main(arm, seed, smoke):
    import torch, torch.nn.functional as F
    from ops import Ops, load, noisy
    o = Ops(geometry=False); T = o.T; TOTAL, WARM, VAL, LB, LH = plan(arm); assert smoke or not (RES / "TEST_OPENED.txt").exists(), "TEST_ALREADY_OPENED"
    name = f"{arm}_s{seed}"; wd = CK / (("smoke_" if smoke else "") + name); wd.mkdir(exist_ok=True); last, sel, logf = wd / "last.pt", wd / "selected.pt", wd / "steps.csv"
    if (wd / "DONE").exists() and not smoke: print("already done", name); return
    d = load("train", ["V", "L"]); V = T(d["V"][:, 0], torch.float64); Y = T(d["L"]); n, _, cpg = SPLIT["train"]; geo_arm = arm == "B2-geo"
    TR = T(np.load(DATA / "train_trig.npy")) if arm == "MSF-geo" else None; RP = T(np.load(DATA / "train_R.npy", mmap_mode="r")[:]) if geo_arm else None; GP = T(np.load(DATA / "train_G.npy"), torch.float64) if geo_arm else None
    net = o.net(arm, seed).train(); hd = list(net.support_head.parameters()); ids = {id(p) for p in hd}; opt = torch.optim.AdamW([dict(params=[p for p in net.parameters() if id(p) not in ids], lr=LB), dict(params=hd, lr=LH)], betas=(.9, .999), weight_decay=.01)
    step, best, hist = 0, None, []
    if smoke: TOTAL_RUN = 4 if TINY else 200; START = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    else: TOTAL_RUN = TOTAL; START = None
    ck = wd / f"at{START}.pt" if smoke and START else last
    if (smoke and START) or (not smoke and last.exists()):
        q = torch.load(ck, map_location="cpu", weights_only=False); net.load_state_dict(q["model"]); opt.load_state_dict(q["opt"]); step, best, hist = q["step"], q["best"], q["hist"]; print("resume at step", step, flush=True)
    rows = [r for r in csv.reader(logf.open())][1:] if logf.exists() and step else []; rows = [r for r in rows if int(r[0]) <= step]
    lf = logf.open("w", newline=""); W = csv.writer(lf); W.writerow(["step", "loss", "image", "bce", "one_minus_softdice", "lr_body", "input_sha"]); W.writerows(rows)
    def rate(top): return top * step / WARM if step <= WARM else 1e-6 + (top - 1e-6) * (1 + math.cos(math.pi * (step - WARM) / (TOTAL - WARM))) / 2
    def save(p): tmp = p.with_suffix(".tmp"); torch.save(dict(arm=arm, seed=seed, step=step, best=best, hist=hist, model={k: v.detach().cpu() for k, v in net.state_dict().items()}, opt=opt.state_dict()), tmp); os.replace(tmp, p)
    vd = load("val", ["V", "L", "LI", "BZ"]); nv = len(vd["L"]); vk = np.r_[np.arange(17), val_pairs()]; GT = (np.abs(vd["L"]) > .05) & DK; GI = (np.abs(vd["LI"]) > .05) & DK
    VT = np.load(DATA / "val_trig.npy"); VR = np.load(DATA / "val_R.npy", mmap_mode="r"); VG = np.load(DATA / "val_G.npy"); kt = T(vk, torch.long); vc = [noisy(*vd["V"][i, 0], 20261305, i) for i in range(nv)]; vg = SPLIT["val"][2]
    def validate(ex):
        net.eval(); S = np.zeros((nv, 25, 2)); cs = 8
        for a in range(0, nv, cs):
            ii = range(a, min(nv, a + cs)); X = [o.cal(T(np.repeat(vc[i][0][None], 25, 0), torch.float64), T(np.repeat(vc[i][1][None], 25, 0), torch.float64), kt) for i in ii]; cal, bad = torch.cat([x[0] for x in X]), torch.cat([x[1] for x in X]); tr = gn = None
            if arm == "MSF-geo": tr = T(np.repeat(VT[[i // vg for i in ii]], 25, 0))
            if arm.startswith("B2"): gn = torch.cat([o.gn(x[0], x[1], *((T(VR[i // vg]), T(VG[i // vg], torch.float64)) if geo_arm else (o.R0, o.G0))) for i, x in zip(ii, X)])
            P = o.masks(arm, net, cal, bad, tr, gn).reshape(len(ii), 25, -1)
            for i, r in zip(ii, ex.map(score, [(P[h], GT[i], GI[i], vd["BZ"][i]) for h, i in enumerate(ii)])): S[i] = r
        net.train(); m = [float(S[:, q, 0].mean()) for q in (slice(0, 1), slice(1, 17), slice(17, 25))]; return .5 * m[0] + .3 * m[1] + .2 * m[2], m
    ex = None if smoke else ProcessPoolExecutor(WORKERS); per = n // BATCH; perm = (None, None); t0 = time.time(); s0 = step
    while step < TOTAL_RUN:
        step += 1; ep, j = divmod(step - 1, per)
        if perm[0] != ep: perm = (ep, np.random.default_rng([seed, 1, ep]).permutation(n))
        ii = perm[1][j * BATCH:(j + 1) * BATCH]; rf = np.random.default_rng([seed, 2, step]); u = rf.random(BATCH); k = np.where(u < .5, 0, np.where(u < .8, rf.integers(1, 17, BATCH), rf.integers(17, 137, BATCH))); snr = rf.uniform(40, 70, (BATCH, 2)); nz = rf.standard_normal((BATCH, 2, 208))
        it = T(ii, torch.long); v = V[it]; sd = v.square().mean(2).sqrt() * T(10**(-snr / 20), torch.float64); v = v + T(nz, torch.float64) * sd[:, :, None]; cal, bad = o.cal(v[:, 1] - v[:, 0], v[:, 0], T(k, torch.long)); gi = it // cpg
        opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = rate(LB), rate(LH); opt.zero_grad(set_to_none=True); L = np.zeros(4)
        for a in range(0, BATCH, MICRO):
            s = slice(a, a + MICRO); im, lg = o.forward(arm, net, cal[s], bad[s], TR[gi[s]] if TR is not None else None, RP[gi[s]] if geo_arm else None, GP[gi[s]] if geo_arm else None); y = Y[it[s]]; e = im[:, o.disk] - y; l = lg[:, o.disk]; t = (y.abs() > .05).float()
            img = (e.abs().mean(1) / A_F2 + e.square().mean(1) / C_F2).mean(); bce = F.binary_cross_entropy_with_logits(l, t); p = l.sigmoid(); sdc = 1 - ((2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)).mean(); tot = img + bce + sdc
            (tot * (MICRO / BATCH)).backward(); L += np.array([float(q.detach()) for q in (tot, img, bce, sdc)]) * MICRO / BATCH
        assert np.isfinite(L).all() and all(bool(torch.isfinite(q.grad).all()) for q in net.parameters() if q.grad is not None), "NONFINITE"
        opt.step(); W.writerow([step, *[repr(float(q)) for q in L], rate(LB), hashlib.sha256(ii.tobytes() + k.tobytes() + nz.tobytes()).hexdigest()[:12]])
        if smoke and START == 0 and step == TOTAL_RUN // 2: save(wd / f"at{step}.pt")
        if step % (1 if TINY else 100) == 0: lf.flush(); print(f"{name} step {step}/{TOTAL_RUN} loss {L[0]:.4f} {(step - s0) / (time.time() - t0):.2f} step/s", flush=True)
        if not smoke and step % VAL == 0:
            sc, m = validate(ex); hist.append([step, sc, *m]); print(f"{name} VAL step {step} score {sc:.4f} {np.round(m, 4)}", flush=True)
            if best is None or sc > best["score"]: best = dict(step=step, score=sc, means=m); save(sel)
        if not smoke and (step % SAVE == 0 or step == TOTAL): save(last)
    lf.close()
    if smoke: print("SMOKE_RATE", (step - s0) / (time.time() - t0), flush=True); return
    ex.shutdown(); csv.writer((wd / "val.csv").open("w", newline="")).writerows([["step", "score", "D0", "D1", "D2"], *hist]); (wd / "DONE").write_text(json.dumps(dict(best=best, params=sum(p.numel() for p in net.parameters()), sha256=hashlib.sha256(sel.read_bytes()).hexdigest()))); print("TRAIN=DONE", name, best, flush=True)
if __name__ == "__main__": main(sys.argv[1], int(sys.argv[2]), "--smoke" in sys.argv)

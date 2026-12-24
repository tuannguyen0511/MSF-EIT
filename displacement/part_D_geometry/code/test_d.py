"""Single test evaluation of the 15 selected models. Resumable by chunks of cases."""
import datetime, hashlib, json, time
from concurrent.futures import ProcessPoolExecutor
from cfg import *
from evalc import score
import numpy as np
def main():
    import torch
    from ops import Ops, load, noisy, DISK
    sel = {}
    for s in SEEDS:
        for a in ARMS:
            w = CK / f"{a}_s{s}"; q = json.loads((w / "DONE").read_text()); assert hashlib.sha256((w / "selected.pt").read_bytes()).hexdigest() == q["sha256"], "CHECKPOINT_SHA"; sel[a, s] = (w / "selected.pt", q)
    f = RES / "TEST_OPENED.txt"
    if not f.exists(): (RES / "SELECTED.json").write_text(json.dumps({f"{a}_s{s}": v[1] for (a, s), v in sel.items()}, indent=1)); f.write_text(datetime.datetime.now().astimezone().isoformat())
    else:
        with f.open("a") as h: h.write("\nresumed " + datetime.datetime.now().astimezone().isoformat())
    o = Ops(); T = o.T; nets = {k: o.net(*k, torch.load(p, map_location="cpu", weights_only=False)["model"]).eval() for k, (p, _) in sel.items()}; old = {(a, s): o.net(a, s).eval() for a in ("MSF-FA", "B2-FA") for s in SEEDS}
    d = load("test", ["V", "disp", "L", "LI", "BZ"]); n = len(d["L"]); GT = (np.abs(d["L"]) > .05) & DISK; GI = (np.abs(d["LI"]) > .05) & DISK; t0 = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        for a0 in range(0, n, TCH):
            out = RES / f"test_{a0:05d}.npz"
            if out.exists(): continue
            ii = list(range(a0, min(n, a0 + TCH))); res = {}
            for b0 in range(0, len(ii), 10):
                jj = ii[b0:b0 + 10]; cal, bad, tr, g1, g0 = [], [], [], [], []; ce, be, te, ge = [], [], [], []
                for i in jj:
                    ks = np.r_[np.arange(17), 17 + np.random.default_rng([20261306, i]).choice(120, 8, False)]; kt = T(ks, torch.long)
                    for h, D_ in enumerate(DTEST):
                        raw, ref = noisy(*d["V"][i, h], 20261307, i); c, b = o.cal(T(np.repeat(raw[None], 25, 0), torch.float64), T(np.repeat(ref[None], 25, 0), torch.float64), kt); th = o.th0 + np.deg2rad(d["disp"][i, h]); R, G = o.Rnew(th) if D_ else (o.R0, o.G0)
                        cal.append(c); bad.append(b); tr.append(np.repeat(o.trig(th)[None], 25, 0)); g1.append(o.gn(c, b, R.float(), G)); g0.append(o.gn(c, b, o.R0, o.G0))
                        if D_ == 4:
                            u = np.random.default_rng([20261308, i]).uniform(-1, 1, 16)
                            for e in ERR: t2 = th + np.deg2rad(e * u); R, G = o.Rnew(t2); ce.append(c[:17]); be.append(b[:17]); te.append(np.repeat(o.trig(t2)[None], 17, 0)); ge.append(o.gn(c[:17], b[:17], R.float(), G))
                cal, bad, tr, g1, g0, ce, be, te, ge = [torch.cat(x) if torch.is_tensor(x[0]) else T(np.concatenate(x)) for x in (cal, bad, tr, g1, g0, ce, be, te, ge)]; jobs = {}
                for (a, s), net in nets.items():
                    jobs[f"{a}_s{s}"] = o.masks(a, net, cal, bad, tr if a == "MSF-geo" else None, g1 if a == "B2-geo" else g0).reshape(len(jj), len(DTEST), 25, -1)
                    if a in ("MSF-geo", "B2-geo"): jobs[f"{a}_s{s}_err"] = o.masks(a, net, ce, be, te, ge).reshape(len(jj), len(ERR), 17, -1)
                z = (torch.arange(len(cal), device=o.dev) // 25) % len(DTEST) == 0
                for (a, s), net in old.items(): jobs[f"{a}_s{s}"] = o.masks(a, net, cal[z], bad[z], None, g0[z]).reshape(len(jj), 1, 25, -1)
                key = [(k, h) for k in jobs for h in range(len(jj))]; q = ex.map(score, [(jobs[k][h].reshape(-1, 512), GT[jj[h]], GI[jj[h]], d["BZ"][jj[h]]) for k, h in key], chunksize=4)
                for (k, h), r in zip(key, q): res.setdefault(k, []).append(r.reshape(*jobs[k].shape[1:3], 2))
            tmp = out.with_name("tmp_" + out.name); np.savez(tmp, **{k: np.stack(v) for k, v in res.items()}); os.replace(tmp, out); print("test", ii[-1] + 1, "/", n, round(time.time() - t0), "s", flush=True)
    print("TEST=DONE", flush=True)
if __name__ == "__main__": main()

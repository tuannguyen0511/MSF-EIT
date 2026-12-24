from base import *
F = Fast(); o = F.o; z = np.load(DD / "val_000000.npz"); V, d = z["V"][:, 0], z["disp"][:, 0]; N = [noisy(V[i, 0], V[i, 1], 20261306, i) for i in range(400)]; raw = o.T(np.array([q[0] for q in N]), F64); ref = o.T(np.array([q[1] for q in N]), F64); th = F.th0 + torch.deg2rad(o.T(d[:400], F64))
ks = torch.randint(0, 137, (400,), device="cuda"); c, b = o.cal(raw, ref, ks); fast = F.gn(c[:40], b[:40], th[:40]); sl = []
for i in range(40): R, G = o.Rnew(th[i].cpu().numpy()); sl.append(o.gn(c[i:i+1], b[i:i+1], R.float(), G))
sl = torch.cat(sl); print("GATE_E1 max relative image difference %.1e" % float(((fast - sl).flatten(1).norm(dim=1) / sl.flatten(1).norm(dim=1)).max()))
net = nets(F, ("B2-geo",), (42,))["B2-geo", 42]; a1, a2 = o.masks("B2-geo", net, c[:40], b[:40], None, fast), o.masks("B2-geo", net, c[:40], b[:40], None, sl); print("support pixels that differ:", int(np.unpackbits(a1 ^ a2).sum()), "of", 40 * 3228)
for B in (40, 80):
    torch.cuda.synchronize(); t = time.time()
    for a in range(0, 400, B): F.gn(c[a:a+B], b[a:a+B], th[a:a+B])
    torch.cuda.synchronize(); print(B, "ms per geometry %.2f" % (1e3 * (time.time() - t) / 400), "GB %.1f" % (torch.cuda.max_memory_allocated() / 1e9))
S = Est(F, None, None); dv = o.T(d[:400], F64)
for g in (.3, .35, .4, .45): print("model", g, np.round([rms((S.model(k, ref, g) - dv).cpu().numpy()[:, np.setdiff1d(np.arange(16), al)]) for k, al in ((0, []), (1, [0]), (5, [4]), (9, [8]), (24, [0, 8]))], 3))

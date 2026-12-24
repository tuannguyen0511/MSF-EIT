"""Development on part D validation data only: speed, gates, and the two regularisation constants."""
from base import *
t = time.time(); F = Fast(); o = F.o; print("elements", F.GU.shape, "setup %.0f s" % (time.time() - t)); z = np.load(DD / "val_000000.npz"); V, d = z["V"][:, 0], z["disp"][:, 0]; n = len(V); N = [noisy(V[i, 0], V[i, 1], 20261306, i) for i in range(n)]; raw = o.T(np.array([q[0] for q in N]), F64); ref = o.T(np.array([q[1] for q in N]), F64); dv = o.T(d, F64)
th = F.th0 + torch.deg2rad(dv); ks = torch.tensor([0, 1, 5, 40, 100, 136] * 4, device="cuda"); c, b = o.cal(raw[:24], ref[:24], ks); fast = F.gn(c, b, th[:24]); slow = []
for i in range(24): R, G = o.Rnew(th[i].cpu().numpy()); slow.append(o.gn(c[i:i+1], b[i:i+1], R.float(), G))
slow = torch.cat(slow); print("GATE_E1 fast GN vs part D code: %.1e" % float((fast - slow).norm() / slow.norm()))
torch.cuda.synchronize(); t1 = time.time(); q = o.cal(raw[:200], ref[:200], torch.zeros(200, dtype=torch.long, device="cuda"))
for a in range(0, 200, 40): F.gn(q[0][a:a+40], q[1][a:a+40], th[a:a+40])
torch.cuda.synchronize(); print("ms per geometry %.1f" % (1e3 * (time.time() - t1) / 200))
h = disk_log(F.th0[None], F.inj, F.meas)[0]; hv = torch.tensor(np.median(V[:, 0], 0), device="cuda").abs().log(); r = h - hv; print("disk formula vs median simulated frame: SD of log ratio %.3f" % float(r.std()))
S = Est(F, None, None); print("train loaded %.0f s" % (time.time() - t)); KS = [0, 1, 5, 9, 13, 24, 100]
def err(p, k): al = np.setdiff1d(np.arange(16), S_[k]); return rms((p - dv).cpu().numpy()[:, al])
from msf_runtime import SETS
S_ = {k: list(SETS[k]) for k in KS}; print("sets", S_)
for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.): print("ridge", lam, [round(err(S.ridge(k, ref, lam), k), 3) for k in KS], flush=True)
for sig in (.02, .05, .1, .15, .2, .3): print("model", sig, [round(err(S.model(k, ref, sig), k), 3) for k in KS], flush=True)
print("no estimate", [round(err(0 * dv, k), 3) for k in KS], "%.0f s" % (time.time() - t))

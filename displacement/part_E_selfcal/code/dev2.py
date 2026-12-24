"""Validation data only. Moebius maps of the disk keep all adjacent four-electrode voltages of a homogeneous disk, so shifts along 1, cos, sin of the electrode angle cannot be seen."""
from base import *
from msf_runtime import SETS
F = Fast(); o = F.o; z = np.load(DD / "val_000000.npz"); V, d = z["V"][:, 0], z["disp"][:, 0]; ref = o.T(np.array([noisy(V[i, 0], V[i, 1], 20261306, i)[1] for i in range(len(V))]), F64); dv = o.T(d, F64)
h = 1e-6; b = disk_log(F.th0[None], F.inj, F.meas); A = torch.stack([(disk_log(F.th0[None] + h * torch.eye(16, device="cuda", dtype=F64)[e], F.inj, F.meas) - b)[0] / h for e in range(16)], 1); s = torch.linalg.svdvals(A); print("singular values of d log|v| / d angle:", np.round(s.cpu().numpy(), 5))
Q = torch.linalg.qr(torch.stack([torch.ones(16, device="cuda", dtype=F64), F.th0.cos(), F.th0.sin()], 1))[0]; print("A times (1, cos, sin):", float((A @ Q).norm()))
S = Est(F, 1e-3, .3)
for k in (0, 5, 24):
    al = np.setdiff1d(np.arange(16), list(SETS[k])); Qk = torch.linalg.qr(torch.stack([torch.ones(16, device="cuda", dtype=F64), F.th0.cos(), F.th0.sin()], 1)[al])[0]
    print("fault", SETS[k], "prior in 3 modes %.2f, in the rest %.2f" % (rms((dv[:, al] @ Qk).cpu()) * (3 / len(al))**.5, rms((dv[:, al] - dv[:, al] @ Qk @ Qk.T).cpu())))
    for nm, p in (("ridge", S.ridge(k, ref)),) + tuple((f"model {g}", S.model(k, ref, g)) for g in (.3, .5, 1.)):
        e = (p - dv)[:, al]; q = e @ Qk @ Qk.T; print(f"   {nm}: total {rms(e.cpu()):.2f}, in the 3 unseen modes {rms(q.cpu()):.2f}, in the visible modes {rms((e - q).cpu()):.2f}")
r = b - ref.abs().log(); kp = ~o.bad[5]; w = 1 / S.cen(S.X - 0).std(0); print("weights range", float(w.min()), float(w.max()))

import time, joint; from joint import *; torch.set_num_threads(16)
from base_paths import *
import base, numpy as np
rt = np.load(H.parent / "part_A_checks/run/gn/protocol_adj208.npz"); th0 = np.load(H.parent / "part_B_tank/runtime/frozen/j2c2_info.npz")["elec_angle_rad"].ravel(); J = Joint(th0, rt["inj"].astype(int), rt["meas"].astype(int), "cpu"); print("nodes", J.n, "elements", len(J.E))
q = .6 * torch.randn((2, J.M), dtype=F64); th = J.th0 + .03 * torch.randn((2, 16), dtype=F64); v, Q = J.fem(q, th, True); e = torch.zeros_like(q); e[:, 3] = 1e-5; print("GATE_H6 conductivity derivative %.1e" % float(((J.fem(q + e, th, False)[0] - v) / 1e-5 - Q[:, :, 3]).norm() / Q[:, :, 3].norm()))
z = np.load(H.parent / "part_D_geometry/data/val_000000.npz"); V, d = z["V"][:24, 0], z["disp"][:24, 0]; ref = torch.tensor(np.array([base.noisy(V[i, 0], V[i, 1], 20261306, i)[1] for i in range(24)])); bad = torch.zeros((24, 208), dtype=torch.bool); t = time.time()
print("none %.3f" % base.rms(d))
for sn in (.05, .15):
    for sq in (.5, 1.5): p, q, c = J(ref, bad, sn, sq, full=True); print(sn, sq, "err %.3f" % base.rms(p.numpy() - d), "cost", c.mean().item(), round(time.time() - t), "s", flush=True)

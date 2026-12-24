"""Gates D2-D5: checks before training."""
import pandas as pd
from ops import *
from evalc import score
o = Ops(); T = o.T; bad_ = 0
def g(n, ok, msg): global bad_; bad_ += not ok; print(f"GATE_{n}={'PASS' if ok else 'FAIL'} {msg}", flush=True)
R, G = o.Rnew(o.th0); e = float(torch.linalg.norm(R - T(o.rt.R, torch.float64)) / torch.linalg.norm(R)); g("D2", max(e, o.erJ) <= 1e-4, f"J {o.erJ:.1e} R {e:.1e}")
z = np.load(C / "newF2.npz"); z = {k: z[k] for k in ("Vd", "d1", "L", "LI", "BZ")}; mx = 0
for i in range(5):
    th = o.th0 + np.deg2rad(7 * z["d1"][i]); R, G = o.Rnew(th); raw, ref = noisy(*z["Vd"][i, 2], 20261224, i)
    for k in (0, 3, 40):
        c, b = o.cal(T(raw[None], torch.float64), T(ref[None], torch.float64), T([k], torch.long)); x = o.gn(c, b, R.float(), G)[0].T.reshape(-1)[o.idx].cpu().numpy()
        J1 = o.Jac(th); A = ~o.BAD[k]; f = np.load(TB / "runtime/frozen/gn_factors.npz"); H = None
        S = np.linalg.solve(np.eye(A.sum()) + J1[A] @ (L_ := np.linalg.solve(float(f["lambda"])**2 * f["RtR"], J1[A].T)), c[0].cpu().numpy()[A]) if i == 0 else None
        Rn, Gn = R.cpu().numpy(), G.cpu().numpy(); F_ = ~A; RS = Rn[:, A] + (Rn[:, F_] @ np.linalg.solve(np.eye(F_.sum()) - Gn[np.ix_(F_, F_)], Gn[np.ix_(F_, A)]) if F_.any() else 0); y = RS @ c[0].cpu().numpy()[A]; mx = max(mx, np.linalg.norm(x - y) / np.linalg.norm(y))
        if S is not None: y2 = f["P"] @ (L_ @ S); mx = max(mx, np.linalg.norm(x - y2) / np.linalg.norm(y2))
g("D3", mx <= 1e-5, f"fast GN vs reduced rows and vs direct solve {mx:.1e}")
n = 6 if TINY else 300; ks = np.array([0, 1, 5, 9, 13]); kt = T(ks, torch.long); N1, N2 = o.net("MSF-FA", 42), o.net("B2-FA", 42); S = np.zeros((n, 3, 4, 5, 2))
for i in range(n):
    GT, GI = (np.abs(z["L"][i]) > .05) & DISK, (np.abs(z["LI"][i]) > .05) & DISK
    for h, D_ in enumerate((2, 4, 7)):
        th = o.th0 + np.deg2rad(D_ * z["d1"][i]); raw, ref = noisy(*z["Vd"][i, h], 20261224, i); c, b = o.cal(T(np.repeat(raw[None], 5, 0), torch.float64), T(np.repeat(ref[None], 5, 0), torch.float64), kt); R, G = o.Rnew(th)
        for a, P in enumerate((o.masks("MSF", N1, c, b), o.masks("MSF", N1, c, b, T(np.repeat(o.trig(th)[None], 5, 0))), o.masks("B2", N2, c, b, gn=o.gn(c, b, o.R0, o.G0)), o.masks("B2", N2, c, b, gn=o.gn(c, b, R.float(), G)))): S[i, h, a] = score((P, GT, GI, z["BZ"][i]))
ref = np.load(C / "cpu_c2_0.npz")["out"][:n, :, :, 0]; d = np.abs(np.nanmean(S[:, :, :, 1:], (0, 3)) - np.nanmean(ref[:, :, :, 1:], (0, 3))); g("D4", d.max() <= .002, f"max difference of the means to part C {d.max():.4f} ({n} cases)")
c, b = o.cal(T(np.random.default_rng(0).normal(size=(3, 208)), torch.float64), T(np.ones((3, 208)), torch.float64), T([1, 5, 40], torch.long)); c2 = c + b * 5.; m = 0
with torch.inference_mode():
    for a, N in (("MSF", N1), ("ZF", o.net("ZF", 42))): m = max(m, float((o.forward(a, N, c, b)[0] - o.forward(a, N, c2, b)[0]).abs().max()))
g("D5", m == 0, f"image change {m:.1e}"); print("GATES=" + ("FAIL" if bad_ else "PASS")); sys.exit(int(bad_ > 0))

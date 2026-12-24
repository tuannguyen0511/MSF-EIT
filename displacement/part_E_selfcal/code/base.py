"""Part E: electrode shifts estimated from the reference frame, then used in the Jacobian. Networks are those of part D (no training)."""
import sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; E = ROOT / "part_E_selfcal"; RES = E / "results"; DAT = E / "data"; sys.path.insert(0, str(ROOT / "part_D_geometry/code"))
import cfg
from evalc import score, boot, DISK
import numpy as np, torch
from ops import Ops, noisy
DD = ROOT / "part_D_geometry/data"; F64 = torch.float64
class Fast:
    """Batched reduced-row GN with one electrode geometry per row of the batch."""
    def __init__(s):
        s.o = o = Ops(); rt = o.rt; s.GU = o.T(o.GU, F64); s.ar = o.T(o.ar, F64); s.ba = o.T(o.ba, F64); s.inj, s.meas = o.T(rt.inj, torch.long), o.T(rt.meas, torch.long)
        s.dr = s.inj[::13]; assert (s.dr.repeat_interleave(13, 0) == s.inj).all(); s.pr = torch.stack([torch.arange(16, device="cuda"), (torch.arange(16, device="cuda") + 1) % 16], 1); a, b = s.meas[:, 0], s.meas[:, 1]; s.mi = torch.where((a + 1) % 16 == b, a, b); s.ms = torch.where((a + 1) % 16 == b, 1., -1.).to(F64); s.dg = torch.arange(16, device="cuda").repeat_interleave(13); s.th0 = o.T(o.th0, F64)
        assert ((s.pr[s.mi, 0] == a) | (s.pr[s.mi, 1] == a)).all()
    def jac(s, th):
        n = len(s.ba); t = torch.atan2(th.sin(), th.cos()); i = torch.searchsorted(s.ba, t); i0, i1 = (i - 1) % n, i % n; w = lambda x: torch.atan2(x.sin(), x.cos()); f = w(t - s.ba[i0]) / w(s.ba[i1] - s.ba[i0])
        g = s.GU[:, :, i0] * (1 - f) + s.GU[:, :, i1] * f                      # (e, 2, B, 16)
        D = g[..., s.dr[:, 0]] - g[..., s.dr[:, 1]]; M = g[..., s.pr[:, 0]] - g[..., s.pr[:, 1]]; D = D * s.ar[:, None, None, None]
        P = torch.einsum("exbd,exbm->bdme", D, M); return -s.o.al * P[:, s.dg, s.mi] * s.ms[None, :, None]
    def gn(s, cal, bad, th):
        """cal, bad: (B,208); th: (B,16) rad. Images (B,64,64) of the GN solution with the failed rows removed."""
        o = s.o; m = (~bad)[:, :, None]; J = s.jac(th) * m; Jt = J.transpose(1, 2); v = cal.double()[:, :, None] * m
        if not hasattr(s, "Hf"): s.Hf = o.Hi.float(); s.A00 = o.J0T @ o.HJ0
        H1 = (s.Hf @ Jt.float()).double(); JH0 = J @ o.HJ0; J0H = o.J0T @ H1; n = len(J); T = torch.cat([torch.cat([J @ H1, JH0], 2), torch.cat([J0H, s.A00.expand(n, -1, -1)], 2)], 1) + o.C
        y = H1 @ v; w = torch.linalg.solve(T, torch.cat([Jt.transpose(1, 2) @ y, o.J0T @ y], 1)); x = ((y - H1 @ w[:, :208] - o.HJ0 @ w[:, 208:])[:, :, 0].float() @ s.PTf.T) if hasattr(s, "PTf") else None
        if x is None: s.PTf = o.PT.T.float().T; return s.gn(cal, bad, th)
        im = torch.zeros((len(x), 4096), device="cuda"); im[:, o.idx] = x; return im.reshape(-1, 64, 64).transpose(1, 2)
def disk_log(th, inj, meas):
    """log |v| of a homogeneous unit disk with point electrodes at angles th (B,16): phi(x) = -(1/pi) log|x - x_source|."""
    d = th[:, :, None] - th[:, None, :]; L = torch.log(2 * (d / 2).sin().abs() + torch.eye(16, device=th.device, dtype=th.dtype)); a, b, m, n = inj[:, 0], inj[:, 1], meas[:, 0], meas[:, 1]
    return (L[:, a, m] - L[:, a, n] - L[:, b, m] + L[:, b, n]).abs().log()
class Est:
    """Learned: ridge regression on log|v_ref|. Model: Gauss-Newton on the homogeneous disk with the same input. One operator per fault set."""
    def __init__(s, F, lam, sig, n=None, err=.02, seed=20261400):
        s.F = F; V = []; d = []
        for f in sorted(DD.glob("train_*.npz")): z = np.load(f); V.append(z["V"][:, 0, 0]); d.append(z["disp"][:, 0])
        V = np.concatenate(V); s.Y = torch.tensor(np.concatenate(d), device="cuda"); r = np.random.default_rng(seed); snr = r.uniform(40, 70, (len(V), 1)); V = (V + r.normal(size=V.shape) * np.sqrt((V**2).mean(1, keepdims=True)) * 10**(-snr / 20)) * (1 + err * r.normal(size=V.shape))
        s.X = torch.tensor(np.log(np.abs(V) + 1e-12), device="cuda"); s.lam, s.sig, s.c = lam, sig, {}
    @staticmethod
    def cen(x): return x - x.median(1, keepdim=True).values
    def ridge(s, k, ref, lam=None):
        lam = lam or s.lam
        if (k, lam) not in s.c:
            kp = ~s.F.o.bad[k]; X = s.cen(s.X[:, kp]); m, sd = X.mean(0), X.std(0); X = (X - m) / sd; ym = s.Y.mean(0); s.c[k, lam] = kp, m, sd, torch.linalg.solve(X.T @ X + lam * len(X) * torch.eye(X.shape[1], device="cuda", dtype=F64), X.T @ (s.Y - ym)), ym
        kp, m, sd, W, ym = s.c[k, lam]; return (s.cen((ref[:, kp].abs() + 1e-12).log()) - m) / sd @ W + ym
    def model(s, k, ref, sig=None, it=6):
        """MAP: shifts ~ N(0, 2.4 deg), log-voltage misfit SD sig, free gain. Returns degrees."""
        sig = sig or s.sig; F = s.F; kp = ~F.o.bad[k]; y = (ref[:, kp].abs() + 1e-12).log(); th = F.th0.expand(len(ref), 16).clone(); f = lambda t: disk_log(t, F.inj, F.meas)[:, kp]; h = 1e-5; pr = (sig / np.deg2rad(2.4))**2; I = torch.eye(17, device="cuda", dtype=F64) * pr; I[16, 16] = 1e-9
        for _ in range(it):
            b = f(th); A = torch.stack([(f(th + h * torch.eye(16, device="cuda", dtype=F64)[e]) - b) / h for e in range(16)] + [torch.ones_like(b)], 2); q = th - F.th0; r = y - b + (A[:, :, :16] @ q[:, :, None])[:, :, 0]; th = F.th0 + torch.linalg.solve(A.transpose(1, 2) @ A + I, A.transpose(1, 2) @ r[:, :, None])[:, :16, 0]
        return torch.rad2deg(th - F.th0)
def rms(a): return float(np.sqrt(np.mean(np.asarray(a)**2)))
def nets(F, arms, seeds): return {(a, s): F.o.net(a, s, torch.load(ROOT / f"part_D_geometry/checkpoints/{a}_s{s}/selected.pt", map_location="cpu", weights_only=False)["model"]).eval() for a in arms for s in seeds}

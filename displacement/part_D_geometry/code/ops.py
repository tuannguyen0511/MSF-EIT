"""GN operators for any electrode angles, inputs, networks. The Jacobian and Woodbury parts are those of part_C_newtest/evalc.py."""
import io, os, urllib.request
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np, scipy.io as sio, torch
from torch import nn
from cfg import *
from evalc import DISK
from msf_runtime import Runtime, SETS
from msf import model_msf as mm
URL = "https://raw.githubusercontent.com/tuannguyen0511/MSF-EIT/HEAD/ref/j2c2_info.mat"
class ZF(nn.Module):
    """Zero-filled scaled voltages + mask -> image and support."""
    def __init__(s):
        super().__init__(); s.fc = nn.Sequential(nn.Linear(416, 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 128 * 64), nn.GELU()); B = []
        for a, b in ((128, 128), (128, 64), (64, 32)): B += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU(), nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU()]
        s.up = nn.Sequential(*B); s.head = nn.Conv2d(32, 1, 1); s.support_head = nn.Conv2d(32, 1, 1); s.register_buffer("disk", torch.from_numpy(DISK.copy()))
    def forward(s, z, bad):
        x = s.up(s.fc(torch.cat([z.masked_fill(bad, 0), bad.float()], 1)).reshape(-1, 128, 8, 8)); return s.head(x)[:, 0] * s.disk, s.support_head(x)[:, 0] * s.disk
def etok(self, sc, ids, typ): t = self.channel_trig; t = t[ids] if t.ndim == 2 else t; return self.token_mlp(torch.cat((sc.unsqueeze(-1), t), -1))
class Ops:
    def __init__(s, dev=DEV, geometry=True):
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False; torch.use_deterministic_algorithms(True, warn_only=True)
        if dev == "cuda": torch.cuda.set_per_process_memory_fraction(.8)
        s.dev = dev; s.rt = rt = Runtime(TB / "checkpoints", device=dev, threads=8 if dev == "cpu" else 4); s.BAD = np.array([rt.bad_mask(q) for q in SETS]); s.bad = s.T(s.BAD, torch.bool); s.idx = s.T(rt.idx, torch.long); s.mu, s.sd, s.Rs = s.T(rt.mean, torch.float64), s.T(rt.std, torch.float64), s.T(rt.R_sim, torch.float64)
        s.R0 = s.T(rt.R); s.G0 = s.T(rt.G, torch.float64); s.disk = s.T(DISK, torch.bool); s.trig0 = s.T(s.trig(rt.angles)); s.th0 = rt.angles
        if geometry: s._geometry()
    def T(s, a, t=torch.float32): return torch.as_tensor(np.asarray(a), dtype=t, device=s.dev)
    def trig(s, th): return mm.channel_angles(s.rt.inj, s.rt.meas, th)
    def _geometry(s):
        rt = s.rt; m = sio.loadmat(io.BytesIO(urllib.request.urlopen(URL, timeout=60).read()), squeeze_me=True, struct_as_record=False)["inv_tpl"].fwd_model
        X, E = m.nodes.astype(float), m.elems.astype(int) - 1; x, y = X[E, 0], X[E, 1]; B = np.stack([np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1), np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1)], 1)
        ar2 = B[:, 0, 0] * B[:, 1, 1] - B[:, 0, 1] * B[:, 1, 0]; s.ar = np.abs(ar2) / 2; G = B / ar2[:, None, None]; K = np.zeros((len(X),) * 2); np.add.at(K, (E[:, :, None], E[:, None, :]), np.einsum("eda,edb,e->eab", G, G, s.ar)); bn = np.unique(m.boundary) - 1; ba = np.arctan2(X[bn, 1], X[bn, 0]); o = np.argsort(ba); bn, s.ba = bn[o], ba[o]
        Ki = np.zeros((len(X), len(bn))); rhs = np.zeros((len(X), len(bn))); rhs[bn, np.arange(len(bn))] = 1; Ki[1:] = np.linalg.solve(K[1:, 1:], rhs[1:]); s.GU = np.einsum("eda,ean->edn", G, Ki[E])
        f = np.load(TB / "runtime/frozen/gn_factors.npz"); s.J0 = f["J"]; s.al = 1.; Jn = s.Jac(rt.angles); s.al = (Jn * s.J0).sum() / (Jn * Jn).sum(); s.erJ = np.linalg.norm(s.al * Jn - s.J0) / np.linalg.norm(s.J0)
        d = torch.float64; s.Hi = s.T(np.linalg.inv(s.J0.T @ s.J0 + float(f["lambda"])**2 * f["RtR"]), d); s.PT = s.T(f["P"].astype(float), d); s.J0T = s.T(s.J0, d); s.HJ0 = s.Hi @ s.J0T.T; s.PH = s.PT @ s.Hi; s.C = torch.diag(torch.cat([torch.ones(208), -torch.ones(208)]).to(s.dev, d))
    def Jac(s, th):
        n = len(s.ba); W = np.zeros((n, 16)); rt = s.rt
        for e, t in enumerate(th):
            t = np.angle(np.exp(1j * t)); i = np.searchsorted(s.ba, t); i0, i1 = (i - 1) % n, i % n; a = np.angle(np.exp(1j * (t - s.ba[i0]))); q = np.angle(np.exp(1j * (s.ba[i1] - s.ba[i0]))); W[i0, e] += 1 - a / q; W[i1, e] += a / q
        gu = s.GU @ W; D_ = gu[:, :, rt.inj[:, 0]] - gu[:, :, rt.inj[:, 1]]; M = gu[:, :, rt.meas[:, 0]] - gu[:, :, rt.meas[:, 1]]; return -s.al * (np.einsum("edc,edc->ec", D_, M) * s.ar[:, None]).T
    def Rnew(s, th):
        """R (3228 x 208) and G = J R (208 x 208), float64, for electrode angles th."""
        J1 = s.T(s.Jac(th), torch.float64); U = torch.cat([J1.T, s.J0T.T], 1); HU = torch.cat([s.Hi @ J1.T, s.HJ0], 1); HJ = HU[:, :208] - HU @ torch.linalg.solve(s.C + U.T @ HU, U.T @ HU[:, :208]); return s.PT @ HJ, J1 @ HJ
    def fill(s, cal, bad, G):
        """Voltages at the failed channels that make the full operator equal to the reduced-row one: (I - M G) w = M G v."""
        M = bad.to(torch.float64); v = cal.double(); G = G.expand(len(v), 208, 208) if G.ndim == 2 else G; Gv = torch.einsum("bij,bj->bi", G, v) * M
        return (v + torch.linalg.solve(torch.eye(208, dtype=torch.float64, device=s.dev) - M[:, :, None] * G, Gv[:, :, None])[:, :, 0]).float()
    def gn(s, cal, bad, R, G):
        w = s.fill(cal, bad, G); x = w @ R.T if R.ndim == 2 else torch.bmm(R, w[:, :, None])[:, :, 0]; im = torch.zeros((len(x), 4096), device=s.dev); im[:, s.idx] = x; return im.reshape(-1, 64, 64).transpose(1, 2)
    def cal(s, raw, ref, ks):
        """raw, ref: float64 (B,208), noisy; ks: fault ids. Returns the scaled, zero-filled difference and the mask."""
        bad = s.bad[ks]; g = s.Rs[ks] / torch.linalg.norm(ref.masked_fill(bad, 0), dim=1); return raw.masked_fill(bad, 0) * g[:, None], bad
    def z(s, cal, bad): return ((cal - s.mu) / s.sd).clamp(-8, 8).masked_fill(bad, 0).float()
    def net(s, arm, seed, state=None):
        name = INIT.get(arm, arm)
        if arm == "ZF":
            with torch.random.fork_rng(devices=[]): torch.manual_seed(seed); n = ZF().to(s.dev)
        else: s.rt._models.clear(); n = s.rt.model(name, seed)
        if name == "MSF-FA": n._embed_token = etok.__get__(n)
        if state is not None: n.load_state_dict(state, strict=True)
        return n
    def forward(s, arm, net, cal, bad, trig=None, R=None, G=None):
        if arm.startswith("MSF"): net.channel_trig = s.trig0 if trig is None else trig; o = net(s.z(cal, bad), key_padding_mask=bad); net.channel_trig = s.trig0; return o
        return net(s.z(cal, bad), bad) if arm == "ZF" else net(s.gn(cal, bad, s.R0 if R is None else R, s.G0 if G is None else G))
    @torch.inference_mode()
    def masks(s, arm, net, cal, bad, trig=None, gn=None, mb=100):
        out = []
        for a in range(0, len(cal), mb):
            q = slice(a, a + mb); o = net(gn[q]) if arm.startswith("B2") else s.forward(arm, net, cal[q], bad[q], None if trig is None else trig[q]); out.append((o[1] > 0).reshape(len(o[1]), -1).cpu().numpy())
        return np.packbits(np.concatenate(out), axis=1)
def noisy(a, b, seed, i):
    """50 dB per frame, fixed by case; same rule as evalc.py."""
    r = np.random.default_rng([seed, i]); sa, sb = [np.sqrt((q * q).mean()) * 10**-2.5 for q in (a, b)]; na = r.normal(0, sa, 208); nb = r.normal(0, sb, 208); return (b + nb) - (a + na), a + na
def load(split, keys):
    fs = sorted(DATA.glob(f"{split}_*.npz")); q = []
    for f in fs:
        with np.load(f) as z: q.append({k: z[k] for k in keys})
    d = {k: np.concatenate([x[k] for x in q]) for k in keys}; assert len(d[keys[0]]) == SPLIT[split][0], "MISSING_SHARDS"; return d

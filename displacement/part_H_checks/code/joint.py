"""Joint estimate of electrode angles and conductivity from one reference frame (MAP Gauss-Newton), the published idea of Darde et al 2012 in log voltages.
Unknowns: 16 angles, free gain, log conductivity in the leading modes of a Gaussian prior. Forward model: point electrodes on the disk,
log|v|(angles, s) = homogeneous disk formula(angles) + log|FEM(angles, s)| - log|FEM(angles, 1)|, so the coarse mesh only carries the effect of the conductivity."""
import sys, numpy as np, torch
from pathlib import Path
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H.parent / "part_E_selfcal/code"))
F64 = torch.float64
def mesh(nr=12, nb=96):
    """Polar mesh; the number of nodes per ring grows towards the boundary, radii are denser there."""
    from scipy.spatial import Delaunay
    rr = np.sin(np.linspace(0, np.pi / 2, nr + 1)); P = [np.zeros((1, 2))]
    for k, r in enumerate(rr[1:], 1): m = nb if k >= nr - 2 else max(8, int(round(nb * r / 8)) * 8 * (1 if r > .5 else 1)); t = np.arange(m) * 2 * np.pi / m; P.append(r * np.c_[np.cos(t), np.sin(t)])
    X = np.concatenate(P); E = Delaunay(X).simplices; a = X[E]; d = (a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 2, 0] - a[:, 0, 0]) * (a[:, 1, 1] - a[:, 0, 1]); E = E[np.abs(d) > 1e-6]; return X, E, np.arange(len(X) - nb, len(X))
class Joint:
    def __init__(s, th0, inj, meas, dev="cuda", modes=60, corr=.25):
        X, E, bn = mesh(); s.dev = dev; T = lambda a, t=F64: torch.as_tensor(a, dtype=t, device=dev); s.n, s.nb = len(X), len(bn); x, y = X[E, 0], X[E, 1]
        B = np.stack([np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1), np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1)], 1); a2 = B[:, 0, 0] * B[:, 1, 1] - B[:, 0, 1] * B[:, 1, 0]; ar = np.abs(a2) / 2; G = B / a2[:, None, None]
        s.L = T(np.einsum("eda,edb,e->eab", G, G, ar)); s.E = T(E, torch.long); s.ix = (s.E[:, :, None] * s.n + s.E[:, None, :]).reshape(-1); c = X[E].mean(1); C = np.exp(-.5 * ((c[:, None] - c[None])**2).sum(2) / corr**2); w = np.sqrt(ar); lam, U = np.linalg.eigh(w[:, None] * C * w); k = np.argsort(-lam)[:modes]; s.Phi = T(U[:, k] / w[:, None] * np.sqrt(lam[k])); s.M = modes
        s.th0, s.inj, s.meas = T(th0), T(inj, torch.long), T(meas, torch.long); s.off = s.n - s.nb
    def fem(s, q, th, jac):
        """log|v| of the FEM model and its derivative with respect to the conductivity coefficients. q (B,modes), th (B,16)."""
        b = len(q); sig = (q @ s.Phi.T).clamp(-7, 3).exp(); K = torch.zeros((b, s.n * s.n), dtype=F64, device=s.dev).index_add_(1, s.ix, (sig[:, :, None, None] * s.L).reshape(b, -1)).reshape(b, s.n, s.n); K[:, 0, 0] += 1.
        p = torch.remainder(th, 2 * np.pi) / (2 * np.pi) * s.nb; i = p.floor().long() % s.nb; f = p - p.floor(); W = torch.zeros((b, s.n, 16), dtype=F64, device=s.dev); e = torch.arange(16, device=s.dev).expand(b, 16); r = torch.arange(b, device=s.dev)[:, None].expand(b, 16); W[r, s.off + i, e] += 1 - f; W[r, s.off + (i + 1) % s.nb, e] += f
        U = torch.cholesky_solve(W, torch.linalg.cholesky(K)); Z = W.transpose(1, 2) @ U; a, c, m, n = s.inj[:, 0], s.inj[:, 1], s.meas[:, 0], s.meas[:, 1]; v = Z[:, a, m] - Z[:, a, n] - Z[:, c, m] + Z[:, c, n]
        if not jac: return v.abs().log(), None
        u = U[:, s.E]                                                    # (B, elements, 3, 16)
        A = torch.einsum("eab,Bebj->Beaj", s.L, u); Q = torch.einsum("Beai,Beaj,Be,em->Bmij", u, A, sig, s.Phi); dv = -(Q[:, :, a, m] - Q[:, :, a, n] - Q[:, :, c, m] + Q[:, :, c, n]); return v.abs().log(), (dv / v[:, None]).transpose(1, 2)
    def __call__(s, ref, bad, sn, sq, sa=2.4, it=8, full=False):
        """sn: SD of the log-voltage misfit; sq: SD of log conductivity; sa: SD of the angles in degrees. Returns degrees."""
        from base import disk_log
        kp = (~bad).to(F64)[:, :, None]; y = (ref.abs() + 1e-12).log(); b = len(y); th = s.th0.expand(b, 16).clone(); q = torch.zeros((b, s.M), dtype=F64, device=s.dev); g = torch.zeros((b, 1), dtype=F64, device=s.dev); h = 1e-5; I = torch.eye(16, dtype=F64, device=s.dev); one = torch.ones((b, 208, 1), dtype=F64, device=s.dev)
        P = torch.diag(torch.cat([torch.full((16,), (sn / np.deg2rad(sa))**2), torch.tensor([1e-9]), torch.full((s.M,), (sn / sq)**2)]).to(F64).to(s.dev))
        def model(th, q, jac): v, J = s.fem(q, th, jac); return disk_log(th, s.inj, s.meas) + v - s.fem(0 * q, th, False)[0], J
        def cost(th, q, r): return (r.square() * kp[:, :, 0]).sum(1) + (th - s.th0).square().sum(1) * P[0, 0] + q.square().sum(1) * P[-1, -1]
        f, J = model(th, q, True); r = y - f; g = ((r * kp[:, :, 0]).sum(1) / kp.sum((1, 2)))[:, None]; r = r - g; c = cost(th, q, r)
        for _ in range(it):
            d0 = disk_log(th, s.inj, s.meas); Ja = torch.stack([(disk_log(th + h * I[e], s.inj, s.meas) - d0) / h for e in range(16)], 2); A = torch.cat([Ja, one, J], 2) * kp; z = torch.cat([th - s.th0, g, q], 1); rhs = A.transpose(1, 2) @ r[:, :, None] - (P @ z.T).T[:, :, None]; dz = torch.linalg.solve(A.transpose(1, 2) @ A + P, rhs)[:, :, 0]
            t = torch.ones((b, 1), dtype=F64, device=s.dev); done = torch.zeros(b, dtype=torch.bool, device=s.dev); nt, nq, ng, nc = th, q, g, c
            for _ in range(4):                                              # step halving, per case
                a1, q1, g1 = th + t * dz[:, :16], q + t * dz[:, 17:], g + t * dz[:, 16:17]; r1 = y - model(a1, q1, False)[0] - g1; c1 = cost(a1, q1, r1); ok = (c1 < c) & ~done; k = ok[:, None]; nt, nq, ng, nc = torch.where(k, a1, nt), torch.where(k, q1, nq), torch.where(k, g1, ng), torch.where(ok, c1, nc); done |= ok
                if bool(done.all()): break
                t = torch.where(done[:, None], t, t / 2)
            th, q, g, c = nt, nq, ng, nc; f, J = model(th, q, True); r = y - f - g
        out = torch.rad2deg(th - s.th0); return (out, q, c) if full else out

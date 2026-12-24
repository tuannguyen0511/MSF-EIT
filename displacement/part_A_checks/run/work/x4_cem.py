"""X4: 2D complete electrode model; electrode present but unused (A) vs removed (B). Linear triangles, sparse LU."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, scipy.io as sio, scipy.sparse as sp
from scipy.sparse.linalg import splu
B = Path(__file__).resolve().parent.parent; c = sio.loadmat(B / "cem/cem_fixture.mat")
X = c["nodes"]; E = c["elems"].astype(int) - 1; N = len(X); gnd = int(c["gnd_node"].item()) - 1; zc = c["z_contact"].ravel(); RAD = float(c["R"].item())
stim, MP = c["stim"].astype(float), c["meas_pattern"].astype(float); SEED = 20261222
pr = np.load(B / "gn/protocol_adj208.npz"); inj, meas = pr["inj"].astype(int), pr["meas"].astype(int)
drv = np.array([next(d for d in range(16) if set(np.flatnonzero(stim[d])) == set(p)) for p in inj])
x, y = X[E, 0], X[E, 1]; b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1); g = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1)
ar = .5 * np.abs(b[:, 0] * g[:, 1] - b[:, 1] * g[:, 0]); K0 = (b[:, :, None] * b[:, None] + g[:, :, None] * g[:, None]) / (4 * ar[:, None, None])
I, J = np.repeat(E, 3, 1).ravel(), np.tile(E, (1, 3)).ravel(); cen = X[E].mean(1) / RAD
EL = []
for e in range(16):
    n = c["elec_nodes"][e, :int(c["elec_n"].ravel()[e])].astype(int) - 1; a = np.arctan2(X[n, 1], X[n, 0]); m = np.angle(np.exp(1j * a).mean()); EL.append(n[np.argsort(np.angle(np.exp(1j * (a - m))))])

def solve(sig, removed=()):
    """208-channel voltages (NaN where a removed electrode is involved)."""
    act = [e for e in range(16) if e not in removed]; r, q, v = [I], [J], [(K0 * sig[:, None, None]).ravel()]
    for k, e in enumerate(act):
        n = EL[e]; p, s = n[:-1], n[1:]; L = np.linalg.norm(X[s] - X[p], axis=1) / zc[e]; o = np.full(len(p), N + k)
        r += [p, s, p, s, p, s, o, o, [N + k]]; q += [p, s, s, p, o, o, p, s, [N + k]]; v += [L / 3, L / 3, L / 6, L / 6, -L / 2, -L / 2, -L / 2, -L / 2, [L.sum()]]
    M = N + len(act); A = sp.csc_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(q))), (M, M)); keep = np.delete(np.arange(M), gnd)
    ds = [d for d in range(16) if not set(np.flatnonzero(stim[d])) & set(removed)]; F = np.zeros((M, len(ds))); F[N:] = stim[ds][:, act].T
    U = np.zeros((M, len(ds))); U[keep] = splu(A[keep][:, keep]).solve(F[keep]); V = np.full((16, 16), np.nan); V[np.ix_(ds, act)] = U[N:].T
    ok = ~np.isin(np.hstack([inj, meas]), removed).any(1); out = np.full(208, np.nan); out[ok] = (np.nan_to_num(V[drv[ok]]) * MP[ok]).sum(1); return out

def maps():
    rng = np.random.default_rng(SEED); out = [("sig_hom", c["sig_hom"].ravel().astype(float), None), ("sig_inc", c["sig_inc"].ravel().astype(float), None)]
    for k in range(20):
        s = np.ones(len(E)); s2 = s.copy(); n = int(rng.integers(0, 5)); bone = rng.random() < .8; br, bs = rng.uniform(.2, .4), np.exp(rng.uniform(np.log(.001), np.log(.05)))
        for _ in range(n):
            ra = rng.uniform(.04, .25); d = (1 - ra) * np.sqrt(rng.random()); t = rng.uniform(0, 2 * np.pi); v = np.exp(rng.uniform(np.log(.5), np.log(2)))
            i = np.hypot(cen[:, 0] - d * np.cos(t), cen[:, 1] - d * np.sin(t)) <= ra; s[i], s2[i] = v, 1.2 * v
        if bone: i = np.hypot(*cen.T) <= br; s[i] = s2[i] = bs
        out.append((f"rand{k:02d}", s, s2 if n and not np.array_equal(s, s2) else None))
    return out

FS = [(e,) for e in range(16)] + [(0, 8)]
def job(a):
    name, s, s2 = a; vA = solve(s); dA = None if s2 is None else solve(s2) - vA; sd = np.linalg.norm(vA) / 208**.5 * 10**(-50 / 20); R = []
    for S in FS:
        vB = solve(s, S); ok = np.isfinite(vB); assert ok.sum() == (156 if len(S) == 1 else 112); d = (vB - vA)[ok]
        r = dict(map=name, electrodes="+".join(str(e + 1) for e in S), n=int(ok.sum()), rel_diff=np.linalg.norm(d) / np.linalg.norm(vA[ok]), max_diff_over_noise_sd=np.abs(d).max() / sd, rms_diff_over_noise_sd=np.sqrt((d**2).mean()) / sd)
        if s2 is not None: r["fd_rel_diff"] = np.linalg.norm((solve(s2, S) - vB - dA)[ok]) / np.linalg.norm(dA[ok])
        R.append(r)
    return R
if __name__ == "__main__":
    ok = True
    for n in ("hom", "inc"):
        v, r = solve(c["sig_" + n].ravel().astype(float)), c["v_" + n].ravel(); e = np.linalg.norm(v - r) / np.linalg.norm(r); ok &= e < 1e-4; print(f"GATE_X4G_{n}={'PASS' if e < 1e-4 else 'FAIL'} rel_l2={e:.3e}")
    if not ok: raise SystemExit("X4=GATE_FAILED")
    with ProcessPoolExecutor(8) as ex: d = pd.DataFrame([r for q in ex.map(job, maps()) for r in q])
    d.to_csv(B / "results/x4_per_electrode_map.csv", index=False); rows = []
    for lab, q in (("single", d[d.n == 156]), ("pair (1,9)", d[d.n == 112])):
        for m in ("rel_diff", "max_diff_over_noise_sd", "rms_diff_over_noise_sd", "fd_rel_diff"):
            z = q[m].dropna(); rows.append(dict(fault=lab, metric=m, n=len(z), median=z.median(), p95=z.quantile(.95), max=z.max()))
    s = pd.DataFrame(rows); s.to_csv(B / "results/x4_summary.csv", index=False); print(s.to_string(index=False)); print("X4=DONE")

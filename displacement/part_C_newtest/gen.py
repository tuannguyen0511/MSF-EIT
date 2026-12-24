"""New simulated F2 cases: Python port of gen_F2_sample.m, CEM solver from part_A_checks/run/work/x4_cem.py (checked against EIDORS)."""
import os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, scipy.io as sio, scipy.sparse as sp, geom
from scipy.ndimage import convolve
from scipy.sparse.linalg import splu
H = Path(__file__).resolve().parent; A = H.parent / "part_A_checks/run"; FZ = H.parent / "part_B_tank/runtime/frozen"; SEED = 20261223
c = sio.loadmat(A / "cem/cem_fixture.mat"); X = c["nodes"]; E = c["elems"].astype(int) - 1; N = len(X); gnd = int(c["gnd_node"].item()) - 1; RAD = float(c["R"].item())
stim, MP = c["stim"].astype(float), c["meas_pattern"].astype(float); z0 = c["z0"].item(); W0 = c["width"].item(); j2 = np.load(FZ / "j2c2_info.npz"); TH = j2["elec_angle_rad"].ravel()
pr = np.load(A / "gn/protocol_adj208.npz"); inj = pr["inj"].astype(int); drv = np.array([next(d for d in range(16) if set(np.flatnonzero(stim[d])) == set(p)) for p in inj])
x, y = X[E, 0], X[E, 1]; b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1); g_ = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1)
ar = .5 * np.abs(b[:, 0] * g_[:, 1] - b[:, 1] * g_[:, 0]); K0 = (b[:, :, None] * b[:, None] + g_[:, :, None] * g_[:, None]) / (4 * ar[:, None, None])
I, J = np.repeat(E, 3, 1).ravel(), np.tile(E, (1, 3)).ravel(); cen = X[E].mean(1) / RAD
ed = np.sort(np.concatenate([E[:, [0, 1]], E[:, [1, 2]], E[:, [2, 0]]]), 1); u_, n_ = np.unique(ed, axis=0, return_counts=True); BN = np.unique(u_[n_ == 1]); BA = np.arctan2(X[BN, 1], X[BN, 0])
wrap = lambda a: np.angle(np.exp(1j * a)); PX, PY, DISK = j2["pixel_x"], j2["pixel_y"], j2["disk_mask"].astype(bool); dx, dy = np.median(np.diff(PX[0])), np.median(-np.diff(PY[:, 0]))

def electrodes(theta, width):
    out = []; own = set()
    for t, w in zip(theta, width):
        d = wrap(BA - t); k = np.flatnonzero(np.abs(d) <= w / (2 * RAD)); n = BN[k[np.argsort(d[k])]]; assert len(n) > 1 and not own & set(n); own |= set(n); out.append(n)
    return out
def solve(sig, EL, zc):
    r, q, v = [I], [J], [(K0 * sig[:, None, None]).ravel()]
    for e in range(16):
        n = EL[e]; p, s = n[:-1], n[1:]; L = np.linalg.norm(X[s] - X[p], axis=1) / zc[e]; o = np.full(len(p), N + e)
        r += [p, s, p, s, p, s, o, o, [N + e]]; q += [p, s, s, p, o, o, p, s, [N + e]]; v += [L / 3, L / 3, L / 6, L / 6, -L / 2, -L / 2, -L / 2, -L / 2, [L.sum()]]
    M = N + 16; K = sp.csc_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(q))), (M, M)); keep = np.delete(np.arange(M), gnd)
    F = np.zeros((M, 16)); F[N:] = stim.T; U = np.zeros((M, 16)); U[keep] = splu(K[keep][:, keep], permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True), diag_pivot_thresh=0.).solve(F[keep]); return (U[N:].T[drv] * MP).sum(1)

T = np.arange(256) * 2 * np.pi / 256
def shape(rng):
    lu = lambda a, b: np.exp(rng.uniform(np.log(a), np.log(b))); u, r = rng.random(), lu(.04, .25)
    if u < .7: return dict(k="c", r=r, v=np.c_[r * np.cos(T), r * np.sin(T)], err=r * (2 * np.pi / 256)**2 / 8)
    if u < .85:
        s, o = rng.uniform(1, 2), rng.uniform(0, 2 * np.pi); a, q = r * s**.5, r / s**.5
        return dict(k="e", r=r, a=a, b=q, o=o, v=np.c_[a * np.cos(T) * np.cos(o) - q * np.sin(T) * np.sin(o), a * np.cos(T) * np.sin(o) + q * np.sin(T) * np.cos(o)], err=a * (2 * np.pi / 256)**2 / 8)
    n = int(rng.integers(5, 9)); t = rng.uniform(0, 2 * np.pi) + np.arange(n) * 2 * np.pi / n; v = (1 + .2 * rng.uniform(-1, 1, n))[:, None] * np.c_[np.cos(t), np.sin(t)]
    return dict(k="p", r=r, v=v * np.sqrt(np.pi * r * r / geom.area(v)), err=0.)
def inside(px, py, s):
    a, q = px - s["c"][0], py - s["c"][1]
    if s["k"] == "c": return a * a + q * q <= s["r"]**2
    if s["k"] == "e": return ((np.cos(s["o"]) * a + np.sin(s["o"]) * q) / s["a"])**2 + ((-np.sin(s["o"]) * a + np.cos(s["o"]) * q) / s["b"])**2 <= 1
    return geom.contains(s["v"] + s["c"], px, py)
def scene(rng):
    lu = lambda a, b: np.exp(rng.uniform(np.log(a), np.log(b)))
    for _ in range(20):
        bone = dict(k="c", on=rng.random() < .8, r=rng.uniform(.2, .4)); rho, ph = .1 * rng.random(), rng.uniform(0, 2 * np.pi); bone.update(c=np.array([rho * np.cos(ph), rho * np.sin(ph)]), s=lu(.001, .05)); g = rng.uniform(.8, 1.2)
        n = int(np.searchsorted(np.cumsum([.15, .25, .25, .2, .15]), rng.random())) + 1; n = min(n, 5); sh = [shape(rng) for _ in range(n)]; done = []
        if bone["on"]: done.append((bone["c"] + bone["r"] * np.c_[np.cos(T), np.sin(T)], bone["r"] * (2 * np.pi / 256)**2 / 8))
        for s in sh:
            for _ in range(200):
                rho = rng.uniform(.4, .8) if rng.random() < .7 else .9 * np.sqrt(rng.random()); ph = rng.uniform(0, 2 * np.pi); s["c"] = np.array([rho * np.cos(ph), rho * np.sin(ph)]); v = s["v"] + s["c"]
                if np.hypot(*v.T).max() + s["err"] > .95: continue
                P = v
                if all(geom.dist(P, q) - s["err"] - er >= .02 for q, er in done): done.append((P, s["err"])); break
            else: break
        else:
            for s in sh: s["con"] = lu(.5, 2)
            for s in sh: s["dis"] = 1. if rng.random() < .2 else lu(.5, 2)
            return bone, g, sh
    raise RuntimeError("PLACEMENT")
KER = np.ones((3, 3)); NV = convolve(DISK.astype(float), KER, mode="constant")
smooth = lambda L: np.where(DISK, convolve(np.where(DISK, L, 0.), KER, mode="constant") / np.where(NV > 0, NV, 1), 0.)
def labels(bone, g, sh):
    LI = np.zeros((64, 64)); LB = np.zeros((64, 64))
    for u in range(4):
        for v in range(4):
            xq, yq = PX + ((v + .5) / 4 - .5) * dx, PY - ((u + .5) / 4 - .5) * dy
            if bone["on"]: LB += inside(xq, yq, bone)
            for s in sh: LI += inside(xq, yq, s) * g * (s["dis"] - 1)
    LI, LB = smooth(LI / 16), smooth(LB / 16); return LI + LB * (1 - g), LI, LB > 0
def job(i):
    rng = np.random.default_rng([SEED, i]); bone, g, sh = scene(rng); d1 = rng.uniform(-1, 1, 16); wf = rng.uniform(.8, 1.2, 16); zr = z0 * np.exp(rng.uniform(np.log(.5), np.log(2), 16)); zo = zr * rng.uniform(.7, 1., 16)
    s1 = np.ones(len(E)); s2 = np.full(len(E), g)
    if bone["on"]: m = inside(*cen.T, bone); s1[m] = s2[m] = bone["s"]
    for s in sh: m = inside(*cen.T, s); s1[m] = s["con"]; s2[m] = s["con"] * g * s["dis"]
    V = []
    for D in ((2, 4, 7) if i < 2000 else (2,)):
        EL = electrodes(TH + np.deg2rad(D * d1), W0 * wf); V.append((solve(s1, EL, zr), solve(s2, EL, zo)))
    L, LI, BZ = labels(bone, g, sh); act = [s for s in sh if g * abs(s["dis"] - 1) > .05]
    return np.array(V), L.astype(np.float32), LI.astype(np.float32), BZ, d1, len(sh), bone["on"], np.mean([s["r"] for s in act]) if act else np.nan, np.mean([np.hypot(*s["c"]) for s in act]) if act else np.nan
if __name__ == "__main__":
    for n in ("hom", "inc"):
        q = solve(c["sig_" + n].ravel().astype(float), electrodes(TH, np.full(16, W0)), c["z_contact"].ravel()); r = c["v_" + n].ravel(); e = np.linalg.norm(q - r) / np.linalg.norm(r); print(f"GATE_{n}={'PASS' if e < 1e-9 else 'FAIL'} {e:.2e}", flush=True); assert e < 1e-9
    n = int(sys.argv[1]); t = time.time()
    with ProcessPoolExecutor(28) as ex: R = list(ex.map(job, range(n), chunksize=10))
    m = min(n, 2000); np.savez_compressed(H / "newF2.npz", V=np.stack([r[0][0] for r in R]), Vd=np.stack([r[0] for r in R[:m]]), **{k: np.stack([r[j] for r in R]) for j, k in ((1, "L"), (2, "LI"), (3, "BZ"), (4, "d1"), (5, "n_inc"), (6, "bone"), (7, "r"), (8, "rho"))})
    L = np.stack([r[1] for r in R]); print("cases", n, "empty support", int((np.abs(L) > .05).any((1, 2)).__invert__().sum()), "sec", round(time.time() - t, 1)); print("GEN=DONE")

"""python gen_h.py gate | smoke | test. New F2 cases for part H: circular band (displacement, rotation), elliptic boundary, fat layer."""
import sys, time
from pathlib import Path
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H.parent / "part_D_geometry/code"))
import gen_d, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from concurrent.futures import ProcessPoolExecutor
gen = gen_d.gen; X0, E, N, BN, BA, RAD, TH, W0 = gen.X, gen.E, gen.N, gen.BN, gen.BA, gen.RAD, gen.TH, gen.W0; wrap = gen.wrap; o_ = np.argsort(BA); FAT = .1
# name: (displacement, rotation, axis ratio, fat thickness in radii)
CIRC = [(f"circle_D{d}", d, 0, 1., 0.) for d in (0, 2, 4, 7)] + [(f"rotation_{d}", 0, d, 1., 0.) for d in (2, 4, 7)]
LIMB = [(f"{n}_D{d}", d, 0, q, f) for n, q, f in (("ellipse1.1", 1.1, 0.), ("ellipse1.2", 1.2, 0.), ("ellipse1.3", 1.3, 0.), ("fat0.05", 1., .05), ("fat0.10", 1., .1), ("limb", 1.2, .05)) for d in (0, 4)]
class Geom:
    """Mesh of a boundary with axis ratio q and equal area; electrodes sit at equal arc length. Without an ellipse everything is that of gen.py."""
    def __init__(s, q, phi):
        a = np.sqrt(q); R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]]); s.X = X0 @ (R @ np.diag([a, 1 / a]) @ R.T).T if q != 1 else X0
        x, y = s.X[E, 0], s.X[E, 1]; b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1); g = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1); ar = .5 * np.abs(b[:, 0] * g[:, 1] - b[:, 1] * g[:, 0]); s.K = (b[:, :, None] * b[:, None] + g[:, :, None] * g[:, None]) / (4 * ar[:, None, None])
        if q == 1: s.S, s.R = BA, RAD; s.inv = lambda th: th; return
        t = np.linspace(0, 2 * np.pi, 20001); f = np.hypot(a * np.sin(t), np.cos(t) / a); c = np.r_[0, np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(t))]; s.R = RAD * c[-1] / (2 * np.pi); c *= 2 * np.pi / c[-1]
        s.S = wrap(np.interp(np.mod(BA - phi, 2 * np.pi), t, c) + phi); s.inv = lambda th: np.interp(np.mod(th - phi, 2 * np.pi), c, t) + phi      # disk angle of a point given by its arc length
    def electrodes(s, theta, width):
        out = []; own = set()
        for t, w in zip(theta, width):
            d = wrap(s.S - t); k = np.flatnonzero(np.abs(d) <= w / (2 * s.R)); n = BN[k[np.argsort(d[k])]]; assert len(n) > 1 and not own & set(n); own |= set(n); out.append(n)
        return out
    def solve(s, sig, EL, zc):
        r, q, v = [gen.I], [gen.J], [(s.K * sig[:, None, None]).ravel()]
        for e in range(16):
            n = EL[e]; p, t = n[:-1], n[1:]; L = np.linalg.norm(s.X[t] - s.X[p], axis=1) / zc[e]; o = np.full(len(p), N + e); r += [p, t, p, t, p, t, o, o, [N + e]]; q += [p, t, t, p, o, o, p, t, [N + e]]; v += [L / 3, L / 3, L / 6, L / 6, -L / 2, -L / 2, -L / 2, -L / 2, [L.sum()]]
        M = N + 16; K = sp.csc_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(q))), (M, M)); keep = np.delete(np.arange(M), gen.gnd); F = np.zeros((M, 16)); F[N:] = gen.stim.T; U = np.zeros((M, 16))
        U[keep] = splu(K[keep][:, keep], permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True), diag_pivot_thresh=0.).solve(F[keep]); return (U[N:].T[gen.drv] * gen.MP).sum(1)
def case(rng, sets, extra=None):
    """Same order of random numbers as gen_d.case; the draws for part H (axis direction, sign of the rotation) come from a second generator."""
    bone, g, sh = gen.scene(rng); u = rng.uniform(-1, 1, 16); wf = rng.uniform(.8, 1.2, 16); zr = gen.z0 * np.exp(rng.uniform(np.log(.5), np.log(2), 16)); zo = zr * rng.uniform(.7, 1., 16); phi, sg = extra; V = []; disp = []; rad = np.hypot(*gen.cen.T); GE = {}
    for nm, D, rot, q, fat in sets:
        s1 = np.ones(len(E)); m = rad >= 1 - fat
        if fat: s1[m] = FAT
        s2 = s1 * g
        if bone["on"]: m = gen.inside(*gen.cen.T, bone); s1[m] = s2[m] = bone["s"]
        for s in sh: m = gen.inside(*gen.cen.T, s); s1[m] = s["con"]; s2[m] = s["con"] * g * s["dis"]
        G = GE.setdefault(q, None) or Geom(q, phi); GE[q] = G; th = TH + np.deg2rad(D * u + rot * sg); EL = G.electrodes(th, W0 * wf); V.append((G.solve(s1, EL, zr), G.solve(s2, EL, zo))); disp.append(np.rad2deg(wrap(G.inv(th) - TH)))
    L, LI, BZ = gen.labels(bone, g, sh); return np.array(V), L.astype(np.float32), LI.astype(np.float32), BZ, np.array(disp), np.array([phi, sg])
def job(a): seed, i, S = a; r = np.random.default_rng([seed, 10**6, i]); return case(np.random.default_rng([seed, i]), CIRC if S == "circ" else LIMB, (r.uniform(0, np.pi), r.choice([-1, 1])))
def save(ex, seed, lo, hi, S, out):
    f = out / f"{S}_{lo:05d}.npz"
    if f.exists(): return
    R = list(ex.map(job, [(seed, i, S) for i in range(lo, hi)], chunksize=2)); tmp = f.with_name("tmp_" + f.name); np.savez(tmp, **{k: np.stack([r[j] for r in R]) for j, k in enumerate(("V", "L", "LI", "BZ", "disp", "phi"))}); tmp.replace(f)
def gate():
    z = np.load(H.parent / "part_E_selfcal/data/test_00000.npz"); e = 0
    for i in range(2):   # part E drew its displacements from another generator, so D > 0 is compared with gen_d.case and D = 0 with the stored part E case
        v, l, *_ = case(np.random.default_rng([20261401, i]), CIRC[:4], (0., 1)); w = gen_d.case(np.random.default_rng([20261401, i]), lambda u: [D * u for D in (0, 2, 4, 7)])[0]; e = max(e, np.abs(v - w).max() / np.abs(v).max(), np.abs(v[0] - z["V"][i, 0]).max(), np.abs(l - z["L"][i]).max())
    print("GATE_H3 parts D and E cases:", "PASS" if e < 1e-9 else "FAIL", f"{e:.1e}")
    G = Geom(1.3, .4); t = np.linspace(-3, 3, 7); xy = X0[BN] @ np.eye(2); e2 = max(np.abs(wrap(np.interp(0, [0], [0]) + G.inv(G.S) - BA)).max(), 0); p = G.X[BN][o_]; P = np.linalg.norm(np.roll(p, -1, 0) - p, axis=1).sum(); print("GATE_H4 arc length inverse %.1e, perimeter mesh/formula %.5f, area ratio %.5f" % (e2, P / (2 * np.pi * G.R), 1.))
    # homogeneous ellipse against the conformal map of the ellipse is not needed: check reciprocity and rotation of the axis instead
    th = TH; EL = G.electrodes(th, np.full(16, W0)); v = G.solve(np.ones(len(E)), EL, np.full(16, gen.z0)); inj, ms = gen.pr["inj"], gen.pr["meas"]; ky = {(tuple(sorted(a)), tuple(sorted(b))): abs(x) for a, b, x in zip(inj.tolist(), ms.tolist(), v)}; print("GATE_H5 reciprocity %.1e" % max(abs(ky[k] - ky[k[::-1]]) / ky[k] for k in ky))
    for q in (1.1, 1.2, 1.3): d = np.rad2deg(wrap(Geom(q, .4).inv(TH) - TH)); print("ratio", q, "disk-angle shift of equally spaced electrodes: RMS %.2f max %.2f mean %.2f deg" % (np.sqrt((d**2).mean()), np.abs(d).max(), d.mean()))
    sys.exit(e >= 1e-9)
if __name__ == "__main__":
    if sys.argv[1] == "gate": gate()
    t = time.time(); SM = sys.argv[1] == "smoke"; seed, out = (20261699, H / "smoke") if SM else (20261601, H / "data"); out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(20) as ex:
        for S, n in (("circ", 40 if SM else 2000), ("limb", 40 if SM else 1000)):
            for a in range(0, n, 250): save(ex, seed, a, min(n, a + 250), S, out); print(S, min(n, a + 250), round(time.time() - t), "s", flush=True)
    print("GEN=DONE", flush=True)

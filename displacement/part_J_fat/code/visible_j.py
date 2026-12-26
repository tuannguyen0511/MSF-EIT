"""Post hoc: errors of the saved part J angles after the rotation and the two crowding modes are removed from the estimates. Reads results/ and results_seed20261701/, estimates nothing again."""
import sys; from pathlib import Path
J = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(J / "code"), str(J.parent / "part_E_selfcal/code")]
from base_paths import *; import cfg, numpy as np, pandas as pd; from msf_runtime import SETS; from gen_j import SETS_J, KIND, DS
EST = ("nominal", "ridge", "ridge-fat", "model", "joint"); NM = [s[0] for s in SETS_J]; W = {0: [0], 1: [1, 2, 3, 4], 2: [5, 6]}; th = 2 * np.pi * np.arange(16) / 16; Q = np.stack([np.ones(16), np.cos(th), np.sin(th)], 1); R, C = [], []
for O, run in (("results", "reported"), ("results_seed20261701", "first")):
    z = [np.load(f) for f in sorted((J / O).glob("angles_?.npz")) or [J / O / "angles.npz"]]; X = np.concatenate([x["angles"] for x in z]).astype(float); FK = np.concatenate([x["faults"] for x in z]); n = len(X); T = np.zeros((n, len(NM), 7, 5, 2)); cnt = np.zeros((n, 7))
    for i in range(n):
        for w in range(7):
            al = [e for e in range(16) if e not in SETS[FK[i, w]]]; u = np.linalg.qr(Q[al])[0]; tr = X[i, :, w, 0][:, al]; cnt[i, w] = len(al)
            for q in range(5): x = X[i, :, w, q][:, al] if q else 0 * tr; p = x - (x @ u) @ u.T; T[i, :, w, q] = np.stack([((x - tr)**2).sum(1), ((p - tr)**2).sum(1)], 1)
    for f, w in W.items():
        for j, s in enumerate(NM):
            for q, e in enumerate(EST): a = np.sqrt(T[:, j][:, w, q].sum((0, 1)) / cnt[:, w].sum()); R.append(dict(run=run, set=s, faults=f, estimate=e, error=a[0], error_modes_removed=a[1]))
    r = np.random.default_rng(20262008); B = np.stack([np.bincount(r.integers(0, n, n), minlength=n) for _ in range(10000)]).astype(float); O1 = np.ones((1, n))
    for k in KIND:
        for f, w in W.items():
            c = cnt[:, w].sum(1); g = lambda q, m, v: np.mean([np.sqrt(v @ T[:, NM.index(f"{k[0]}_D{D}")][:, w, q, m].sum(1) / (v @ c)) for D in DS], 0)
            for b, q, m in (("ridge-fat, all modes", 2, 0), ("model", 3, 0), ("joint", 4, 0), ("ridge", 1, 0)): d = g(2, 1, B) - g(q, m, B); C.append(dict(run=run, set=k[0], faults=f, a="ridge-fat, modes removed", b=b, a_mean=g(2, 1, O1)[0], b_mean=g(q, m, O1)[0], diff=(g(2, 1, O1) - g(q, m, O1))[0], lo90=np.percentile(d, 5), hi90=np.percentile(d, 95)))
    if run == "reported": x0 = X[:, NM.index("uneven0.10_D0"), 0, 2]
R = pd.DataFrame(R); C = pd.DataFrame(C); R.to_csv(J / "results/visible_errors.csv", index=False); C.to_csv(J / "results/visible_comparisons.csv", index=False)
# direction of the reported crowding against the thick side (electrode k at 90 - 22.5 k deg)
f = [np.load(q) for q in sorted((J / "data/test2").glob("test_0*.npz"))]; dr = np.concatenate([q["phi"] for q in f])[:, 1]; t = np.pi / 2 - th; a, b = x0 @ np.cos(t) / 8, x0 @ np.sin(t) / 8; toward = np.arctan2(a, -b); ang = np.rad2deg(np.angle(np.exp(1j * (toward - dr)))); L = ["uneven layer, nothing displaced, all attached, second map: crowding amplitude %.2f deg (SD %.2f); direction minus thick side: mean %.2f, SD %.2f, largest %.1f deg" % (np.hypot(a, b).mean(), np.hypot(a, b).std(), ang.mean(), ang.std(), np.abs(ang).max())]
# conformal map that makes the eccentric inner circle concentric (ends of its diameter at 0.85 and -0.95)
x1, x2 = .85, -.95; q = np.roots([x1 + x2, -2 * (1 + x1 * x2), x1 + x2]); q = q[np.abs(q) < 1][0].real; m = lambda z: (z - q) / (1 - q * z); e = np.exp(1j * th); d = np.rad2deg(np.angle(m(e) / e)); L.append("equivalent concentric layer: inner radius %.3f, crowding RMS %.1f deg, at 90 deg %.1f deg" % (m(x1), np.sqrt((d**2).mean()), d[4])); assert abs(m(x1) + m(x2)) < 1e-9
(J / "results/visible_direction.txt").write_text("\n".join(L) + "\n"); print("\n".join(L)); print(C[(C.faults == 1)].round(3).to_string()); P = R[(R.run == "reported") & (R.estimate == "ridge-fat") & (R.faults < 2)].pivot(index="set", columns="faults", values=["error", "error_modes_removed"]).loc[NM]; print(P.round(3).to_string())

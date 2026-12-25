"""python agg_j.py [smoke]. Summary of part J."""
import sys, json; from pathlib import Path
J = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(J / "code"), str(J.parent / "part_E_selfcal/code")]
from base_paths import *; import cfg, numpy as np, pandas as pd; from msf_runtime import SETS; from gen_j import SETS_J, KIND, DS
SM = sys.argv[1:] == ["smoke"]; O = J / ("smoke" if SM else "results"); q_ = [np.load(f) for f in sorted(O.glob("angles_?.npz")) or [O / "angles.npz"]]; z = q_[0]; X = np.concatenate([x["angles"] for x in q_]).astype(float); FK = np.concatenate([x["faults"] for x in q_]); n = len(X); EST = ("nominal", "ridge", "ridge-fat", "model", "joint"); NM = [s[0] for s in SETS_J]; W = {0: [0], 1: [1, 2, 3, 4], 2: [5, 6]}; th = 2 * np.pi * np.arange(16) / 16; Q = np.stack([np.ones(16), np.cos(th), np.sin(th)], 1); assert np.isfinite(X).all()
T = np.zeros((n, len(NM), 7, 5, 3)); cnt = np.zeros((n, 7))
for i in range(n):
    for w in range(7):
        al = [e for e in range(16) if e not in SETS[FK[i, w]]]; u = np.linalg.qr(Q[al])[0]; tr = X[i, :, w, 0][:, al]; cnt[i, w] = len(al)
        for q in range(5): x = X[i, :, w, q][:, al] if q else 0 * tr; e = x - tr; T[i, :, w, q] = np.stack([(e**2).sum(1), ((e @ u)**2).sum(1), (x**2).sum(1)], 1)
R = []
for f, w in W.items():
    c = cnt[:, w].sum()
    for j, s in enumerate(NM):
        for q, e in enumerate(EST): a = T[:, j][:, w, q].sum((0, 1)) / c; R.append(dict(set=s, faults=f, estimate=e, error=np.sqrt(a[0]), visible=np.sqrt(max(a[0] - a[1], 0)), invisible=np.sqrt(a[1]), reported=np.sqrt(a[2])))
R = pd.DataFrame(R); R.to_csv(O / "angle_errors.csv", index=False); rg = np.random.default_rng(20261708); B = np.stack([np.bincount(rg.integers(0, n, n), minlength=n) for _ in range(10000)]).astype(float)
def cmp(kind, a, b, f=1, Ds=DS):
    d0, d = 0, 0
    for D in Ds: j = NM.index(f"{kind}_D{D}"); c = cnt[:, W[f]].sum(1); g = lambda q, w: np.sqrt((w @ T[:, j][:, W[f], q, 0].sum(1)) / (w @ c)); d0 = d0 + g(EST.index(a), np.ones(n)) - g(EST.index(b), np.ones(n)); d = d + g(EST.index(a), B) - g(EST.index(b), B)
    return d0 / len(Ds), *np.percentile(d / len(Ds), [5, 95])
C = [dict(set=k[0], a="ridge-fat", b=b, faults=f, D="0,4,7" if len(D) > 1 else str(D[0]), **dict(zip(("diff", "lo90", "hi90"), cmp(k[0], "ridge-fat", b, f, D)))) for k in KIND for b in ("ridge", "joint", "model") for f in W for D in (DS, (0,), (4,), (7,))]
C = pd.DataFrame(C); C.to_csv(O / "comparisons.csv", index=False); g = lambda s, b: C[(C.set == s) & (C.b == b) & (C.faults == 1) & (C.D == "0,4,7")].iloc[0]; L = ["# Part J: ridge fitted with a fat layer", "", f"n = {n} cases, ridge constant {float(z['lam'])}", ""]
for h, s, b, lim in (("A", "fat0.10", "ridge", 0), ("B", "circle", "ridge", .10), ("C", "fat0.10", "joint", 0)): x = g(s, b); L.append(f"{h}: ridge-fat minus {b}, {s}: {x['diff']:+.4f} [{x.lo90:+.4f}, {x.hi90:+.4f}] deg, criterion upper limit < {lim}: {'MET' if x.hi90 < lim else 'NOT MET'}")
for f in W: L += ["", f"RMS angle error (deg), {f} detached", "", "```", R[R.faults == f].pivot(index="set", columns="estimate", values="error").loc[NM, list(EST)].round(3).to_string(), "```"]
L += ["", "Visible part, one detached", "", "```", R[R.faults == 1].pivot(index="set", columns="estimate", values="visible").loc[NM, list(EST)].round(3).to_string(), "```"]
(O / "SUMMARY_J.md").write_text("\n".join(L) + "\n", encoding="utf8"); print("\n".join(L)); print("AGG=DONE")

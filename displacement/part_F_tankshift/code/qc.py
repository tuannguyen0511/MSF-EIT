"""Quality control of one batch, no estimator. Usage: python -I qc.py <data folder> <batch letter>"""
import sys, json, csv
from pathlib import Path
import numpy as np, pandas as pd
P = Path(sys.argv[1]); B = sys.argv[2]; R = Path(__file__).resolve().parents[1]
plan = [r["state"] for r in csv.DictReader(open(R / "states.csv", encoding="utf8")) if r["batch"] == B]
V, S, meta = {}, {}, {}
for js in sorted(P.glob("*.json")):
    k = js.stem.split("_", 3)[3]; m = json.loads(js.read_text(encoding="utf8")); q = pd.read_csv(P / ("_".join(js.stem.split("_")[:3]) + ".csv"))
    assert k not in V, k
    W = np.stack([g.sort_values("idx").real_ohm.values for _, g in q.groupby("sweep")]); fr = q[q.sweep == 1].sort_values("idx")
    V[k], S[k], meta[k] = W.mean(0), W, m
    if len(meta) == 1: base = fr; keep = (fr.touches_drive == 0).values
    print(f"{k:20s} {m['started'][11:]} sweeps {m['sweeps']} rows {len(q)} freq {m['freq']} amp {m['amp']} rtia {m['rtia']} finite {np.isfinite(W).all()} keep {keep.sum()}"
          f" t_s {q.t_s.min():.0f}-{q.t_s.max():.0f} sweepSD% median {100*np.median(W[:,keep].std(0,ddof=1)/abs(W[:,keep].mean(0))):.2f} max {100*np.max(W[:,keep].std(0,ddof=1)/abs(W[:,keep].mean(0))):.1f} imag/real {np.median(abs(q.imag_ohm[q.touches_drive==0]/q.real_ohm[q.touches_drive==0])):.3f}")
print("missing", [x for x in plan if x not in V], "extra", [x for x in V if x not in plan], "order ok", list(V) == plan)
F = base[["Fp", "Fm", "Sp", "Sm"]].values
idx = {(a, b, c, d): i for i, (a, b, c, d) in enumerate(F)}
rec = np.array([idx[(c, d, a, b)] for a, b, c, d in F])
L = lambda k: np.log(np.abs(V[k][keep]))
rel = lambda a, b: 100 * np.sqrt(np.mean((L(a) - L(b))**2)); n = lambda x: f"{B}_bg_{x}"
print("\nsign flips against N_r1:", {k: int((np.sign(V[k][keep]) != np.sign(V[n('N_r1')][keep])).sum()) for k in V if (np.sign(V[k][keep]) != np.sign(V[n('N_r1')][keep])).any()})
print("reciprocity error % (median over channels)"); print({k: round(float(100 * np.median(np.abs(V[k] - V[k][rec])[keep] / np.abs(V[k][keep]))), 2) for k in V})
print("\nRMS change of log|V| in %");
for a, b in (("N_norods", "N_r1"), ("N_r1", "N_r2"), ("N_r2", "N_end"), ("N_r1", "N_end"), ("E2_r1", "E2_r2"), ("E7_r1", "E7_r2"), ("E11_r1", "E11_r2"), ("E15_r1", "E15_r2"), ("E2_E11_r1", "E2_E11_r2"), ("all4_r1", "all4_r2"), ("E2_r1", "E2_single"), ("E2_r2", "E2_single"), ("E7_r1", "E7_single"), ("E7_r2", "E7_single")): print(f"  {a:10s} {b:10s} {rel(n(a), n(b)):.2f}")
E = F[keep]
def per(k, ref):
    d = np.abs(L(k) - L(ref)); return np.array([np.mean(d[(E == e).any(1)]) - np.mean(d[~(E == e).any(1)]) for e in range(16)]) * 100
print("\nchannels with electrode e minus channels without (mean |dlog| %), top 4 electrodes; median and max |dlog| %")
for k in V:
    if k.endswith(("N_r1", "norods")): continue
    ref = f"{B}_P3_N" if "_P3_" in k and k != f"{B}_P3_N" else n("N_r2") if k.endswith(("_r2", "single", "end", "det13")) and k != n("N_r2") else n("N_r1")
    p = per(k, ref); t = np.argsort(-p)[:4]; d = np.abs(L(k) - L(ref)) * 100
    print(f"  {k:18s} vs {ref:10s} " + "  ".join(f"E{e+1}:{p[e]:.1f}" for e in t) + f"   | {np.median(d):.2f} {d.max():.1f}")
o = R.parent / "part_B_tank/data/MSF_thucnghiem_bosung/phantom_20261222_151725.csv"; q = pd.read_csv(o); v = q.groupby("idx").real_ohm.mean().sort_index().values
x = np.log(np.abs(v[keep])); print("\n22 Dec background against N_norods: scale", round(float(np.exp(np.median(L(n('N_norods')) - x))), 3), "RMS after scale %", round(float(100 * np.std(L(n('N_norods')) - x)), 2))

"""Numbers quoted in the manuscript for the displaced-electrode tank test."""
import pandas as pd, numpy as np; from pathlib import Path
R = Path(__file__).resolve().parents[1] / "results"; p = pd.read_csv(R / "primary.csv"); L = pd.read_csv(R / "per_electrode.csv")
print(p.groupby(["mode", "est", "n"])[["err", "err_visible", "nominal"]].agg(["mean", "min", "max"]).round(2).to_string()); print("min share of draws better", p.groupby(["mode", "est"]).p_better.min().to_string()); print((p.err / p.nominal).groupby([p["mode"], p.est]).max())
q = p[~((p.batch == "A") & (p.state == "E15"))]; print("single without A-E15", q[q.n == 1].groupby(["mode", "est"])[["err", "nominal"]].mean().round(2).to_string())
for g, d in L.groupby("est"):
    s = lambda x, y: (x @ y) / (x @ x); print(g, "slope true", round(s(d.true, d.estimate), 2), "visible", round(s(d.visible, d.estimate), 2), "r true", round(np.corrcoef(d.true, d.estimate)[0, 1], 3), len(d)); e = d[d.state.isin(["E2", "E7", "E11", "E15"])]; print("  single |est| for 3.58", e[e.true.abs() < 4].estimate.abs().agg(["min", "max", "mean"]).round(2).tolist(), "for 5.73", e[e.true.abs() > 4].estimate.abs().agg(["min", "max", "mean"]).round(2).tolist())
print(p[(p["mode"] == "absolute")].groupby(["est", "batch", "state"])[["err", "err_visible", "nominal"]].mean().round(2).to_string())

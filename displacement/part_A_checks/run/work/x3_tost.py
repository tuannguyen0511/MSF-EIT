"""X3: paired bootstrap 90% percentile CI of MSF-FA - B2-FA; TOST margin +-0.02. Fault count 2 is POST HOC."""
from pathlib import Path
import numpy as np, pandas as pd
B = Path(__file__).resolve().parent.parent
SEED, NB, MARGIN = 20261222, 10000, 0.02
e = pd.read_csv(B / "e1/e1_case_means_50dB.csv")
rows = []
for fc in (1, 2):
    for dom in ("F1", "F2"):
        for seed in (42, 43, 44):
            q = e[(e.fault_count == fc) & (e.domain == dom) & (e.seed == seed)]
            assert not q.duplicated(["case_id", "model"]).any() and set(q.n_faults_averaged) == {16 if fc == 1 else 8}
            w = q.pivot(index="case_id", columns="model", values="D_mask")
            assert len(w) == 10000 and not w.isna().any().any()
            d = (w["MSF-FA"] - w["B2-FA"]).to_numpy()
            rng = np.random.default_rng([SEED, fc, int(dom[1]), seed])
            b = np.concatenate([d[rng.integers(0, len(d), (500, len(d)))].mean(1) for _ in range(NB // 500)])
            lo, hi = np.percentile(b, [5, 95]); l95, h95 = np.percentile(b, [2.5, 97.5])
            rows.append(dict(fault_count=fc, status="check" if fc == 1 else "post hoc", domain=dom, seed=seed, n=len(d),
                             mean_MSF_FA=w["MSF-FA"].mean(), mean_B2_FA=w["B2-FA"].mean(), diff=d.mean(), sd_diff=d.std(ddof=1),
                             ci90_lo=lo, ci90_hi=hi, ci95_lo=l95, ci95_hi=h95, equivalent=bool(lo > -MARGIN and hi < MARGIN)))
r = pd.DataFrame(rows); r.to_csv(B / "results/x3_tost.csv", index=False)
print(r.round(5).to_string(index=False))
for dom, exp in (("F1", (-.0033, -.0038, -.0029)), ("F2", (.0082, .0073, .0092))):
    x = r[(r.fault_count == 1) & (r.domain == dom) & (r.seed == 42)].iloc[0]
    dev = [abs(x[c] - v) for c, v in zip(("diff", "ci90_lo", "ci90_hi"), exp)]
    dev95 = [abs(x[c] - v) for c, v in zip(("diff", "ci95_lo", "ci95_hi"), exp)]
    print(f"X3_CHECK_{dom}_seed42 max_dev_90CI={max(dev):.5f} {'PASS' if max(dev) <= 2e-4 else 'FAIL'} (max_dev_if_95CI={max(dev95):.5f})")

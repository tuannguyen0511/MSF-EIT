"""Post hoc sensitivity: planned gaps (3 and 6 mm, 4.3 and 6.4 deg) instead of the stated ones (2 and 5 mm)."""
from pathlib import Path
p = Path(__file__).with_name("analyse_f.py"); src = p.read_text(encoding="utf8"); __file__ = str(p); exec(compile(src[:src.index("rng = np.random.default_rng(20261224)")], "analyse_f", "exec")); r = []
for b in "AB":
    for c, n in (("E2", 1), ("E7", 1), ("E11", 1), ("E15", 1), ("E2_E11", 2), ("all4", 4)):
        for k in ("r1", "r2"):
            t = np.asarray(truth(b, c)); q = np.where(t == 0, 0, np.sign(t) * np.where(abs(t) < 4.5, 4.297, 6.446))
            for e in ("ridge", "model"): x = E(e, f"{b}_bg_{c}_{k}") - E(e, f"{b}_bg_N_{k}"); f = lambda z: np.sqrt((z * z).mean()); r.append((e, n, f(x - t), f(x - q), f(q)))
d = pd.DataFrame(r, columns=["est", "n", "err_stated", "err_planned", "nominal_planned"]); d.to_csv(OUT / "sens_spacing.csv", index=False); print(d.groupby(["est", "n"]).mean().round(2), (d.err_planned < d.nominal_planned).all())

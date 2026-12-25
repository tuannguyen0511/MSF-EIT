"""Summary of tank_results/tank_images.csv"""
import pandas as pd; from pathlib import Path
O = Path(__file__).resolve().parents[1] / "tank_results"; D = pd.read_csv(O / "tank_images.csv"); D["arm"] = D.method + " " + D.angles; V = ["D_mask", "D_half", "pe_mm", "area"]; pd.set_option("display.width", 250, "display.max_columns", 40); L = ["# Part I networks on measured tank frames (post hoc, descriptive)", "", "area: predicted support / true cross-section"]
def add(t, x): L.extend(["", t, "", "```", x.round(3).to_string(), "```"])
M = D[D.seed == "mean"]; f = M[M.exp == "F"]; dsp = f[f.state != "N"]
for n, q in (("no electrode detached", lambda x: x[x.k == 0]), ("one electrode detached (emulated, mean of 16)", lambda x: x[x.k > 0])):
    add(f"T1, {n}: slot rods (N), both rounds", q(f[f.state == "N"]).groupby(["arm", "batch"])[V].mean().unstack()); add(f"T1, {n}: displaced states, both rounds", q(dsp).groupby(["arm", "batch"])[V + ["rel", "corr"]].mean().unstack())
    c = q(dsp).groupby(["batch", "state", "arm"])[["D_mask", "D_half", "pe_mm", "rel"]].mean(); g = lambda a: c.xs(a, level="arm")
    for a, b in (("B2-geo-ref ridge", "B2-nom-ref nominal"), ("B2-geo-ref ridge", "B2-geo-ref nominal"), ("B2-geo-ref stated", "B2-nom-ref nominal"), ("B2-geo-ref ridge", "ZF-ref none"), ("B2-geo-ref ridge", "B2-geo ridge"), ("B2-geo-ref ridge", "MSF-nom nominal"), ("B2-geo ridge", "B2-nom nominal"), ("B2-geo ridge", "B2-geo nominal")): d = g(a) - g(b); add(f"T1, {n}: {a} minus {b}; better in {int((d.D_mask > 0).sum())} of 6 (D_mask), {int((d.pe_mm < 0).sum())} of 6 (position)", d)
b = M[M.exp == "B"]; b = b.assign(det=b.k.map(lambda k: "full" if k == 0 else "detached")); add("T2, fixed slots", b.groupby(["arm", "det", "batch"])[V].mean().unstack([1, 2]))
s = D[(D.seed != "mean") & (D.exp == "F") & (D.state != "N") & (D.k == 0)]; add("T1 by seed, displaced, no electrode detached", s.groupby(["arm", "seed"])[["D_mask", "D_half", "pe_mm"]].mean().unstack())
(O / "SUMMARY_TANK_I.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))

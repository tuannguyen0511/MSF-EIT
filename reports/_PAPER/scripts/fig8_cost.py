"""Fig8: operational cost of handling an arbitrary fault set.

(a) M2: memory of a cache of reduced-Jacobian GN operators that covers every
    fault set up to a given |S| limit (FP64 and FP32), with operator counts.
    The MSF fault input is one 208-entry Boolean mask (reference line).
(b) M1: median end-to-end inference latency at |S| = 0 (200 timed runs after
    50 warm-up, 1 CPU thread), log scale, with the median cold GN re-solve
    time for a new fault set (M2, n = 10) as a reference line.

Sources: reports/_FINAL/EVAL/M/summary/M2_operator_memory.csv,
M2_mask_memory.json, M1_latency.csv, reports/_FINAL/EVAL/M/M2/M2_summary.json.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import paper_common as pc  # noqa: E402

P = pc.paths(pc.parse_root())
pc.apply_style()
mem = pc.read_csv(P["m"] / "summary" / "M2_operator_memory.csv")
lat = pc.read_csv(P["m"] / "summary" / "M1_latency.csv")
mask_p = P["m"] / "summary" / "M2_mask_memory.json"
m2_p = P["m"] / "M2" / "M2_summary.json"
pc.SOURCES.update([mask_p, m2_p])
mask = json.loads(mask_p.read_text())
m2 = json.loads(m2_p.read_text())

fig, (a, b) = plt.subplots(1, 2, figsize=(pc.IEEE_TWO_COL_IN, 2.6), constrained_layout=True,
                           gridspec_kw=dict(width_ratios=[1, 1.15]))
# (a) operator cache memory
mib = 1024 ** 2
a.plot(mem.max_faults, mem.FP64_bytes / mib, color=pc.PALETTE["traditional"], marker="^", ls="-", lw=1.5,
       label="GN operator cache, FP64")
a.plot(mem.max_faults, mem.FP32_bytes / mib, color=pc.PALETTE["traditional"], marker="^", ls="--", mfc="white",
       lw=1.2, label="GN operator cache, FP32")
a.axhline(mask["single_mask_bool_bytes"] / mib, color=pc.PALETTE["proposed"], lw=1.4,
          label="MSF fault input: one 208-entry mask")
for x, y, n in zip(mem.max_faults, mem.FP64_bytes / mib, mem.operator_count):
    a.annotate(f"{n:,}", (x, y), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=6.5)
a.set_yscale("log")
a.set_xticks(mem.max_faults)
a.set_xlabel("Largest fault set covered, |S| limit")
a.set_ylabel("Memory (MiB, log scale)")
a.set_ylim(1e-4, 3e4)
a.grid(axis="y", which="major")
a.legend(loc="center right", fontsize=6.5, handlelength=2.4)
a.text(0.02, 0.97, "labels: number of operators", transform=a.transAxes, fontsize=6.5, va="top")
pc.panel_label(a, "a")

# (b) latency
e2e = lat[lat.boundary == "end_to_end"]
models = ["B0", "B2", "B2-FA", "MSF", "MSF-FA"]
names = {"B0": "GN", "B2": "B2", "B2-FA": "B2-FA", "MSF": "MSF", "MSF-FA": "MSF-FA"}
x = np.arange(len(models))
w = 0.38
gpu = [e2e[(e2e.model == m) & (e2e.device == "cuda:0")].median_seconds.iloc[0] * 1e3 for m in models]
cpu = [e2e[(e2e.model == m) & (e2e.device == "cpu")].median_seconds.iloc[0] * 1e3 for m in models]
b.bar(x - w / 2, gpu, w, color=pc.PALETTE["cost"], edgecolor=pc.PALETTE["text"], lw=0.5, label="GPU (Quadro M6000)")
b.bar(x + w / 2, cpu, w, color="white", edgecolor=pc.PALETTE["cost"], hatch="////", lw=0.8, label="CPU (1 thread)")
t_resolve = m2["median_seconds"] * 1e3
b.axhline(t_resolve, color=pc.PALETTE["traditional"], ls=":", lw=1.2)
b.text(len(models) - 0.55, t_resolve * 1.6,
       f"GN re-solve for a new fault set: {m2['median_seconds']:.1f} s (median, n = {m2['n_random']})",
       ha="right", va="bottom", fontsize=6.5, color=pc.PALETTE["traditional"])
b.set_yscale("log")
b.set_xticks(x)
b.set_xticklabels([names[m] for m in models])
b.set_ylabel("Median end-to-end latency (ms, log scale)")
b.set_ylim(0.1, 3e6)
b.grid(axis="y")
b.legend(loc="upper left", fontsize=6.5, ncol=2)
pc.panel_label(b, "b")

src = pd.concat([mem.assign(panel="a"),
                 pd.DataFrame(dict(panel="b", model=models, gpu_ms=gpu, cpu_ms=cpu,
                                   gn_resolve_ms=m2["median_seconds"] * 1e3))], ignore_index=True)
pc.save_figure(fig, P, "Fig8_cost", src)
print("Fig8 done")

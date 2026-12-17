"""Tab2-Tab5 and TabS (CSV + LaTeX booktabs) from the registered FINAL EVAL outputs.

The only new computation is the POST-HOC lymph CNR / decoy-CNR median [IQR]
(Tab4), pooled over seeds and fault sets per arm x |S|, from
E2/cases/*/rows.csv. Everything else is copied from the aggregate CSVs and
rounded for display only.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd  # noqa: E402

import paper_common as pc  # noqa: E402

P = pc.paths(pc.parse_root())
P["tab"].mkdir(parents=True, exist_ok=True)
ARMS = pc.ARM_ORDER


def data_arm(arm, fc):
    return pc.ALIAS_AT_ZERO.get(arm, arm) if fc == 0 else arm


def f(x, d=3):
    return "" if pd.isna(x) else f"{x:.{d}f}"


def write(df: pd.DataFrame, stem: str, caption: str, note: str = "") -> None:
    df.to_csv(P["tab"] / f"{stem}.csv", index=False)
    cols = "l" * 2 + "r" * (df.shape[1] - 2)
    esc = lambda s: str(s).replace("%", r"\%").replace("&", r"\&").replace("|S|", r"$|S|$").replace("±", r"$\pm$")
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{tab:{stem}}}",
             r"\small", rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             " & ".join(esc(c) for c in df.columns) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(esc(v) for v in r.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines.append(rf"\par\vspace{{2pt}}\footnotesize {esc(note)}")
    lines.append(r"\end{table}")
    (P["tab"] / f"{stem}.tex").write_text("\n".join(lines), encoding="utf-8")
    pc.write_provenance(P, stem)
    pc.SOURCES.clear()


# ---------- Tab2: E1 simulation test ----------
s = pc.read_csv(P["e1"] / "summary.csv")
s = s[(s.analysis == "E1") & (s.view == "noisy") & (s.snr_db == 50)]
sm = pc.read_csv(P["e1"] / "seed_mean_sd.csv")
sm = sm[(sm.analysis == "E1") & (sm.view == "noisy") & (sm.snr_db == 50)]
rows = []
for dom in ("F1", "F2"):
    for fc in (0, 1, 2):
        for arm in ARMS:
            a = data_arm(arm, fc)
            r = s[(s.arm == a) & (s.domain == dom) & (s.fault_count == fc) & ((s.seed == 42) | s.seed.isna())]
            if r.empty:
                continue
            r = r.iloc[0]
            q = sm[(sm.arm == a) & (sm.domain == dom) & (sm.fault_count == fc)]
            seeds = f"{q.iloc[0].D_mask_mean:.3f} ± {q.iloc[0].D_mask_sd:.3f}" if len(q) else "deterministic"
            rows.append({"Domain": dom, "|S|": fc, "Arm": pc.ARM_LABEL[arm],
                         "D_mask [CI95]": f"{r.D_mask:.3f} [{r.D_mask_ci95_low:.3f}, {r.D_mask_ci95_high:.3f}]",
                         "D_imgB [CI95]": f"{r.D_imgB:.3f} [{r.D_imgB_ci95_low:.3f}, {r.D_imgB_ci95_high:.3f}]",
                         "D_half [CI95]": f"{r.D_half:.3f} [{r.D_half_ci95_low:.3f}, {r.D_half_ci95_high:.3f}]",
                         "D_mask seeds 42-44 (mean ± SD)": seeds})
write(pd.DataFrame(rows), "Tab2_E1_simulation",
      "Simulation test (E1, 50 dB, n = 10,000 cases per domain). Seed 42 with case-bootstrap CI95; last column: mean ± SD over seeds 42, 43, 44.",
      "At |S| = 0 the fault-naive arms are the intact models. D_mask is primary.")

# ---------- Tab3: T1-T4 ----------
t = pc.read_csv(P["e1"] / "T1_T4_paired.csv")
t = t[(t.metric == "D_mask") & (t.view == "noisy")]
rows = []
for (claim, dom, fc, arm, comp), g in t.groupby(["claim", "domain", "fault_count", "arm", "comparator"], sort=True):
    p = g[g.seed == 42].iloc[0]
    other = "; ".join(f"{int(x.seed)}: {x.mean_delta:+.4f}" for _, x in g[g.seed != 42].sort_values("seed").iterrows())
    rows.append({"Test": claim, "Domain": dom, "|S|": fc, "Contrast": f"{arm} − {comp}",
                 "Δ seed 42": f"{p.mean_delta:+.4f}",
                 "CI": f"[{p.ci_low:+.4f}, {p.ci_high:+.4f}] ({int(round(p.confidence * 100))}%)",
                 "Criterion": p.criterion, "Met": "" if pd.isna(p.criterion_met) else str(p.criterion_met),
                 "Seeds 43; 44": other})
write(pd.DataFrame(rows), "Tab3_T1_T4",
      "Pre-declared paired tests on D_mask (E1, 50 dB, case bootstrap, 10,000 draws, seed 42).",
      "T3 uses a 90% interval and the ±0.02 TOST margin (fixed after validation, before test). T1 and T4 are descriptive.")

# ---------- Tab4: E2 real data ----------
e2 = pc.read_csv(P["e2"] / "seed_mean_sd.csv")
e2s = pc.read_csv(P["e2"] / "summary.csv")
gn = e2s[e2s.seed.isna()]
case_files = sorted(P["e2cases"].glob("*/rows.csv"))
# Per-case E2 rows are derived from the lymphedema phantom measurements and are
# not distributed publicly. Without them Tab4 is not rebuilt; the registered
# Tab4 output shipped with the tables is kept unchanged.
HAVE_CASES = bool(case_files)
if HAVE_CASES:
    cases = pd.concat([pc.read_csv(p) for p in case_files], ignore_index=True)
    lym = cases[cases.domain == "lymph"]
else:
    print("Tab4 skipped: E2/cases/*/rows.csv not available (lymph-derived, on request).")


def ms(r, m, d=3):
    return f"{r[m + '_mean']:.{d}f} ± {r[m + '_sd']:.{d}f}"


def med_iqr(v):
    v = v.dropna()
    return f"{v.median():.2f} [{v.quantile(0.25):.2f}, {v.quantile(0.75):.2f}]" if len(v) else ""


rows = []
for fc in ((0, 1, 2) if HAVE_CASES else ()):
    for arm in ARMS:
        a = data_arm(arm, fc)
        rec = {"|S|": fc, "Arm": pc.ARM_LABEL[arm]}
        if arm == "B0-rows":
            for dom, key in (("kit4", "KIT4 Dice"), ("deng", "Deng Dice")):
                r = gn[(gn.arm == a) & (gn.domain == dom) & (gn.fault_count == fc)]
                rec[key] = f(r.iloc[0].D_half) if len(r) else ""
            r = gn[(gn.arm == a) & (gn.domain == "lymph") & (gn.fault_count == fc)].iloc[0]
            rec.update({"Hit": f(r.hit), "Decoy Hit": f(r.decoy_hit), "PE (mm)": f(r.pe_mm, 1),
                        "Local Dice": f(r.local_dice)})
        else:
            for dom, key in (("kit4", "KIT4 Dice"), ("deng", "Deng Dice")):
                r = e2[(e2.arm == a) & (e2.domain == dom) & (e2.fault_count == fc)]
                rec[key] = ms(r.iloc[0], "D_half") if len(r) else ""
            r = e2[(e2.arm == a) & (e2.domain == "lymph") & (e2.fault_count == fc)].iloc[0]
            rec.update({"Hit": ms(r, "hit"), "Decoy Hit": ms(r, "decoy_hit"), "PE (mm)": ms(r, "pe_mm", 1),
                        "Local Dice": ms(r, "local_dice")})
        L = lym[(lym.arm == a) & (lym.fault_count == fc)]
        rec["CNR median [IQR]†"] = med_iqr(L.cnr)
        rec["Decoy |CNR| median [IQR]†"] = med_iqr(L.decoy_abs_cnr)
        rows.append(rec)
if HAVE_CASES:
    write(pd.DataFrame(rows), "Tab4_E2_real",
      "Real data with emulated detached electrodes (E2, descriptive). Learned arms: mean ± SD over seeds 42-44; GN is deterministic.",
      "KIT4 22 frames, Deng 79 frames (shared reference, not independent), lymph phantom 23 conditions, 92 targets, 92 decoys. "
      "†POST-HOC: CNR summarized as median [IQR] pooled over seeds and fault sets because means are unstable (near-zero background); means in TabS. No claim rests on CNR.")

# ---------- Tab5: cost ----------
lat = pc.read_csv(P["m"] / "summary" / "M1_latency.csv")
rows = []
for m in ["B0", "B2", "B2-FA", "MSF", "MSF-FA"]:
    rec = {"Model": {"B0": "GN"}.get(m, m)}
    for dev, dn in (("cuda:0", "GPU"), ("cpu", "CPU")):
        for b, bn in (("device", "device"), ("end_to_end", "end-to-end")):
            r = lat[(lat.model == m) & (lat.device == dev) & (lat.boundary == b)].iloc[0]
            rec[f"{dn} {bn} (ms)"] = f"{r.median_seconds * 1e3:.2f} [{r.iqr_seconds * 1e3:.2f}]"
    rows.append(rec)
write(pd.DataFrame(rows), "Tab5a_M1_latency",
      "Inference latency at |S| = 0, median [IQR] in ms (50 warm-up, 200 timed runs; GPU Quadro M6000, CPU Xeon E5-2680 v4, 1 thread).")
mem = pc.read_csv(P["m"] / "summary" / "M2_operator_memory.csv")
m2p = P["m"] / "M2" / "M2_summary.json"
mkp = P["m"] / "summary" / "M2_mask_memory.json"
pc.SOURCES.update([m2p, mkp])
m2 = json.loads(m2p.read_text())
mk = json.loads(mkp.read_text())
rows = [{"|S| limit": int(r.max_faults), "GN operators": int(r.operator_count),
         "FP64 (MiB)": f"{r.FP64_MiB:.1f}", "FP32 (MiB)": f"{r.FP32_MiB:.1f}"} for _, r in mem.iterrows()]
write(pd.DataFrame(rows), "Tab5b_M2_fault_handling",
      f"Fault handling cost. GN: cache of reduced-Jacobian operators for every fault set up to the |S| limit. "
      f"A new fault set without a cache needs one EIDORS re-solve: median {m2['median_seconds']:.1f} s [IQR {m2['iqr_seconds']:.2f} s], n = {m2['n_random']}. "
      f"MSF-FA needs one Boolean mask of {mk['single_mask_bool_bytes']} entries.")

# ---------- TabS ----------
rows = []
for fc in (0, 1, 2):
    for arm in ARMS:
        a = data_arm(arm, fc)
        if arm == "B0-rows":
            r = gn[(gn.arm == a) & (gn.domain == "lymph") & (gn.fault_count == fc)].iloc[0]
            rows.append({"|S|": fc, "Arm": pc.ARM_LABEL[arm], "CNR mean": f(r.cnr, 2), "Decoy |CNR| mean": f(r.decoy_abs_cnr, 2)})
        else:
            r = e2[(e2.arm == a) & (e2.domain == "lymph") & (e2.fault_count == fc)].iloc[0]
            rows.append({"|S|": fc, "Arm": pc.ARM_LABEL[arm], "CNR mean": ms(r, "cnr", 2),
                         "Decoy |CNR| mean": ms(r, "decoy_abs_cnr", 2)})
write(pd.DataFrame(rows), "TabS1_lymph_CNR_means",
      "Lymph CNR as pre-declared (mean; ± SD over seed means for learned arms). Unstable for the B2 family under faults; see Tab4.")
m3 = pc.read_csv(P["e1"] / "M3_snr.csv")
m3 = m3[m3.seed == 42]
rows = []
for dom in ("F1", "F2"):
    for fc in (0, 1):
        for arm in ["B2-zero", "MSF-intact", "B2-FA", "MSF-FA"]:
            a = data_arm(arm, fc)
            d = m3[(m3.arm == a) & (m3.domain == dom) & (m3.fault_count == fc)].set_index("snr_db")
            rows.append({"Domain": dom, "|S|": fc, "Arm": pc.ARM_LABEL[arm],
                         **{f"{db} dB": f(d.loc[db].D_mask) for db in (40, 50, 60, 70)}})
write(pd.DataFrame(rows), "TabS2_M3_snr", "M3: D_mask vs SNR, seed 42 (50 dB = E1).")
m4 = pc.read_csv(P["e1"] / "M4_electrode_curves.csv")
g = m4.groupby(["domain", "arm", "electrode_1based"]).D_mask.mean().reset_index()
rows = [{"Domain": d, "Arm": pc.ARM_LABEL[a], "min over electrodes": f(x.D_mask.min()),
         "max over electrodes": f(x.D_mask.max()), "range": f(x.D_mask.max() - x.D_mask.min())}
        for (d, a), x in g.groupby(["domain", "arm"])]
write(pd.DataFrame(rows), "TabS3_M4_position", "M4: spread of D_mask over the 16 single-fault positions (seed mean).")
m5 = pc.read_csv(P["e2"] / "M5_option_A_pooled.csv")
m5.to_csv(P["tab"] / "TabS4_M5_full.csv", index=False)
pc.write_provenance(P, "TabS4_M5_full")
print("tables done")

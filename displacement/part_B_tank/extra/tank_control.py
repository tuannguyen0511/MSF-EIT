"""POST HOC control for the tank: is physical-vs-emulated image disagreement larger than drift under the SAME mask?
detach: physical(det) vs emulated(full), for the full frames before and after. drift: emulated(full before) vs emulated(full after).
noise : emulated from sweeps 1-5 vs sweeps 6-10 of the full frame before."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(H / "runtime"))
from msf_runtime import Runtime
X = {}
for js in sorted((H / "data/MSF_thucnghiem_bosung").glob("*.json")):
    d = pd.read_csv(H / "data/MSF_thucnghiem_bosung" / ("_".join(js.stem.split("_")[:3]) + ".csv"))
    d = d[d.touches_drive == 0].sort_values(["sweep", "idx"]); X[js.stem.split("_", 3)[3][3:]] = -d.real_ohm.to_numpy().reshape(10, 208)
assert len(X) == 15
rt = Runtime(H / "checkpoints"); disk = rt.disk; old = np.load(H / "out/tank_images.npz")
ref = {"P3": X["bg_full"].mean(0), "P1": X["bg_full_end"].mean(0)}
DET = {"det5": ((4,), "full_a", "full_b"), "det13": ((12,), "full_b", "full_c"), "det5_13": ((4, 12), "full_b", "full_c")}
rows, sig, par = [], [], 0
for p in ("P3", "P1"):
    for det, (S, b, a) in DET.items():
        keep = ~rt.bad_mask(S); f = X[f"{p}_{b}"].mean(0) - ref[p]
        sig.append(dict(pos=p, det=det, signal_norm_kept_pct=100 * np.linalg.norm(f[keep]) / np.linalg.norm(f),
                        kept_signal_rel_ref_pct=100 * np.linalg.norm(f[keep]) / np.linalg.norm(ref[p][keep]),
                        detach_change_rel_signal_pct=100 * np.linalg.norm((X[f"{p}_{det}"].mean(0) - X[f"{p}_{b}"].mean(0))[keep]) / np.linalg.norm(f[keep]),
                        drift_rel_signal_pct=100 * np.linalg.norm((X[f"{p}_{a}"].mean(0) - X[f"{p}_{b}"].mean(0))[keep]) / np.linalg.norm(f[keep])))
        for m, s in [("GN", None)] + [(m, s) for m in ("B2-FA", "MSF-FA") for s in (42, 43, 44)]:
            I = lambda fr: rt.predict(m, s or 42, fr - ref[p], ref[p], S)[0]
            ph, eb, ea = I(X[f"{p}_{det}"].mean(0)), I(X[f"{p}_{b}"].mean(0)), I(X[f"{p}_{a}"].mean(0))
            h1, h2 = I(X[f"{p}_{b}"][:5].mean(0)), I(X[f"{p}_{b}"][5:].mean(0))
            par = max(par, np.abs(ph - old[f"{p}__{det}_physical__{m}__{s}"]).max())
            for kind, u, v in (("detach_vs_before", ph, eb), ("detach_vs_after", ph, ea), ("drift_same_mask", ea, eb), ("noise_half_sweeps", h1, h2)):
                rows.append(dict(pos=p, det=det, model=m, seed=s or 0, kind=kind, corr=np.corrcoef(u[disk], v[disk])[0, 1], rel_l2=np.linalg.norm((u - v)[disk]) / np.linalg.norm(v[disk])))
print("PARITY with tank_images.npz max abs diff", par)
d = pd.DataFrame(rows); d.to_csv(H / "out_extra/tank_same_mask_control.csv", index=False); sg = pd.DataFrame(sig); sg.to_csv(H / "out_extra/tank_signal_kept.csv", index=False)
print(sg.round(2).to_string(index=False))
for v in ("corr", "rel_l2"): print(v, "seed mean [min over seeds in csv]"); print(d.pivot_table(index=["pos", "det", "model"], columns="kind", values=v, sort=False).round(3).to_string())
print("TANK_CONTROL=DONE")

"""Saline-tank detachment experiment: voltage-level and image-level analysis.

Data: data/MSF_thucnghiem_bosung/ (15 states, 50 kHz, 10 sweeps each, 300 mVpp, RTIA 1 kOhm).
Tank diameter 160 mm (R = 80 mm); copper cylinder d = 20 mm at 45 mm (P3) or 65 mm (P1) from the
centre, towards E5 (right side). Detachment = alligator clip removed from the electrode (open lead,
electrode still in the saline).

Conventions (verified on the recorded files):
  - rows with touches_drive == 0, sorted by idx, give the 208 channels in the model protocol order;
  - v = -Re(Z): the tank drive polarity is opposite to the simulation (corr -0.999 with v_hom);
  - electrodes in the files are 0-based (X4 = E5, X12 = E13).
Outputs: out/*.csv, out/*.npz, out/fig_tank_images.(pdf|png), out/fig_tank_voltage.(pdf|png).
Run: python run_tank.py [--seeds 42 43 44] [--device cpu]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H / "runtime"))
from msf_runtime import Runtime  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
ap.add_argument("--device", default="cpu")
args = ap.parse_args()
DATA = H / "data" / "MSF_thucnghiem_bosung"
OUT = H / "out"
OUT.mkdir(exist_ok=True)
R_TANK, R_OBJ = 80.0, 10.0
POS = {"P3": 45.0, "P1": 65.0}

# ---------------------------------------------------------------- load states
states, meta = {}, None
for js in sorted(DATA.glob("*.json")):
    tag = js.stem.split("_", 3)[3]                     # e.g. 03_P3_det5
    csv = DATA / ("_".join(js.stem.split("_")[:3]) + ".csv")
    m = json.loads(js.read_text(encoding="utf-8"))
    assert m["freqs_khz"] == [50] and m["amp"] == 300 and m["rtia"] == 1000, f"SETTINGS {tag}"
    d = pd.read_csv(csv)
    sw = [g.sort_values("idx") for _, g in d.groupby("sweep")]
    assert len(sw) == 10 and all(len(g) == 256 for g in sw), f"SWEEPS {tag}"
    if meta is None:
        meta = sw[0]
    ok = meta.touches_drive.values == 0
    X = -np.stack([g.real_ohm.values[ok] for g in sw])      # 10 x 208
    states[tag[3:]] = X                                       # key without the number, e.g. P3_det5
assert len(states) == 15, "STATE_COUNT"
mean = {k: v.mean(0) for k, v in states.items()}
DET = {"det5": (4,), "det13": (12,), "det5_13": (4, 12)}


def label(k):
    return k.split("_", 1)[1] if k.startswith("P") else k


# ---------------------------------------------------------------- voltage level
rt = Runtime(H / "checkpoints", device=args.device)
rows = []


def rel(a, b, keep):
    return float(np.linalg.norm((a - b)[keep]) / np.linalg.norm(b[keep]))


allc = np.ones(208, bool)
for p in ("P3", "P1"):
    rows.append(dict(kind="object", a=f"{p}_full_a", b="bg_full", n=208, rel_pct=100 * rel(mean[f"{p}_full_a"], mean["bg_full"], allc)))
    for a, b in (("full_b", "full_a"), ("full_c", "full_b")):
        rows.append(dict(kind="drift", a=f"{p}_{a}", b=f"{p}_{b}", n=208, rel_pct=100 * rel(mean[f"{p}_{a}"], mean[f"{p}_{b}"], allc)))
    for det, refs in (("det5", ("full_a", "full_b")), ("det13", ("full_b", "full_c")), ("det5_13", ("full_b", "full_c"))):
        keep = ~rt.bad_mask(DET[det])
        for r in refs:
            rows.append(dict(kind="detach", a=f"{p}_{det}", b=f"{p}_{r}", n=int(keep.sum()), rel_pct=100 * rel(mean[f"{p}_{det}"], mean[f"{p}_{r}"], keep)))
rows.append(dict(kind="drift", a="bg_full_end", b="bg_full", n=208, rel_pct=100 * rel(mean["bg_full_end"], mean["bg_full"], allc)))
keep = ~rt.bad_mask((4,))
rows.append(dict(kind="detach", a="bg_det5", b="bg_full_end", n=int(keep.sum()), rel_pct=100 * rel(mean["bg_det5"], mean["bg_full_end"], keep)))
sd = np.sqrt(np.mean([states[k].std(0, ddof=1) ** 2 for k in states if "det" not in k], 0))
snr = 20 * np.log10(np.linalg.norm(mean["bg_full"]) / np.sqrt(np.sum(sd ** 2)))
vt = pd.DataFrame(rows)
vt.to_csv(OUT / "tank_voltage_level.csv", index=False)
print(vt.round(3).to_string(index=False))
print(f"FRAME_SNR_REPEATS_dB={snr:.1f}")

# ---------------------------------------------------------------- image level
n = 64
xy = (np.arange(n) + 0.5) * 2 / n - 1
X, Y = np.meshgrid(xy, xy[::-1])
disk = X ** 2 + Y ** 2 <= 1


def gt(p):
    return disk & ((X - POS[p] / R_TANK) ** 2 + Y ** 2 <= (R_OBJ / R_TANK) ** 2)


def dice(a, b):
    s = a.sum() + b.sum()
    return 2 * np.count_nonzero(a & b) / s if s else 1.0


def metrics(im, sup, p):
    g = gt(p)
    a = np.where(disk, np.abs(im), 0.0)
    half = a >= 0.5 * a.max()
    w = np.where(half, a, 0.0)
    cx, cy = (w * X).sum() / w.sum(), (w * Y).sum() / w.sum()
    out = dict(D_half=dice(half & disk, g), pe_mm=R_TANK * float(np.hypot(cx - POS[p] / R_TANK, cy)),
               angle_deg=float(np.degrees(np.arctan2(cy, cx))))
    out["D_mask"] = dice((1 / (1 + np.exp(-sup)) > 0.5) & disk, g) if sup is not None else dice((a > 0.05) & disk, g)
    return out


ref_for = {"P3": "bg_full", "P1": "bg_full_end"}
models = [("GN", None)] + [(m, s) for m in ("B2-FA", "MSF-FA") for s in args.seeds]
img_rows, images = [], {}
for p in ("P3", "P1"):
    ref = mean[ref_for[p]]
    jobs = [("full_a", "full_a", ()), ("full_b", "full_b", ()), ("full_c", "full_c", ())]
    for det, near in (("det5", "full_a"), ("det13", "full_b"), ("det5_13", "full_c")):
        jobs += [(f"{det}_physical", det, DET[det]), (f"{det}_emulated", near, DET[det])]
    for model, seed in models:
        for name, src, S in jobs:
            raw = mean[f"{p}_{src}"] - ref
            im, sup, g = rt.predict(model, seed if seed else 42, raw, ref, S)
            images[f"{p}|{name}|{model}|{seed}"] = im
            img_rows.append(dict(pos=p, state=name, model=model, seed=seed, fault=str(S), gain=g, **metrics(im, sup, p)))
        for det in DET:
            a, b = images[f"{p}|{det}_physical|{model}|{seed}"], images[f"{p}|{det}_emulated|{model}|{seed}"]
            img_rows.append(dict(pos=p, state=f"{det}_phys_vs_emul", model=model, seed=seed,
                                 rel_l2=float(np.linalg.norm((a - b)[disk]) / np.linalg.norm(b[disk])),
                                 corr=float(np.corrcoef(a[disk], b[disk])[0, 1])))
        for a, b in (("full_b", "full_a"), ("full_c", "full_b")):
            A, B = images[f"{p}|{a}|{model}|{seed}"], images[f"{p}|{b}|{model}|{seed}"]
            img_rows.append(dict(pos=p, state=f"drift_{a}_vs_{b}", model=model, seed=seed,
                                 rel_l2=float(np.linalg.norm((A - B)[disk]) / np.linalg.norm(B[disk])),
                                 corr=float(np.corrcoef(A[disk], B[disk])[0, 1])))
it = pd.DataFrame(img_rows)
it.to_csv(OUT / "tank_image_level.csv", index=False)
np.savez_compressed(OUT / "tank_images.npz", **{k.replace("|", "__"): v for k, v in images.items()})
chk = it[(it.state == "full_a") & (it.model == "GN")]
print("ORIENTATION_CHECK object angle (deg, expected near 0 = E5 side):", chk[["pos", "angle_deg"]].round(1).to_dict("records"))
print("TANK_RUN=DONE")

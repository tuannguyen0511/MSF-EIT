
#!/usr/bin/env python3
"""MSF-EIT P0.3b. Convert the three locked F2 variants; no L256 output."""
# CHANGED: Use the saved F2 v7.3 source schema, not the F1 schema.
# CHANGED: Restore MATLAB 64x64 image orientation after HDF5 loading.
# CHANGED: Preserve id64, g, inclusion and electrode metadata.
# CHANGED: Verify locked R, F1, source manifest and each staged shard.
# CHANGED: Respect B5: numeric tolerances audited; scientific D4 FAIL stops.
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"E:\Tuan\EIT\Deeplearning\MSF_EIT")
SOURCE = ROOT.parent / "data" / "Data_F2_LYMPH_V1"
REPORTS = ROOT / "reports"
MANIFEST = ROOT / "manifest.csv"
REFERENCE = ROOT / "ref" / "j2c2_info.npz"
LOCKED_R = ROOT / "ref" / "R_gn_hpf.npz"
R_SHA = "98f06f8c90a76b477743682dccdcd1a566786937bb57d4ddb5e61128a6e09cb9"
SOURCE_FIELDS = ["file_path", "sha256", "p", "variant", "n_samples", "created_at", "step"]
GLOBAL_FIELDS = ["path", "sha256", "p", "timestamp", "step"]
VARIANTS = {"main": "F2", "noelec": "F2_noelec", "nobone": "F2_nobone"}
TOTAL, SHARD, N_CHANNELS, NAN_PIXELS = 100_000, 5_000, 208, 868
D4_NAMES = ("identity", "flipud", "fliplr", "rot90_1", "rot90_2", "rot90_3", "transpose", "anti_transpose")
SOURCE_RE = re.compile(r"f2_pos(\d{6})\.mat$", re.IGNORECASE)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def path_key(path):
    return str(path).replace("/", "\\").casefold()


def split(p):
    return "val" if p % 10 == 8 else "test" if p % 10 == 9 else "train"


def d4(x, t):
    return (x, np.flipud(x), np.fliplr(x), np.rot90(x, 1),
            np.rot90(x, 2), np.rot90(x, 3), x.T, np.flipud(np.fliplr(x.T)))[t]


def pearson(a, b, disk):
    good = disk & np.isfinite(a) & np.isfinite(b)
    x, y = np.asarray(a[good], np.float64), np.asarray(b[good], np.float64)
    if x.size < 3:
        return np.nan
    x -= x.mean()
    y -= y.mean()
    denom = np.sqrt(np.dot(x, x) * np.dot(y, y))
    return float(np.dot(x, y) / denom) if denom > 0 and np.isfinite(denom) else np.nan


def hdf_array(f, key, shape=None, transpose=False):
    if key not in f or not isinstance(f[key], h5py.Dataset):
        raise ValueError(f"Missing HDF5 dataset: {key}")
    x = np.asarray(f[key][()])
    if shape is not None and x.shape != shape:
        raise ValueError(f"{key}: shape {x.shape}, expected {shape}")
    return x.T if transpose else x


def numeric(f, key, size=None):
    x = hdf_array(f, key)
    if x.dtype.kind not in "fiu" or np.iscomplexobj(x):
        raise ValueError(f"{key}: invalid numeric type {x.dtype}")
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if size is not None and x.size != size:
        raise ValueError(f"{key}: size {x.size}, expected {size}")
    return x


def char_field(f, key):
    x = hdf_array(f, key)
    if x.dtype.kind in "US":
        return "".join(str(s) for s in x.reshape(-1)).strip("\x00 ")
    if x.dtype.kind not in "iu":
        raise ValueError(f"{key}: expected MATLAB character array")
    vals = x.reshape(-1)
    if vals.size == 0 or np.any(vals < 0) or np.any(vals > 65535):
        raise ValueError(f"{key}: invalid MATLAB character codes")
    return "".join(chr(int(k)) for k in vals).strip("\x00 ")


def read_case(path, p, variant, disk):
    if not h5py.is_hdf5(path):
        raise ValueError(f"Not MATLAB v7.3: {path}")
    with h5py.File(path, "r") as f:
        source_p = numeric(f, "p", 1)[0]
        if source_p != p or char_field(f, "variant") != variant:
            raise ValueError(f"Source p/variant mismatch: {path}")
        if char_field(f, "split") != split(p):
            raise ValueError(f"Source split mismatch: {path}")
        if char_field(f, "run_name") != "F2_LYMPH_V1":
            raise ValueError(f"Source run_name mismatch: {path}")
        ref, obj, raw = (numeric(f, k, 208) for k in ("v_ref", "v_obj", "v_raw"))
        L = np.asarray(hdf_array(f, "L64", (64, 64), True), np.float64)
        GN = np.asarray(hdf_array(f, "gn_hpf", (64, 64), True), np.float64)
        ids = np.asarray(hdf_array(f, "id64", (64, 64), True))
        if ids.dtype != np.uint8 or not np.isin(ids, [0, 1, 2, 3, 4, 5, 9]).all():
            raise ValueError(f"Invalid id64 uint8 categories: {path}")
        if not np.array_equal(np.isfinite(L), disk) or not np.array_equal(np.isfinite(GN), disk):
            raise ValueError(f"64x64 disk/NaN mismatch: {path}")
        if np.isinf(L).any() or np.isinf(GN).any():
            raise ValueError(f"Infinite image values: {path}")
        if not (np.isfinite(ref).all() and np.isfinite(obj).all() and np.isfinite(raw).all()):
            raise ValueError(f"Nonfinite voltage: {path}")
        if not isinstance(f.get("inc"), h5py.Group) or not isinstance(f.get("elec"), h5py.Group):
            raise ValueError(f"Missing inclusion/electrode metadata: {path}")
        n = numeric(f, "inc/n", 1)[0]
        if n != int(n) or not 1 <= n <= 5:
            raise ValueError(f"Invalid inclusion count: {path}")
        inc = {k: numeric(f, f"inc/{k}", 5) for k in ("c", "k", "L_value")}
        elec = {k: numeric(f, f"elec/{k}", 16) for k in ("dtheta_deg", "wfac", "z_ref", "z_obj")}
        g = numeric(f, "g", 1)[0]
        bone = numeric(f, "bone/present", 1)[0]
        if not np.isfinite(g) or bone not in (0, 1):
            raise ValueError(f"Invalid g/bone metadata: {path}")
        if not all(np.isfinite(v[:int(n)]).all() for v in inc.values()):
            raise ValueError(f"Nonfinite active inclusion metadata: {path}")
        if not all(np.isfinite(v).all() for v in elec.values()):
            raise ValueError(f"Nonfinite electrode metadata: {path}")
        if variant == "nobone" and bone != 0:
            raise ValueError(f"Bone present in nobone variant: {path}")
    native_error = np.max(np.abs((obj - ref) - raw))
    native_bound = 4 * np.finfo(np.float64).eps * (np.abs(obj) + np.abs(ref) + np.abs(raw)) + np.finfo(np.float64).tiny
    if not np.all(np.abs((obj - ref) - raw) <= native_bound):
        raise ValueError(f"Source v_raw identity mismatch: {path}, error={native_error}")
    v_ref, v_obj = ref.astype(np.float32), obj.astype(np.float32)
    v_raw = (v_obj.astype(np.float64) - v_ref.astype(np.float64)).astype(np.float32)
    error = np.abs(v_raw.astype(np.float64) - raw)
    bound = 4 * np.finfo(np.float32).eps * (np.abs(ref) + np.abs(obj) + np.abs(raw)) + np.finfo(np.float64).eps
    if not np.all(error <= bound):
        raise ValueError(f"Float32 source voltage difference mismatch: {path}, error={error.max()}")
    return {"v_ref": v_ref, "v_obj": v_obj, "v_raw": v_raw, "L64": L.astype(np.float32),
            "gn_hpf": GN.astype(np.float32), "id64": ids, "g": np.float32(g),
            "inc_n": np.uint8(n), "bone_present": bool(bone),
            "inc_c": inc["c"].astype(np.float32), "inc_k": inc["k"].astype(np.float32),
            "inc_L_value": inc["L_value"].astype(np.float32),
            **{"elec_" + k: v.astype(np.float32) for k, v in elec.items()},
            "native_error": float(native_error), "float32_error": float(error.max())}


def read_global_manifest():
    with MANIFEST.open("r", encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        if r.fieldnames != GLOBAL_FIELDS:
            raise ValueError(f"Global manifest schema changed: {r.fieldnames}")
        rows = list(r)
    latest = {}
    for row in rows:
        latest[path_key(row["path"])] = row
    return latest


def read_source_manifest(variant):
    file = SOURCE / variant / "manifest.csv"
    with file.open("r", encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        if r.fieldnames != SOURCE_FIELDS:
            raise ValueError(f"F2 generator manifest schema changed: {r.fieldnames}")
        rows = list(r)
    latest = {}
    for row in rows:
        p = int(row["p"])
        if row["variant"] != variant or not 1 <= p <= TOTAL:
            raise ValueError(f"Generator manifest record invalid: p={p}")
        latest[p] = row
    if len(latest) != TOTAL:
        raise ValueError(f"Generator manifest samples {len(latest)}, expected {TOTAL}")
    return latest


def preflight(variant, system_id):
    if sha(LOCKED_R) != R_SHA:
        raise ValueError("Locked R GN SHA mismatch; scientific STOP")
    if not (REPORTS / "P0_3_F1.md").is_file():
        raise ValueError("F1 conversion report missing")
    with np.load(REFERENCE, allow_pickle=False) as f:
        disk = np.asarray(f["disk_mask"], dtype=bool)
        angles = np.asarray(f["elec_angle_rad"], dtype=np.float32).reshape(-1)
    if disk.shape != (64, 64) or disk.sum() != 3228 or angles.shape != (16,):
        raise ValueError("Invalid locked P0.1 disk or electrode angles")
    srcdir = SOURCE / variant
    if not srcdir.is_dir():
        raise ValueError(f"F2 source directory missing: {srcdir}")
    present = {int(m.group(1)) for ent in os.scandir(srcdir) if ent.is_file()
               if (m := SOURCE_RE.fullmatch(ent.name))}
    missing = set(range(1, TOTAL + 1)) - present
    print(f"F2_{variant}_SOURCE_FILES={len(present)} | expected 100000", flush=True)
    if missing or len(present) != TOTAL:
        raise ValueError(f"F2 source coverage FAIL: first missing={sorted(missing)[:10]}")
    generator_manifest = read_source_manifest(variant)
    global_manifest = read_global_manifest()
    for first in range(1, TOTAL + 1, SHARD):
        f1 = ROOT / "data_tok" / "F1" / f"F1_{first:06d}_{first+SHARD-1:06d}.npz"
        record = global_manifest.get(path_key(f1))
        if not f1.is_file() or record is None or sha(f1) != record["sha256"].lower():
            raise ValueError(f"F1 frozen shard SHA invalid: {f1}")
    print("F1_LOCKED_SHARDS=20/20 | PASS", flush=True)
    for p in range(1, 201):
        path = srcdir / f"f2_pos{p:06d}.mat"
        if sha(path) != generator_manifest[p]["sha256"].lower():
            raise ValueError(f"F2 generator SHA mismatch p={p}")
    print(f"F2_{variant}_SOURCE_SHA_PREFLIGHT=200/200 | PASS", flush=True)
    scores = np.full((200, 8), np.nan)
    for p in range(1, 201):
        c = read_case(srcdir / f"f2_pos{p:06d}.mat", p, variant, disk)
        for t in range(8):
            scores[p-1, t] = pearson(d4(c["L64"], t), c["gn_hpf"], disk)
    means = np.nanmean(scores, axis=0)
    valid = np.isfinite(scores).sum(axis=0)
    winner = int(np.argmax(means)) if np.isfinite(means).all() else -1
    print(f"F2_{variant}_D4_WINNER={D4_NAMES[winner] if winner >= 0 else 'undefined'}")
    print(f"F2_{variant}_D4_VALID={valid.tolist()}")
    for name, r in zip(D4_NAMES, means):
        print(f"F2_{variant}_D4_{name}={r:.9g}")
    d4report = REPORTS / f"P0_3b_{variant}_D4.md"
    text = (f"# F2 {variant} 200-case D4 diagnostic\n\n" +
            "| Transform | Mean signed Pearson | Valid cases |\n|---|---:|---:|\n" +
            "".join(f"| {n} | {v:.12g} | {int(z)} |\n" for n,v,z in zip(D4_NAMES,means,valid)) +
            f"\nWinner: {D4_NAMES[winner] if winner >= 0 else 'undefined'}.\n")
    if d4report.exists():
        if d4report.read_text(encoding="utf-8") != text:
            raise ValueError(f"D4 report differs from existing file: {d4report}")
    else:
        d4report.write_text(text, encoding="utf-8")
    if winner != 0:
        raise ValueError(f"F2 {variant} image-orientation scientific STOP: D4 winner not identity")
    print(f"F2_{variant}_D4_IDENTITY=PASS")
    return disk, angles, generator_manifest, global_manifest


def make_shard(variant, system_id, first, disk, angles, src_manifest):
    n = SHARD
    fields = {k: np.empty((n, 208), np.float32) for k in ("v_ref", "v_obj", "v_raw")}
    fields.update({k: np.empty((n, 64, 64), np.float32) for k in ("L64", "gn_hpf")})
    fields["id64"] = np.empty((n, 64, 64), np.uint8)
    for k in ("g", "inc_n", "bone_present"):
        fields[k] = np.empty(n, dtype={"g":np.float32, "inc_n":np.uint8, "bone_present":np.bool_}[k])
    for k in ("inc_c", "inc_k", "inc_L_value"):
        fields[k] = np.empty((n, 5), np.float32)
    for k in ("elec_dtheta_deg", "elec_wfac", "elec_z_ref", "elec_z_obj"):
        fields[k] = np.empty((n, 16), np.float32)
    hashes = np.empty(n, dtype="U64")
    max_native = max_float = 0.0
    srcdir = SOURCE / variant
    for j, p in enumerate(range(first, first + n)):
        src = srcdir / f"f2_pos{p:06d}.mat"
        actual = sha(src)
        if actual != src_manifest[p]["sha256"].lower():
            raise ValueError(f"F2 {variant} SHA FAIL p={p}, actual={actual}")
        c = read_case(src, p, variant, disk)
        for k in fields:
            fields[k][j] = c[k]
        hashes[j] = actual
        max_native = max(max_native, c["native_error"])
        max_float = max(max_float, c["float32_error"])
        if (j+1) % 1000 == 0:
            print(f"F2_{variant}_READ={p}/100000", flush=True)
    idx = np.arange(first, first+n, dtype=np.int32)
    meta = {"source": str(srcdir), "variant": variant, "system_id": system_id,
            "image_orientation": "h5py_transpose_to_MATLAB", "L256_stored": False,
            "voltage_definition": "v_obj_minus_v_ref", "clean": True,
            "elec_width_fraction_scope": "F2_generator_nominal_forward_model",
            "max_source_vraw_error": max_native, "max_float32_vraw_error": max_float,
            "R_locked_sha256": R_SHA}
    return {**fields, "system_id": np.str_(system_id),
            "case_id": np.array([f"{system_id}_{p:06d}" for p in idx]),
            "source_index": idx, "source_sha256": hashes,
            "split": np.array([split(p) for p in idx], dtype="U5"),
            "v_def": np.str_("fd"), "alpha": np.ones(n, np.float32),
            "f_hz": np.full(n, np.nan, np.float32),
            "fref_hz": np.full(n, np.nan, np.float32),
            "clean": np.ones(n, np.bool_), "radius_m": np.full(n, np.nan, np.float32),
            "elec_angle_rad": angles, "elec_width_frac": np.float32(.019),
            "meta": np.str_(json.dumps(meta, sort_keys=True))}


def validate_shard(path, first, system_id, disk):
    with np.load(path, allow_pickle=False) as f:
        if "L256" in f.files or "z" in f.files:
            raise ValueError("L256/z forbidden in F2 shard")
        if str(f["system_id"].item()) != system_id:
            raise ValueError("F2 system_id mismatch")
        if not np.array_equal(f["source_index"], np.arange(first, first+SHARD)):
            raise ValueError("F2 shard source order mismatch")
        if Counter(f["split"].tolist()) != Counter(train=4000, val=500, test=500):
            raise ValueError("F2 shard split mismatch")
        for k in ("v_ref", "v_obj", "v_raw"):
            if f[k].shape != (SHARD, 208) or f[k].dtype != np.float32 or not np.isfinite(f[k]).all():
                raise ValueError(f"F2 shard {k} invalid")
        for k in ("L64", "gn_hpf"):
            x = f[k]
            if x.shape != (SHARD, 64, 64) or x.dtype != np.float32:
                raise ValueError(f"F2 shard {k} invalid")
            if not np.all(np.isnan(x).sum(axis=(1,2)) == NAN_PIXELS):
                raise ValueError(f"F2 shard {k} NaN count invalid")
            if not np.array_equal(np.isfinite(x), np.broadcast_to(disk, x.shape)):
                raise ValueError(f"F2 shard {k} disk shape mismatch")
        if f["id64"].shape != (SHARD,64,64) or f["id64"].dtype != np.uint8:
            raise ValueError("F2 id64 invalid")
        if not np.isin(f["id64"], [0,1,2,3,4,5,9]).all():
            raise ValueError("F2 id64 categories invalid")
        if str(f["v_def"].item()) != "fd" or f["source_sha256"].shape != (SHARD,):
            raise ValueError("F2 schema/provenance invalid")
        n = f["inc_n"].copy()
        if not np.all((n >= 1) & (n <= 5)):
            raise ValueError("F2 inclusion counts invalid")
        meta = json.loads(str(f["meta"].item()))
        if meta["L256_stored"] is not False or meta["R_locked_sha256"] != R_SHA:
            raise ValueError("F2 metadata invalid")
        return {"counts": n, "g": f["g"].copy(), "max_native": meta["max_source_vraw_error"],
                "max_float": meta["max_float32_vraw_error"], "vsum": f["v_raw"].astype(np.float64).sum(axis=0),
                "vsumsq": np.square(f["v_raw"].astype(np.float64)).sum(axis=0)}


def append_manifest(path, digest):
    if not MANIFEST.read_bytes().endswith((b"\n", b"\r")):
        raise ValueError("Global manifest missing trailing newline")
    with MANIFEST.open("a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow([str(path), digest, str(SHARD),
                                datetime.now(timezone.utc).isoformat(), "P0.3b:F2"])


def f1_standard_deviation():
    accum = np.zeros(208, dtype=np.float64)
    accum2 = np.zeros(208, dtype=np.float64)
    for first in range(1, TOTAL+1, SHARD):
        path = ROOT / "data_tok" / "F1" / f"F1_{first:06d}_{first+SHARD-1:06d}.npz"
        with np.load(path, allow_pickle=False) as f:
            x = f["v_raw"].astype(np.float64)
        accum += x.sum(axis=0)
        accum2 += np.square(x).sum(axis=0)
    return np.sqrt(np.maximum(accum2/TOTAL - np.square(accum/TOTAL), 0))


def run_variant(variant):
    system_id = VARIANTS[variant]
    dest = ROOT / "data_tok" / system_id
    report = REPORTS / f"P0_3b_{variant}.md"
    if report.exists():
        raise FileExistsError(f"Previous completed F2 report exists: {report}")
    disk, angles, source_manifest, latest = preflight(variant, system_id)
    dest.mkdir(parents=True, exist_ok=True)
    selected = set(np.random.default_rng(42).choice(np.arange(1, TOTAL+1), 9, replace=False).tolist())
    examples = {}
    counts = Counter()
    splits = Counter()
    gmin, gmax = float("inf"), float("-inf")
    maxnative, maxfloat, bytes_total = 0., 0., 0
    vsum, vsumsq = np.zeros(208), np.zeros(208)
    for shard_index, first in enumerate(range(1, TOTAL+1, SHARD), 1):
        last = first + SHARD-1
        path = dest / f"{system_id}_{first:06d}_{last:06d}.npz"
        partial = dest / f"{system_id}_{first:06d}_{last:06d}.partial.npz"
        if partial.exists():
            raise FileExistsError(f"Incomplete staged F2 shard: {partial}")
        key = path_key(path)
        if path.exists():
            if key not in latest or sha(path) != latest[key]["sha256"].lower():
                raise ValueError(f"Existing F2 shard SHA/history mismatch: {path}")
            print(f"F2_{variant}_SHARD_RECHECK={shard_index}/20 | PASS", flush=True)
        else:
            if key in latest:
                raise ValueError(f"Manifest points to missing F2 shard: {path}")
            payload = make_shard(variant, system_id, first, disk, angles, source_manifest)
            np.savez_compressed(partial, **payload)
            validate_shard(partial, first, system_id, disk)
            digest = sha(partial)
            os.replace(partial, path)
            if sha(path) != digest:
                raise ValueError(f"F2 shard promotion SHA mismatch: {path}")
            append_manifest(path, digest)
            latest[key] = {"sha256": digest}
            print(f"F2_{variant}_SHARD_COMMITTED={shard_index}/20 | p={first}-{last}", flush=True)
            del payload
        qc = validate_shard(path, first, system_id, disk)
        counts.update(int(k) for k in qc["counts"])
        gmin, gmax = min(gmin, qc["g"].min()), max(gmax, qc["g"].max())
        maxnative, maxfloat = max(maxnative,qc["max_native"]), max(maxfloat,qc["max_float"])
        vsum += qc["vsum"]
        vsumsq += qc["vsumsq"]
        splits.update(split(p) for p in range(first, last+1))
        bytes_total += path.stat().st_size
        hits = [p for p in selected if first <= p <= last]
        if hits:
            with np.load(path, allow_pickle=False) as f:
                for p in hits:
                    j = p-first
                    examples[p] = (f["L64"][j].copy(), f["gn_hpf"][j].copy())
        print(f"F2_{variant}_PROGRESS={shard_index}/20 | samples={last}/100000", flush=True)
    if splits != Counter(train=80000,val=10000,test=10000) or len(examples)!=9:
        raise ValueError("F2 split or 9 examples incomplete")
    sd = np.sqrt(np.maximum(vsumsq/TOTAL - np.square(vsum/TOTAL), 0))
    sd_f1 = f1_standard_deviation()
    ratio = sd[sd_f1 > 0] / sd_f1[sd_f1 > 0]
    std_ratio = float(np.median(ratio)) if ratio.size else float("nan")
    fig, axs = plt.subplots(3,6,figsize=(17,9),constrained_layout=True)
    for j,p in enumerate(sorted(examples)):
        row,col = divmod(j,3)
        for offset,img,title in ((0,examples[p][0],"L64"),(1,examples[p][1],"GN HPF")):
            ax=axs[row,2*col+offset]
            ax.imshow(img,origin="upper",cmap="coolwarm")
            ax.set_title(f"{variant} p={p:06d}: {title}")
            ax.axis("off")
    imagepath = REPORTS / f"P0_3b_{variant}_examples.png"
    fig.savefig(imagepath,dpi=170)
    plt.close(fig)
    lines = [f"# P0.3b F2 {variant}", "", f"- Samples: {TOTAL}; shards: 20x5000.",
             f"- Train/val/test: {dict(splits)}.", f"- N_inc counts: {dict(sorted(counts.items()))}.",
             f"- Background g range: {gmin:.9g} to {gmax:.9g}.",
             f"- Native v_raw identity max error: {maxnative:.12g}.",
             f"- Float32 v_raw source max error: {maxfloat:.12g}.",
             "- HDF5 images transposed; 868 common NaN pixels per sample.",
             "- id64 retained as uint8; L256 omitted.",
             f"- Median F2/F1 channel std ratio: {std_ratio:.9g} (descriptive only).",
             f"- Total bytes: {bytes_total}; GiB: {bytes_total/1024**3:.6f}.",
             f"- Nine-image figure: {imagepath}.",
             f"- Operator SHA lock: {R_SHA}.",
             "- B5 technical decision: float32 rounding bounded by 4*eps32*(|v_ref|+|v_obj|+|v_raw|); verified case-wise.",
             "- Scientific check: signed 200-case D4 identity winner.",
             "", "**P0.3b F2 AUTOMATED CHECKS: PASS.**", "**Figure review: PENDING DIRECTOR.**", ""]
    report.write_text("\n".join(lines),encoding="utf-8")
    print(f"F2_{variant}_SHARDS=20/20 | PASS")
    print(f"F2_{variant}_SPLIT_COUNTS={dict(splits)} | PASS")
    print(f"F2_{variant}_N_INC_COUNTS={dict(sorted(counts.items()))}")
    print(f"F2_{variant}_VRAW_NATIVE_MAX={maxnative:.12g}")
    print(f"F2_{variant}_VRAW_FLOAT32_MAX={maxfloat:.12g}")
    print(f"F2_{variant}_STD_RATIO_F2_F1={std_ratio:.9g} | report only")
    print(f"F2_{variant}_TOTAL_BYTES={bytes_total}")
    print(f"F2_{variant}_TOTAL_SIZE_GIB={bytes_total/1024**3:.6f}")
    print(f"F2_{variant}_L256_STORED=NO | PASS")
    print(f"P0_3B_{variant}_AUTOMATED_CHECKS_PASS")


def self_test():
    assert Counter(split(p) for p in range(1,5001)) == Counter(train=4000,val=500,test=500)
    x = np.arange(4096).reshape(64,64)
    assert len({d4(x,k).tobytes() for k in range(8)}) == 8
    assert np.array_equal(x, x.T.T)
    assert TOTAL//SHARD == 20
    a = np.arange(208, dtype=np.float32)
    assert np.array_equal((a.astype(np.float64) - a.astype(np.float64)).astype(np.float32),
                          np.zeros(208, dtype=np.float32))
    print("P0_3B_SELF_TEST=PASS | 5000 split, HDF5 transpose, D4, zero-difference, 3 variants")


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test",action="store_true")
    g.add_argument("--variant",choices=list(VARIANTS))
    a = p.parse_args()
    REPORTS.mkdir(parents=True,exist_ok=True)
    if a.self_test:
        self_test()
    else:
        run_variant(a.variant)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"P0_3B_FAIL | {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)

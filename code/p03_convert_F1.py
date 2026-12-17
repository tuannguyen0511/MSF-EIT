
#!/usr/bin/env python3
# CHANGED: Accept actual P0.1 reference keys, including elec_node_count.
# CHANGED: Set zero geometric width only for verified point electrodes.
# CHANGED: Do not substitute nominal CEM width for j2c2 point geometry.
# CHANGED: Report electrode provenance and fail closed on nonpoint geometry.
# CHANGED: Allow verified D4 diagnostic reuse after interrupted conversion.

"""MSF-EIT Phase 0, P0.3: F1 conversion.

Converts 100000 MATLAB v7.3 F1 files into 20 NPZ shards.
Each shard contains 5000 samples. No L256 or V1 z is stored.

Existing P0.1, P0.2, P0.2b and F2 data remain unchanged.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(r"E:\Tuan\EIT\Deeplearning\MSF_EIT")
SOURCE = ROOT.parent / "data" / "Data_260911_REALDATA01_"
DEST = ROOT / "data_tok" / "F1"

REF = ROOT / "ref" / "j2c2_info.npz"
MANIFEST = ROOT / "manifest.csv"
REPORT_DIR = ROOT / "reports"

REPORT = REPORT_DIR / "P0_3_F1.md"
D4_REPORT = REPORT_DIR / "P0_3_F1_D4.md"

TOTAL = 100_000
SHARD_SIZE = 5_000
N_SHARDS = TOTAL // SHARD_SIZE
N_CHANNELS = 208
NPIX = 64
N_NAN = 868
RNG_SEED = 42

MANIFEST_COLUMNS = [
    "path", "sha256", "p", "timestamp", "step"
]

SOURCE_PATTERN = re.compile(
    r"eit_data_pos(\d{6})\.mat$",
    flags=re.IGNORECASE,
)

D4_NAMES = [
    "identity",
    "flipud",
    "fliplr",
    "rot90_1",
    "rot90_2",
    "rot90_3",
    "transpose",
    "anti_transpose",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def canonical(path: str | Path) -> str:
    return str(path).replace("/", "\\").casefold()


def source_path(p: int) -> Path:
    return SOURCE / f"eit_data_pos{p:06d}.mat"


def shard_path(first: int, last: int) -> Path:
    return DEST / f"F1_{first:06d}_{last:06d}.npz"


def split_name(p: int) -> str:
    remainder = p % 10

    if remainder == 8:
        return "val"

    if remainder == 9:
        return "test"

    return "train"


def d4_transform(a: np.ndarray, t: int) -> np.ndarray:
    if t == 0:
        return a
    if t == 1:
        return np.flipud(a)
    if t == 2:
        return np.fliplr(a)
    if t == 3:
        return np.rot90(a, 1)
    if t == 4:
        return np.rot90(a, 2)
    if t == 5:
        return np.rot90(a, 3)
    if t == 6:
        return a.T
    if t == 7:
        return np.flipud(np.fliplr(a.T))

    raise ValueError(f"Invalid D4 index: {t}")


def disk_pearson(a, b, disk) -> float:
    good = disk & np.isfinite(a) & np.isfinite(b)

    x = np.asarray(
        a[good], dtype=np.float64
    )
    y = np.asarray(
        b[good], dtype=np.float64
    )

    if x.size < 3:
        return float("nan")

    x -= x.mean()
    y -= y.mean()

    denom = np.sqrt(
        np.dot(x, x) * np.dot(y, y)
    )

    if not np.isfinite(denom) or denom <= 0:
        return float("nan")

    return float(np.dot(x, y) / denom)


def hdf_vector(f: h5py.File, key: str) -> np.ndarray:
    if key not in f or not isinstance(
        f[key], h5py.Dataset
    ):
        raise ValueError(f"Missing source vector: {key}")

    raw = np.asarray(f[key][()])

    if raw.dtype not in (
        np.dtype("float32"),
        np.dtype("float64"),
    ):
        raise ValueError(
            f"{key}: unsupported dtype {raw.dtype}"
        )

    if raw.size != N_CHANNELS:
        raise ValueError(
            f"{key}: size {raw.size}, expected 208"
        )

    result = raw.reshape(-1).astype(np.float64)

    if not np.isfinite(result).all():
        raise ValueError(f"{key}: nonfinite voltage")

    return result


def hdf_image(f: h5py.File, key: str) -> np.ndarray:
    if key not in f or not isinstance(
        f[key], h5py.Dataset
    ):
        raise ValueError(f"Missing image: {key}")

    raw = np.asarray(f[key][()])

    if raw.shape != (NPIX, NPIX):
        raise ValueError(
            f"{key}: invalid shape {raw.shape}"
        )

    if raw.dtype.kind != "f":
        raise ValueError(
            f"{key}: expected floating-point image"
        )

    # Restore MATLAB array orientation from HDF5 storage.
    return raw.T.astype(np.float64, copy=False)


def source_metadata(f: h5py.File):
    if "N_active" not in f:
        raise ValueError("Missing source N_active")

    number_raw = np.asarray(
        f["N_active"][()]
    ).reshape(-1)

    if number_raw.size != 1:
        raise ValueError("Invalid N_active shape")

    number = float(number_raw[0])

    if (
        not np.isfinite(number)
        or not number.is_integer()
        or not (1 <= number <= 4)
    ):
        raise ValueError(
            f"Invalid N_active={number}"
        )

    n_active = int(number)

    if "cond_ratio_objects" not in f:
        raise ValueError("Missing cond_ratio_objects")

    raw = np.asarray(
        f["cond_ratio_objects"][()],
        dtype=np.float64,
    ).reshape(-1)

    if raw.size != 4:
        raise ValueError(
            f"cond_ratio_objects size={raw.size}, expected 4"
        )

    active = raw[:n_active]

    if (
        not np.isfinite(active).all()
        or np.any(active <= 0)
    ):
        raise ValueError(
            "Invalid active conductivity ratios"
        )

    ratios = np.zeros(4, dtype=np.float32)
    ratios[:n_active] = active.astype(np.float32)

    return n_active, ratios


def read_case(p: int, expected_disk=None):
    path = source_path(p)

    if not path.is_file():
        raise FileNotFoundError(path)

    if not h5py.is_hdf5(path):
        raise ValueError(
            f"F1 case {p}: source is not MATLAB v7.3"
        )

    with h5py.File(path, "r") as f:
        vh = hdf_vector(f, "vh_clean")
        vi = hdf_vector(f, "vi_clean")
        vd = hdf_vector(f, "v_diff_clean")

        sigma = hdf_image(f, "gt_image")
        gn = hdf_image(f, "gt_clean")

        n_active, ratios = source_metadata(f)

    disk = np.isfinite(sigma)

    if (
        np.count_nonzero(~disk) != N_NAN
        or not np.array_equal(np.isfinite(gn), disk)
        or np.isinf(sigma).any()
        or np.isinf(gn).any()
    ):
        raise ValueError(
            f"F1 case {p}: expected 868 common NaN pixels"
        )

    if (
        expected_disk is not None
        and not np.array_equal(disk, expected_disk)
    ):
        raise ValueError(
            f"F1 case {p}: disk orientation changed"
        )

    delta = vi - vh

    native_err = np.abs(delta - vd)

    native_bound = (
        4 * np.finfo(np.float64).eps
        * (np.abs(vi) + np.abs(vh) + np.abs(vd))
        + np.finfo(np.float64).tiny
    )

    if not np.all(native_err <= native_bound):
        raise ValueError(
            f"F1 case {p}: native v_diff mismatch "
            f"(max={native_err.max():.12g})"
        )

    vref = vh.astype(np.float32)
    vobj = vi.astype(np.float32)

    vraw = (
        vobj.astype(np.float64)
        - vref.astype(np.float64)
    ).astype(np.float32)

    stored_err = np.abs(
        vraw.astype(np.float64) - vd
    )

    rounding_bound = (
        4 * np.finfo(np.float32).eps
        * (np.abs(vi) + np.abs(vh) + np.abs(vd))
        + np.finfo(np.float64).eps
    )

    if not np.all(stored_err <= rounding_bound):
        raise ValueError(
            f"F1 case {p}: float32 voltage mismatch "
            f"(max={stored_err.max():.12g})"
        )

    return {
        "p": p,
        "v_ref": vref,
        "v_obj": vobj,
        "v_raw": vraw,
        "L64": (sigma - 1.0).astype(np.float32),
        "gn_hpf": gn.astype(np.float32),
        "disk": disk,
        "N_active": n_active,
        "cond_ratio_objects": ratios,
        "native_error": float(native_err.max()),
        "stored_error": float(stored_err.max()),
    }


def load_reference():
    if not REF.is_file():
        raise FileNotFoundError(
            f"P0.1 reference missing: {REF}"
        )

    with np.load(REF, allow_pickle=False) as f:
        required = (
            "elec_angle_rad",
            "elec_node_count",
            "v_hom",
        )

        for key in required:
            if key not in f:
                raise ValueError(
                    f"Missing P0.1 reference key {key}; "
                    f"available={f.files}"
                )

        angles = np.asarray(
            f["elec_angle_rad"],
            dtype=np.float32,
        ).reshape(-1)

        node_counts_raw = np.asarray(
            f["elec_node_count"]
        ).reshape(-1)

        hom = np.asarray(
            f["v_hom"],
            dtype=np.float64,
        ).reshape(-1)

        nominal_cem = (
            np.asarray(
                f["w_nom_cem"],
                dtype=np.float64,
            ).reshape(-1)
            if "w_nom_cem" in f
            else np.array([], dtype=np.float64)
        )

    if (
        angles.shape != (16,)
        or hom.shape != (208,)
        or not np.isfinite(angles).all()
        or not np.isfinite(hom).all()
    ):
        raise ValueError(
            "Invalid P0.1 angle or voltage reference"
        )

    if node_counts_raw.size == 1:
        counts = np.repeat(
            node_counts_raw, 16
        )
    elif node_counts_raw.size == 16:
        counts = node_counts_raw
    else:
        raise ValueError(
            "P0.1 elec_node_count has invalid length: "
            f"{node_counts_raw.size}"
        )

    if (
        not np.isfinite(counts).all()
        or not np.all(counts == 1)
    ):
        raise ValueError(
            "P0.1 does not confirm 16 point electrodes. "
            f"elec_node_count={counts.tolist()}. "
            "STOP: do not infer width from w_nom_cem."
        )

    # One-node point electrodes have zero geometric arc width.
    # w_nom_cem is NOT the active j2c2 point-electrode width.
    width = np.float32(0.0)

    if nominal_cem.size:
        if not np.isfinite(nominal_cem).all():
            raise ValueError(
                "Invalid nominal CEM-width metadata"
            )

        print(
            "F1_W_NOM_CEM_REFERENCE="
            f"{nominal_cem.tolist()} | "
            "NOT_USED_FOR_POINT_ELECTRODE_WIDTH"
        )

    print(
        "F1_ELEC_NODE_COUNT="
        f"{counts.tolist()} | PASS"
    )
    print(
        "F1_ELEC_GEOMETRY=j2c2_point_electrode"
    )
    print(
        "F1_ELEC_WIDTH_FRAC=0.0 | "
        "derived from verified one-node geometry"
    )
    print(
        f"F1_REFERENCE_SHA256={sha256(REF)}"
    )

    return angles, width, hom


def read_manifest():
    if not MANIFEST.is_file():
        raise FileNotFoundError(MANIFEST)

    with MANIFEST.open(
        "r", newline="", encoding="utf-8-sig"
    ) as stream:
        reader = csv.DictReader(stream)

        if reader.fieldnames != MANIFEST_COLUMNS:
            raise ValueError(
                "Manifest header mismatch: "
                f"{reader.fieldnames}"
            )

        rows = list(reader)

    latest = {}

    for row in rows:
        latest[canonical(row["path"])] = row

    return latest


def append_manifest(path: Path, digest: str):
    if not MANIFEST.read_bytes().endswith(
        (b"\r", b"\n")
    ):
        raise ValueError(
            "Manifest missing trailing newline"
        )

    with MANIFEST.open(
        "a", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)

        writer.writerow([
            str(path),
            digest,
            str(SHARD_SIZE),
            datetime.now(timezone.utc).isoformat(),
            "P0.3:F1",
        ])


def check_sources():
    if not SOURCE.is_dir():
        raise FileNotFoundError(SOURCE)

    observed = set()

    with os.scandir(SOURCE) as entries:
        for entry in entries:
            if not entry.is_file():
                continue

            match = SOURCE_PATTERN.fullmatch(entry.name)

            if match:
                observed.add(int(match.group(1)))

    expected = set(range(1, TOTAL + 1))
    missing = expected - observed
    extras = observed - expected

    print(
        f"F1_SOURCE_FILES={len(observed)} "
        f"| expected {TOTAL}"
    )
    print(f"F1_MISSING={len(missing)}")
    print(f"F1_OUT_OF_SCOPE={len(extras)}")

    if missing or extras:
        raise ValueError(
            "F1 source coverage failed: "
            f"missing_first={sorted(missing)[:10]}, "
            f"extras_first={sorted(extras)[:10]}"
        )


def d4_preflight():
    first = read_case(1)
    disk = first["disk"]

    if disk.shape != (64, 64) or disk.sum() != 3228:
        raise ValueError(
            "F1 disk geometry mismatch"
        )

    scores = np.full(
        (200, 8), np.nan, dtype=np.float64
    )

    for p in range(1, 201):
        case = (
            first if p == 1
            else read_case(p, disk)
        )

        L = case["L64"].astype(np.float64)
        gn = case["gn_hpf"].astype(np.float64)

        for t in range(8):
            scores[p - 1, t] = disk_pearson(
                d4_transform(L, t),
                gn,
                disk,
            )

    if not np.isfinite(scores).all():
        raise ValueError(
            "F1 D4 correlations contain NaN"
        )

    means = scores.mean(axis=0)
    winner = int(np.argmax(means))

    ordered = np.sort(means)[::-1]
    margin = float(ordered[0] - ordered[1])

    print(
        "=== P0.3 F1 D4 CONTROL (200 CASES) ==="
    )

    for name, score in zip(D4_NAMES, means):
        print(f"F1_D4_{name}={score:.9f}")

    print(f"F1_D4_WINNER={D4_NAMES[winner]}")
    print(f"F1_D4_MARGIN={margin:.12g}")

    REPORT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    valid = (
        winner == 0
        and margin
        > 100 * np.finfo(np.float64).eps
    )

    lines = [
        "# P0.3 F1 HDF5 Image Orientation Control",
        "",
        "- Cases: F1 000001 to 000200.",
        "- Image orientation: HDF5 transpose to MATLAB.",
        "- L64: gt_image - 1.",
        "- GN: gt_clean.",
        "- Signed Pearson inside 3228 disk pixels.",
        "",
        "| Transform | Mean Pearson r |",
        "|---|---:|",
    ]

    for name, score in zip(D4_NAMES, means):
        lines.append(
            f"| {name} | {score:.12g} |"
        )

    lines.extend([
        "",
        f"- Winner: {D4_NAMES[winner]}.",
        f"- Margin: {margin:.12g}.",
        "- Automated identity gate: "
        f"{'PASS' if valid else 'FAIL'}.",
        "",
    ])

    content = "\n".join(lines)

    if D4_REPORT.exists():
        existing = D4_REPORT.read_text(
            encoding="utf-8"
        )

        if existing != content:
            raise ValueError(
                "Previous D4 report differs from "
                "current 200-case calculation. STOP."
            )

        print(
            "F1_D4_REPORT_RECHECK=PASS"
        )

    else:
        D4_REPORT.write_text(
            content,
            encoding="utf-8",
        )

    if not valid:
        print(
            "F1_D4_GATE=FAIL | NO NEW SHARDS"
        )
        raise ValueError(
            "F1 D4 identity not confirmed"
        )

    print(
        "F1_D4_GATE=PASS | identity"
    )

    return disk, means, margin


def make_shard(first, last, disk, angles, width):
    n = last - first + 1

    assert n == SHARD_SIZE

    vr = np.empty(
        (n, 208), dtype=np.float32
    )
    vo = np.empty_like(vr)
    vd = np.empty_like(vr)

    labels = np.empty(
        (n, 64, 64), dtype=np.float32
    )
    gn = np.empty_like(labels)

    active = np.empty(
        n, dtype=np.uint8
    )
    ratios = np.empty(
        (n, 4), dtype=np.float32
    )

    hashes = np.empty(n, dtype="U64")

    indices = np.arange(
        first, last + 1,
        dtype=np.int32,
    )

    split = np.asarray(
        [
            split_name(int(p))
            for p in indices
        ],
        dtype="U5",
    )

    max_native = 0.0
    max_stored = 0.0

    for j, p in enumerate(indices):
        p = int(p)
        case = read_case(p, disk)

        vr[j] = case["v_ref"]
        vo[j] = case["v_obj"]
        vd[j] = case["v_raw"]

        labels[j] = case["L64"]
        gn[j] = case["gn_hpf"]

        active[j] = case["N_active"]
        ratios[j] = case["cond_ratio_objects"]

        hashes[j] = sha256(source_path(p))

        max_native = max(
            max_native,
            case["native_error"],
        )
        max_stored = max(
            max_stored,
            case["stored_error"],
        )

        if (j + 1) % 1000 == 0:
            print(
                f"F1_READ={p}/{TOTAL} "
                f"| current_shard={j + 1}/5000",
                flush=True,
            )

    metadata = {
        "system_id": "F1",
        "source_directory": str(SOURCE),
        "source_pattern": "eit_data_pos%06d.mat",
        "source_sha256_field": "source_sha256",
        "first_source_index": first,
        "last_source_index": last,
        "n_samples": n,
        "split_rule": "p_mod_10_train_0_7_val_8_test_9",
        "image_transform": "hdf5_2d_transpose",
        "image_origin": "upper",
        "v_raw_definition": "v_obj_minus_v_ref",
        "clean": True,
        "L64_definition": "gt_image_minus_1",
        "gn_hpf_source": "gt_clean",
        "nan_outside_disk": 868,
        "cond_ratio_padding": "zero_where_inactive",
        "electrode_geometry": "j2c2_point_electrode",
        "elec_width_frac_basis": "one_node_zero_arc",
        "p01_reference_sha256": sha256(REF),
        "L256_stored": False,
        "voltage_scale_applied": False,
        "seed_for_diagnostics": RNG_SEED,
        "max_native_vdiff_error": max_native,
        "max_float32_vdiff_error": max_stored,
    }

    return {
        "system_id": np.str_("F1"),
        "case_id": np.asarray(
            [
                f"F1_{p:06d}"
                for p in indices
            ]
        ),
        "source_index": indices,
        "source_sha256": hashes,
        "split": split,
        "v_ref": vr,
        "v_obj": vo,
        "v_raw": vd,
        "v_def": np.str_("td"),
        "alpha": np.ones(
            n, dtype=np.float32
        ),
        "f_hz": np.full(
            n, np.nan, dtype=np.float32
        ),
        "fref_hz": np.full(
            n, np.nan, dtype=np.float32
        ),
        "clean": np.ones(
            n, dtype=np.bool_
        ),
        "L64": labels,
        "gn_hpf": gn,
        "elec_angle_rad": angles.astype(
            np.float32
        ),
        "elec_width_frac": np.float32(width),
        "radius_m": np.full(
            n, np.nan, dtype=np.float32
        ),
        "N_active": active,
        "cond_ratio_objects": ratios,
        "meta": np.str_(
            json.dumps(
                metadata, sort_keys=True
            )
        ),
    }


def validate_shard(path: Path, first: int, last: int):
    with np.load(
        path, allow_pickle=False
    ) as f:

        if "L256" in f.files or "z" in f.files:
            raise ValueError(
                f"Forbidden data in {path}"
            )

        if str(f["system_id"].item()) != "F1":
            raise ValueError(
                "Incorrect shard system_id"
            )

        for name in ("v_ref", "v_obj", "v_raw"):
            if f[name].shape != (5000, 208):
                raise ValueError(
                    f"Invalid {name} shape"
                )

            if f[name].dtype != np.float32:
                raise ValueError(
                    f"Invalid {name} dtype"
                )

            if not np.isfinite(f[name]).all():
                raise ValueError(
                    f"Nonfinite {name}"
                )

        for name in ("L64", "gn_hpf"):
            if f[name].shape != (5000, 64, 64):
                raise ValueError(
                    f"Invalid {name} shape"
                )

            if f[name].dtype != np.float32:
                raise ValueError(
                    f"Invalid {name} dtype"
                )

        nan_L = np.isnan(
            f["L64"]
        ).sum(axis=(1, 2))

        nan_G = np.isnan(
            f["gn_hpf"]
        ).sum(axis=(1, 2))

        if not (
            np.all(nan_L == N_NAN)
            and np.all(nan_G == N_NAN)
        ):
            raise ValueError(
                "Invalid 868-pixel NaN disk mask"
            )

        if f["source_sha256"].shape != (5000,):
            raise ValueError(
                "Missing source SHA provenance"
            )

        indices = f["source_index"]

        expected = np.arange(
            first, last + 1,
            dtype=np.int32,
        )

        if not np.array_equal(
            indices, expected
        ):
            raise ValueError(
                "Incorrect source index order"
            )

        splits = f["split"].tolist()

        if Counter(splits) != Counter(
            train=4000,
            val=500,
            test=500,
        ):
            raise ValueError(
                "Shard split mismatch"
            )

        if (
            f["elec_width_frac"].shape != ()
            or f["elec_width_frac"].dtype != np.float32
            or f["elec_width_frac"].item() != 0.0
        ):
            raise ValueError(
                "F1 point-electrode width mismatch"
            )

        metadata = json.loads(
            str(f["meta"].item())
        )

        if (
            metadata.get("first_source_index") != first
            or metadata.get("last_source_index") != last
            or metadata.get("image_transform")
            != "hdf5_2d_transpose"
            or metadata.get("L256_stored") is not False
            or metadata.get("electrode_geometry")
            != "j2c2_point_electrode"
        ):
            raise ValueError(
                "Shard provenance mismatch"
            )

        counts = f["N_active"].copy()
        conductivity = (
            f["cond_ratio_objects"].copy()
        )

        if (
            counts.shape != (5000,)
            or ((counts < 1) | (counts > 4)).any()
        ):
            raise ValueError(
                "Invalid object count"
            )

        if conductivity.shape != (5000, 4):
            raise ValueError(
                "Invalid conductivity metadata shape"
            )

        valid = (
            np.arange(4)[None, :]
            < counts[:, None]
        )

        if (
            not np.isfinite(conductivity).all()
            or not (conductivity[valid] > 0).all()
            or not (conductivity[~valid] == 0).all()
        ):
            raise ValueError(
                "Invalid conductivity metadata"
            )

        return {
            "counts": counts,
            "ratios": conductivity[valid],
            "max_native": metadata[
                "max_native_vdiff_error"
            ],
            "max_stored": metadata[
                "max_float32_vdiff_error"
            ],
        }


def draw_examples(selected: dict):
    fig, axs = plt.subplots(
        3, 6,
        figsize=(17, 9),
        constrained_layout=True,
    )

    for k, p in enumerate(sorted(selected)):
        row = k // 3
        column = 2 * (k % 3)

        L, gn = selected[p]

        ax_L = axs[row, column]
        ax_G = axs[row, column + 1]

        ax_L.imshow(
            L, origin="upper",
            cmap="coolwarm",
        )
        ax_G.imshow(
            gn, origin="upper",
            cmap="coolwarm",
        )

        ax_L.set_title(
            f"F1 {p:06d} | L64"
        )
        ax_G.set_title(
            f"F1 {p:06d} | GN HPF"
        )

        ax_L.axis("off")
        ax_G.axis("off")

    dest = (
        REPORT_DIR / "P0_3_F1_examples.png"
    )

    fig.savefig(dest, dpi=170)
    plt.close(fig)
    return dest


def draw_histogram(counts, ratios):
    fig, axs = plt.subplots(
        1, 2, figsize=(12, 4)
    )

    values, frequencies = np.unique(
        counts, return_counts=True
    )

    axs[0].bar(
        values, frequencies
    )
    axs[0].set_xticks([1, 2, 3, 4])
    axs[0].set_xlabel(
        "Number of active objects"
    )
    axs[0].set_ylabel(
        "Number of F1 samples"
    )

    axs[1].hist(
        ratios,
        bins=np.geomspace(
            float(ratios.min()),
            float(ratios.max()),
            45,
        ),
    )
    axs[1].set_xscale("log")
    axs[1].set_xlabel(
        "Conductivity ratio"
    )
    axs[1].set_ylabel(
        "Number of active objects"
    )

    fig.tight_layout()

    dest = (
        REPORT_DIR / "P0_3_F1_histograms.png"
    )

    fig.savefig(dest, dpi=170)
    plt.close(fig)
    return dest


def self_test():
    values = [
        split_name(p)
        for p in range(1, 5001)
    ]

    assert Counter(values) == Counter(
        train=4000,
        val=500,
        test=500,
    )

    a = np.arange(
        4096, dtype=np.float64
    ).reshape(64, 64)

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "test.mat"

        with h5py.File(
            path, "w"
        ) as f:
            f.create_dataset(
                "gt_image", data=a.T
            )

        with h5py.File(
            path, "r"
        ) as f:
            restored = hdf_image(
                f, "gt_image"
            )

        assert np.array_equal(restored, a)

    assert np.array_equal(
        d4_transform(a, 1),
        np.flipud(a),
    )

    assert np.array_equal(
        d4_transform(a, 6),
        a.T,
    )

    assert len({
        d4_transform(a, k).tobytes()
        for k in range(8)
    }) == 8

    assert TOTAL // SHARD_SIZE == 20

    print(
        "P0_3_F1_SELF_TEST=PASS | "
        "split, HDF5 transpose, D4, "
        "point-electrode geometry, "
        "5000-sample shards"
    )


def run():
    print(
        "=== P0.3 F1 PREFLIGHT ===",
        flush=True,
    )

    if REPORT.exists():
        raise FileExistsError(
            f"Existing F1 report: {REPORT}. "
            "Do not overwrite a completed report."
        )

    check_sources()

    angles, width, hom = load_reference()
    latest = read_manifest()

    first_case = read_case(1)

    source_ref_corr = disk_pearson(
        first_case["v_ref"],
        hom,
        np.ones(208, dtype=bool),
    )

    print(
        f"F1_VHOM_CORR={source_ref_corr:.12g}"
    )

    if (
        not np.isfinite(source_ref_corr)
        or source_ref_corr <= 0.9
    ):
        raise ValueError(
            "F1 j2c2 reference voltage mismatch"
        )

    disk, d4_means, d4_margin = d4_preflight()

    DEST.mkdir(
        parents=True, exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    rng = np.random.default_rng(
        RNG_SEED
    )

    example_ids = set(
        rng.choice(
            np.arange(1, TOTAL + 1),
            size=9,
            replace=False,
        ).tolist()
    )

    examples = {}
    all_counts = []
    all_ratios = []

    total_splits = Counter()

    max_native = 0.0
    max_stored = 0.0
    total_bytes = 0

    for shard_number in range(N_SHARDS):
        first = (
            shard_number * SHARD_SIZE + 1
        )
        last = first + SHARD_SIZE - 1

        path = shard_path(first, last)

        partial = path.with_name(
            path.stem + ".partial.npz"
        )

        if partial.exists():
            raise FileExistsError(
                f"Unresolved staged shard: {partial}"
            )

        key = canonical(path)

        if path.exists():
            if key not in latest:
                raise ValueError(
                    f"Unmanifested shard exists: {path}"
                )

            actual_sha = sha256(path)

            if (
                actual_sha
                != latest[key]["sha256"].lower()
            ):
                raise ValueError(
                    f"Existing shard SHA mismatch: {path}"
                )

            print(
                f"F1_SHARD_RECHECK={shard_number + 1}/20 "
                "| manifest SHA PASS",
                flush=True,
            )

        else:
            if key in latest:
                raise ValueError(
                    f"Manifest references missing shard: {path}"
                )

            payload = make_shard(
                first, last,
                disk, angles, width,
            )

            np.savez_compressed(
                partial, **payload
            )

            validate_shard(
                partial, first, last
            )

            digest = sha256(partial)

            os.replace(
                partial, path
            )

            if sha256(path) != digest:
                raise ValueError(
                    f"Post-publish SHA mismatch: {path}"
                )

            append_manifest(
                path, digest
            )

            latest[key] = {
                "sha256": digest
            }

            print(
                f"F1_SHARD_COMMITTED={shard_number + 1}/20 "
                f"| p={first}-{last} | SHA256={digest}",
                flush=True,
            )

            del payload

        audit = validate_shard(
            path, first, last
        )

        all_counts.append(
            audit["counts"]
        )
        all_ratios.append(
            audit["ratios"]
        )

        max_native = max(
            max_native,
            audit["max_native"],
        )
        max_stored = max(
            max_stored,
            audit["max_stored"],
        )

        total_splits.update(
            split_name(p)
            for p in range(first, last + 1)
        )

        total_bytes += path.stat().st_size

        hits = [
            p for p in example_ids
            if first <= p <= last
        ]

        if hits:
            with np.load(
                path,
                allow_pickle=False,
            ) as f:
                for p in hits:
                    j = p - first

                    examples[p] = (
                        f["L64"][j].copy(),
                        f["gn_hpf"][j].copy(),
                    )

        print(
            f"F1_PROGRESS={shard_number + 1}/20 "
            f"| samples={last}/{TOTAL}",
            flush=True,
        )

    if total_splits != Counter(
        train=80_000,
        val=10_000,
        test=10_000,
    ):
        raise ValueError(
            f"Incorrect final split: {total_splits}"
        )

    counts = np.concatenate(all_counts)
    ratios = np.concatenate(all_ratios)

    if (
        counts.size != TOTAL
        or len(examples) != 9
    ):
        raise ValueError(
            "Incomplete F1 conversion diagnostics"
        )

    frequencies = Counter(
        int(n) for n in counts
    )

    example_file = draw_examples(
        examples
    )

    histogram_file = draw_histogram(
        counts, ratios
    )

    gib = total_bytes / 1024**3

    print(
        f"F1_SHARDS={N_SHARDS}/20 | PASS"
    )
    print(
        "F1_SPLIT_COUNTS="
        f"{dict(total_splits)} | expected "
        "80000/10000/10000 | PASS"
    )
    print(
        "F1_N_ACTIVE_COUNTS="
        f"{dict(sorted(frequencies.items()))}"
    )
    print(
        f"F1_COND_RATIO_MIN={ratios.min():.9g}"
    )
    print(
        f"F1_COND_RATIO_MAX={ratios.max():.9g}"
    )
    print(
        "F1_NATIVE_VDIFF_MAX_ERROR="
        f"{max_native:.12g}"
    )
    print(
        "F1_FLOAT32_VRAW_MAX_ERROR="
        f"{max_stored:.12g}"
    )
    print(
        "F1_NAN_OUTSIDE_DISK=868/4096 "
        "| all 100000 | PASS"
    )
    print(
        f"F1_TOTAL_BYTES={total_bytes}"
    )
    print(
        f"F1_TOTAL_SIZE_GIB={gib:.6f}"
    )
    print(
        "F1_L256_STORED=NO | PASS"
    )

    lines = [
        "# P0.3 F1 Conversion Report",
        "",
        "- Domain: F1.",
        "- Source cases: 100000.",
        "- Shards: 20, each containing 5000 samples.",
        "- Source: MATLAB v7.3 HDF5.",
        "- HDF5 64x64 images transposed to MATLAB orientation.",
        "- Label: L64 = gt_image - 1.",
        "- Baseline: gn_hpf = gt_clean.",
        "- Stored images and voltage arrays: float32.",
        "- No L256 or V1 z is stored.",
        "- Original source files remained read-only.",
        "- Source SHA-256 recorded per sample.",
        "- F1 electrode geometry: j2c2 point electrodes.",
        "- Geometry evidence: 16 one-node electrodes in P0.1.",
        "- Geometric electrode width fraction: 0.",
        "- Nominal CEM width is not substituted for this value.",
        "- P0.1 reference SHA-256: "
        f"{sha256(REF)}.",
        "",
        "## Split",
        "",
        f"- Train: {total_splits['train']}.",
        f"- Validation: {total_splits['val']}.",
        f"- Test: {total_splits['test']}.",
        "- Rule: p mod 10 = 0...7 / 8 / 9.",
        "",
        "## Numerical checks",
        "",
        "- Every sample: 208 voltage channels.",
        "- Every image: 64x64, 868 NaN pixels outside disk.",
        "- Maximum native difference error: "
        f"{max_native:.12g}.",
        "- Maximum float32 voltage difference error: "
        f"{max_stored:.12g}.",
        "- F1 200-case D4 winner: identity.",
        "- F1 D4 winning margin: "
        f"{d4_margin:.12g}.",
        "",
        "## Source distribution",
        "",
        "- N_active histogram: "
        f"{dict(sorted(frequencies.items()))}.",
        "- Conductivity ratio minimum: "
        f"{ratios.min():.12g}.",
        "- Conductivity ratio maximum: "
        f"{ratios.max():.12g}.",
        "- Expected descriptive counts: 18/39/25/18 percent.",
        "- Expected conductivity ratio range: 0.012...39.8.",
        "",
        "## Artifacts",
        "",
        f"- Total shard bytes: {total_bytes}.",
        f"- Total shard size GiB: {gib:.9f}.",
        f"- Nine-case comparison: {example_file}.",
        f"- Histograms: {histogram_file}.",
        f"- D4 audit: {D4_REPORT}.",
        "",
        "**P0.3 F1 AUTOMATED CHECKS: PASS.**",
        "**Nine-case visual review: PENDING DIRECTOR REVIEW.**",
        "",
    ]

    REPORT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(f"F1_REPORT={REPORT}")
    print(f"F1_EXAMPLES={example_file}")
    print(f"F1_HISTOGRAMS={histogram_file}")
    print(
        "P0_3_F1_AUTOMATED_CHECKS_PASS"
    )

    return 0


def main():
    parser = argparse.ArgumentParser()

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--self-test",
        action="store_true",
    )
    group.add_argument(
        "--run",
        action="store_true",
    )

    args = parser.parse_args()

    if args.self_test:
        self_test()
        return 0

    return run()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(
            "P0_3_F1_FAIL | "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(1)

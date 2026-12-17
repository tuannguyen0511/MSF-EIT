
#!/usr/bin/env python3
# CHANGED: Deng mask uses source gt_mask_64 without np.flipud.
# CHANGED: Move 79 previous Deng NPZ into the approved dated backup.
# CHANGED: Assert all 79 masks are flipped relative to old and voltages bitwise identical.
# CHANGED: Append 79 historical manifest records; preserve all earlier records.
# CHANGED: Preserve the approved KIT4 converter through its frozen code backup.

"""MSF-EIT Phase 0, P0.2 Deng mask orientation correction.

Director authorization: 2026-11-13.
Scope: Deng mask only. No voltage, material-group, KIT4 or F2 changes.

The previous P0.2 converter is preserved as:
    code/p02_convert_real_pre_maskfix_20261113.py

The approved KIT4 behavior is delegated to this frozen copy.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.io import loadmat


ROOT = Path(r"E:\Tuan\EIT\Deeplearning\MSF_EIT")

SOURCE = ROOT.parent / "data_thuctien" / "REAL_"
DENG = ROOT / "data_tok" / "deng"
KIT4 = ROOT / "data_tok" / "kit4"

REFERENCE = ROOT / "ref" / "j2c2_info.npz"
MANIFEST = ROOT / "manifest.csv"
REPORTS = ROOT / "reports"

OLD_CODE = (
    ROOT / "code"
    / "p02_convert_real_pre_maskfix_20261113.py"
)

BACKUP = DENG / "_backup_flipped_20261113"
STAGE = DENG / "_stage_mask_identity_20261113"

REPORT = (
    REPORTS / "P0_2_deng_mask_fix_20261113.md"
)

MANIFEST_BACKUP = (
    REPORTS / "manifest_before_deng_mask_fix_20261113.csv"
)

N_DENG = 79
N_KIT4 = 22

EXPECTED_GROUPS = Counter(
    acrylic=56,
    mixed=12,
    metal=11,
)

MANIFEST_FIELDS = [
    "path",
    "sha256",
    "p",
    "timestamp",
    "step",
]

FIX_REASON = "mask orientation fix 13/11"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def case_name(p: int) -> str:
    return f"eit_real_{p:02d}"


def manifest_key(path: str | Path) -> str:
    return (
        str(path)
        .replace("/", "\\")
        .casefold()
    )


def bitwise_equal(a, b) -> bool:
    a = np.asarray(a)
    b = np.asarray(b)

    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and a.tobytes(order="C") == b.tobytes(order="C")
    )


def read_npz(path: Path) -> dict:
    with np.load(
        path,
        allow_pickle=False,
    ) as source:
        return {
            key: source[key].copy()
            for key in source.files
        }


def load_manifest():
    if not MANIFEST.is_file():
        raise RuntimeError(
            f"Missing manifest: {MANIFEST}"
        )

    with MANIFEST.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        reader = csv.DictReader(stream)

        if reader.fieldnames != MANIFEST_FIELDS:
            raise RuntimeError(
                "Unexpected manifest schema: "
                f"{reader.fieldnames}"
            )

        rows = list(reader)

    latest = {}

    # Historical entries are permitted.
    # The last entry for a path is the active version.
    for row in rows:
        key = manifest_key(row["path"])
        latest[key] = row

    return rows, latest


def verify_manifest_hash(path: Path, latest: dict):
    key = manifest_key(path)

    if key not in latest:
        raise RuntimeError(
            f"No manifest entry for {path}"
        )

    actual = sha256(path)
    recorded = latest[key]["sha256"].lower()

    if actual != recorded:
        raise RuntimeError(
            f"SHA mismatch: {path}\n"
            f"recorded={recorded}\n"
            f"actual={actual}"
        )

    return actual


def snapshot_kit4(latest: dict) -> dict:
    hashes = {}

    for p in range(1, N_KIT4 + 1):
        path = KIT4 / f"{case_name(p)}.npz"

        if not path.is_file():
            raise RuntimeError(
                f"KIT4 missing: {path}"
            )

        hashes[p] = verify_manifest_hash(
            path, latest
        )

    return hashes


def source_group(mat: dict) -> str:
    if "material_group" not in mat:
        raise RuntimeError(
            "Missing material_group in Deng MAT"
        )

    raw = np.asarray(
        mat["material_group"]
    )

    if raw.size != 1:
        raise RuntimeError(
            "Invalid material_group dimensions"
        )

    label = str(raw.item()).strip().casefold()

    mapping = {
        "acrylic_nonconductive": "acrylic",
        "metal_conductive": "metal",
        "mixed_metal_acrylic": "mixed",
    }

    if label not in mapping:
        raise RuntimeError(
            f"Unknown Deng source group: {label}"
        )

    return mapping[label]


def source_voltages(mat: dict):
    result = []

    for name in (
        "vh_clean",
        "vi_clean",
        "v_diff_clean",
    ):
        array = np.asarray(
            mat[name]
        ).reshape(-1)

        if (
            array.shape != (208,)
            or array.dtype != np.float32
            or not np.isfinite(array).all()
        ):
            raise RuntimeError(
                f"Invalid {name}: "
                f"{array.shape}, {array.dtype}"
            )

        result.append(array)

    return tuple(result)


def verify_numeric_difference(vh, vi, vd):
    h = vh.astype(np.float64)
    i = vi.astype(np.float64)
    d = vd.astype(np.float64)

    error = np.abs(
        (i - h) - d
    )

    bound = np.finfo(np.float32).eps * (
        np.abs(i)
        + np.abs(h)
        + np.abs(d)
    )

    return (
        float(error.max()),
        bool(np.all(error <= bound)),
    )


def check_old_case(
    p: int,
    latest: dict,
    v_hom: np.ndarray,
):
    name = case_name(p)

    src_path = SOURCE / f"{name}.mat"
    old_path = DENG / f"{name}.npz"

    if not src_path.is_file():
        raise RuntimeError(
            f"Missing source: {src_path}"
        )

    if not old_path.is_file():
        raise RuntimeError(
            f"Missing current Deng NPZ: {old_path}"
        )

    old_sha = verify_manifest_hash(
        old_path, latest
    )

    original = read_npz(old_path)
    source_sha = sha256(src_path)

    metadata = json.loads(
        str(original["meta"].item())
    )

    if str(original["system_id"].item()) != "deng":
        raise RuntimeError(
            f"Incorrect system_id in {name}"
        )

    if str(original["case_id"].item()) != f"deng_{p:02d}":
        raise RuntimeError(
            f"Incorrect case_id in {name}"
        )

    if metadata.get("mask_transform") != "flipud":
        raise RuntimeError(
            f"{name}: old mask is not marked flipud"
        )

    if metadata.get("source_sha256") != source_sha:
        raise RuntimeError(
            f"{name}: source SHA provenance changed"
        )

    mat = loadmat(
        src_path,
        squeeze_me=True,
        struct_as_record=False,
    )

    group = source_group(mat)

    if metadata.get("material_group") != group:
        raise RuntimeError(
            f"{name}: material group mismatch"
        )

    source_mask = np.asarray(
        mat["gt_mask_64"]
    )

    if (
        source_mask.shape != (64, 64)
        or not np.isfinite(source_mask).all()
        or not np.isin(source_mask, (0, 1)).all()
    ):
        raise RuntimeError(
            f"{name}: invalid original source mask"
        )

    new_mask = source_mask.astype(np.uint8)

    old_mask = np.asarray(
        original["mask"]
    )

    if (
        old_mask.shape != (64, 64)
        or old_mask.dtype != np.uint8
    ):
        raise RuntimeError(
            f"{name}: invalid existing mask"
        )

    # Expected relation for the Director-approved correction.
    if not np.array_equal(
        new_mask,
        np.flipud(old_mask),
    ):
        raise RuntimeError(
            f"{name}: source mask != flipud(old mask)"
        )

    vh, vi, vd = source_voltages(mat)

    max_diff, within = verify_numeric_difference(
        vh, vi, vd
    )

    if not within:
        raise RuntimeError(
            f"{name}: source voltage difference FAIL"
        )

    expected_ref = vh.astype(np.float32)
    expected_obj = vi.astype(np.float32)

    expected_raw = (
        vi.astype(np.float64)
        - vh.astype(np.float64)
    ).astype(np.float32)

    for field, expected in (
        ("v_ref", expected_ref),
        ("v_obj", expected_obj),
        ("v_raw", expected_raw),
    ):
        if not bitwise_equal(
            original[field],
            expected,
        ):
            raise RuntimeError(
                f"{name}: existing {field} differs "
                "bitwise from source reconstruction"
            )

    corr = float(
        np.corrcoef(
            vh.astype(np.float64),
            v_hom,
        )[0, 1]
    )

    if (
        not np.isfinite(corr)
        or corr <= 0.9
    ):
        raise RuntimeError(
            f"{name}: reference correlation FAIL: {corr}"
        )

    if "gn_hpf" in original:
        raise RuntimeError(
            f"{name}: gn_hpf already exists; "
            "STOP before modifying a committed GN image"
        )

    # Make a new NPZ payload. Preserve all existing values.
    updated = {
        key: value.copy()
        for key, value in original.items()
    }

    # The only scientific data field changed is mask.
    updated["mask"] = new_mask

    metadata["mask_transform"] = "identity"
    metadata["mask_orientation_fix"] = FIX_REASON
    metadata["mask_orientation_fix_date"] = "2026-11-13"
    metadata["previous_npz_sha256"] = old_sha
    metadata["previous_mask_transform"] = "flipud"

    updated["meta"] = np.str_(
        json.dumps(
            metadata,
            sort_keys=True,
        )
    )

    # No other NPZ fields may change.
    for field in original:
        if field in ("mask", "meta"):
            continue

        if not bitwise_equal(
            original[field],
            updated[field],
        ):
            raise RuntimeError(
                f"{name}: unexpected change in {field}"
            )

    return {
        "p": p,
        "name": name,
        "path": old_path,
        "old_sha": old_sha,
        "source_sha": source_sha,
        "old": original,
        "new": updated,
        "group": group,
        "corr": corr,
        "max_diff": max_diff,
    }


def verify_new_case(record, new_path):
    name = record["name"]

    current = read_npz(new_path)
    previous = record["old"]

    if set(current) != set(previous):
        raise RuntimeError(
            f"{name}: NPZ keys changed"
        )

    if not np.array_equal(
        current["mask"],
        np.flipud(previous["mask"]),
    ):
        raise RuntimeError(
            f"{name}: corrected mask FAIL"
        )

    for field in previous:
        if field in ("mask", "meta"):
            continue

        if not bitwise_equal(
            current[field],
            previous[field],
        ):
            raise RuntimeError(
                f"{name}: {field} changed bitwise"
            )

    new_meta = json.loads(
        str(current["meta"].item())
    )

    if new_meta.get("mask_transform") != "identity":
        raise RuntimeError(
            f"{name}: corrected metadata FAIL"
        )

    if new_meta.get("previous_npz_sha256") != record["old_sha"]:
        raise RuntimeError(
            f"{name}: old SHA missing from metadata"
        )

    return sha256(new_path)


def verify_already_applied():
    _, latest = load_manifest()

    changed = 0
    voltage_ok = 0

    for p in range(1, N_DENG + 1):
        name = case_name(p)

        old_path = BACKUP / f"{name}.npz"
        new_path = DENG / f"{name}.npz"

        if not (
            old_path.is_file()
            and new_path.is_file()
        ):
            raise RuntimeError(
                "Existing mask-fix backup is incomplete. "
                "Do not rerun or overwrite."
            )

        old = read_npz(old_path)
        new = read_npz(new_path)

        if not np.array_equal(
            new["mask"],
            np.flipud(old["mask"]),
        ):
            raise RuntimeError(
                f"{name}: existing corrected mask FAIL"
            )

        for field in ("v_ref", "v_obj", "v_raw"):
            if not bitwise_equal(
                old[field],
                new[field],
            ):
                raise RuntimeError(
                    f"{name}: existing voltage changed"
                )

        verify_manifest_hash(
            new_path, latest
        )

        meta = json.loads(
            str(new["meta"].item())
        )

        if (
            meta.get("mask_transform") != "identity"
            or meta.get("previous_npz_sha256")
            != sha256(old_path)
        ):
            raise RuntimeError(
                f"{name}: corrected provenance FAIL"
            )

        changed += 1
        voltage_ok += 1

    if not REPORT.is_file():
        raise RuntimeError(
            "Corrected data exist but audit report is missing"
        )

    print(
        f"DENG_MASK_FIX_RECHECK={changed}/79 | PASS"
    )
    print(
        f"DENG_VOLTAGE_BITWISE={voltage_ok}/79 | PASS"
    )
    print("DENG_ALREADY_APPLIED=TRUE")

    return 0


def write_staged_manifest(records):
    target = STAGE / "manifest_next.csv"

    raw = MANIFEST.read_bytes()

    if not raw.endswith(
        (b"\n", b"\r")
    ):
        raise RuntimeError(
            "Manifest has no final newline; "
            "STOP to avoid corrupting historical rows"
        )

    target.write_bytes(raw)

    with target.open(
        "a",
        encoding="utf-8",
        newline="",
    ) as stream:
        writer = csv.writer(stream)

        for record in records:
            writer.writerow([
                str(record["path"]),
                record["new_sha"],
                str(record["p"]),
                datetime.now(timezone.utc).isoformat(),
                f"P0.2:deng:{FIX_REASON}",
            ])

    # Verify that every original row remains in place.
    with target.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        rows = list(csv.DictReader(stream))

    if len(rows) < N_DENG:
        raise RuntimeError(
            "Unexpected staged manifest length"
        )

    for record, row in zip(
        records, rows[-N_DENG:]
    ):
        if (
            manifest_key(row["path"])
            != manifest_key(record["path"])
            or row["sha256"] != record["new_sha"]
            or FIX_REASON not in row["step"]
        ):
            raise RuntimeError(
                "Staged manifest history check FAIL"
            )

    return target


def make_report(records, kit4_count):
    groups = Counter(
        record["group"]
        for record in records
    )

    content = [
        "# P0.2 Deng Mask Orientation Correction",
        "",
        "Date: 2026-11-13",
        "Authorized by: Project Director",
        "",
        "## Scientific correction",
        "",
        "- Previous stored mask: flipud(source mask).",
        "- Corrected stored mask: source mask, identity.",
        "- Source MAT files were read-only.",
        "- Exactly 79 historical NPZ files retained in backup.",
        "- Voltage vectors preserved bit-for-bit.",
        "- KIT4 NPZ files unchanged.",
        "- F2 files and generators untouched.",
        "- No new GN image was computed.",
        "- P0.2b D4 must be rerun after this correction.",
        "",
        "## Verification",
        "",
        f"- Files: {len(records)}/79.",
        f"- Groups: {dict(groups)}.",
        "- Mask relation: new == flipud(old), all 79.",
        "- v_ref/v_obj/v_raw: bitwise identical, all 79.",
        f"- KIT4 SHA unchanged: {kit4_count}/22.",
        f"- Source voltage maximum difference: "
        f"{max(r['max_diff'] for r in records):.12g}.",
        f"- Minimum Deng reference correlation: "
        f"{min(r['corr'] for r in records):.12g}.",
        "- Manifest: original entries preserved.",
        f"- New manifest records: {len(records)}.",
        f"- Reason: {FIX_REASON}.",
        "",
        "## Historical SHA-256 audit",
        "",
        "| Case | Old SHA-256 | New SHA-256 |",
        "|---|---|---|",
    ]

    for record in records:
        content.append(
            f"| {record['p']:02d} | "
            f"`{record['old_sha']}` | "
            f"`{record['new_sha']}` |"
        )

    content.extend([
        "",
        "**DENG MASK CORRECTION: PASS.**",
        "**P0.2b D4 REVALIDATION: PENDING.**",
        "",
    ])

    return "\n".join(content)


def commit_correction(records, kit4_before):
    # All 79 staged NPZ and the staged manifest exist.
    # Move old files to backup before installing new files.

    BACKUP.mkdir()

    moved = []
    installed = []
    manifest_replaced = False

    try:
        for record in records:
            old_path = record["path"]
            backup_path = BACKUP / old_path.name

            if backup_path.exists():
                raise RuntimeError(
                    f"Backup target exists: {backup_path}"
                )

            os.replace(
                old_path,
                backup_path,
            )
            moved.append(record)

        print(
            f"DENG_BACKUP_MOVED={len(moved)}/79"
        )

        if len(moved) != 79:
            raise RuntimeError(
                "Incomplete backup operation"
            )

        for record in records:
            staged_path = (
                STAGE / f"{record['name']}.npz"
            )

            os.replace(
                staged_path,
                record["path"],
            )
            installed.append(record)

        for record in records:
            actual = verify_new_case(
                record,
                record["path"],
            )

            if actual != record["new_sha"]:
                raise RuntimeError(
                    f"{record['name']}: final SHA mismatch"
                )

            backup_sha = sha256(
                BACKUP / f"{record['name']}.npz"
            )

            if backup_sha != record["old_sha"]:
                raise RuntimeError(
                    f"{record['name']}: backup SHA mismatch"
                )

        _, current_latest = load_manifest()

        kit4_after = snapshot_kit4(
            current_latest
        )

        if kit4_after != kit4_before:
            raise RuntimeError(
                "KIT4 SHA changed during Deng correction"
            )

        print(
            "DENG_KIT4_SHA_UNCHANGED=22/22 | PASS"
        )

        os.replace(
            STAGE / "manifest_next.csv",
            MANIFEST,
        )
        manifest_replaced = True

        _, updated_latest = load_manifest()

        for record in records:
            verify_manifest_hash(
                record["path"],
                updated_latest,
            )

        os.replace(
            STAGE / "audit_next.md",
            REPORT,
        )

    except Exception:
        # Restore the active dataset and manifest.
        # Keep the dated backup files for audit.
        if manifest_replaced:
            shutil.copy2(
                MANIFEST_BACKUP,
                MANIFEST,
            )

        for record in installed:
            live = record["path"]

            if live.exists():
                os.replace(
                    live,
                    STAGE / live.name,
                )

        for record in moved:
            old_copy = (
                BACKUP
                / f"{record['name']}.npz"
            )

            if old_copy.exists():
                shutil.copy2(
                    old_copy,
                    record["path"],
                )

        print(
            "DENG_MASK_FIX_ROLLBACK=ATTEMPTED"
        )
        print(
            "STOP: inspect backup, stage and manifest "
            "before any retry"
        )
        raise

    # A successful transaction leaves the backup intact.
    try:
        STAGE.rmdir()
    except OSError:
        print(
            f"DENG_EMPTY_STAGE_CLEANUP_PENDING={STAGE}"
        )


def run_deng_fix() -> int:
    if not OLD_CODE.is_file():
        raise RuntimeError(
            "Frozen previous converter missing. "
            f"Expected: {OLD_CODE}"
        )

    if BACKUP.exists():
        return verify_already_applied()

    for path in (
        STAGE,
        REPORT,
        MANIFEST_BACKUP,
    ):
        if path.exists():
            raise RuntimeError(
                "Pre-existing correction artifact. "
                f"STOP without overwrite: {path}"
            )

    if not SOURCE.is_dir():
        raise RuntimeError(
            f"Deng source missing: {SOURCE}"
        )

    _, latest = load_manifest()

    kit4_before = snapshot_kit4(
        latest
    )

    if not REFERENCE.is_file():
        raise RuntimeError(
            f"Missing j2c2 reference: {REFERENCE}"
        )

    with np.load(
        REFERENCE,
        allow_pickle=False,
    ) as reference:
        v_hom = np.asarray(
            reference["v_hom"],
            dtype=np.float64,
        ).reshape(-1)

    if (
        v_hom.size != 208
        or not np.isfinite(v_hom).all()
    ):
        raise RuntimeError(
            "Invalid j2c2 homogeneous reference"
        )

    # Read and validate every case before writing.
    records = []
    groups = Counter()

    for p in range(1, N_DENG + 1):
        record = check_old_case(
            p,
            latest,
            v_hom,
        )

        records.append(record)
        groups[record["group"]] += 1

    if groups != EXPECTED_GROUPS:
        raise RuntimeError(
            f"Deng material counts {groups} "
            f"!= {EXPECTED_GROUPS}"
        )

    print(
        "DENG_PREFLIGHT=79/79 | PASS"
    )
    print(
        f"DENG_GROUPS={dict(groups)} | PASS"
    )
    print(
        "DENG_MASK_SOURCE_IDENTITY=79/79 | PASS"
    )

    # Preflight passed. Stage all replacement files.
    STAGE.mkdir()

    for record in records:
        path = (
            STAGE / f"{record['name']}.npz"
        )

        np.savez_compressed(
            path,
            **record["new"],
        )

        record["new_sha"] = verify_new_case(
            record,
            path,
        )

    print(
        "DENG_STAGED_NPZ=79/79 | PASS"
    )

    # Preserve the entire previous manifest.
    shutil.copy2(
        MANIFEST,
        MANIFEST_BACKUP,
    )

    write_staged_manifest(
        records
    )

    report_text = make_report(
        records,
        len(kit4_before),
    )

    (
        STAGE / "audit_next.md"
    ).write_text(
        report_text,
        encoding="utf-8",
    )

    commit_correction(
        records,
        kit4_before,
    )

    print(
        "DENG_BACKUP_RETAINED="
        f"{BACKUP}"
    )
    print(
        "DENG_MASK_NEW_EQUALS_FLIPUD_OLD=79/79 | PASS"
    )
    print(
        "DENG_VOLTAGE_BITWISE=79/79 | PASS"
    )
    print(
        "DENG_MANIFEST_APPENDED=79 | PASS"
    )
    print(
        f"DENG_MASK_FIX_REPORT={REPORT}"
    )
    print(
        "P0_2_DENG_MASK_FIX_PASS"
    )
    print(
        "P0_2B_D4_RERUN=PENDING"
    )

    return 0


def self_test() -> int:
    sample = np.arange(
        4096,
        dtype=np.uint16,
    ).reshape(64, 64)

    old_mask = (
        sample % 7 == 0
    ).astype(np.uint8)

    source_mask = np.flipud(
        old_mask
    )

    assert np.array_equal(
        source_mask,
        np.flipud(old_mask),
    )

    assert not np.array_equal(
        source_mask,
        old_mask,
    )

    a = np.array(
        [0.1, -0.2, 0.3],
        dtype=np.float32,
    )

    b = a.copy()

    assert bitwise_equal(a, b)

    b[0] = np.nextafter(
        b[0],
        np.float32(1.0),
    )

    assert not bitwise_equal(a, b)

    assert len(
        range(1, N_DENG + 1)
    ) == 79

    assert len(
        range(1, N_KIT4 + 1)
    ) == 22

    print(
        "DENG_MASK_FIX_SELF_TEST=PASS | "
        "identity mask, flip verification, "
        "bitwise voltage comparison"
    )

    return 0


def main() -> int:
    if len(sys.argv) != 2:
        print(
            "Usage: p02_convert_real.py "
            "--self-test | --deng | "
            "--deng-mask-fix-20261113 | --kit4"
        )
        return 2

    mode = sys.argv[1]

    if mode == "--self-test":
        return self_test()

    if mode in (
        "--deng",
        "--deng-mask-fix-20261113",
    ):
        return run_deng_fix()

    if mode == "--kit4":
        # Run the exact approved converter snapshot.
        if not OLD_CODE.is_file():
            raise RuntimeError(
                f"Frozen KIT4 converter missing: {OLD_CODE}"
            )

        completed = subprocess.run([
            sys.executable,
            str(OLD_CODE),
            "--kit4",
        ], check=False)

        return completed.returncode

    print(
        f"Unsupported mode: {mode}"
    )

    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(
            f"P0_2_DENG_MASK_FIX_FAIL: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)

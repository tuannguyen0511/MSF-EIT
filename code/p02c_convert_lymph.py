# CHANGED: P0.2c protocol check accepts uniform reversed drive endpoints (i+1,i), never changes rows/signs.
# CHANGED: P0.2c File 2 converts the Director-approved 23 main + 12 secondary lymph conditions.
# CHANGED: Preserve original 208-channel order, 1 kHz reference, and raw XLSX voltage units.
# CHANGED: Export paired FD/WFD, locked HPF/Laplace reconstructions, and shared paper1_gt mask.
# CHANGED: Apply fail-closed source/protocol/correlation checks and SHA-audited, resumable outputs.
# CHANGED: Manifest history duplicates require newest record to match on-disk SHA; no manifest edits.
# CHANGED: Original raw workbook is the only possible strict 0.1% comparator; exact sheet matching is required.
# CHANGED: Retained 100-measurement workbook differences are diagnostics only, not original-source verification.
# CHANGED: Report frame reciprocity, original source coverage, and white-exterior figures.
"""P0.2c: read-only source XLSX -> 70 separately verified lymph NPZ files."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import posixpath
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"E:\Tuan\EIT\Deeplearning\MSF_EIT")
SRC = ROOT / "data_thuctien" / "Lymphe" / "Phantom.xlsx"
GT = ROOT / "ref" / "lymph_mask_id_paper1_gt.npz"
J2 = ROOT / "ref" / "j2c2_info.npz"
PROTO = ROOT / "ref" / "protocol_adj208.npz"
HPF = ROOT / "ref" / "R_gn_hpf.npz"
LAP = ROOT / "ref" / "R_gn_lap.npz"
OUT = ROOT / "data_tok" / "lymph"
REPORTS = ROOT / "reports"
MANIFEST = ROOT / "manifest.csv"
REPORT = REPORTS / "P0_2c_lymph.md"
HPF_SHA = "98f06f8c90a76b477743682dccdcd1a566786937bb57d4ddb5e61128a6e09cb9"
LAP_SHA = "16b4b1c113882f775a81746adfcaf794b9abea12934a5f29ed68f5f9cc2a1f40"
MANIFEST_HEADER = ["path", "sha256", "p", "timestamp", "step"]
FREQS = (50, 60, 70, 80, 90, 100)
# (sheet, concentration, block, frame role, output suffix): 4 main + 2 secondary.
FRAMES = [
    ("4Hole_3%", 3, ("B", "Q"), "main", "a"),
    ("4Hole_5%", 5, ("B", "Q"), "main", "a"),
    ("4Hole_7%", 7, ("B", "Q"), "main", "a"),
    ("4Hole_9%", 9, ("B", "Q"), "main", "a"),
    ("4Hole_7%", 7, ("S", "AH"), "secondary", "b"),
    ("4Hole_9%_0621", 9, ("B", "Q"), "secondary", "b"),
]
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PKG_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def fail(condition, message):
    if not condition:
        raise RuntimeError("P02C_STOP: " + message)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def colnum(label: str) -> int:
    n = 0
    for ch in label:
        n = n * 26 + ord(ch) - ord("A") + 1
    return n


def load_xlsx(path: Path, names: set[str]) -> dict:
    """Read cached values for cells A1:AH257 using Python standard OOXML support."""
    fail(path.is_file(), f"missing workbook {path}")
    with ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rmap = {e.get("Id"): e.get("Target") for e in rels.findall(PKG_REL + "Relationship")}
        sheets = {e.get("name"): e.get(REL + "id") for e in wb.iter(NS + "sheet")}
        fail(names.issubset(sheets), f"workbook missing sheets {sorted(names-set(sheets))}")
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in si.iter(NS + "t")) for si in root]
        result = {}
        for name in names:
            target = rmap[sheets[name]]
            entry = (target.lstrip("/") if target.startswith("/") else
                     posixpath.normpath(posixpath.join("xl", target)))
            fail(entry in z.namelist(), f"missing sheet XML {entry}")
            cells = {}
            with z.open(entry) as handle:
                for _, row in ET.iterparse(handle, events=("end",)):
                    if row.tag != NS + "row":
                        continue
                    number = int(row.get("r", "0"))
                    if 1 <= number <= 257:
                        for cell in row.findall(NS + "c"):
                            address = cell.get("r", "")
                            match = re.fullmatch(r"([A-Z]+)(\d+)", address)
                            if not match or colnum(match[1]) > colnum("AH"):
                                continue
                            node = cell.find(NS + "v")
                            typ = cell.get("t", "n")
                            if typ == "inlineStr":
                                node = cell.find(NS + "is")
                                value = "".join(t.text or "" for t in node.iter(NS + "t")) if node is not None else None
                            elif node is None:
                                value = None
                            elif typ == "s":
                                value = shared[int(node.text)]
                            elif typ == "b":
                                value = (node.text == "1")
                            elif typ in ("str", "e"):
                                value = node.text
                            else:
                                try:
                                    value = float(node.text)
                                except (ValueError, TypeError):
                                    value = node.text
                            cells[address] = value
                    row.clear()
            result[name] = cells
    return result


def header_frequency(value) -> int | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value) if float(value).is_integer() else None
    s = str(value).strip().lower().replace(" ", "")
    s = s.replace("khz", "").replace("k", "")
    if re.fullmatch(r"\d+(\.0+)?", s):
        return int(float(s))
    return None


def get_columns(cells: dict, block: tuple[str, str]) -> dict[int, str]:
    cols = {}
    for i in range(colnum(block[0]), colnum(block[1]) + 1):
        # Excel col number -> col letter, used only to address by header.
        n, letters = i, ""
        while n:
            n, rem = divmod(n - 1, 26)
            letters = chr(65 + rem) + letters
        freq = header_frequency(cells.get(letters + "1"))
        if freq is not None:
            fail(freq not in cols, f"duplicate frequency header {freq} in {block}")
            cols[freq] = letters
    fail(set((1, *FREQS)).issubset(cols), f"missing 1/50..100 kHz headers {block}: {cols}")
    return cols


def bool_mask(cells: dict) -> np.ndarray:
    values = []
    for row in range(2, 258):
        v = cells.get(f"A{row}")
        if isinstance(v, str):
            v = {"TRUE": 1, "FALSE": 0}.get(v.strip().upper(), v)
        fail(v is not None and v in (0, 1, False, True), f"invalid source channel mask A{row}: {v}")
        values.append(bool(v))
    return np.asarray(values, bool)


def column256(cells: dict, column: str) -> np.ndarray:
    vals = [cells.get(f"{column}{row}") for row in range(2, 258)]
    fail(all(v is not None and isinstance(v, (int, float)) for v in vals),
         f"missing/non-numeric values in {column}2:{column}257")
    x = np.asarray(vals, dtype=np.float64)
    fail(x.shape == (256,) and np.isfinite(x).all(), "invalid 256-channel XLSX column")
    return x


def expected_protocol():
    triples = [(i, j) for i in range(16) for j in range(16)
               if {i, (i + 1) % 16}.isdisjoint({j, (j + 1) % 16})]
    mask = np.array([((i, j) in set(triples)) for i in range(16) for j in range(16)], bool)
    inj = np.array([(i, (i+1)%16) for i,j in triples], np.int64)
    meas = np.array([(j, (j+1)%16) for i,j in triples], np.int64)
    fail(int(mask.sum()) == 208, "analytic AD/AD mask did not select 208 channels")
    return mask, inj, meas


def verify_protocol_orientation(inj: np.ndarray, meas: np.ndarray,
                                expected_inj: np.ndarray,
                                expected_meas: np.ndarray) -> str:
    """Verify each AD/AD row without channel reordering or polarity manipulation.

    The locked protocol_adj208.npz has drive endpoints (i+1,i), whereas
    the analytic row-major mask convention writes (i,i+1). Measurement
    endpoints are identical (j,j+1). This must hold for ALL 208 rows;
    mixed or shifted conventions fail closed. The measured XLSX amplitudes
    retain their sign rule sign(v_hom_j2c2), not a synthetic sign flip.
    """
    inj = np.asarray(inj)
    meas = np.asarray(meas)
    expected_inj = np.asarray(expected_inj)
    expected_meas = np.asarray(expected_meas)
    fail(inj.shape == meas.shape == expected_inj.shape == expected_meas.shape == (208, 2),
         f"protocol shape mismatch: inj={inj.shape}, meas={meas.shape}")
    fail(inj.dtype.kind in "iu" and meas.dtype.kind in "iu", "protocol electrode IDs must be integers")
    fail(np.all((inj >= 0) & (inj < 16)) and np.all((meas >= 0) & (meas < 16)),
         "protocol electrode IDs outside 0..15")
    fail(np.array_equal(meas, expected_meas),
         "measurement pair orientation/order differs from row-major AD/AD; STOP")
    original = np.array_equal(inj, expected_inj)
    reversed_all = np.array_equal(inj, expected_inj[:, ::-1])
    fail(original or reversed_all,
         "drive pair orientation/order differs from uniform expected or reversed AD/AD; STOP")
    fail(not (original and reversed_all), "degenerate protocol orientation")
    convention = "INJ_FORWARD_208" if original else "INJ_REVERSED_208"
    print("P02C_PROTOCOL_ROW_GEOMETRY=208/208 | PASS")
    print(f"P02C_PROTOCOL_DRIVE={convention} | PASS")
    print("P02C_PROTOCOL_MEAS=FORWARD_208 | PASS")
    print("P02C_PROTOCOL_CHANNEL_PERMUTATION=NONE | PASS")
    print("P02C_PROTOCOL_VOLTAGE_SIGN=UNCHANGED_SIGN_VHOM | PASS")
    return convention


def get_ref():
    fail(sha(HPF) == HPF_SHA and sha(LAP) == LAP_SHA, "locked R SHA changed")
    with np.load(PROTO, allow_pickle=False) as z:
        fail({"inj", "meas"}.issubset(z.files), "protocol missing inj/meas")
        inj, meas = z["inj"], z["meas"]
    emask, ei, em = expected_protocol()
    protocol_orientation = verify_protocol_orientation(inj, meas, ei, em)
    with np.load(J2, allow_pickle=False) as z:
        fail({"v_hom", "elec_angle_rad"}.issubset(z.files), "j2c2_info missing keys")
        hom = np.asarray(z["v_hom"], np.float64).reshape(-1)
        angles = np.asarray(z["elec_angle_rad"], np.float64).reshape(-1)
    fail(hom.shape == (208,) and np.isfinite(hom).all() and np.all(hom > 0),
         "v_hom must be finite, positive and 208-long")
    fail(angles.shape == (16,) and np.isfinite(angles).all(), "electrode angles malformed")
    a = np.mod(angles, 2 * np.pi)
    fail(abs(np.arctan2(np.sin(a[0]-np.pi/2), np.cos(a[0]-np.pi/2))) < 1e-5,
         "electrode E1 is not at 12 o'clock")
    fail(np.max(np.abs(np.angle(np.exp(1j*(np.diff(a)+np.pi/8))))) < 1e-5,
         "j2c2 electrode numbering is not clockwise")
    print(f"P02C_E1_ANGLE_DEG={np.degrees(a[0]):.6f} | clockwise | PASS")
    print("P02C_CHANNEL_MAPPING=IDENTITY_208 | PASS")
    Rs = {}
    for name, p in (("gn_hpf", HPF), ("gn_lap", LAP)):
        with np.load(p, allow_pickle=False) as z:
            fail({"R", "disk_mask", "linear_index_matlab_1based"}.issubset(z.files),
                 f"{name} missing R/schema keys")
            R = np.asarray(z["R"], np.float64)
            disk = np.asarray(z["disk_mask"], bool)
            indices = np.asarray(z["linear_index_matlab_1based"], np.int64).reshape(-1)
        fail(R.shape == (3228,208) and disk.shape == (64,64) and np.isfinite(R).all(),
             f"{name} R/disk shape invalid")
        fail(np.array_equal(indices, np.flatnonzero(disk.ravel(order="F")) + 1),
             f"{name} MATLAB index order invalid")
        Rs[name] = (R, disk, indices - 1)
    fail(np.array_equal(Rs["gn_hpf"][1], Rs["gn_lap"][1]), "HPF/Lap disk differs")
    with np.load(GT, allow_pickle=False) as z:
        labels = np.asarray(z["mask_id"])
        fail(str(z["geometry"].item()) == "paper1_gt", "GT geometry not paper1_gt")
    fail(labels.shape == (64,64) and np.array_equal(np.unique(labels), np.arange(6)),
         "GT labels invalid")
    fail(np.mean(np.where(labels == 1)[0]) < 32 and np.mean(np.where(labels == 3)[0]) > 32,
         "GT mask orientation is not row1=top")
    return emask, hom, angles, Rs, labels


def image_from_R(entry: tuple, vraw: np.ndarray) -> np.ndarray:
    R, disk, idx = entry
    flat = np.full(4096, np.nan, np.float64)
    flat[idx] = R @ np.asarray(vraw, np.float64)
    result = flat.reshape((64,64), order="F")
    fail(np.array_equal(np.isfinite(result), disk), "GN image disk mismatch")
    return result.astype(np.float32)


def reciprocity(full_ref: np.ndarray, emask: np.ndarray) -> float:
    pairs = [(i*16+j,j*16+i) for i in range(16) for j in range(i+1,16)
             if emask[i*16+j] and emask[j*16+i]]
    fail(len(pairs) == 104, "reciprocity 104 pairs expected")
    a = full_ref[[x for x,_ in pairs]]
    b = full_ref[[y for _,y in pairs]]
    den = (np.abs(a) + np.abs(b))/2
    fail(np.all(den>0), "reciprocity denominator has zero")
    return float(np.median(np.abs(a-b)/den))


def manifest_records():
    """Read append-only manifest without rewriting or silently accepting replaced files.

    A repeated path with a DIFFERENT SHA is historical only when its newest
    manifest record matches the actual on-disk file. Otherwise STOP. The
    newest record remains authoritative for all downstream source audits.
    """
    fail(MANIFEST.is_file(), "project manifest missing")
    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fail(reader.fieldnames == MANIFEST_HEADER,
             f"manifest schema changed: {reader.fieldnames}")
        records = {}
        history = {}
        for lineno, row in enumerate(reader, start=2):
            path_text = row.get("path", "").strip()
            hash_text = row.get("sha256", "").strip().lower()
            fail(bool(path_text) and re.fullmatch(r"[0-9a-f]{64}", hash_text) is not None,
                 f"manifest malformed row {lineno}")
            row["sha256"] = hash_text
            k = path_text.replace("/", "\\").casefold()
            previous = records.get(k)
            if previous is not None and previous["sha256"] != hash_text:
                h = history.setdefault(k, [previous["sha256"]])
                if h[-1] != hash_text:
                    h.append(hash_text)
            # For append-only manifests, the last record is the current version.
            records[k] = row
    for k, versions in history.items():
        latest = records[k]
        path = Path(latest["path"])
        if not path.is_absolute():
            path = ROOT / path
        fail(path.is_file(),
             f"manifest historical path missing on disk: {latest['path']} "
             f"history={versions} latest={latest['sha256']}")
        actual = sha(path)
        fail(actual == latest["sha256"],
             f"manifest latest SHA differs from disk: {latest['path']} "
             f"history={versions} latest={latest['sha256']} current={actual}")
        print("P02C_MANIFEST_HISTORY_LATEST_SHA=PASS "
              f"path={latest['path']} versions={len(versions)} "
              f"latest={latest['sha256'][:16]}")
    print(f"P02C_MANIFEST_HISTORY_RECONCILED={len(history)} | "
          "latest_SHA_matches_disk=YES | manifest_modified=NO | PASS")
    return records


def key(p: Path):
    return str(p).replace("/", "\\").casefold()


def emit(path: Path, payload: dict, records: dict):
    old = records.get(key(path))
    if path.exists():
        fail(old is not None and sha(path) == old["sha256"].lower(),
             f"existing NPZ unverified: {path}")
        with np.load(path, allow_pickle=False) as z:
            fail(set(z.files) == set(payload), f"existing NPZ keys differ: {path}")
            for k,v in payload.items():
                a,b = z[k],np.asarray(v)
                match = (np.array_equal(a,b,equal_nan=True) if a.dtype.kind in "fc"
                         else np.array_equal(a,b))
                fail(match, f"existing NPZ data differ at {k}: {path}")
        return False
    fail(old is None, f"manifest names missing file: {path}")
    stage = path.with_name(path.name + ".stage")
    fail(not stage.exists(), f"unresolved staged file: {stage}")
    with stage.open("wb") as f:
        np.savez_compressed(f, **payload)
    with np.load(stage, allow_pickle=False) as z:
        fail(set(z.files) == set(payload), "NPZ stage write corrupted")
    os.replace(stage, path)
    record = [str(path), sha(path), "1", datetime.now(timezone.utc).isoformat(), "P0.2c:lymph"]
    with MANIFEST.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(record)
    records[key(path)] = dict(zip(MANIFEST_HEADER, record))
    return True


def check_twin_lap_20(entry: tuple, records: dict):
    """P0.2c File-1 compatibility audit omitted by exporter: 20 closed twin FD cases."""
    data = ROOT / "data_tok" / "twin_paper1_gt"
    files = sorted(data.glob("twin_paper1_gt_cell*_rep*.npz"))
    fail(len(files)==2160, f"closed twin sample count {len(files)} != 2160")
    selected = [files[i] for i in np.linspace(0,2159,20,dtype=int)]
    max_error = 0.0
    for path in selected:
        rec = records.get(key(path))
        fail(rec is not None and sha(path)==rec["sha256"].lower(),
             f"closed twin file SHA not in manifest: {path}")
        with np.load(path,allow_pickle=False) as z:
            fd=np.asarray(z["v_raw"],np.float64).reshape(-1)
            saved=np.asarray(z["gn_lap"],np.float64)
        predicted=image_from_R(entry,fd).astype(float)
        valid=np.isfinite(saved)&np.isfinite(predicted)
        fail(valid.sum()==3228 and fd.shape==(208,), f"twin shape/mask invalid: {path}")
        err=float(np.linalg.norm((predicted-saved)[valid]) /
                  max(np.linalg.norm(saved[valid]),np.finfo(float).eps))
        max_error=max(max_error,err)
        fail(err < 1e-6, f"R_lap disagrees with closed twin GN Laplace: {path.name} err={err:.9g}")
    print(f"P02C_R_LAP_VS_TWIN_FD=20/20 | max_rel={max_error:.9g} <1e-6 | PASS")
    return max_error


def plot_data(frame_rows, cases, hom, labels):
    REPORTS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(12,5), constrained_layout=True)
    ax.plot(np.arange(1,209), hom/np.max(np.abs(hom)), label="j2c2 homogeneous", lw=2)
    for fr in frame_rows:
        ref = fr["v_ref"]
        ax.plot(np.arange(1,209),ref/np.max(np.abs(ref)), label=fr["label"],alpha=.75,lw=.9)
    ax.set(xlabel="AD/AD channel",ylabel="value / max absolute value",title="Lymph 1 kHz reference U-shape (plot normalization only)")
    ax.legend(fontsize=8,ncol=2)
    fig.savefig(REPORTS/"P0_2c_lymph_ushape.png",dpi=150)
    plt.close(fig)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("white")
    def grid_plot(role,definition,filename):
        rows = [3,5,7,9] if role=="main" else [7,9]
        fig, axes = plt.subplots(len(rows),6,figsize=(17,3.1*len(rows)),squeeze=False,constrained_layout=True)
        items = [cases[(pct,"a" if role=="main" else "b", f,definition)]
                 for pct in rows for f in FREQS if (pct,"a" if role=="main" else "b",f,definition) in cases]
        vmax = max(float(np.nanmax(np.abs(p["gn_lap"]))) for p in items)
        fail(np.isfinite(vmax) and vmax>0, f"zero image scale for {role}/{definition}")
        for i,pct in enumerate(rows):
            for j,freq in enumerate(FREQS):
                a = axes[i,j]
                p = cases.get((pct,"a" if role=="main" else "b",freq,definition))
                a.set_xticks([]);a.set_yticks([])
                if p is None:
                    a.set_facecolor("white")
                    a.text(.5,.5,"excluded\n5% / 100 kHz",ha="center",va="center",transform=a.transAxes)
                else:
                    a.imshow(np.ma.masked_invalid(p["gn_lap"]),origin="upper",cmap=cmap,vmin=-vmax,vmax=vmax)
                    for lab in range(1,6):
                        a.contour(labels==lab,levels=[.5],colors="black" if lab<5 else "gray",linewidths=.5)
                if i==0:a.set_title(f"{freq} kHz")
                if j==0:a.set_ylabel(f"{pct}% BSA")
        import matplotlib.colors as colors
        sm=plt.cm.ScalarMappable(norm=colors.Normalize(vmin=-vmax,vmax=vmax),cmap=cmap)
        fig.colorbar(sm,ax=axes.ravel().tolist(),shrink=.75,label="GN Laplace relative change (signed)")
        fig.suptitle(f"Lymph {role} | 1 kHz reference | {definition.upper()} | outside disk white")
        fig.savefig(REPORTS/filename,dpi=150)
        plt.close(fig)
    grid_plot("main","fd","P0_2c_lymph_main_fd.png")
    grid_plot("main","wfd","P0_2c_lymph_main_wfd.png")
    grid_plot("secondary","fd","P0_2c_lymph_secondary_fd.png")
    grid_plot("secondary","wfd","P0_2c_lymph_secondary_wfd.png")


def selftest():
    emask, ei, em = expected_protocol()
    fail(emask.sum()==208 and len(ei)==208 and len(em)==208, "protocol selftest")
    assert verify_protocol_orientation(ei[:, ::-1], em, ei, em) == "INJ_REVERSED_208"
    assert verify_protocol_orientation(ei, em, ei, em) == "INJ_FORWARD_208"
    for mutant_inj, mutant_meas in (
        (np.roll(ei[:, ::-1], 1, axis=0), em),  # shifted rows
        (np.column_stack((ei[:1, 0], ei[:1, 1])).repeat(208, axis=0), em),
        (np.vstack((ei[:1], ei[1:, ::-1])), em),  # mixed drive conventions
        (ei[:, ::-1], em[:, ::-1]),  # measurement polarity reversed
        (ei[:, ::-1] + 1, em),  # 1-based indexing
    ):
        try:
            verify_protocol_orientation(mutant_inj, mutant_meas, ei, em)
        except RuntimeError as ex:
            assert str(ex).startswith("P02C_STOP:"), ex
        else:
            raise AssertionError("P02C_PROTOCOL_MUTATION_NOT_REJECTED")
    print("P02C_SELFTEST_PROTOCOL_CONVENTION_STRICT_208=PASS")
    a=np.array([1,2,3],dtype=np.float32)
    b=2*a
    alpha=np.float32(np.dot(b.astype(float),a.astype(float))/np.dot(a.astype(float),a.astype(float)))
    fd=b-a
    wfd=(b.astype(float)-float(alpha)*a.astype(float)).astype(np.float32)
    fail(alpha==2 and np.array_equal(fd,a) and np.count_nonzero(wfd)==0,
         "FD/WFD analytic selftest")
    print("P02C_SELFTEST_PROTOCOL_208_FD_WFD=PASS")


def main():
    selftest()
    if len(sys.argv)>1 and sys.argv[1]=="--selftest":
        return
    if len(sys.argv)>1 and sys.argv[1]=="--audit-manifest":
        manifest_records()
        print("P02C_MANIFEST_READONLY_AUDIT=PASS")
        return
    inputs=[SRC,GT,J2,PROTO,HPF,LAP,MANIFEST]
    fail(all(p.is_file() for p in inputs), "required inputs missing: " +
         ", ".join(str(p) for p in inputs if not p.is_file()))
    manifest=manifest_records()
    emask,hom,angles,Rs,labels=get_ref()
    rcheck=check_twin_lap_20(Rs["gn_lap"],manifest)
    source_sha,gt_sha=sha(SRC),sha(GT)
    sheets=load_xlsx(SRC,{x[0] for x in FRAMES})
    frame_rows=[];cases={};stats=[];file_data={}
    for sheet,pct,block,role,suffix in FRAMES:
        cells=sheets[sheet]
        rowmask=bool_mask(cells)
        fail(np.array_equal(rowmask,emask), f"{sheet} channel mask does not match protocol")
        cols=get_columns(cells,block)
        ref_full=column256(cells,cols[1]);ref64=ref_full[emask]
        fail(np.all(ref64>0),f"{sheet} nonpositive 1 kHz amplitude")
        vref=ref64.astype(np.float32)*np.sign(hom).astype(np.float32)
        corr=float(np.corrcoef(vref.astype(float),hom)[0,1])
        fail(np.isfinite(corr) and corr>0.8, f"{sheet}/{suffix} corr(v_ref,v_hom)={corr:.9g} <=0.8")
        ratio=float(np.linalg.norm(vref.astype(float))/np.linalg.norm(hom))
        rec=reciprocity(ref_full,emask)
        frame_rows.append(dict(label=f"{sheet}/{suffix}",v_ref=vref,correlation=corr,
                               ratio=ratio,reciprocity=rec,ref_mismatch=corr<.9))
        print(f"P02C_FRAME={sheet}/{suffix} ref_corr={corr:.6f} ref_ratio={ratio:.6g} "
              f"reciprocity_median_pct={rec*100:.4f} mismatch={corr<.9}")
        for freq in FREQS:
            arr=column256(cells,cols[freq])[emask]
            if pct==5 and suffix=="a" and freq==100:
                fail(np.count_nonzero(arr==0)==4, "expected exactly four bad 5%/100k channels")
                print("P02C_EXCLUDED_5PCT_100K_FOUR_ZEROS=PASS")
                continue
            fail(np.isfinite(arr).all() and np.all(arr>0),
                 f"{sheet}/{suffix}/{freq}k has missing/bad selected channel")
            vobj=arr.astype(np.float32)*np.sign(hom).astype(np.float32)
            a64=vref.astype(float);b64=vobj.astype(float)
            awfd=np.float32(np.dot(a64,b64)/np.dot(a64,a64))
            fail(np.isfinite(awfd),"nonfinite WFD alpha")
            caseID=f"lymph_{pct}pct_{suffix}_{freq}k"
            fd_ratio=float(np.linalg.norm(b64-a64)/np.linalg.norm(a64))
            wfd_ratio=float(np.linalg.norm(b64-float(awfd)*a64)/np.linalg.norm(a64))
            stats.append(dict(case=caseID,frame_role=role,ref_column=cols[1],
                              obj_column=cols[freq],alpha=float(awfd),
                              fd_ratio=fd_ratio,wfd_ratio=wfd_ratio))
            for definition in ("fd","wfd"):
                alpha=np.float32(1 if definition=="fd" else awfd)
                raw=(b64-float(alpha)*a64).astype(np.float32)
                meta=dict(sheet=sheet,ref_column=cols[1],obj_column=cols[freq],
                          frame_role=role,source_sha256=source_sha,gt_sha256=gt_sha,
                          R_hpf_sha256=HPF_SHA,R_lap_sha256=LAP_SHA,
                          units="xlsx_raw",sign_rule="sign(v_hom_j2c2)",
                          ref_mismatch=bool(corr<.9),channel_map="identity",
                          geometry="paper1_gt",reciprocity_median=rec,
                          reference_correlation=corr,ref_norm_ratio=ratio)
                payload=dict(system_id=np.str_("lymph"),case_id=np.str_(caseID),
                             split=np.str_("test"),v_ref=vref,v_obj=vobj,
                             v_raw=raw,v_def=np.str_(definition),alpha=alpha,
                             f_hz=np.float32(freq*1000),fref_hz=np.float32(1000),
                             clean=np.bool_(False),mask=np.isin(labels,[1,2,3,4]).astype(np.uint8),
                             mask_id=labels.astype(np.uint8),
                             elec_angle_rad=angles.astype(np.float32),
                             elec_width_frac=np.float32(.019),radius_m=np.float32(.045),
                             gn_hpf=image_from_R(Rs["gn_hpf"],raw),
                             gn_lap=image_from_R(Rs["gn_lap"],raw),
                             meta=np.str_(json.dumps(meta,sort_keys=True)))
                k=(pct,suffix,freq,definition)
                fail(k not in cases, f"duplicate condition {k}")
                cases[k]=payload
                file_data[OUT/f"{caseID}_{definition}.npz"]=payload
    fail(len(stats)==35 and len(cases)==70,"expected 35 conditions / 70 FD-WFD outputs")
    print("P02C_CONDITIONS=23_MAIN+12_SECONDARY=35 | PASS")
    print("P02C_PLANNED_NPZ=70/70 | PASS")
    # Scientific provenance gate: DO NOT substitute the retained 100-measurement
    # summary workbook for the actual original "Raw Data (Final)/EIT" workbook.
    # Only explicitly matching sheet names and frequency headers are eligible
    # for the strict <=0.1% test.  "4Hole_" cannot safely be assumed to
    # identify any particular "4Hole_3%" / "4Hole_5%" acquisition.
    raw_relative = Path("Raw Data (Final)")/"EIT"/"image_3%4%"/"Phantom3%.4%.xlsx"
    original_candidates = [
        ROOT/"data_thuctien"/"Lymphe"/raw_relative,
        ROOT.parent/"data_thuctien"/"Lymphe"/raw_relative,
        ROOT/"data_thuctien"/"Lymphe"/"Ingrid Final"/raw_relative,
        ROOT.parent/"data_thuctien"/"Lymphe"/"Ingrid Final"/raw_relative,
    ]
    raw_matches = [x for x in original_candidates if x.is_file()]
    # Multiple locations are permitted only if their bytes are identical.
    if raw_matches:
        hashes = {sha(x) for x in raw_matches}
        fail(len(hashes)==1, "conflicting original raw workbook copies; STOP")
    original_raw = raw_matches[0] if raw_matches else None
    raw_comparisons = []
    raw_status = []
    if original_raw:
        from zipfile import ZipFile as _ZipFile
        with _ZipFile(original_raw) as z:
            wbroot=ET.fromstring(z.read("xl/workbook.xml"))
            raw_sheet_names={x.get("name") for x in wbroot.iter(NS+"sheet")}
        common = set(sheet for sheet, *_ in FRAMES) & raw_sheet_names
        raw_sheets=load_xlsx(original_raw,common) if common else {}
        print(f"P02C_ORIGINAL_RAW_FOUND={original_raw} sha256={sha(original_raw)} "
              f"sheets={','.join(sorted(raw_sheet_names))}")
    else:
        raw_sheets={}
        print("P02C_ORIGINAL_RAW_WORKBOOK=SOURCE_NOT_AVAILABLE | REPORT_ONLY")
    for sheet,pct,block,role,suffix in FRAMES:
        frame_id=f"{sheet}/{suffix}"
        if sheet not in raw_sheets:
            raw_status.append((frame_id,"NO_MATCHING_ORIGINAL_SHEET",None))
            print(f"P02C_ORIGINAL_RAW_FRAME={frame_id} NO_MATCHING_ORIGINAL_SHEET | REPORT_ONLY")
            continue
        # This branch strictly enforces 0.1% on the original workbook, not the
        # retained summary.  No arbitrary sheet-name or B:Q/S:AH remapping.
        raw_columns=get_columns(raw_sheets[sheet],block)
        new_columns=get_columns(sheets[sheet],block)
        rmask=bool_mask(raw_sheets[sheet])
        fail(np.array_equal(rmask,emask),
             f"original raw workbook channel mask differs: {frame_id}")
        frame_max=0.0
        for f in (1,*FREQS):
            if pct==5 and suffix=="a" and f==100: continue
            x=column256(sheets[sheet],new_columns[f])[emask]
            y=column256(raw_sheets[sheet],raw_columns[f])[emask]
            dif=float(np.max(np.abs(x-y)/np.maximum(np.abs(y),np.finfo(float).tiny)))
            fail(np.isfinite(dif) and dif<=.001,
                 f"original RAW workbook comparison {frame_id}/{f}k "
                 f"{dif:.9g} >0.1%; STOP")
            raw_comparisons.append(dif)
            frame_max=max(frame_max,dif)
        raw_status.append((frame_id,"MATCHED_STRICT_0P1_PASS",frame_max))
        print(f"P02C_ORIGINAL_RAW_FRAME={frame_id} "
              f"MATCHED_STRICT_0P1_PASS max_rel={frame_max:.9g}")
    print(f"P02C_ORIGINAL_RAW_MATCHED_COLUMNS={len(raw_comparisons)} | "
          f"nonmatched_frames={sum(x[1]=='NO_MATCHING_ORIGINAL_SHEET' for x in raw_status)} "
          "| NO_CLAIM_FOR_UNMATCHED")
    if not raw_comparisons:
        print("P02C_ORIGINAL_RAW_0P1PCT_CROSSCHECK=NOT_VERIFIED "
              "| sheet_identity_not_established | REPORT_ONLY")

    # Supplementary retrospective diagnostic only: two different workbooks
    # cannot be assumed to be acquisition-identical. Differences are preserved.
    retained_candidates=[ROOT/"data_thuctien"/"Lymphe"/"Phantom_4Hole_100Measurements.xlsx",
                         ROOT.parent/"data_thuctien"/"Lymphe"/"Phantom_4Hole_100Measurements.xlsx"]
    retained=next((x for x in retained_candidates if x.is_file()),None)
    retained_diffs=[];retained_rows=[]
    if retained:
        old=load_xlsx(retained,{"4Hole_3%","4Hole_5%","4Hole_7%","4Hole_9%"})
        for sheet,pct,block,role,suffix in FRAMES:
            if role=="secondary" and sheet!="4Hole_7%": continue
            old_cols=get_columns(old[sheet],block)
            new_cols=get_columns(sheets[sheet],block)
            for f in (1,*FREQS):
                if pct==5 and suffix=="a" and f==100: continue
                x=column256(sheets[sheet],new_cols[f])[emask]
                y=column256(old[sheet],old_cols[f])[emask]
                dif=float(np.max(np.abs(x-y)/np.maximum(np.abs(y),np.finfo(float).tiny)))
                retained_diffs.append(dif)
                retained_rows.append((f"{sheet}/{suffix}",f,dif))
        fail(len(retained_diffs)==34,
             f"unexpected retained summary comparison columns: {len(retained_diffs)}")
        excessive=sum(d>.001 for d in retained_diffs)
        print(f"P02C_RETAINED_100MEAS_DIAGNOSTIC={len(retained_diffs)}_COLUMNS "
              f"max_rel={max(retained_diffs):.9g} above_0p1pct={excessive} "
              "| REPORT_ONLY_NOT_ORIGINAL_RAW")
        for sheet,f,dif in retained_rows:
            if dif>.001:
                print(f"P02C_RETAINED_DIFFERENCE={sheet}/{f}k "
                      f"rel={dif:.9g} | REPORT_ONLY")
    else:
        print("P02C_RETAINED_100MEAS_DIAGNOSTIC=SOURCE_NOT_AVAILABLE | REPORT_ONLY")
    # Full preflight complete before committing artifacts.
    OUT.mkdir(parents=True,exist_ok=True);REPORTS.mkdir(parents=True,exist_ok=True)
    reused=written=0
    for path,payload in file_data.items():
        if emit(path,payload,manifest):written+=1
        else:reused+=1
    fail(len(list(OUT.glob("lymph_*pct_*k_*.npz")))==70,
         "output directory does not contain exactly 70 lymph NPZ")
    current=manifest_records()
    for path in file_data:
        fail(key(path) in current and sha(path)==current[key(path)]["sha256"],
             f"post-write manifest SHA audit failed: {path}")
    print(f"P02C_NPZ_SHA_AUDIT=70/70 | PASS written={written} reused={reused}")
    plot_data(frame_rows,cases,hom,labels)
    report=["# P0.2c | Lymph FD/WFD conversion", "",
            "**Status: 70/70 NPZ, SHA verified, no model selection.**", "",
            f"- Source: `{SRC}`; SHA256 `{source_sha}`.",
            f"- Shared GT: `{GT}`; SHA256 `{gt_sha}`; geometry `paper1_gt`.",
            f"- R_hpf SHA256 `{HPF_SHA}`; R_lap SHA256 `{LAP_SHA}`.",
            "- Channel order: identity AD/AD 208. Locked protocol: uniform reversed DRIVE endpoints "+
            "(i+1,i), measurement endpoints (j,j+1); no channel reordering or voltage sign inversion.",
            "- Electrode 1: 12 o'clock, clockwise; sign=sign(v_hom_j2c2), no voltage rescaling.",
            "- Main: 23 frequency conditions; secondary: 12; FD+WFD=70 files.",
            "- 5%/100 kHz excluded: exactly four zero-valued selected channels.",
            "- 0.8 correlation cutoff enforced; <0.9 is reported as ref_mismatch.",
            f"- R_lap reproduces 20 SHA-verified closed twin FD GN Laplace images, max relative error {rcheck:.9g} (<1e-6).",
            "- Reciprocity median uses 104 undirected injection/measurement exchanged pairs, abs(a-b)/mean(abs(a),abs(b)).",
            (f"- Original raw workbook: `{original_raw}`; SHA256 `{sha(original_raw)}`."
             if original_raw else "- Original raw workbook: SOURCE_NOT_AVAILABLE; no source-match claim."),
            f"- Original raw exact-sheet comparisons <=0.1%: {len(raw_comparisons)} frequency columns; "
            f"unmatched frames: {sum(row[1]=='NO_MATCHING_ORIGINAL_SHEET' for row in raw_status)}/6; "
            "unmatched means NO SOURCE COMPARISON, not PASS.",
            (f"- Retained 100-measurement workbook (NOT the original raw source): "
             f"{len(retained_diffs)} columns; max relative difference "
             f"{max(retained_diffs):.9g}; {sum(x>.001 for x in retained_diffs)} columns exceed 0.1%; "
             "REPORT ONLY; different provenance."
             if retained_diffs else "- Retained 100-measurement workbook: SOURCE_NOT_AVAILABLE; report only."),
            "- Original-source <=0.1% gate is NOT VERIFIED if no exact, scientifically mapped sheets were found.",
            "- GN images: NaN outside disk; signed red-positive/blue-negative; no localization/CNR evaluated.",
            "", "## Reference frames", "",
            "| Sheet/frame | corr(v_ref, v_hom) | mismatch | ||v_ref||/||v_hom|| | reciprocity median (%) |",
            "|---|---:|:---:|---:|---:|" ]
    for f in frame_rows:
        report.append(f"| {f['label']} | {f['correlation']:.6f} | {f['ref_mismatch']} | {f['ratio']:.6g} | {100*f['reciprocity']:.4f} |")
    report.extend(["", "## Original raw workbook frame matching", "",
                   "| Frame | Status | Max relative difference |",
                   "|---|---|---:|"])
    for frame_id,status,max_value in raw_status:
        value=f"{max_value:.9g}" if max_value is not None else "not available"
        report.append(f"| {frame_id} | {status} | {value} |")
    report.extend(["", "## Retained 100-measurement workbook diagnostic", "",
                   "**This workbook is NOT substituted for the original raw acquisition. "
                   "A difference above 0.1% is reported, not silently accepted as an original-source match.**", "",
                   "| Frame | Frequency (kHz) | Max relative difference |",
                   "|---|---:|---:|"])
    for frame_id,f,dif in retained_rows:
        report.append(f"| {frame_id} | {f} | {dif:.9g} |")
    report.extend(["", "## Per-frequency FD/WFD diagnostics (report-only)", "",
                   "| Case | frame | ref col | obj col | alpha WFD | ||fd||/||ref|| | ||wfd||/||ref|| |",
                   "|---|---|---|---|---:|---:|---:|"])
    for s in stats:
        report.append(f"| {s['case']} | {s['frame_role']} | {s['ref_column']} | {s['obj_column']} | "
                      f"{s['alpha']:.9g} | {s['fd_ratio']:.9g} | {s['wfd_ratio']:.9g} |")
    report.extend(["", "## Figures", "",
                   "- `P0_2c_lymph_ushape.png` (all six reference frames and normalized j2c2 reference).",
                   "- `P0_2c_lymph_main_fd.png`, `P0_2c_lymph_main_wfd.png` (4x6; excluded cell white).",
                   "- `P0_2c_lymph_secondary_fd.png`, `P0_2c_lymph_secondary_wfd.png` (2x6).",
                   "", "**P02C_LYMPH_PASS (conversion and data integrity); original raw source comparison "
                   "remains limited to verified matching sheets only; pending P1.6 MATLAB Table 2 comparison.**", ""])
    body="\n".join(report)
    if REPORT.exists():
        fail(REPORT.read_text(encoding="utf-8")==body,"existing P0_2c_lymph.md differs; no overwrite")
    else:
        REPORT.write_text(body,encoding="utf-8")
    print("P02C_FRAMES=6/6 | PASS")
    print("P02C_NPZ=70/70 | PASS")
    print("P02C_REPORT="+str(REPORT))
    print("P02C_LYMPH_PASS")

if __name__=="__main__":
    main()

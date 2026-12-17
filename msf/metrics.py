#!/usr/bin/env python3
# P1.6 B5 | MSF-EIT | one-source-file implementation
# Scientific core: exact text port of p05b_eval.py (source SHA lock below).
# No model, training, data regeneration, rescaling, or source modification.
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import ast
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any
import numpy as np
from scipy.ndimage import label as connected_label

EXPECTED_GT_SHA = "eaa24e1150b30dbd430ba22aebd81e36d4c5ab279171d830421e9028c4652dcc"
EXPECTED_P05B_SHA = "1d72f6ef08b9a548881cb013749ae6a868f64a4f852c3df1008c900b5bd348be"
EXPECTED_MATLAB_SHA = "e77c068fd2aaee7cfa4a5eef0e2e1202d9b3c99d6bc133411c9884f983427109"
EXPECTED_M1_OLD_REPORT_SHA = "30441746a36ebd279992488b3740ef069f3c112d2ac352133addef5bc998f118"
EXPECTED_CSV24_SHA = "636253c62a8235b7c6339c9b34ad4b85826a4d93468bf48ae22ad543ed34bbeb"
EXPECTED_CSV96_SHA = "84e42b8b2dc12acc8ce2dfe8576a2f9b76279940021e1f2126d616d06d4b4987"
CAVITY_NAMES = {1:"I", 2:"II", 3:"III", 4:"IV"}
N = 64
R_MM = 45.0
STEP = 2.0 / N
STRUCT8 = np.ones((3,3), dtype=np.uint8)
FREQS = (50,60,70,80,90,100)
PCTS = (3,5,7,9)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def stop(msg: str):
    raise RuntimeError("P16_B5_STOP: " + msg)


def require(cond: bool, msg: str):
    if not cond:
        stop(msg)


def exact_input(path: Path, digest: str, label: str):
    require(path.is_file(),f"{label}_MISSING: {path}")
    require(sha256(path)==digest,f"{label}_SHA_MISMATCH: {path}")


def normpath(path: Path) -> str:
    return str(path).replace("/",chr(92)).casefold()


def audit_manifest(root:Path, files:list[Path]) -> None:
    path=root/"manifest.csv"
    require(path.is_file(),"MANIFEST_MISSING")
    targets={normpath(p):p for p in files}
    current={}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader=csv.DictReader(f)
        require({"path","sha256"}.issubset(reader.fieldnames or []),"MANIFEST_COLS_MISSING")
        for r in reader:
            key=r["path"].replace("/",chr(92)).casefold()
            if key in targets:
                current[key]=r["sha256"].strip().lower()
    require(len(current)==len(targets),f"LYMPH_MANIFEST_MISSING={len(targets)-len(current)}")
    for key,p in targets.items():
        require(sha256(p)==current[key],f"LYMPH_NPZ_SHA_MISMATCH: {p.name}")
    print(f"P16_M2_NPZ_MANIFEST={len(files)}/{len(files)} | PASS",flush=True)


def verify_scientific_port(root:Path) -> None:
    path=root/"code"/"p05b_eval.py"
    # If code has changed, reject instead of silently changing the metric definitions.
    exact_input(path,EXPECTED_P05B_SHA,"P05B_FROZEN_SOURCE")
    a=ast.parse(path.read_text(encoding="utf-8-sig"))
    b=ast.parse(Path(__file__).read_text(encoding="utf-8-sig"))
    names={"shifted_mask_nn","build_geometry","load_geometry", "component_at_peak", "evaluate_roi", "verify_image"}
    def nodes(tree):
        return {n.name:n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names}
    aa,bb=nodes(a),nodes(b)
    require(set(aa)==names and set(bb)==names,"METRIC_PORT_FN_SET")
    for name in sorted(names):
        require(ast.dump(aa[name],include_attributes=False)==ast.dump(bb[name],include_attributes=False),
                f"METRIC_PORT_AST_DIFF: {name}")
    print("P16_M2_PORT_P05B_AST=6/6_IDENTICAL | PASS",flush=True)


@dataclass(frozen=True)
class Geometry:
    mask: np.ndarray
    disk: np.ndarray
    x: np.ndarray
    y: np.ndarray
    target: dict[int, dict[str, Any]]


def shifted_mask_nn(mask: np.ndarray, xq: np.ndarray, yq: np.ndarray) -> np.ndarray:
    """Sample the 64x64 top-row-high Cartesian grid by nearest neighbor."""
    col = np.floor((xq / STEP + (N - 1) / 2) + .5).astype(int)
    row = np.floor(((N - 1) / 2 - yq / STEP) + .5).astype(int)
    inbounds = (row >= 0) & (row < N) & (col >= 0) & (col < N)
    result = np.zeros((N, N), dtype=bool)
    result[inbounds] = mask[row[inbounds], col[inbounds]]
    return result


def build_geometry(mask: np.ndarray) -> Geometry:
    if mask.shape != (N, N) or mask.dtype != np.uint8:
        raise ValueError("MASK64_SHAPE_OR_TYPE_INVALID")
    x1 = (np.arange(N) - (N - 1) / 2) * STEP
    y1 = ((N - 1) / 2 - np.arange(N)) * STEP
    x, y = np.meshgrid(x1, y1)
    disk = x*x + y*y <= 1.0
    if int(np.count_nonzero(disk)) != 3228:
        raise ValueError("DISK3228_INVALID")
    if not np.array_equal(np.unique(mask), np.arange(6)):
        raise ValueError("MASK64_LABEL_SET_INVALID")
    if np.any(mask[~disk] != 0):
        raise ValueError("MASK64_OUTSIDE_NOT_BACKGROUND")
    if not (float(y[mask == 1].mean()) > 0 and float(x[mask == 2].mean()) > 0
            and float(y[mask == 3].mean()) < 0 and float(x[mask == 4].mean()) < 0):
        raise ValueError("MASK64_ORIENTATION_INVALID")
    out: dict[int, dict[str, Any]] = {}
    real_gt = (mask >= 1) & (mask <= 4)
    all_exclusions = real_gt | (mask == 5)
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    for cavity in range(1, 5):
        gt = (mask == cavity)
        center = (float(x[gt].mean()), float(y[gt].mean()))
        req = math.sqrt(int(gt.sum()) * STEP * STEP / math.pi)
        rroi = 1.5 * req
        roi = disk & ((x-center[0])**2 + (y-center[1])**2 <= rroi**2)
        if np.any(gt & ~roi):
            raise ValueError(f"ROI_NOT_CONTAINING_GT_{cavity}")
        bg = roi & ~all_exclusions
        peak_eligible = roi & (mask != 5)
        if np.count_nonzero(bg) < 2 or not np.any(peak_eligible):
            raise ValueError(f"ROI_LOCAL_BACKGROUND_EMPTY_{cavity}")
        decoy_center = (c*center[0]-s*center[1], s*center[0]+c*center[1])
        decoy_roi = disk & ((x-decoy_center[0])**2 + (y-decoy_center[1])**2 <= rroi**2)
        # Pseudo-GT: rotate the target's actual binary footprint by +45°.
        # Inverse rotation maps a decoy pixel to the unrotated true mask.
        xinv, yinv = c*x+s*y, -s*x+c*y
        pseudo_gt = shifted_mask_nn(gt, xinv, yinv)
        dvalid = decoy_roi & ~all_exclusions
        dbg = dvalid & ~pseudo_gt
        dtarget = dvalid & pseudo_gt
        if np.count_nonzero(dbg) < 2 or np.count_nonzero(dtarget) < 1:
            raise ValueError(f"DECOY_LOCAL_BACKGROUND_EMPTY_{cavity}")
        out[cavity] = dict(center=center, r_eq=req, roi_radius=rroi,
                            gt=gt, roi=roi, bg=bg, valid=peak_eligible,
                            decoy_center=decoy_center, decoy_roi=decoy_roi,
                            decoy_gt=pseudo_gt, decoy_bg=dbg, decoy_valid=dvalid,
                            decoy_target=dtarget,
                            decoy_excluded_pixels=int(np.count_nonzero(decoy_roi & all_exclusions)),
                            decoy_roi_pixels=int(np.count_nonzero(decoy_roi)))
    return Geometry(mask=mask, disk=disk, x=x, y=y, target=out)


def load_geometry(root: Path) -> Geometry:
    path = root / "ref" / "lymph_mask_id_paper1_gt.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as d:
        if str(d["geometry"].item()) != "paper1_gt":
            raise ValueError("SHARED_MASK_NOT_PAPER1_GT")
        if str(d["source_gt_sha256"].item()).lower() != EXPECTED_GT_SHA:
            raise ValueError("GT_SHA_CHANGED")
        mask = np.asarray(d["mask_id"], dtype=np.uint8)
    return build_geometry(mask)


def component_at_peak(response: np.ndarray, roi_valid: np.ndarray,
                      peak_idx: tuple[int, int], peak_abs: float) -> np.ndarray:
    """8-connected, peak-seeded, sign-consistent >=50% local peak mask."""
    if not np.isfinite(peak_abs) or peak_abs <= 0:
        return np.zeros(response.shape, bool)
    selected = roi_valid & np.isfinite(response) & (response >= .5 * peak_abs)
    components, _ = connected_label(selected, structure=STRUCT8)
    seed_id = int(components[peak_idx])
    if seed_id == 0:
        raise AssertionError("PEAK_NOT_INSIDE_HALF_MAX_COMPONENT")
    return components == seed_id


def evaluate_roi(image: np.ndarray, geometry: Geometry, cavity: int,
                 decoy: bool = False) -> dict[str, float | bool | int]:
    d = geometry.target[cavity]
    if decoy:
        center = d["decoy_center"]
        roi_valid = d["decoy_valid"]
        background = d["decoy_bg"]
        target = d["decoy_target"]
        truth = d["decoy_gt"]
    else:
        center = d["center"]
        roi_valid = d["valid"]
        background = d["bg"]
        target = d["gt"]
        truth = d["gt"]
    use_bg = background & np.isfinite(image)
    use_roi = roi_valid & np.isfinite(image)
    use_target = target & np.isfinite(image)
    if np.count_nonzero(use_bg) < 2 or not np.any(use_roi) or not np.any(use_target):
        raise ValueError(f"EMPTY_OR_NONFINITE_ROI: cavity={cavity} decoy={decoy}")

    mu_bg = float(np.mean(image[use_bg]))
    sigma_bg = float(np.std(image[use_bg], ddof=0))
    mu_target = float(np.mean(image[use_target]))
    cnr_signed = ((mu_target - mu_bg) / sigma_bg) if sigma_bg > 0 else float("nan")
    delta = image - mu_bg
    candidates = np.where(use_roi, np.abs(delta), -np.inf)
    flat = int(np.argmax(candidates))  # tie-breaking: first row-major pixel
    peak_idx = np.unravel_index(flat, image.shape)
    peak_abs = float(candidates[peak_idx])
    peak_sign = float(np.sign(delta[peak_idx])) if peak_abs > 0 else 0.0
    hit = bool(truth[peak_idx]) if peak_abs > 0 else False

    weights = np.where(use_roi, np.abs(delta), 0.0)
    mass = float(weights.sum())
    if mass > 0:
        mx = float((weights * geometry.x).sum() / mass)
        my = float((weights * geometry.y).sum() / mass)
        pe_r = math.hypot(mx-center[0], my-center[1])
        pe_percent = 100.0 * pe_r
        pe_mm = R_MM * pe_r
    else:
        pe_percent = pe_mm = float("nan")
    m = component_at_peak(peak_sign * delta, use_roi, peak_idx, peak_abs)
    area_m = int(m.sum())
    overlap = int(np.count_nonzero(m & target))
    area_gt = int(np.count_nonzero(target))
    dice = (2 * overlap / (area_m + area_gt)) if (area_m + area_gt) else float("nan")
    return dict(hit=hit, cnr=cnr_signed,
                abs_cnr=abs(cnr_signed), pe_percent_R=pe_percent, pe_mm=pe_mm,
                dice=dice, m_pixels=area_m, peak_abs=peak_abs, peak_sign=peak_sign,
                mu_bg=mu_bg, sigma_bg=sigma_bg, n_bg=int(np.count_nonzero(use_bg)),
                n_roi=int(np.count_nonzero(use_roi)),
                peak_row=int(peak_idx[0]), peak_col=int(peak_idx[1]))


def verify_image(image: np.ndarray, geometry: Geometry, method: str) -> None:
    if image.shape != (N, N):
        raise ValueError(f"BAD_IMAGE_SHAPE_{method}")
    if np.count_nonzero(~np.isfinite(image)) != 868:
        raise ValueError(f"BAD_NAN_COUNT_{method}")
    if not np.all(np.isfinite(image[geometry.disk])):
        raise ValueError(f"NONFINITE_INSIDE_DISK_{method}")
    if not np.all(np.isnan(image[~geometry.disk])):
        raise ValueError(f"OUTSIDE_DISK_NOT_NAN_{method}")




def roi_metrics(image: np.ndarray, geometry: Geometry, cavity: int,
                decoy: bool = False) -> dict[str,float | bool | int]:
    """P1.6 stable public API. Identical scientific definition to P0.5b evaluate_roi."""
    return evaluate_roi(image, geometry, cavity, decoy=decoy)

def selftest() -> None:
    x1 = (np.arange(N) - (N - 1)/2)*STEP
    x,y=np.meshgrid(x1, x1[::-1])
    disk=x*x+y*y<=1
    mask=np.zeros((N,N),np.uint8)
    centers = ((0,.55),(.55,0),(0,-.55),(-.55,0))
    for i,(cx,cy) in enumerate(centers,1):
        mask[((x-cx)**2+(y-cy)**2 <= .09**2) & disk] = i
    mask[(x*x+y*y<=.24**2)&disk]=5
    geom=build_geometry(mask)
    img = np.zeros((N,N),float)
    img[~disk]=np.nan
    for cavity in range(1,5):
        gt=mask==cavity
        img[gt] = 3.0
    # Synthetic local background has nonzero variance and no global 3-MAD gate.
    img[disk] += .005*x[disk] + .009*y[disk]
    true=evaluate_roi(img,geom,1)
    assert true["hit"] and true["cnr"]>0 and true["pe_mm"]<2.0
    neg=img.copy()
    neg[disk]=-neg[disk]
    negat=evaluate_roi(neg,geom,1)
    assert negat["hit"] and negat["cnr"]<0
    assert np.isclose(negat["abs_cnr"],true["abs_cnr"])
    assert np.array_equal(component_at_peak(np.ones((3,3)),np.ones((3,3),bool),(1,1),1),np.ones((3,3),bool))
    print("P05B_SELFTEST_LOCAL_PEAK_SIGN_CNR_PE_8CONNECTED=PASS")


# Paper Table 2: source table values are written at two-decimal precision.
TABLE2 = {
    3: dict(CNR_I_IV=(.43,.07),CNR_decoy=(.25,.05),PE_I_IV_mm=1.77,PE_decoy_mm=2.07,
            CNR_III=(.83,.14),Dice_III=(0.,0.),Hit_III=0,Hit_I_II_IV=0,Hit_decoy=0),
    5: dict(CNR_I_IV=(.48,.14),CNR_decoy=(.47,.01),PE_I_IV_mm=1.08,PE_decoy_mm=1.55,
            CNR_III=(.85,.23),Dice_III=(.37,.33),Hit_III=3,Hit_I_II_IV=0,Hit_decoy=6),
    7: dict(CNR_I_IV=(.81,.10),CNR_decoy=(.30,.02),PE_I_IV_mm=1.15,PE_decoy_mm=1.34,
            CNR_III=(1.28,.22),Dice_III=(.11,.28),Hit_III=1,Hit_I_II_IV=0,Hit_decoy=0),
    9: dict(CNR_I_IV=(.83,.16),CNR_decoy=(.24,.13),PE_I_IV_mm=1.21,PE_decoy_mm=1.39,
            CNR_III=(1.72,.52),Dice_III=(.71,.04),Hit_III=6,Hit_I_II_IV=0,Hit_decoy=0),
}


def read_csv(path:Path) -> tuple[list[str],list[dict]]:
    require(path.is_file(),f"CSV_MISSING: {path}")
    with path.open(encoding="utf-8-sig",newline="") as f:
        r=csv.DictReader(f)
        fields=r.fieldnames or []
        rows=list(r)
    require(bool(fields) and bool(rows),f"CSV_EMPTY: {path}")
    return fields,rows


def val(s) -> float:
    x=float(str(s).strip())
    require(math.isfinite(x),f"NONFINITE: {s}")
    return x


def integer(s) -> int:
    x=val(s)
    require(x.is_integer(),f"NOT_INT: {s}")
    return int(x)


def fmt2(x) -> str:
    return format(Decimal(str(float(x))).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP),'f')


def pair_key(row:dict) -> tuple[int,int]:
    pct=integer(row['BSA_%'])
    pair=str(row['Pair_kHz']).strip()
    match=re.fullmatch(r'1-(50|60|70|80|90|100)',pair)
    require(pct in PCTS and match is not None,f'BAD_CASE_KEY: {pct}/{pair}')
    return pct,int(match.group(1))


def get_target_id(raw) -> int:
    s=str(raw).strip().upper()
    s=s.replace('CAVITY','').replace('TARGET','').replace('GT','').replace('HOLE','').strip(' _-#')
    rom={'I':1,'II':2,'III':3,'IV':4}
    if s in rom:
        return rom[s]
    if re.fullmatch(r'0*[1-4]',s):
        return int(s)
    stop('UNRESOLVED_GT_TARGET: '+repr(raw))


def m1_measure(row:dict,metric:str) -> float|int:
    # G21: inclusion CNR signed before across-cavity averaging;
    # decoy |CNR|; target III |CNR|. No other transformation.
    if metric=='CNR_I_IV':
        return float(np.mean([val(row[f'CNR_{i:02d}_signed']) for i in range(1,5)]))
    if metric=='CNR_decoy': return val(row['Decoy_CNR_abs_mean'])
    if metric=='PE_I_IV_mm': return val(row['PE_%R_mean'])*R_MM/100.
    if metric=='PE_decoy_mm': return val(row['Decoy_PE_%R_mean'])*R_MM/100.
    if metric=='CNR_III': return abs(val(row['CNR_03_signed']))
    if metric=='Dice_III': return val(row['Dice_03'])
    if metric=='Hit_III': return integer(row['Hit_03'])
    if metric=='Hit_I_II_IV': return sum(integer(row[f'Hit_{i:02d}']) for i in (1,2,4))
    if metric=='Hit_decoy': return integer(row['Decoy_Hit_count'])
    stop('UNKNOWN_M1_METRIC: '+metric)


def audit_m1(root:Path) -> tuple[dict,dict,list[str]]:
    src=root/'code'/'p16_table2_repro.m'
    csv24=root/'reports'/'P1_6_M1_Table2_outputs'/'Lymphedema_EIT_ROI_Quantitative_24rows.csv'
    csv96=root/'reports'/'P1_6_M1_Table2_outputs'/'Lymphedema_EIT_ROI_PerTarget_96rows.csv'
    exact_input(src,EXPECTED_MATLAB_SHA,'FROZEN_MATLAB')
    exact_input(csv24,EXPECTED_CSV24_SHA,'FROZEN_MATLAB_CSV24')
    exact_input(csv96,EXPECTED_CSV96_SHA,'FROZEN_MATLAB_CSV96')
    h24,r24=read_csv(csv24)
    h96,r96=read_csv(csv96)
    required24={'BSA_%','Pair_kHz','CNR_abs_mean','Decoy_CNR_abs_mean','PE_%R_mean','Decoy_PE_%R_mean','Dice_03','CNR_03_signed','Hit_count','Decoy_Hit_count'}
    required24 |= {f'CNR_{i:02d}_signed' for i in range(1,5)}
    required24 |= {f'Hit_{i:02d}' for i in range(1,5)}
    required96={'BSA_%','Pair_kHz','GT_target','CNR_local_signed','CNR_local_abs','PE_%R','Dice','Hit',
                'Decoy_CNR_local_signed','Decoy_PE_%R','Decoy_Dice','Decoy_Hit'}
    require(required24.issubset(h24),f'CSV24_COLS_MISSING: {sorted(required24-set(h24))}')
    require(required96.issubset(h96),f'CSV96_COLS_MISSING: {sorted(required96-set(h96))}')
    require(len(r24)==24 and len(r96)==96,f'M1_ROW_COUNTS={len(r24)}_{len(r96)}')
    by24={};by96={}
    for row in r24:
        key=pair_key(row)
        require(key not in by24,f'M1_DUP24: {key}')
        by24[key]=row
        hits=sum(integer(row[f'Hit_{i:02d}']) for i in range(1,5))
        require(hits==integer(row['Hit_count']),f'M1_HIT_COUNT: {key}')
    for row in r96:
        key=(*pair_key(row),get_target_id(row['GT_target']))
        require(key not in by96,f'M1_DUP96: {key}')
        by96[key]=row
    keys24={(pct,f) for pct in PCTS for f in FREQS}
    keys96={(pct,f,c) for pct in PCTS for f in FREQS for c in range(1,5)}
    require(set(by24)==keys24 and set(by96)==keys96,'M1_FULL_GRID_MISSING')
    table=[
        '| BSA | Metric | Table 2 | Reproduced | Status |',
        '|---|---|---|---|---|',
    ]
    matched=0;failed=[]
    for pct in PCTS:
        group=[by24[(pct,f)] for f in FREQS]
        for metric,exp in TABLE2[pct].items():
            vals=np.asarray([m1_measure(r,metric) for r in group],float)
            if metric.startswith('Hit_'):
                got=int(vals.sum());ok=got==exp
                display_exp=str(exp);display_got=str(got)
            elif isinstance(exp,tuple):
                mean=float(vals.mean());sd=float(vals.std(ddof=1))
                display_exp=f'{fmt2(exp[0])} +/- {fmt2(exp[1])}'
                display_got=f'{fmt2(mean)} +/- {fmt2(sd)}'
                ok=fmt2(mean)==fmt2(exp[0]) and fmt2(sd)==fmt2(exp[1])
            else:
                mean=float(vals.mean());display_exp=fmt2(exp);display_got=fmt2(mean)
                ok=display_exp==display_got
            matched+=int(ok)
            if not ok:failed.append((pct,metric,display_exp,display_got))
            table.append(f'| {pct}% | {metric} | {display_exp} | {display_got} | {"MATCH" if ok else "MISMATCH"} |')
    print(f'P16_M1_G21_MATCHED={matched}/36',flush=True)
    for item in failed:
        print('P16_M1_G21_DIFF=',item,flush=True)
    require(not failed and matched==36,'M1_TABLE2_NOT_36_OF_36')
    assert any(pct==5 and f==100 for pct,f in by24)
    print('P16_M1_G21_SIGNED_CNR_5PCT=PASS',flush=True)
    print('P16_M1_TABLE2_PASS_36_OF_36',flush=True)
    return by24,by96,table


def write_csv_idempotent(path:Path,rows:list[dict]) -> None:
    require(bool(rows),'CSV_NO_ROWS')
    import io
    f=io.StringIO(newline='')
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n',extrasaction='raise')
    writer.writeheader();writer.writerows(rows)
    b=f.getvalue().encode('utf-8-sig')
    if path.exists():
        require(path.read_bytes()==b,f'OUTPUT_CONFLICT: {path}')
    else:
        stage=path.with_name(path.name+'.stage')
        require(not stage.exists(),f'STAGE_ALREADY_EXISTS: {stage}')
        stage.write_bytes(b)
        os.replace(stage,path)
    print(f'P16_OUTPUT={path.name} sha256={sha256(path)}',flush=True)


def update_report(path:Path, content:str) -> None:
    b=content.encode('utf-8')
    if path.exists():
        old=path.read_bytes()
        if old==b:
            print('P16_REPORT_REUSED=PASS',flush=True)
            return
        if sha256(path)==EXPECTED_M1_OLD_REPORT_SHA:
            backup=path.with_name('P1_6_table2.before_G21_'+EXPECTED_M1_OLD_REPORT_SHA[:12]+'.md')
            if backup.exists():
                require(backup.read_bytes()==old,'REPORT_BACKUP_CONFLICT')
            else:backup.write_bytes(old)
            print('P16_OLD_REPORT_BACKUP=',backup.name,flush=True)
        elif 'P1.6 G21 B5 | Table 2' not in old.decode('utf-8',errors='replace'):
            stop('REPORT_UNKNOWN_EXISTING_VERSION')
    stage=path.with_name(path.name+'.G21_stage')
    require(not stage.exists(),'REPORT_STAGING_UNRESOLVED')
    stage.write_bytes(b)
    os.replace(stage,path)
    print(f'P16_REPORT_UPDATED={path.name} sha256={sha256(path)}',flush=True)


def make_report_m1(root:Path,table:list[str]) -> str:
    lines=[
        '# P1.6 G21 B5 | Table 2 reproduction and GN-only comparison','',
        '## M1: source integrity and numerical reproduction','',
        f'- MATLAB code SHA256: `{EXPECTED_MATLAB_SHA}`; unchanged after path-only changes.',
        f'- MATLAB CSV24 SHA256: `{EXPECTED_CSV24_SHA}`.',
        f'- MATLAB CSV96 SHA256: `{EXPECTED_CSV96_SHA}`.',
        '- 24/24 frequency conditions, including BSA 5%, 100 kHz; 96/96 target rows.',
        '- **Table 2: PASS 36/36 at published rounding.**','',
        '### G21 | Table 2 aggregation rule (file 07 section 4.1)','',
        '- CNR I-IV: for each frequency pair, arithmetic mean of CNR_01_signed through CNR_04_signed; '
        'then mean and sample SD (`ddof=1`) over the six frequency pairs. Negative CNR is retained.',
        '- CNR decoy: Decoy_CNR_abs_mean (absolute CNR), mean and sample SD across six pairs.',
        '- CNR III: `abs(CNR_03_signed)` before mean and sample SD across six pairs.',
        '- PE mm: `PE_%R * 45 / 100`, averaged across six pairs.',
        '- Dice III: mean and sample SD across six pairs.',
        '- Localization: sums of `Hit_03` / `Hit_01+Hit_02+Hit_04` / `Decoy_Hit_count`.','',
        '### Full 36-check comparison','',*table,'',
        '## M2 status','',
        'Pending read-only evaluation of frozen 35 FD GN images. No model execution.','',
    ]
    return '\n'.join(lines)+'\n'


def load_lymph_fd(root:Path) -> tuple[dict,list[Path]]:
    directory=root/'data_tok'/'lymph'
    files=sorted(directory.glob('lymph_*pct_*k_fd.npz'))
    require(len(files)==35,f'LYMPH_FD_EXPECTED_35_GOT_{len(files)}')
    pattern=re.compile(r'lymph_(3|5|7|9)pct_([ab])_(50|60|70|80|90|100)k_fd\.npz$',re.I)
    entries={}
    for path in files:
        m=pattern.fullmatch(path.name)
        require(m is not None,f'UNEXPECTED_LYMPH_NAME: {path.name}')
        key=int(m[1]),m[2].lower(),int(m[3])
        require(key not in entries,f'LYMPH_DUPLICATE: {key}')
        entries[key]=path
    required={(pct,'a',freq) for pct in PCTS for freq in FREQS}
    required.remove((5,'a',100))
    required|={(pct,'b',freq) for pct in (7,9) for freq in FREQS}
    require(set(entries)==required,f'LYMPH_35_GRID_DIFF={sorted(set(entries)^required)}')
    require(not (directory/'lymph_5pct_a_100k_fd.npz').exists(),'UNEXPECTED_5P100_FD')
    audit_manifest(root,files)
    print('P16_M2_FD_35=23_MAIN_PLUS_12_SECONDARY | PASS',flush=True)
    print('P16_M2_5PCT_100KHZ=SOURCE_EXCLUDED_FOUR_ZERO_CHANNELS',flush=True)
    return entries,files


def read_gn_image(path:Path,geom:Geometry,pct:int,frame:str,freq:int) -> np.ndarray:
    with np.load(path,allow_pickle=False) as z:
        require(str(z['system_id'].item())=='lymph','LYMPH_SYSTEM')
        require(str(z['v_def'].item())=='fd','LYMPH_NOT_FD')
        require(str(z['split'].item())=='test','LYMPH_NOT_TEST')
        require(abs(float(z['f_hz'])-1000*freq)<1e-3,'LYMPH_FREQ')
        require(abs(float(z['fref_hz'])-1000)<1e-3,'LYMPH_REF_FREQ')
        require(abs(float(z['radius_m'])-0.045)<1e-6,'LYMPH_RADIUS')
        require(np.array_equal(z['mask_id'],geom.mask),'LYMPH_GT_MASK_DIFF')
        image=np.asarray(z['gn_lap'],float)
        meta=json.loads(str(z['meta'].item()))
        require(meta['geometry']=='paper1_gt','LYMPH_GEOMETRY')
        require(meta['frame_role']==('main' if frame=='a' else 'secondary'),'LYMPH_FRAME_ROLE')
        require(meta['sign_rule']=='sign(v_hom_j2c2)','LYMPH_SIGN_CONVENTION')
    verify_image(image,geom,'gn_lap')
    return image


def point_m1(row:dict,decoy:bool) -> dict:
    if decoy:
        signed=val(row['Decoy_CNR_local_signed'])
        pe=val(row['Decoy_PE_%R'])*R_MM/100.
        dice=val(row['Decoy_Dice'])
        hit=integer(row['Decoy_Hit'])
    else:
        signed=val(row['CNR_local_signed'])
        pe=val(row['PE_%R'])*R_MM/100.
        dice=val(row['Dice'])
        hit=integer(row['Hit'])
    require(hit in (0,1),'M1_HIT_INVALID')
    return dict(hit=hit,cnr_signed=signed,cnr_abs=abs(signed),pe_mm=pe,dice=dice)


def point_m2(result:dict) -> dict:
    require(bool(np.isfinite([result['cnr'],result['pe_mm'],result['dice']]).all()),'M2_NONFINITE_METRICS')
    return dict(hit=int(result['hit']),cnr_signed=float(result['cnr']),
                cnr_abs=float(result['abs_cnr']),pe_mm=float(result['pe_mm']),dice=float(result['dice']))


def parallel_record(pct:int,freq:int,cavity:int,role:str,kind:str,
                    m1:dict|None,m2:dict|None,source:str|None) -> dict:
    row=dict(BSA_pct=pct,frequency_pair_kHz=f'1-{freq}',frame_role=role,
             cavity_id=cavity,cavity=CAVITY_NAMES[cavity],roi_type=kind,
             source_npz=source or '',coverage='COMPARABLE' if m1 is not None and m2 is not None else 'NOT_AVAILABLE')
    for metric in ('hit','cnr_signed','cnr_abs','pe_mm','dice'):
        a=m1[metric] if m1 is not None else ''
        b=m2[metric] if m2 is not None else ''
        row[f'M1_{metric}']=a
        row[f'M2_{metric}']=b
        row[f'delta_M2_minus_M1_{metric}']=(b-a) if m1 is not None and m2 is not None else ''
    row['hit_disagree']=(int(m1['hit']!=m2['hit']) if m1 is not None and m2 is not None else '')
    return row


def m2_run(root:Path,by96:dict,table:list[str]) -> None:
    verify_scientific_port(root)
    entries,files=load_lymph_fd(root)
    manifest_sha=sha256(root/'manifest.csv')
    geometry=load_geometry(root)
    # Audit all 35 datasets before emitting any result.
    images={}
    for (pct,frame,freq),path in sorted(entries.items()):
        images[pct,frame,freq]=read_gn_image(path,geometry,pct,frame,freq)
    print('P16_M2_PRECHECK_ALL35_IMAGES=PASS',flush=True)
    all_rows=[];main_by={}
    for (pct,frame,freq),path in sorted(entries.items()):
        image=images[pct,frame,freq]
        for cavity in range(1,5):
            for decoy in (False,True):
                out=point_m2(roi_metrics(image,geometry,cavity,decoy=decoy))
                key=pct,freq,cavity,'decoy' if decoy else 'real'
                record=dict(BSA_pct=pct,frequency_pair_kHz=f'1-{freq}',frame_role=frame,
                            cavity_id=cavity,roi_type=key[3],source_npz=path.name,**out)
                all_rows.append(record)
                if frame=='a':
                    require(key not in main_by,f'DUPLICATE_MAIN_METRIC={key}')
                    main_by[key]=(out,path.name)
    require(len(all_rows)==280 and len(main_by)==184,
            f'M2_METRIC_COUNTS={len(all_rows)}_{len(main_by)}')
    expected96={(pct,freq,cavity,kind) for pct in PCTS for freq in FREQS
                for cavity in range(1,5) for kind in ('real','decoy')}
    parallel=[]
    for pct,freq,cavity,kind in sorted(expected96):
        m1=point_m1(by96[pct,freq,cavity],kind=='decoy')
        item=main_by.get((pct,freq,cavity,kind))
        m2,src=item if item else (None,None)
        parallel.append(parallel_record(pct,freq,cavity,'main',kind,m1,m2,src))
    require(len(parallel)==192,'M2_PARALLEL_EXPECTED_192')
    good=[r for r in parallel if r['coverage']=='COMPARABLE']
    miss=[r for r in parallel if r['coverage']=='NOT_AVAILABLE']
    require(len(good)==184 and len(miss)==8,'M2_COVERAGE_NOT_184_8')
    require(all(r['BSA_pct']==5 and r['frequency_pair_kHz']=='1-100' for r in miss),
            'M2_UNEXPECTED_MISSING_CASE')
    disagreements={}
    for kind in ('real','decoy'):
        matches=[r for r in good if r['roi_type']==kind]
        require(len(matches)==92,'M2_KIND_COVERAGE_NOT_92')
        disagreements[kind]=sum(int(r['hit_disagree']) for r in matches)
        print(f'P16_M2_{kind.upper()}_HIT_MISMATCH={disagreements[kind]}/92_COMPARABLE (+4 unavailable of 96)',flush=True)
    out=root/'reports'
    write_csv_idempotent(out/'P1_6_m1_m2_parallel_192rows.csv',parallel)
    write_csv_idempotent(out/'P1_6_m2_all35_280rows.csv',all_rows)
    require(sha256(root/'manifest.csv')==manifest_sha,'MANIFEST_CHANGED')
    audit_manifest(root,files)
    summary=[
        '## M2: GN-only comparison on frozen FD lymph data','',
        '- P0.5b source science: unchanged and ported with six AST-identical functions.',
        '- Input: `gn_lap`, FD only, 35 NPZ with frozen `paper1_gt` masks; no models.',
        '- All 35 FD images evaluated (23 main and 12 secondary); 280 ROI evaluations (true and decoy).',
        '- MATLAB M1: 24 frequency pairs x 4 GT targets = 96; plus 96 decoy evaluations.',
        '- M2: 23 main frequency pairs x 4 GT targets = 92; plus 92 decoy evaluations.',
        '- The frozen converter intentionally excluded BSA 5%, 1–100 kHz due to four zero channels.',
        '- Four missing main-target rows and four missing decoy rows are marked NOT_AVAILABLE in the parallel CSV.',
        '- Signed CNR and absolute CNR are both output at ROI level. P2 uses |CNR| on both real and decoy.',
        '- PE and Dice differences are descriptive; Hit gates must be evaluated separately.','',
        '| ROI | Matched cases | Hit disagreements | Director limit | Status |',
        '|---|---:|---:|---:|---|',
        f'| Real | 92/96 | {disagreements["real"]} | 10/96 | {"ABOVE_10_STOP" if disagreements["real"]>10 else "WITHIN_10_OBSERVED; COVERAGE_PENDING"} |',
        f'| Decoy | 92/96 | {disagreements["decoy"]} | 10/96 | {"ABOVE_10_STOP" if disagreements["decoy"]>10 else "WITHIN_10_OBSERVED; COVERAGE_PENDING"} |',
        '',
        f'- 96-pair parallel CSV (192 real+decoy rows): `P1_6_m1_m2_parallel_192rows.csv`.',
        f'- All35 diagnostics CSV (280 real+decoy rows): `P1_6_m2_all35_280rows.csv`.',
        f'- Manifest SHA256: `{manifest_sha}`.',
        '',
        '### Frequency coverage and audit disposition','',
        '**B5 status: STOP/COVERAGE_PENDING.** A complete 96/96 Hit comparison cannot be claimed',
        'without the excluded BSA 5%, 100 kHz FD image. Do not synthesize or backfill it.',
        'If an observed Hit mismatch count exceeds 10, the corresponding strict disagreement gate fails.',
        'Director must authorize how missing rows should be handled before declaring M2 fully approved.',
        'FD 80–100 kHz is outside the hardware amplifier range, even where included for paper reproduction.',
        '',
    ]
    content=make_report_m1(root,table).replace('## M2 status\n\nPending read-only evaluation of frozen 35 FD GN images. No model execution.\n\n','\n'.join(summary))
    update_report(out/'P1_6_table2.md',content)
    if any(x>10 for x in disagreements.values()):
        stop('M2_HIT_DISAGREEMENT_ABOVE_10_DIRECTOR_GATE')
    print('P16_M2_OBSERVED_HIT_GATES=WITHIN_10_ON_92_COMPARABLE',flush=True)
    print('P16_M2_FINAL_STATUS=COVERAGE_PENDING_5PCT_100KHZ',flush=True)


def tests() -> None:
    selftest() # original P0.5b known-answer test, copied exactly.
    signed=np.mean([2.,-1.,3.,4.])
    unsigned=np.mean(np.abs([2.,-1.,3.,4.]))
    require(signed==2.0 and unsigned==2.5,'G21_SIGNED_MEAN_TEST')
    require(fmt2(0.481)=='0.48' and fmt2(0.142)=='0.14','TABLE2_ROUNDING_TEST')
    print('P16_B5_SELFTEST=PASS; SIGNED_CNR; PE_MM; 8CONNECTED; 45DEG_DECOY',flush=True)


def main() -> None:
    parser=argparse.ArgumentParser(description='P1.6 Table2 G21 and M2 GN-only B5 auditor')
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--selftest',action='store_true')
    parser.add_argument('--level',choices=('all','m1','m2'),default='all')
    a=parser.parse_args()
    tests()
    if a.selftest:return
    root=a.root.resolve()
    by24,by96,table=audit_m1(root)
    report=root/'reports'/'P1_6_table2.md'
    if a.level=='m1':
        update_report(report,make_report_m1(root,table))
    else:
        m2_run(root,by96,table)


if __name__=='__main__':
    main()

# P1 Stage0 F2 geometry adapter, original P1.6 roi_metrics untouched.
from msf.roi_sim_adapter import make_decoys_sim, roi_geometry_sim

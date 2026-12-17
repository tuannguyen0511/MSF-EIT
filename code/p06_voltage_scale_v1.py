#!/usr/bin/env python3
"""P0.6: frozen VOLTAGE_SCALE_METHOD_V1, simulation-only training fit.

# CHANGED: Fit seven locked branch scalers from clean simulation TRAIN rows only.
# CHANGED: Record source shard SHA-256, selected-row SHA, n_fit and ddof=0.
# CHANGED: Apply immutable scalers to validation and real domains for reporting.
# CHANGED: No refit, no units rescaling, no implicit standard-deviation epsilon.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT_DEFAULT = Path(r"E:\Tuan\EIT\Deeplearning\MSF_EIT")
SEED = 42
C = 208
CLIP = 8.0
DDOF = 0
N_SHARDS = 20
SHARD_SIZE = 5000
TRAIN_PER_POOL = 80000
FITTING_POOLS = ("F1", "F2", "F2_noelec", "F2_nobone")
SIM_ONLY = set(FITTING_POOLS)
FILENAMES = {
    "A": "V1_A_F1.npz",
    "B": "V1_B_F2.npz",
    "C50": "V1_C_F1F2_50.npz",
    "C75": "V1_C_F1F2_75.npz",
    "C25": "V1_C_F1F2_25.npz",
    "C_noelec": "V1_C_noelec.npz",
    "C_nobone": "V1_C_nobone.npz",
}
# Source membership counts; 50/50 unions use *all* 80k TRAIN rows from each source.
# The C' mixtures select 60k/20k or 20k/60k WITHOUT replacement, seed=42.
MIXES = {
    "A": (("F1", 80000),),
    "B": (("F2", 80000),),
    "C50": (("F1", 80000), ("F2", 80000)),
    "C75": (("F1", 60000), ("F2", 20000)),
    "C25": (("F1", 20000), ("F2", 60000)),
    "C_noelec": (("F1", 80000), ("F2_noelec", 80000)),
    "C_nobone": (("F1", 80000), ("F2_nobone", 80000)),
}
MANIFEST_HEADER = ["path", "sha256", "p", "timestamp", "step"]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def path_key(path) -> str:
    return str(path).replace("/", "\\").casefold()


def read_manifest(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise RuntimeError("P06_MANIFEST_MISSING")
    latest = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != MANIFEST_HEADER:
            raise RuntimeError(f"P06_MANIFEST_HEADER_STOP {reader.fieldnames}")
        for line in reader:
            p, h = line["path"], line["sha256"].strip().lower()
            if not p or len(h) != 64 or not all(x in '0123456789abcdef' for x in h):
                raise RuntimeError(f"P06_MANIFEST_ROW_INVALID {line}")
            latest[path_key(p)] = h
    return latest


def source_audit(path: Path, latest: dict[str, str]) -> str:
    key = path_key(path)
    if key not in latest:
        raise RuntimeError(f"P06_SOURCE_NOT_IN_MANIFEST {path}")
    actual = sha(path)
    if actual != latest[key]:
        raise RuntimeError(f"P06_SOURCE_SHA_STOP {path}: latest={latest[key]} disk={actual}")
    return actual


def guard_fit(system_id: str, clean: np.ndarray, splits: np.ndarray) -> None:
    if system_id not in SIM_ONLY:
        raise RuntimeError(f"P06_FIT_REJECT_REAL_OR_UNAPPROVED_SYSTEM={system_id}")
    if not np.all(np.asarray(clean, dtype=bool)):
        raise RuntimeError(f"P06_FIT_REJECT_NOISY_SYSTEM={system_id}")
    if not np.all(np.asarray(splits).astype(str) == "train"):
        raise RuntimeError(f"P06_FIT_REJECT_NONTRAIN_SYSTEM={system_id}")


class Moments:
    """Chan-Golub-LeVeque population moments; no numerical variance floor."""
    def __init__(self):
        self.n = 0
        self.mu = np.zeros(C, dtype=np.float64)
        self.m2 = np.zeros(C, dtype=np.float64)

    def update(self, rows: np.ndarray) -> None:
        x = np.asarray(rows, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != C or not np.isfinite(x).all():
            raise RuntimeError("P06_FIT_INVALID_VRAW")
        n = x.shape[0]
        if n == 0:
            return
        mu = np.mean(x, axis=0)
        m2 = np.sum((x - mu) ** 2, axis=0, dtype=np.float64)
        self.merge_values(n, mu, m2)

    def merge_values(self, n: int, mu: np.ndarray, m2: np.ndarray) -> None:
        if n == 0:
            return
        total = self.n + n
        delta = mu - self.mu
        self.m2 += m2 + delta * delta * (self.n * n / total)
        self.mu += delta * n / total
        self.n = total

    def merge(self, other: 'Moments') -> None:
        self.merge_values(other.n, other.mu, other.m2)

    def finalize(self) -> tuple[np.ndarray, np.ndarray]:
        if self.n < 2:
            raise RuntimeError("P06_INSUFFICIENT_FIT_COUNT")
        variance = self.m2 / self.n  # ddof=0, strictly no epsilon and no floor
        if not np.all(np.isfinite(variance)) or np.any(variance <= 0):
            bad = np.flatnonzero(variance <= 0).tolist()
            raise RuntimeError(f"P06_ZERO_OR_INVALID_CHANNEL_STD_STOP {bad}")
        return self.mu.copy(), np.sqrt(variance)


def apply_v1(v_raw: np.ndarray, scaler: dict) -> np.ndarray:
    """Channelwise V1, float64 intermediate; no rescale, clip at exactly +/-8."""
    raw = np.asarray(v_raw, dtype=np.float64)
    if raw.shape[-1] != C or not np.isfinite(raw).all():
        raise RuntimeError("P06_APPLY_INVALID_VRAW_208")
    mean, std = np.asarray(scaler["mean"]), np.asarray(scaler["std"])
    if mean.shape != (C,) or std.shape != (C,) or not np.all(std > 0):
        raise RuntimeError("P06_APPLY_SCALER_SCHEMA_STOP")
    return np.clip((raw - mean) / std, -CLIP, CLIP)


def train_shards(root: Path) -> dict[str, list[Path]]:
    result = {}
    for pool in FITTING_POOLS:
        path = root / "data_tok" / pool
        files = sorted(path.glob("*.npz"))
        if len(files) != N_SHARDS:
            raise RuntimeError(f"P06_FIT_SHARD_COUNT_STOP {pool} found={len(files)} expected={N_SHARDS}")
        result[pool] = files
    return result


def selection_masks() -> dict[str, dict[int, np.ndarray]]:
    out = {}
    for pool in FITTING_POOLS:
        rng = np.random.default_rng(SEED)
        permutation = rng.permutation(TRAIN_PER_POOL)
        masks = {}
        for n in (20000, 60000, 80000):
            mask = np.zeros(TRAIN_PER_POOL, dtype=bool)
            mask[permutation[:n]] = True
            masks[n] = mask
        out[pool] = masks
    return out


def shard_arrays(path: Path, expected_system: str, strict_train: bool):
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        need = {'system_id', 'split', 'clean', 'v_raw'}
        if not need.issubset(keys):
            raise RuntimeError(f"P06_SHARD_SCHEMA_STOP {path}: {sorted(need-keys)}")
        sid = str(z['system_id'].item())
        if sid != expected_system:
            raise RuntimeError(f"P06_SHARD_SYSTEM_STOP {path} {sid} != {expected_system}")
        raw = np.asarray(z['v_raw'])
        splits = np.asarray(z['split']).astype(str)
        clean = np.asarray(z['clean'])
        if raw.shape != (SHARD_SIZE,C) or splits.shape != (SHARD_SIZE,):
            raise RuntimeError(f"P06_SHARD_SHAPE_STOP {path} raw={raw.shape} split={splits.shape}")
        if raw.dtype != np.float32 or not np.isfinite(raw).all():
            raise RuntimeError(f"P06_SHARD_FINITE_DTYPE_STOP {path}")
        if clean.size == 1:
            clean = np.full(SHARD_SIZE, bool(clean.item()))
        if clean.shape != (SHARD_SIZE,):
            raise RuntimeError(f"P06_SHARD_CLEAN_SHAPE_STOP {path}")
        if Counter(splits) != Counter(train=4000,val=500,test=500):
            raise RuntimeError(f"P06_SHARD_SPLIT_STOP {path} counts={Counter(splits)}")
        train = splits == 'train'
        if strict_train:
            guard_fit(sid, clean[train], splits[train])
        if 'source_index' in keys:
            index = np.asarray(z['source_index'], dtype=np.int64)
            if index.shape != (SHARD_SIZE,):
                raise RuntimeError(f"P06_SOURCE_INDEX_SHAPE_STOP {path}")
            expected_split = np.where(index % 10 == 8,'val',np.where(index % 10 == 9,'test','train'))
            if not np.array_equal(splits,expected_split):
                raise RuntimeError(f"P06_SOURCE_INDEX_SPLIT_STOP {path}")
    return raw, splits, np.asarray(clean, bool)


def fit_v1(root: Path, paths: dict[str, list[Path]], manifest: dict, masks: dict):
    """Fit only clean TRAIN rows, with recorded exact selected membership."""
    stats = {pool:{n:Moments() for n in (20000,60000,80000)} for pool in FITTING_POOLS}
    sources = defaultdict(list)
    for pool in FITTING_POOLS:
        rank = 0
        for i, path in enumerate(paths[pool],1):
            digest = source_audit(path,manifest)
            raw, splits, clean = shard_arrays(path,pool,strict_train=True)
            train = raw[splits=='train']
            selections = {}
            for n in (20000,60000,80000):
                pick = masks[pool][n][rank:rank+train.shape[0]]
                stats[pool][n].update(train[pick])
                selections[str(n)] = int(np.count_nonzero(pick))
            rank += train.shape[0]
            sources[pool].append({'path':str(path),'sha256':digest,
                                  'train_rows':int(train.shape[0]),'selected':selections})
            if i % 5 == 0:
                print(f'P06_FIT_SOURCE={pool} shards={i}/20 train_rows={rank}',flush=True)
        if rank != TRAIN_PER_POOL:
            raise RuntimeError(f"P06_FIT_POOL_COUNT_STOP {pool}={rank}")
        for n in (20000,60000,80000):
            if stats[pool][n].n != n:
                raise RuntimeError(f"P06_SELECTED_COUNT_STOP {pool}/{n}={stats[pool][n].n}")
        print(f'P06_FIT_POOL={pool} train={rank} clean=YES | PASS',flush=True)

    scalers = {}
    for name, mixture in MIXES.items():
        joined = Moments()
        selection = []
        provenance = []
        for pool,n in mixture:
            joined.merge(stats[pool][n])
            chosen = np.flatnonzero(masks[pool][n]).astype('<i8')
            selection.append({'pool':pool,'selected':n,'seed':SEED,
                              'selected_train_rank_sha256':hashlib.sha256(chosen.tobytes()).hexdigest()})
            provenance.extend({**r, 'selected_rows_for_this_scaler':r['selected'][str(n)], 'pool':pool}
                              for r in sources[pool])
        mean, std = joined.finalize()
        if joined.n != sum(n for _,n in mixture):
            raise RuntimeError(f'P06_NFIT_STOP {name}')
        scalers[name] = dict(mean=mean,std=std,clip=np.float64(CLIP),ddof=np.int32(DDOF),
                             n_fit=np.int64(joined.n),
                             fit_source=np.str_(json.dumps(provenance,sort_keys=True)),
                             fit_selection=np.str_(json.dumps(selection,sort_keys=True)),
                             fit_rule=np.str_('clean_simulation_train_only; deterministic_without_replacement_seed42'))
        print(f'P06_FIT_SCALER={name} n_fit={joined.n} mix={mixture} std_min={std.min():.9g} | PASS',flush=True)
    return scalers


class Check:
    def __init__(self):
        self.n = 0
        self.total = 0
        self.abs_sum = 0.0
        self.max_abs = 0.0
        self.clipped = 0

    def add(self, raw, scaler):
        x = np.asarray(raw,dtype=np.float64)
        if x.ndim == 1:
            x=x.reshape(1,-1)
        if x.ndim != 2 or x.shape[1]!=C or not np.isfinite(x).all():
            raise RuntimeError('P06_SELFCHECK_VRAW_STOP')
        before=(x-scaler['mean'])/scaler['std']
        if not np.isfinite(before).all():
            raise RuntimeError('P06_SELFCHECK_NONFINITE_Z_STOP')
        z = np.clip(before,-CLIP,CLIP)
        self.n += x.shape[0]
        self.total += z.size
        self.abs_sum += float(np.abs(z).sum(dtype=np.float64))
        self.max_abs = max(self.max_abs,float(np.max(np.abs(z))))
        self.clipped += int(np.count_nonzero(np.abs(before)>CLIP))

    def summary(self):
        if self.n == 0:
            raise RuntimeError('P06_EMPTY_SELFCHECK_DOMAIN')
        return self.abs_sum / self.total, self.max_abs, 100*self.clipped/self.total


def selfcheck(root: Path, scalers: dict, shard_paths: dict, manifest: dict):
    """Read-only, full-dataset domain audit. Every scaler is applied to every domain."""
    checks = defaultdict(Check)
    counts=Counter()
    audit_count=0
    def add_domain(domain, block):
        nonlocal audit_count
        x=np.asarray(block,dtype=np.float64)
        if x.ndim==1:
            x=x.reshape(1,-1)
        counts[domain]+=x.shape[0]
        for name, scaler in scalers.items():
            checks[(name,domain)].add(x,scaler)

    for pool in FITTING_POOLS:
        for i,path in enumerate(shard_paths[pool],1):
            source_audit(path,manifest)
            raw,split,clean=shard_arrays(path,pool,strict_train=False)
            if not clean.all():
                raise RuntimeError(f'P06_SIM_DOMAIN_NOISY_STOP {path}')
            for s in ('train','val','test'):
                domain=s if pool in ('F1','F2') else f'{pool}_{s}'
                add_domain(domain,raw[split==s])
            audit_count+=1
            if i==20: print(f'P06_SELFCHECK_SIM={pool} shards=20/20 | PASS',flush=True)

    # Optional F1fine, strict read-only; no fit or parameter changes.
    fine = root/'data_tok'/'F1fine'
    if fine.is_dir():
        files=sorted(fine.glob('*.npz'))
        if not files:
            raise RuntimeError('P06_F1FINE_DIR_EMPTY_STOP')
        for path in files:
            source_audit(path,manifest)
            with np.load(path,allow_pickle=False) as z:
                raw=np.asarray(z['v_raw']); sid=str(z['system_id'].item())
                if sid!='F1fine':
                    raise RuntimeError(f'P06_F1FINE_ID_STOP {path} {sid}')
                add_domain('F1fine',raw)
            audit_count+=1
    else:
        print('P06_F1FINE=NOT_AVAILABLE | REPORT_ONLY')

    groups=(('twin_fd','twin_paper1_gt',2160),
            ('twin_wfd','twin_paper1_gt_wfd',2160),
            ('Deng','deng',79),('KIT4','kit4',22),('lymph','lymph',70))
    for tag,folder,expected in groups:
        paths=sorted((root/'data_tok'/folder).glob('*.npz'))
        if len(paths)!=expected:
            raise RuntimeError(f'P06_DOMAIN_FILECOUNT_STOP {tag}: {len(paths)} != {expected}')
        for path in paths:
            source_audit(path,manifest)
            with np.load(path,allow_pickle=False) as z:
                raw=np.asarray(z['v_raw'])
                sid=str(z['system_id'].item()).lower()
                if tag=='lymph':
                    if sid!='lymph':
                        raise RuntimeError(f'P06_LYMPH_ID_STOP {path}')
                    definition=str(z['v_def'].item())
                    meta=json.loads(str(z['meta'].item()))
                    role=meta.get('frame_role')
                    if definition not in ('fd','wfd') or role not in ('main','secondary'):
                        raise RuntimeError(f'P06_LYMPH_STRATA_STOP {path}')
                    domain=f'lymph_{definition}_{role}'
                else:
                    required={'twin_fd':'twin','twin_wfd':'twin','Deng':'deng','KIT4':'kit4'}[tag]
                    if sid!=required:
                        raise RuntimeError(f'P06_DOMAIN_ID_STOP {path}: {sid} != {required}')
                    domain=tag
                    if tag.startswith('twin'):
                        vdef=str(z['v_def'].item())
                        if vdef != ('wfd' if tag=='twin_wfd' else 'fd'):
                            raise RuntimeError(f'P06_TWIN_VDEF_STOP {path}')
                add_domain(domain,raw)
            audit_count+=1
        print(f'P06_SELFCHECK_DOMAIN={tag} files={len(paths)} | PASS',flush=True)
    required_counts={'train':160000,'val':20000,'test':20000,
                     'F2_noelec_train':80000,'F2_noelec_val':10000,'F2_noelec_test':10000,
                     'F2_nobone_train':80000,'F2_nobone_val':10000,'F2_nobone_test':10000,
                     'twin_fd':2160,'twin_wfd':2160,'Deng':79,'KIT4':22,
                     'lymph_fd_main':23,'lymph_fd_secondary':12,
                     'lymph_wfd_main':23,'lymph_wfd_secondary':12}
    for dom,expected in required_counts.items():
        if counts[dom]!=expected:
            raise RuntimeError(f'P06_DOMAIN_COUNTS_STOP {dom}: {counts[dom]} != {expected}')
    print(f'P06_SELFCHECK_INPUT_AUDIT={audit_count} NPZ | PASS',flush=True)
    return checks,counts


def append_manifest(path:Path,out:Path,digest:str,n_fit:int) -> None:
    if not path.read_bytes().endswith(b'\n'):
        raise RuntimeError('P06_MANIFEST_NO_FINAL_NEWLINE_STOP')
    with path.open('a',encoding='utf-8',newline='') as handle:
        csv.writer(handle,lineterminator='\n').writerow([
            str(out),digest,n_fit,datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            'P0.6:VOLTAGE_SCALE_METHOD_V1'])
        handle.flush(); os.fsync(handle.fileno())


def write_scaler(path:Path,data:dict,manifest_path:Path,known:dict) -> tuple[str,bool]:
    key=path_key(path)
    if path.exists():
        actual=sha(path)
        if known.get(key)!=actual:
            raise RuntimeError(f'P06_EXISTING_SCALER_SHA_STOP {path}')
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!=set(data) or any(not np.array_equal(z[k],v) for k,v in data.items()):
                raise RuntimeError(f'P06_EXISTING_SCALER_CONTENT_STOP {path}')
        return actual,False
    if key in known:
        raise RuntimeError(f'P06_MANIFEST_SCALER_FILE_MISSING_STOP {path}')
    stage=path.with_suffix('.stage.npz')
    if stage.exists():
        raise RuntimeError(f'P06_STAGE_EXISTS_STOP {stage}')
    with stage.open('wb') as handle:
        np.savez_compressed(handle,**data)
    with np.load(stage,allow_pickle=False) as z:
        if set(z.files)!=set(data) or any(not np.array_equal(z[k],v) for k,v in data.items()):
            raise RuntimeError(f'P06_STAGE_VERIFY_STOP {stage}')
    os.replace(stage,path)
    digest=sha(path)
    append_manifest(manifest_path,path,digest,int(data['n_fit']))
    known[key]=digest
    return digest,True


def report_text(root,scalers,checks,counts,sha_by_name):
    lines=['# P0.6 | VOLTAGE_SCALE_METHOD_V1','','## Scientific lock','',
           '- Fit ONLY `v_raw` from clean TRAIN simulation shards (F1/F2 variants).',
           '- Per-channel C=208; population std (`ddof=0`), `z=clip((v_raw-mean)/std,-8,8)`.',
           '- No normalization by current, tank radius, voltage magnitude or real-data statistics.',
           '- C50 and C-minus: full 80k + full 80k train union (160k).',
           '- C-prime: deterministic subsampling without replacement, 60k/20k and 20k/60k (seed 42).',
           '- No zero-std channel regularization or implicit epsilon.',
           '- Scaler sources include every contributing shard SHA and the selected-train-rank SHA.',
           '- Self-check below is DESCRIPTIVE ONLY. No tuning to real data.',
           '- G19: FD remains primary; WFD is supplementary. P1.6 validation pending.','',
           '## Scaler inventory','',
           '| Branch | Filename | n_fit | Source counts | SHA-256 |','|---|---|---:|---|---|']
    for name,mixture in MIXES.items():
        lines.append(f"| {name} | `{FILENAMES[name]}` | {int(scalers[name]['n_fit'])} | "+
                     ', '.join(f'{p}:{n}' for p,n in mixture)+f" | `{sha_by_name[name]}` |")
    lines += ['','## Domain self-checks','',
              'Clipped fraction counts samples with pre-clip `abs((v_raw-mean)/std) > 8`, divided by all channel values.',
              'Values after clipping obey max|z| <=8. Scaler SHA is repeated for each domain row.','',
              '| Scaler | Scaler SHA-256 | Domain | N | mean|z| | max|z| | clipped % |',
              '|---|---|---|---:|---:|---:|---:|']
    domain_order=['train','val','test','F2_noelec_train','F2_noelec_val','F2_noelec_test',
                  'F2_nobone_train','F2_nobone_val','F2_nobone_test','F1fine',
                  'twin_fd','twin_wfd','Deng','KIT4',
                  'lymph_fd_main','lymph_fd_secondary','lymph_wfd_main','lymph_wfd_secondary']
    for name in MIXES:
        for domain in domain_order:
            if counts[domain] == 0:
                continue
            meanabs,maxabs,cut=checks[(name,domain)].summary()
            lines.append(f'| {name} | `{sha_by_name[name]}` | {domain} | {counts[domain]} | '+
                         f'{meanabs:.10g} | {maxabs:.10g} | {cut:.8g} |')
    lines += ['','## B5 run-check','',
              '- TRAIN-only/noise-free guard: PASS, including synthetic rejection of real/noisy/val inputs.',
              '- 80k TRAIN + 10k VAL + 10k TEST checked for each simulation source.',
              '- Every input NPZ SHA audited against newest manifest record; no NPZ modified.',
              '- F1fine absent is reported rather than synthesized.',
              '- Real domains are used for self-check only, not fit or hyperparameter selection.',
              '- P0.2c original raw sheet identity remains NOT_VERIFIED as approved; no substitute workbook claim.',
              '- Output status: P06_V1_PASS if console confirms all SHA/write gates.','']
    return '\n'.join(lines)


def selftest():
    x=np.zeros((2,C),np.float64); x[0,:]=1; x[1,:]=3
    m=Moments();m.update(x);mu,st=m.finalize()
    assert np.allclose(mu,2) and np.allclose(st,1),'P06_SELFTEST_POP_DDOF0_STOP'
    z=apply_v1(x,{'mean':mu,'std':st})
    assert np.allclose(z[0],-1) and np.allclose(z[1],1),'P06_SELFTEST_Z_STOP'
    assert np.all(apply_v1(np.ones(C)*100,{'mean':mu,'std':st})==8),'P06_SELFTEST_CLIP_STOP'
    for sid,cl,sp in [('deng',[True],['train']),('F1',[False],['train']),('F1',[True],['val'])]:
        try:
            guard_fit(sid,np.array(cl),np.array(sp))
        except RuntimeError:
            pass
        else:
            raise RuntimeError(f'P06_SELFTEST_REJECTION_STOP {sid} {cl} {sp}')
    a=Moments();a.update(x[:1]);b=Moments();b.update(x[1:]);a.merge(b)
    assert np.allclose(a.finalize()[0],mu) and np.allclose(a.finalize()[1],st)
    sm=selection_masks()
    assert all(int(sm[pool][n].sum())==n for pool in FITTING_POOLS for n in (20000,60000,80000))
    print('P06_SELFTEST_DDOF0_CLIP_CHAN_MERGE_SEED42_REJECT_REAL_NOISY_VAL=PASS')


def run(root:Path):
    root=root.resolve()
    manifest_path=root/'manifest.csv'; known=read_manifest(manifest_path)
    paths=train_shards(root)
    sm=selection_masks()
    scalers=fit_v1(root,paths,known,sm)
    checks,counts=selfcheck(root,scalers,paths,known)
    scale_dir=root/'scalers'; scale_dir.mkdir(parents=True,exist_ok=True)
    print('P06_SCIENCE_FIT_TRAIN_ONLY=PASS')
    sha_by_name={}; created=0
    for name, filename in FILENAMES.items():
        path=scale_dir/filename
        digest,isnew=write_scaler(path,scalers[name],manifest_path,known)
        sha_by_name[name]=digest
        created+=int(isnew)
        print(f'P06_SCALER={filename} n_fit={int(scalers[name]["n_fit"])} sha256={digest} '+
              f'created={int(isnew)} | PASS',flush=True)
    report=root/'reports'/'P0_6_v1.md'
    report.parent.mkdir(parents=True,exist_ok=True)
    content=report_text(root,scalers,checks,counts,sha_by_name)
    if report.exists():
        if report.read_text(encoding='utf-8')!=content:
            raise RuntimeError('P06_EXISTING_REPORT_DIFFERS_STOP')
    else:
        stage=report.with_suffix('.stage.md')
        if stage.exists():
            raise RuntimeError('P06_REPORT_STAGE_EXISTS_STOP')
        stage.write_text(content,encoding='utf-8')
        os.replace(stage,report)
    print(f'P06_SCALERS=7/7 | PASS new={created} reused={7-created}')
    print('P06_SELFCHECK_DOMAINS='+str(len([c for c in counts if counts[c]>0]))+' | PASS')
    print('P06_REAL_DATA_USED_FOR_FIT=0 | PASS')
    print(f'P06_REPORT={report}')
    print('P06_V1_PASS')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT_DEFAULT)
    parser.add_argument('--selftest',action='store_true')
    args=parser.parse_args()
    selftest()
    if not args.selftest:
        run(args.root)

if __name__=='__main__':
    main()

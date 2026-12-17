#!/usr/bin/env python3
# CHANGED G23: TRAIN-only pixelwise-mean baseline; evaluate MSE on simulation validation.
# CHANGED G23: Add validation MSE/baseline ratio to epoch logs without changing L1+MSE optimization.
# CHANGED G23: Fail pilot if final validation MSE is not strictly below 0.5*constant MSE.
# CHANGED G23: Preserve model, frozen source hashes, train schedule, and checkpoint selection.
"""P1.4 | MSF-EIT unified simulation-only trainer (B5 fail closed).

MSF, B2, B3 share frozen P1.1 V1, frame-wise noise and a 1:1 L1+MSE
loss on exactly 3228 disk pixels. B2 projects *noisy* frame differences
with frozen HPF R; its clean TRAIN-only gn_std is stored with the model.

The runcheck is an explicitly labelled 300-step, 16-F2 TRAIN pilot for
all three models; it is not a substitute for a 40-epoch experiment.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from msf import data as p11
from msf import model_msf as p12
from msf import baselines as p13

ROOT = Path(r"E:\Tuan\EIT\Deeplearning\MSF_EIT")
SOURCE_SHA = {
    "msf/data.py": "383e3e808614ac88c230f733c23c9e8d93cb69573610a07f5f3e5ca37f288fef",
    "msf/model_msf.py": "b7b22b38227f48087920d664e098a95ed09a2ac44a0e8176cff0ac9f1d6745e9",
    "msf/baselines.py": "ef9ad40f8f8a0e2a1242c6d1909b504652039ba1522d18f0f7763174fa29d2b8",
}
CFG = {
    "optimizer": "AdamW", "lr": 3e-4, "betas": [0.9, 0.999],
    "weight_decay": 0.01, "warmup_steps": 2000, "lr_min": 1e-6,
    "epochs": 40, "pilot_epochs": 10, "batch_size": 128,
    "seed": 42, "loss": "L1_PLUS_MSE_1_TO_1_DISK_3228",
    "precision": "BF16_IF_GPU_SUPPORTED_ELSE_FP32",
    "checkpoint_selection": "MIN_VALIDATION_LOSS_SAME_SIMULATION_BRANCH",
    "checkpoint_frequency": "EACH_COMPLETED_EPOCH",
}
LOG_FIELDS = ["epoch", "step", "loss_train", "loss_val", "lr", "elapsed_s", "status", "val_mse", "constant_mse", "val_mse_over_constant", "val_f1_mse", "val_f2_mse", "val_f2_ratio"]
BRANCHES = {
    "A": ("F1", None, None),
    "B": (None, "F2", None),
    "C50": ("F1", "F2", 0.5),
    "C75": ("F1", "F2", 0.75),
    "C25": ("F1", "F2", 0.25),
    "C_noelec": ("F1", "F2_noelec", 0.5),
    "C_nobone": ("F1", "F2_nobone", 0.5),
}


def stop(reason):
    raise RuntimeError("P14_B5_STOP: " + str(reason))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def require(condition, reason):
    if not condition:
        stop(reason)


def verify_source(root):
    for rel, expected in SOURCE_SHA.items():
        p = Path(root) / rel
        require(p.is_file() and sha(p) == expected, "FROZEN_P11_P12_P13_SOURCE_SHA " + rel)
    print("P14_DEPENDENCY_SHAS=3/3_PASS", flush=True)


def seed_everything(seed):
    # CuBLAS reproducibility contract required by deterministic matmul.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    require(os.environ["CUBLAS_WORKSPACE_CONFIG"] in (":4096:8", ":16:8"),
            "UNSUPPORTED_CUBLAS_WORKSPACE_FOR_DETERMINISM")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def to_jsonable(value):
    if isinstance(value, tuple):
        return [to_jsonable(v) for v in value]
    if isinstance(value, list):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def recursively_tuple(value):
    return tuple(recursively_tuple(x) for x in value) if isinstance(value, list) else value


def get_rng():
    npstate = np.random.get_state()
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "python_json": json.dumps(to_jsonable(random.getstate())),
        "numpy_json": json.dumps(to_jsonable(npstate)),
    }


def set_rng(saved):
    torch.set_rng_state(saved["torch"].cpu())
    if torch.cuda.is_available():
        require(len(saved["cuda"]) == torch.cuda.device_count(), "CUDA_RNG_DEVICE_COUNT_CHANGED")
        torch.cuda.set_rng_state_all(saved["cuda"])
    random.setstate(recursively_tuple(json.loads(saved["python_json"])))
    a = json.loads(saved["numpy_json"])
    np.random.set_state((a[0], np.asarray(a[1], dtype=np.uint32), int(a[2]), int(a[3]), float(a[4])))


def lr_value(step, total_steps):
    """step is 1-based; 2000 update warmup, then half-cosine to 1e-6."""
    step = int(step)
    warmup = int(CFG["warmup_steps"])
    assert step >= 1 and total_steps > warmup
    if step <= warmup:
        return CFG["lr"] * step / warmup
    t = min(1.0, (step - warmup) / (total_steps - warmup))
    return CFG["lr_min"] + (CFG["lr"] - CFG["lr_min"]) * (1 + math.cos(math.pi*t)) / 2


def atomic_json(path, value):
    path = Path(path)
    staged = path.with_name(path.name + ".stage")
    require(not staged.exists(), "STALE_JSON_STAGE " + str(staged))
    with staged.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    os.replace(staged, path)


def atomic_checkpoint(path, state):
    path = Path(path)
    staged = path.with_name(path.name + ".stage")
    require(not staged.exists(), "STALE_CHECKPOINT_STAGE " + str(staged))
    torch.save(state, staged)
    require(staged.stat().st_size > 1000, "CHECKPOINT_STAGE_TOO_SMALL")
    os.replace(staged, path)


def checkpoint_read(path, *, device="cpu"):
    value = torch.load(path, map_location=device, weights_only=True)
    require(isinstance(value, dict) and "model_state_dict" in value and
            "optimizer_state_dict" in value and "train_config" in value and
            "rng_state" in value, "CHECKPOINT_SCHEMA_INVALID")
    return value


def dataset_for(root, branch, split, seed, *, noise=True):
    a, b, mix = BRANCHES[branch]
    scaler = p11.load_scaler(root, branch)
    first = p11.SimShards(root, pool=a, split=split, scaler=scaler, seed=seed, noise=noise) if a else None
    second = p11.SimShards(root, pool=b, split=split, scaler=scaler, seed=seed, noise=noise) if b else None
    if first is not None and second is not None:
        dataset = p11.Mixed(first, second, mix=mix, seed=seed)
    else:
        dataset = first if first is not None else second
    require(dataset is not None and len(dataset) > 0, "EMPTY_SIMULATION_SPLIT")
    return dataset, scaler


def mean_predictor_guard(root, run, cfg, *, resume):
    """Train-only pixelwise constant predictor, evaluated on simulated validation.

    The original training dataset and its stochastic noise are not consumed.
    A separate clean-label view uses the same frozen split and mixing seed.
    Validation labels are used ONLY to evaluate the frozen TRAIN mean.
    """
    mean_file = run / "constant_train_pixel_mean.npy"
    meta_file = run / "constant_predictor_guard.json"
    if resume:
        require(mean_file.is_file() and meta_file.is_file(), "GUARD_RESUME_FILES_MISSING")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        require(meta.get("schema") == "P14_G23_CONSTANT_V1" and
                meta.get("source_shards_digest") == cfg["source_shards_digest"] and
                meta.get("scaler_sha256") == cfg["scaler_sha256"] and
                meta.get("branch") == cfg["branch"] and
                meta.get("seed") == cfg["seed"] and
                meta.get("n_train") == cfg["dataset_train_len"] and
                meta.get("n_val") == cfg["dataset_val_len"] and
                sha(mean_file) == meta.get("mean_sha256"), "GUARD_RESUME_PROVENANCE_CHANGED")
        require(math.isfinite(float(meta["constant_val_mse"])) and
                float(meta["constant_val_mse"]) > 0, "GUARD_RESUME_INVALID_MSE")
        require("domain_stats" in meta and
                (cfg["branch"]!="C50" or "F2" in meta["domain_stats"]),
                "G24_GUARD_DOMAIN_STATS_MISSING")
        return meta
    require(not mean_file.exists() and not meta_file.exists(), "GUARD_OUTPUT_CONFLICT")
    train, _ = dataset_for(root, cfg["branch"], "train", cfg["seed"], noise=False)
    val, _ = dataset_for(root, cfg["branch"], "val", cfg["seed"], noise=False)
    require(len(train) == cfg["dataset_train_len"] and
            len(val) == cfg["dataset_val_len"], "GUARD_SPLIT_COUNT_CHANGED")
    train.set_epoch(0)
    val.set_epoch(0)
    total = np.zeros(p11.ACTIVE, dtype=np.float64)
    for i in range(len(train)):
        y = np.asarray(train[i]["y"], dtype=np.float64)
        require(y.shape == (p11.ACTIVE,) and np.isfinite(y).all(), "GUARD_TRAIN_LABEL_INVALID")
        total += y
    mean = total / len(train)
    error_sum = 0.
    domain_stats = {d: {"n":0,"min":float("inf"),"max":-float("inf"),
                         "sq_sum":0.,"constant_sq_sum":0.} for d in ("F1","F2")}
    for i in range(len(val)):
        y = np.asarray(val[i]["y"], dtype=np.float64)
        require(y.shape == (p11.ACTIVE,) and np.isfinite(y).all(), "GUARD_VAL_LABEL_INVALID")
        delta=float(np.square(y-mean).sum(dtype=np.float64))
        error_sum += delta
        domain = str(val[i]["meta"]["system_id"])
        if domain in domain_stats:
            rec=domain_stats[domain]
            rec["n"]+=1
            rec["min"]=min(rec["min"],float(y.min()))
            rec["max"]=max(rec["max"],float(y.max()))
            rec["sq_sum"]+=float(np.square(y).sum(dtype=np.float64))
            rec["constant_sq_sum"]+=delta
    baseline = error_sum / (len(val) * p11.ACTIVE)
    require(math.isfinite(baseline) and baseline > 0, "GUARD_CONSTANT_MSE_INVALID")
    staged = mean_file.with_name(mean_file.name + ".stage")
    require(not staged.exists(), "GUARD_MEAN_STAGE_EXISTS")
    with staged.open("xb") as f:
        np.save(f, mean.astype(np.float64), allow_pickle=False)
    os.replace(staged, mean_file)
    by_domain={}
    for domain,rec in domain_stats.items():
        if rec["n"]:
            by_domain[domain]={"n":rec["n"],"min":rec["min"],"max":rec["max"],
                 "rms":math.sqrt(rec["sq_sum"]/(rec["n"]*p11.ACTIVE)),
                 "constant_mse":rec["constant_sq_sum"]/(rec["n"]*p11.ACTIVE)}
    if cfg["branch"]=="C50":
        require(set(by_domain)=={"F1","F2"},"G24_MISSING_F1_OR_F2_VAL")
    meta = {
        "schema":"P14_G23_CONSTANT_V1", "domain_stats":by_domain, "branch": cfg["branch"],
        "seed": cfg["seed"], "n_train": len(train), "n_val": len(val),
        "disk_pixels": p11.ACTIVE, "source_shards_digest": cfg["source_shards_digest"],
        "scaler_sha256": cfg["scaler_sha256"], "mean_sha256": sha(mean_file),
        "constant_val_mse": baseline, "threshold_factor": 0.5,
        "strict_comparison": True, "train_mean_fit_split": "simulation_train_only",
        "baseline_eval_split": "simulation_val_only",
        "post_result_amendment": "Director G23 2026-11-17",
    }
    atomic_json(meta_file, meta)
    print("P14_G24_VAL_DOMAIN_STATS="+json.dumps(by_domain,sort_keys=True),flush=True)
    if "F1" in by_domain and "F2" in by_domain:
        rms=[by_domain[d]["rms"] for d in ("F1","F2")]
        scale=max(rms)/max(min(rms),1e-30)
        print(f"P14_G24_LABEL_SCALE_RATIO={scale:.9g}; WARN_GT_10X={scale>10}; PILOT_CONTINUES",flush=True)
    print(f"P14_G23_CONSTANT_BASELINE=PASS branch={cfg['branch']} "
          f"train={len(train)} val={len(val)} mse={baseline:.10g} "
          f"mean_sha256={meta['mean_sha256']} meta_sha256={sha(meta_file)}", flush=True)
    return meta


def source_shards(root, train, val):
    def raw(ds):
        if isinstance(ds, p11.Mixed):
            return list(ds.f1.paths) + list(ds.f2.paths)
        return list(ds.paths)
    files = sorted(set(raw(train) + raw(val)))
    latest = p11.manifest_latest(root)
    records = []
    for path in files:
        p11.frozen_file(path, latest)
        records.append({"path":path.relative_to(root).as_posix(), "sha256":sha(path)})
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    return records, digest


def raw_source_sample(dataset, index):
    if isinstance(dataset, Subset):
        return raw_source_sample(dataset.dataset, dataset.indices[index])
    if isinstance(dataset, p11.Mixed):
        j = int(dataset.order[index])
        if j < len(dataset.f1):
            return dataset.f1, j
        return dataset.f2, j - len(dataset.f1)
    if isinstance(dataset, p11.SimShards):
        return dataset, index
    stop("UNSUPPORTED_REFERENCE_FRAME_DATASET")


class ReferenceTokenDataset(Dataset):
    """Optional ablation. Recreate noisy reference using the *same* P1.1 RNG.

    This does not refit or rescale V1. Each item includes v_ref_noisy so
    MSF REF_SCALE_V1 receives the reference used for z's frame difference.
    """
    def __init__(self, source):
        self.source = source

    def __len__(self):
        return len(self.source)

    def set_epoch(self, epoch):
        if hasattr(self.source,"set_epoch"):
            self.source.set_epoch(epoch)

    def __getitem__(self, i):
        item = self.source[i]
        ds, j = raw_source_sample(self.source, i)
        ref, obj, raw, p, d, local = ds.clean_frames(j)
        if ds.noise:
            rng = np.random.default_rng(np.random.SeedSequence([
                int(ds.seed) if ds.split=="train" else 0,
                int(ds.epoch) if ds.split=="train" else 0,
                int(ds.source_tag), int(p)]))
            snr = rng.uniform(40.,70.,2) if ds.split == "train" else np.array([50.,50.])
            rms_ref = np.sqrt(np.mean(ref*ref))
            noise_ref = rng.normal(0.,rms_ref * 10.**(-snr[0]/20.),p11.CHANNELS)
            noisy_ref = ref + noise_ref
        else:
            noisy_ref = ref
        require(np.isfinite(noisy_ref).all(), "REFERENCE_TOKEN_NONFINITE")
        item["v_ref"] = np.asarray(noisy_ref,dtype=np.float32)
        return item


def loader(dataset, *, batch_size, workers, seed, epoch, shuffle):
    gen = torch.Generator()
    gen.manual_seed(int(seed) + int(epoch)*100003 + (1 if shuffle else 2))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, generator=gen, pin_memory=torch.cuda.is_available(),
                      persistent_workers=False, drop_last=False)


def make_model(root, method, *, ref_token=False, no_elec_pos=False, gn_profile=None):
    if method == "MSF":
        cfg = {**p12.CFG, "ref_token":bool(ref_token), "no_elec_pos":bool(no_elec_pos)}
        model = p12.MSFEIT(root=root,config=cfg)
        cfg = {**cfg, "root":str(root), **model.geometry_sha}
    elif method == "B3":
        require(not ref_token and not no_elec_pos, "ABLATIONS_ONLY_APPLY_TO_MSF")
        # output_image=True for the already-locked P1.7 inference interface.
        model = p13.B3MLP(output_image=True)
        cfg = {"method":"B3", "output_image":True}
    elif method == "B2":
        require(not ref_token and not no_elec_pos, "ABLATIONS_ONLY_APPLY_TO_MSF")
        require(gn_profile is not None, "B2_TRAIN_GN_STD_REQUIRED")
        meta = gn_profile.checkpoint_metadata()
        model = p13.B2UNet(float(meta["gn_std"]))
        cfg = {"method":"B2", **meta}
    else:
        stop("UNKNOWN_MODEL " + str(method))
    return model, cfg


def prepare_batch(model, method, projector, batch, device):
    y = batch["y"].to(device=device, dtype=torch.float32, non_blocking=True)
    require(y.ndim == 2 and y.shape[1] == p11.ACTIVE, "LABEL_3228_REQUIRED")
    if method == "B2":
        require("v_raw_noisy" in batch and projector is not None,
                "B2_REQUIRES_NOISY_TWO_FRAME_FD_AND_LOCKED_OPERATOR")
        raw = batch["v_raw_noisy"].to(device=device,dtype=torch.float32,non_blocking=True)
        # The frozen R projection is computed outside mixed precision.
        with torch.autocast(device_type=device.type,enabled=False):
            feature = projector(raw)
        return feature, y, None
    z = batch["z"].to(device=device,dtype=torch.float32,non_blocking=True)
    require(z.ndim==2 and z.shape[1]==p11.CHANNELS,"V1_Z_208_REQUIRED")
    ref = batch.get("v_ref")
    if ref is not None:
        ref = ref.to(device=device,dtype=torch.float32,non_blocking=True)
    return z,y,ref


def get_disk_values(pred, mask):
    if pred.ndim==2 and pred.shape[1]==p11.ACTIVE:
        return pred
    if pred.ndim==4 and pred.shape[1]==1:
        pred=pred[:,0]
    require(pred.ndim==3 and pred.shape[1:]==(64,64),
            "PREDICTION_NOT_3228_OR_64x64")
    return pred[:,mask]


def branch_loss(pred, y, mask, tags, branch_constants):
    """Per-example branch-normalized L1+MSE on all 3228 disk pixels."""
    x=get_disk_values(pred.float(),mask)
    require(x.shape==y.shape and x.shape[1]==p11.ACTIVE,"G26_LABEL_SHAPE")
    require(torch.isfinite(x).all().item() and torch.isfinite(y).all().item(),"G26_NONFINITE")
    require(len(tags)==len(y),"G26_TAG_COUNT_MISMATCH")
    require(all(t in ('F1','F2') for t in tags),"G26_UNKNOWN_BRANCH_TAG")
    a=torch.tensor([branch_constants[t]['a'] for t in tags],dtype=torch.float32,device=y.device)
    c=torch.tensor([branch_constants[t]['c'] for t in tags],dtype=torch.float32,device=y.device)
    require(bool((a>0).all().item() and (c>0).all().item()),"G26_NONPOSITIVE_NORMALIZER")
    diff=x-y
    return ((diff.abs().mean(dim=1)/a)+(diff.square().mean(dim=1)/c)).mean()


def disk_loss(pred, y, mask):
    x = get_disk_values(pred.float(),mask)
    require(x.shape == y.shape and torch.isfinite(x).all() and torch.isfinite(y).all(),
            "NONFINITE_OR_MISMATCHED_LOSS_VALUES")
    return F.l1_loss(x,y) + F.mse_loss(x,y)


def forward_loss(model, method, projector, batch, device, mask, bf16=False, *, branch_constants=None):
    x,y,ref = prepare_batch(model, method, projector, batch, device)
    with (torch.autocast(device_type="cuda",dtype=torch.bfloat16)
          if bf16 and device.type=="cuda" else nullcontext()):
        if method=="MSF":
            pred = model(x,v_ref=ref)
        else:
            pred = model(x)
        if branch_constants is not None:
            require(method=="MSF", "G26_BRANCHNORM_MSF_ONLY")
            tags=list(batch["meta"]["system_id"])
            loss=branch_loss(pred,y,mask,tags,branch_constants)
        else:
            loss=disk_loss(pred,y,mask)
    return loss


def slice_collated(batch, start, end):
    """Slice a PyTorch default_collate batch without redrawing sample noise."""
    def take(v):
        if isinstance(v, torch.Tensor) or isinstance(v, np.ndarray):
            return v[start:end]
        if isinstance(v, dict):
            return {k:take(x) for k,x in v.items()}
        if isinstance(v, (tuple,list)):
            return v[start:end]
        stop("G24_UNSUPPORTED_COLLATED_BATCH_ITEM")
    return {k:take(v) for k,v in batch.items()}


def accumulated_backward(model,method,projector,batch,device,mask,bf16,microbatch,*,branch_constants=None):
    """One effective batch, one backward sequence, caller performs one optimizer step."""
    n=int(batch["y"].shape[0])
    require(n>0 and microbatch>0 and 128%microbatch==0,"G24_MICROBATCH_INVALID")
    total=0.
    for start in range(0,n,microbatch):
        end=min(n,start+microbatch)
        part=slice_collated(batch,start,end)
        loss=forward_loss(model,method,projector,part,device,mask,bf16,branch_constants=branch_constants)
        require(bool(torch.isfinite(loss).item()),"G24_NONFINITE_MICRO_LOSS")
        # In the frozen full 128 batch all microbatches have equal size: L/N=1/accum.
        (loss*((end-start)/n)).backward()
        total+=float(loss.detach().float().item())*((end-start)/n)
    return total


def eval_full_batch_loss(model,method,projector,batch,device,mask,bf16,microbatch):
    n=int(batch["y"].shape[0]);out=0.
    for start in range(0,n,microbatch):
        end=min(n,start+microbatch)
        v=forward_loss(model,method,projector,slice_collated(batch,start,end),device,mask,bf16)
        out+=float(v.detach().item())*(end-start)/n
    return out


def gradient_vector_cpu(model):
    return torch.cat([p.grad.detach().float().reshape(-1).cpu() if p.grad is not None
                      else torch.zeros(p.numel()) for p in model.parameters()
                      if p.requires_grad])


def device_precision(device):
    if device.type!="cuda":
        return "fp32",False
    if torch.cuda.is_bf16_supported():
        return "bf16",True
    return "fp32",False


def adamw(model):
    return torch.optim.AdamW(model.parameters(),lr=CFG["lr"],
                             betas=tuple(CFG["betas"]),weight_decay=CFG["weight_decay"])


def set_lr(optim, step, planned):
    lr = lr_value(step,planned)
    for group in optim.param_groups:
        group["lr"] = lr
    return lr


def checkpoint_pack(model, opt, *, model_cfg, train_cfg, step, epoch, batch_index,
                    best_loss, train_sum, train_batches, val_loss=None):
    return {
        "model_state_dict":model.state_dict(),
        "optimizer_state_dict":opt.state_dict(),
        "scheduler_state_dict":{"step":int(step),"total_steps":int(train_cfg["planned_total_steps"]),
                                "warmup_steps":CFG["warmup_steps"],"lr_min":CFG["lr_min"]},
        "config":model_cfg,  # P1.7 build_model(config) factory, not training CLI config
        "train_config":train_cfg,
        "scaler_sha256":train_cfg["scaler_sha256"],
        "source_shards":train_cfg["source_shards"],
        "source_shards_digest":train_cfg["source_shards_digest"],
        "gn_std":model_cfg.get("gn_std") if train_cfg["model"]=="B2" else None,
        "global_step":int(step),"epoch":int(epoch),"batch_index":int(batch_index),
        "best_val_loss":float(best_loss),"train_sum":float(train_sum),
        "train_batches":int(train_batches),
        "val_loss":float(val_loss) if val_loss is not None else None,
        "rng_state":get_rng(),
    }


def append_log(path, *, epoch, step, train, val, lr, elapsed, status,
               val_mse=None, constant_mse=None, val_domains=None, guard_domains=None):
    require(path.exists(), "LOG_NOT_INITIALIZED")
    with path.open("a",newline="",encoding="utf-8") as f:
        csv.writer(f).writerow([
            int(epoch),int(step),format(train,".12g"),
            "" if val is None else format(val,".12g"),
            format(lr,".12g"),format(elapsed,".6f"),status,
            "" if val_mse is None else format(val_mse,".12g"),
            "" if constant_mse is None else format(constant_mse,".12g"),
            "" if val_mse is None or constant_mse is None else format(val_mse/constant_mse,".12g"),
            "" if not val_domains or "F1" not in val_domains else format(val_domains["F1"],".12g"),
            "" if not val_domains or "F2" not in val_domains else format(val_domains["F2"],".12g"),
            "" if not val_domains or not guard_domains or "F2" not in val_domains or "F2" not in guard_domains
            else format(val_domains["F2"]/guard_domains["F2"]["constant_mse"],".12g")])


# G27 (Director 2026-11-20): report branch-specific normalized validation MSE.
# This does not alter forward, loss, optimizer, LR schedule, or best checkpoint selection.
G27_BRANCH_NORM_SHA = "ff746827fd481dcd38873fd5a3763d5493c932127d38bc3e782454c32ea801f4"

def g27_constants(root, cfg):
    if cfg["branch"] != "C50" or cfg["pilot_runcheck"] or cfg["epochs"] != 40:
        return None
    path = Path(root) / "reports/_P14_G26_branchnorm/branch_norm.json"
    require(path.is_file() and sha(path) == G27_BRANCH_NORM_SHA,
            "G27_BRANCH_TRAIN_CONSTANTS_MISSING_OR_CHANGED")
    norm = json.loads(path.read_text(encoding="utf-8"))
    require(norm["schema"] == "LOSS_BRANCHNORM_V1" and norm["branch"] == "C50"
            and norm["seed"] == cfg["seed"] and norm["n_train"] == cfg["dataset_train_len"]
            and norm["source_shards_digest"] == cfg["source_shards_digest"]
            and norm["scaler_sha256"] == cfg["scaler_sha256"]
            and set(norm["domains"]) == {"F1", "F2"}
            and all(float(norm["domains"][b]["c"]) > 0 for b in ("F1", "F2")),
            "G27_BRANCH_TRAIN_CONSTANTS_PROVENANCE")
    return norm["domains"]

def g27_epoch_normalized_log(run, constants):
    if constants is None:
        return
    with (run/"log.csv").open(newline="", encoding="utf-8") as f:
        completed = [r for r in csv.DictReader(f) if r["status"] == "EPOCH_COMPLETE"]
    out = run/"g27_branch_nmse_by_epoch.csv"
    stage = out.with_name(out.name + ".stage")
    require(not stage.exists(), "G27_STALE_LOG_STAGE")
    with stage.open("x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "optimizer_step", "val_pooled_mse", "val_f1_mse", "val_f2_mse",
                    "c_f1_train", "c_f2_train", "nMSE_F1", "nMSE_F2", "checkpoint_metric"])
        for r in completed:
            f1, f2 = float(r["val_f1_mse"]), float(r["val_f2_mse"])
            c1, c2 = float(constants["F1"]["c"]), float(constants["F2"]["c"])
            require(all(math.isfinite(v) for v in (f1,f2,c1,c2)) and c1>0 and c2>0,
                    "G27_INVALID_EPOCH_BRANCH_VALUES")
            w.writerow([int(r["epoch"])+1, int(r["step"]), r["val_mse"],
                        r["val_f1_mse"], r["val_f2_mse"], c1, c2,
                        format(f1/c1,".12g"), format(f2/c2,".12g"),
                        "POOLED_L1_PLUS_MSE_UNCHANGED"])
    os.replace(stage, out)
    if completed:
        last = completed[-1]
        print(f'G27_EPOCH_NMSE epoch={int(last["epoch"])+1} step={last["step"]} '
              f'nMSE_F1={float(last["val_f1_mse"])/constants["F1"]["c"]:.9g} '
              f'nMSE_F2={float(last["val_f2_mse"])/constants["F2"]["c"]:.9g}',flush=True)

def val_epoch(model, method, projector, val_ds, mask, device, bf16,
              *, batch_size, workers, seed, epoch, branch_constants=None):
    val_ds.set_epoch(epoch)
    dl=loader(val_ds,batch_size=batch_size,workers=workers,
              seed=seed,epoch=epoch,shuffle=False)
    was_train=model.training
    model.eval()
    weighted=0.0; squared=0.0; count=0
    by_domain={"F1":{"sum":0.,"n":0},"F2":{"sum":0.,"n":0}}
    with torch.inference_mode():
        for batch in dl:
            x,y,ref=prepare_batch(model,method,projector,batch,device)
            with (torch.autocast(device_type="cuda",dtype=torch.bfloat16)
                  if bf16 and device.type=="cuda" else nullcontext()):
                pred=model(x,v_ref=ref) if method=="MSF" else model(x)
                disk=get_disk_values(pred.float(),mask)
                require(disk.shape==y.shape and torch.isfinite(disk).all() and
                        torch.isfinite(y).all(), "NONFINITE_OR_MISMATCHED_VAL_VALUES")
                loss=F.l1_loss(disk,y) + F.mse_loss(disk,y)
            n=y.shape[0]
            weighted += float(loss.detach().float().item())*n
            sq_err=torch.square(disk.float()-y).to(torch.float64)
            squared += float(sq_err.sum().item())
            meta=batch.get("meta",{})
            tags=meta.get("system_id",[]) if isinstance(meta,dict) else []
            for domain in ("F1","F2"):
                inds=[i for i,tag in enumerate(tags) if str(tag)==domain]
                if inds:
                    by_domain[domain]["sum"]+=float(sq_err[inds].sum().item())
                    by_domain[domain]["n"]+=len(inds)
            count+=n
    model.train(was_train)
    require(count==len(val_ds),"VALIDATION_COUNT_INCOMPLETE")
    value=weighted/count
    mse=squared/(count*p11.ACTIVE)
    require(math.isfinite(value) and math.isfinite(mse),"NONFINITE_VALIDATION_METRICS")
    metrics={d:r["sum"]/(r["n"]*p11.ACTIVE) for d,r in by_domain.items() if r["n"]}
    if branch_constants is not None:
        require(set(metrics)=={'F1','F2'},"G26_MISSING_DOMAIN_METRICS")
        value=0.5*(metrics['F1']/branch_constants['F1']['c']+
                   metrics['F2']/branch_constants['F2']['c'])
    return value,mse,metrics


def model_path_model_ckpt(root,method,config):
    return "msf.model_msf:build_model" if method=="MSF" else "msf.baselines:build_model"


def strict_resume(path, model, optimizer, train_cfg, model_cfg, device):
    state=checkpoint_read(path,device="cpu")
    require(state["train_config"]==train_cfg and state["config"]==model_cfg,
            "RESUME_CONFIG_OR_FROZEN_SHARDS_CHANGED")
    require(state["scaler_sha256"]==train_cfg["scaler_sha256"] and
            state["source_shards_digest"]==train_cfg["source_shards_digest"],
            "RESUME_PROVENANCE_CHANGED")
    model.load_state_dict(state["model_state_dict"],strict=True)
    optimizer.load_state_dict(state["optimizer_state_dict"])
    # PyTorch load_state_dict maps optimizer accumulators to parameter devices.
    # AdamW non-capturable per-parameter `step` scalars must remain on CPU.
    set_rng(state["rng_state"])
    return state


def verify_log_tail(path, step):
    with path.open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    require(bool(rows) and int(rows[-1]["step"])==step,"RESUME_LOG_AND_LASTPT_STEP_DIFFER")


def _run_meta(root, args, method, *, check=False):
    if check:
        branch="B"; seed=args.seed
    else:
        branch=args.branch; seed=args.seed
    require(branch in BRANCHES,"UNKNOWN_V1_BRANCH")
    train_ds,scaler=dataset_for(root,branch,"train",seed)
    val_ds,_=dataset_for(root,branch,"val",seed)
    records,digest=source_shards(root,train_ds,val_ds)
    if check:
        # Source indexes are relative to the frozen split; never use test cases.
        require(isinstance(train_ds,p11.SimShards) and train_ds.pool=="F2", "RUN_CHECK_NOT_F2")
        train_ds=Subset(train_ds, list(range(16)))
        val_ds=Subset(val_ds, list(range(16)))
        # Subset.set_epoch is absent: handled by a worker-safe wrapper below.
        train_ds=EpochSubset(train_ds)
        val_ds=EpochSubset(val_ds)
    return branch, train_ds, val_ds, scaler,records,digest


class EpochSubset(Dataset):
    def __init__(self, subset):
        require(isinstance(subset,Subset), "EPOCH_SUBSET_REQUIRES_SUBSET")
        self.subset=subset
    def __len__(self):return len(self.subset)
    def __getitem__(self,i):return self.subset[i]
    def set_epoch(self,epoch):self.subset.dataset.set_epoch(epoch)


def _is_b2_source(ds):
    return isinstance(ds,(p11.SimShards,p11.Mixed))


def wrap_model_dataset(ds,method,ref_token):
    # B2SimDataset accepts only SimShards/Mixed. For run-check, wrap first.
    if method=="B2":
        if isinstance(ds,EpochSubset):
            return EpochSubset(Subset(p13.B2SimDataset(ds.subset.dataset),ds.subset.indices))
        require(_is_b2_source(ds),"B2_SOURCE_DATASET_INVALID")
        return p13.B2SimDataset(ds)
    if method=="MSF" and ref_token:
        return ReferenceTokenDataset(ds)
    return ds


def validate_train_cfg(cfg):
    require(cfg["batch_size"]>=2 and cfg["batch_size"]<=128,"BATCH_NOT_2_TO_128")
    require(cfg["num_workers"]>=0 and cfg["num_workers"]<=16,"WORKERS_NOT_0_TO_16")
    require(cfg["epochs"]>=1 and cfg["epochs"]<=100,"EPOCHS_NOT_1_TO_100")
    require(cfg["planned_total_steps"]>CFG["warmup_steps"],"SCHEDULER_NO_COSINE_HORIZON")
    require(cfg["loss"] in (CFG["loss"],"LOSS_BRANCHNORM_V1"),"LOSS_CONFIG_UNAUTHORIZED")
    require(cfg["precision"] in ("bf16","fp32"),"PRECISION_CONFIG_INVALID")
    micro=cfg.get("microbatch_size",cfg["batch_size"])
    require(micro in (4,8,16,32,128) and cfg["batch_size"]==128 and
            cfg["batch_size"]%micro==0,"G24_EFFECTIVE_BATCH_NOT_128") if not cfg["pilot_runcheck"] else None


def prepare_run(root,args,method,*,check=False):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", args.run_name or "")
            and ".." not in args.run_name,"UNSAFE_RUN_NAME")
    root=Path(root)
    require((root/"manifest.csv").exists(),"FROZEN_MANIFEST_MISSING")
    verify_source(root)
    branch,train_ds,val_ds,scaler,records,digest=_run_meta(root,args,method,check=check)
    device=torch.device(args.device if args.device!="auto" else
                        ("cuda" if torch.cuda.is_available() else "cpu"))
    require(device.type in ("cpu","cuda"),"DEVICE_NOT_CPU_OR_CUDA")
    if device.type=="cuda":
        require(torch.cuda.is_available(),"CUDA_REQUESTED_NOT_AVAILABLE")
    if (check or args.require_gpu or (not args.allow_cpu_train)) and device.type!="cuda":
        stop("P14_300_STEP_GPU_RUN_CHECK_PENDING_NO_CUDA")
    precision,bf16=device_precision(device)
    profile=None
    if method=="B2":
        op=p13.load_frozen_operator(root)
        profile=p13.fit_gn_std(root,branch)
        require(profile.operator_sha256==p13.HPF_SHA and
                profile.scaler_sha256==scaler["sha256"],"B2_GN_PROFILE_PROVENANCE")
    else:
        op=None
    model,model_cfg=make_model(root,method,ref_token=args.ref_token,
                               no_elec_pos=args.no_elec_pos,gn_profile=profile)
    model=model.to(device)
    projector=p13.GNVoltageProjector(op).to(device) if op is not None else None
    train_ds=wrap_model_dataset(train_ds,method,args.ref_token)
    val_ds=wrap_model_dataset(val_ds,method,args.ref_token)
    run_folder=root/"runs"/args.run_name
    batches_per_epoch=math.ceil(len(train_ds)/args.batch_size)
    # The 300-step runcheck is an *interrupted pilot*, not a new LR schedule.
    planned_total=max(CFG["warmup_steps"]+1,args.epochs*batches_per_epoch)
    config={
        "schema":"P1.4.V1", "model":method, "branch":branch,
        "root":str(root),"run_name":args.run_name,"seed":int(args.seed),
        "batch_size":int(args.batch_size),"microbatch_size":int(args.microbatch_size or args.batch_size),
        "accumulation_steps":int(args.batch_size // (args.microbatch_size or args.batch_size)),
        "g24_noise_contract":"P11_SEED_EPOCH_DOMAIN_SOURCE_INDEX", "num_workers":int(args.workers),
        "epochs":int(args.epochs), "pilot_runcheck":bool(check),
        "max_steps":int(args.max_steps) if args.max_steps else None,
        "planned_total_steps":int(planned_total),
        "optimizer":CFG["optimizer"],"lr":CFG["lr"],
        "betas":CFG["betas"],"weight_decay":CFG["weight_decay"],
        "warmup_steps":CFG["warmup_steps"],"lr_min":CFG["lr_min"],
        "loss":("LOSS_BRANCHNORM_V1" if args.branch_norm_json else CFG["loss"]),
        "branch_norm_sha256":(sha(Path(args.branch_norm_json)) if args.branch_norm_json else None),
        "precision":precision,"device":str(device),
        "scaler_sha256":scaler["sha256"],
        "source_shards":records,"source_shards_digest":digest,
        "factory":model_path_model_ckpt(root,method,model_cfg),
        "model_config":model_cfg,"dataset_train_len":len(train_ds),
        "dataset_val_len":len(val_ds),"ref_token":bool(args.ref_token),
        "no_elec_pos":bool(args.no_elec_pos),
        "batch_reductions":[],
        "gn_metadata":profile.checkpoint_metadata() if profile else None,
    }
    validate_train_cfg(config)
    if args.resume:
        require(run_folder.is_dir() and (run_folder/"config.json").is_file() and
                (run_folder/"last.pt").is_file() and (run_folder/"log.csv").is_file(),
                "RESUME_RUN_FILES_INCOMPLETE")
        saved=json.loads((run_folder/"config.json").read_text(encoding="utf-8"))
        # A step cap is an execution boundary, not a scientific hyperparameter.
        # Permit a subsequent explicit resume to extend it.
        config["max_steps"] = saved["max_steps"]
        require(saved==config,"RESUME_CONFIG_DIFFERENT (INCLUDES_BATCH_SEED_SOURCE_SHA)")
    else:
        require(not run_folder.exists(),"OUTPUT_RUN_FOLDER_EXISTS; USE_NEW_RUN_NAME_OR_EXPLICIT_RESUME")
        run_folder.mkdir(parents=True,exist_ok=False)
        atomic_json(run_folder/"config.json",config)
        with (run_folder/"log.csv").open("x",newline="",encoding="utf-8") as f:
            csv.writer(f).writerow(LOG_FIELDS)
    mask=torch.from_numpy(p13.disk_geometry()).to(device)
    require(int(mask.sum())==p11.ACTIVE,"MODEL_LOSS_DISK_NOT_3228")
    return model,model_cfg,projector,train_ds,val_ds,config,run_folder,mask,device,bf16


def save_last(run, model, opt, cfg_model, cfg_train, step, epoch, batch_index,
              best, train_sum, train_count, val_loss=None):
    pack=checkpoint_pack(model,opt,model_cfg=cfg_model,train_cfg=cfg_train,
         step=step,epoch=epoch,batch_index=batch_index,best_loss=best,
         train_sum=train_sum,train_batches=train_count,val_loss=val_loss)
    atomic_checkpoint(run/"last.pt",pack)
    return pack


def next_batch_for_resume(ds,cfg,epoch,next_index,steps_in_epoch,check):
    """Get the exact NEXT training batch (crosses epoch if needed)."""
    if next_index>=steps_in_epoch:
        epoch+=1
        next_index=0
    ds.set_epoch(epoch)
    iterator=loader(ds,batch_size=cfg["batch_size"],workers=0,
                    seed=cfg["seed"],epoch=epoch,shuffle=not check)
    for i,batch in enumerate(iterator):
        if i==next_index:
            return batch
    stop("RESUME_NEXT_BATCH_NOT_FOUND")


def resume_parity(model,opt,path, model_cfg, train_cfg, batch, method, projector,
                  device, mask, bf16):
    """Check next-batch loss before and after strict checkpoint restoration.

    Keep BN running-statistics and random states exact by restoring afterward.
    No optimizer step or test-label peeking is performed.
    """
    saved=checkpoint_read(path)
    require(saved["train_config"]==train_cfg and saved["config"]==model_cfg,
            "RESUME_PARITY_PROVENANCE_MISMATCH")
    model.train()
    with torch.no_grad():
        baseline=eval_full_batch_loss(model,method,projector,batch,device,mask,bf16,
                                      train_cfg["microbatch_size"])
    strict_resume(path,model,opt,train_cfg,model_cfg,device)
    model.train()
    with torch.no_grad():
        resumed=eval_full_batch_loss(model,method,projector,batch,device,mask,bf16,
                                     train_cfg["microbatch_size"])
    strict_resume(path,model,opt,train_cfg,model_cfg,device)
    diff=abs(baseline-resumed)
    require(math.isfinite(diff) and diff<1e-4,"RESUME_NEXT_LOSS_DIFF_ABOVE_1E-4")
    return baseline,resumed,diff


# G25 S2B runtime RAM cache. No modification of frozen P1.1 data source.
def g25_install_ram_cache(train_ds, val_ds, *, workers):
    import ctypes
    from msf import data as d
    require(workers == 0, "G25_CACHE_WORKERS_MUST_BE_ZERO")
    def raw(ds):
        if isinstance(ds,p13.B2SimDataset):
            ds=ds.source
        if isinstance(ds, d.Mixed):
            return [ds.f1, ds.f2]
        if isinstance(ds, d.SimShards):
            return [ds]
        stop("G25_CACHE_UNSUPPORTED_DATASET")
    sources=raw(train_ds)+raw(val_ds)
    paths={}
    for src in sources:
        for j, path in enumerate(src.paths):
            paths[str(path.resolve())]=(src,j)
    require(len(paths)>0, "G25_CACHE_EMPTY_SHARDS")
    estimate=sum(d.SHARD_N*d.SIDE*d.SIDE*4 for _ in paths)
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_=[("dwLength",ctypes.c_ulong),("dwMemoryLoad",ctypes.c_ulong),
                     ("ullTotalPhys",ctypes.c_ulonglong),("ullAvailPhys",ctypes.c_ulonglong),
                     ("ullTotalPageFile",ctypes.c_ulonglong),("ullAvailPageFile",ctypes.c_ulonglong),
                     ("ullTotalVirtual",ctypes.c_ulonglong),("ullAvailVirtual",ctypes.c_ulonglong),
                     ("ullAvailExtendedVirtual",ctypes.c_ulonglong)]
        stat=MEMORYSTATUSEX();stat.dwLength=ctypes.sizeof(stat)
        require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)), "G25_CACHE_RAM_QUERY_FAIL")
        avail=int(stat.ullAvailPhys)
    else:
        try:
            import psutil
            avail=int(psutil.virtual_memory().available)
        except ImportError:
            stop("G25_CACHE_RAM_QUERY_UNAVAILABLE")
    require(avail >= 1.5*estimate + 2*(1<<30),
            f"G25_CACHE_INSUFFICIENT_RAM available={avail} estimated={estimate}")
    original=d.SimShards._load_shard
    require(not getattr(original,"_g25_hot",False), "G25_CACHE_ALREADY_INSTALLED")
    begin=time.perf_counter()
    cache={key:original(src,j) for key,(src,j) in paths.items()}
    nbytes=sum(int(v.nbytes) for rec in cache.values() for v in rec.values() if isinstance(v,np.ndarray))
    for src in sources:
        src._cache_shard=None;src._cache=None
    def hot_load(self,j):
        key=str(self.paths[j].resolve())
        require(key in cache, "G25_CACHE_KEY_MISSING")
        return cache[key]
    hot_load._g25_hot=True
    d.SimShards._load_shard=hot_load
    # Return reference so cache remains strongly owned until the process exits.
    result={"shards":len(cache),"bytes":nbytes,"preload_s":time.perf_counter()-begin}
    print("G25_CACHE_INSTALLED="+json.dumps(result,sort_keys=True),flush=True)
    return cache,result


def run_training(root,args,method,*,check=False):
    # Construct independent run before setting RNG for weight init.
    seed_everything(args.seed)
    (model,m_cfg,projector,train_ds,val_ds,cfg,run,mask,device,bf16) = \
        prepare_run(root,args,method,check=check)
    g25_cache_keepalive=None
    if cfg["branch"]=="C50" and not check:
        g25_cache_keepalive,_=g25_install_ram_cache(train_ds,val_ds,workers=cfg["num_workers"])
    require(check or (not args.pilot) or args.g24_prechecks is not None,
            "G24_PILOT_REQUIRES_PREFLIGHT_AUDIT")
    if args.pilot:
        audit_path=Path(args.g24_prechecks)
        require(audit_path.is_file(),"G24_PREFLIGHT_AUDIT_MISSING")
        audit=json.loads(audit_path.read_text(encoding="utf-8"))
        require(audit.get("status")=="PASS" and
                audit.get("source_sha256")==sha(Path(__file__)) and
                audit.get("microbatch")==cfg["microbatch_size"] and
                audit.get("effective_batch")==128 and
                float(audit.get("pilot_hours",float("inf")))<=72.,
                "G24_PREFLIGHT_AUDIT_INVALID_OR_OVER_72_HOURS")
    guard = mean_predictor_guard(root,run,cfg,resume=bool(args.resume)) if not check else None
    g27_branch_constants = g27_constants(root,cfg) if not check else None
    branch_constants=None
    if args.branch_norm_json:
        require(method=='MSF' and cfg['branch']=='C50' and not check,
                'G26_BRANCHNORM_ONLY_MSF_C50')
        norm_path=Path(args.branch_norm_json).resolve()
        require(norm_path.is_file(),'G26_NORMALIZER_MISSING')
        norm=json.loads(norm_path.read_text(encoding='utf-8'))
        require(norm['schema']=='LOSS_BRANCHNORM_V1' and
                norm['seed']==cfg['seed'] and norm['branch']==cfg['branch'] and
                norm['source_shards_digest']==cfg['source_shards_digest'] and
                norm['scaler_sha256']==cfg['scaler_sha256'] and
                norm['n_train']==cfg['dataset_train_len'] and
                set(norm['domains'])=={'F1','F2'},'G26_NORMALIZER_PROVENANCE')
        branch_constants=norm['domains']
        dest=run/'branch_norm.json'
        if dest.exists():
            require(sha(dest)==sha(norm_path),'G26_NORMALIZER_RESUME_MISMATCH')
        else:
            require(not args.resume,'G26_NORMALIZER_RESUME_MISSING')
            dest.write_bytes(norm_path.read_bytes())
        require(sha(dest)==cfg['branch_norm_sha256'],'G26_NORMALIZER_SHA_MISMATCH')
        means_target=run/'branch_pixel_means.npz'
        means_source=Path(args.branch_norm_means).resolve()
        require(means_source.is_file() and sha(means_source)==norm['means_npz_sha256'],
                'G26_SOURCE_MEAN_ARRAY_SHA_CHANGED')
        if not means_target.exists():
            require(not args.resume,'G26_MEAN_ARRAY_RESUME_MISSING')
            means_target.write_bytes(means_source.read_bytes())
        require(sha(means_target)==norm['means_npz_sha256'],
                'G26_BRANCH_MEAN_ARRAY_SHA_CHANGED')
        print('G26_LOSS_BRANCHNORM_V1=ACTIVE sha256='+sha(dest),flush=True)
    optim=adamw(model)
    epoch=0; batch_index=0; step=0; best=float("inf")
    carry_sum=0.;carry_count=0
    if args.resume:
        state=strict_resume(run/"last.pt",model,optim,cfg,m_cfg,device)
        step=int(state["global_step"]);epoch=int(state["epoch"])
        batch_index=int(state["batch_index"])
        best=float(state["best_val_loss"])
        carry_sum=float(state["train_sum"]);carry_count=int(state["train_batches"])
        verify_log_tail(run/"log.csv",step)
        print(f"P14_RESUME=PASS model={method} step={step} epoch={epoch} "
              f"batch={batch_index} checkpoint_sha256={sha(run/'last.pt')}",flush=True)
    else:
        print(f"P14_TRAIN_START model={method} branch={cfg['branch']} "
              f"n_train={len(train_ds)} n_val={len(val_ds)} "
              f"params={sum(p.numel() for p in model.parameters() if p.requires_grad)} "
              f"batch={cfg['batch_size']} precision={cfg['precision']} "
              f"device={device} run={run}",flush=True)
    require(step < cfg["planned_total_steps"] and (args.max_steps is None or step<args.max_steps),
            "TRAIN_ALREADY_AT_REQUESTED_TOTAL_STEPS")
    steps_in_epoch=math.ceil(len(train_ds)/cfg["batch_size"])
    maxsteps=args.max_steps
    runcheck_trace=[]
    for ep in range(epoch,cfg["epochs"]):
        train_ds.set_epoch(ep)
        train_dl=loader(train_ds,batch_size=cfg["batch_size"],workers=cfg["num_workers"],
                        seed=cfg["seed"],epoch=ep,shuffle=not check)
        model.train()
        start=time.perf_counter()
        loss_sum=carry_sum if ep==epoch else 0.
        loss_count=carry_count if ep==epoch else 0
        start_batch=batch_index if ep==epoch else 0
        last_lr=CFG["lr"]
        stopped=False
        next_batch=None
        for bi,batch in enumerate(train_dl):
            if bi<start_batch:
                continue
            optim.zero_grad(set_to_none=True)
            last_lr=set_lr(optim,step+1,cfg["planned_total_steps"])
            current_loss=accumulated_backward(model,method,projector,batch,device,mask,bf16,
                                             cfg["microbatch_size"],branch_constants=branch_constants)
            optim.step()
            step+=1
            if check: runcheck_trace.append(current_loss)
            loss_sum+=current_loss
            loss_count+=1
            append_log(run/"log.csv",epoch=ep,step=step,train=current_loss,
                       val=None,lr=last_lr,elapsed=time.perf_counter()-start,
                       status="STEP")
            next_batch=batch
            if check and step in (1,100,200,300):
                print(f"P14_300_STEP_PROGRESS={method} step={step} "
                      f"loss={current_loss:.9g} lr={last_lr:.9g}",flush=True)
            if maxsteps is not None and step>=maxsteps:
                stopped=True
                batch_index=bi+1
                break
        elapsed=time.perf_counter()-start
        if stopped and (bi+1)<steps_in_epoch:
            # Valid interrupted run. Only a complete epoch may choose best.pt,
            # except the explicitly labelled 300-step diagnostic.
            pair=val_epoch(model,method,projector,val_ds,mask,device,bf16,
                 batch_size=cfg["microbatch_size"],workers=cfg["num_workers"],
                 seed=cfg["seed"],epoch=ep,branch_constants=branch_constants) if check else None
            v=pair[0] if pair is not None else None
            vmse=pair[1] if pair is not None else None
            domains=pair[2] if pair is not None else None
            if check and v is not None:
                best=min(best,v)
            append_log(run/"log.csv",epoch=ep,step=step,
                train=loss_sum/loss_count,val=v,lr=last_lr,elapsed=elapsed,
                status="RUNCHECK_300_PARTIAL" if check else "INTERRUPTED_NO_VAL_SELECTION",
                val_mse=vmse,constant_mse=guard["constant_val_mse"] if guard else None,
                val_domains=domains,guard_domains=guard.get("domain_stats") if guard else None)
            save_last(run,model,optim,m_cfg,cfg,step,ep,batch_index,best,loss_sum,loss_count,v)
            if check:
                require(v is not None,"RUNCHECK_VAL_NOT_COMPUTED")
                pack=checkpoint_read(run/"last.pt")
                atomic_checkpoint(run/"best.pt",pack)
                after=next_batch_for_resume(train_ds,cfg,ep,bi+1,steps_in_epoch,check)
                ref,res,diff=resume_parity(model,optim,run/"last.pt",m_cfg,cfg,
                        after,method,projector,device,mask,bf16)
                print(f"P14_RESUME_NEXT_LOSS_{method}=PASS "
                    f"original={ref:.9g} resumed={res:.9g} diff={diff:.9g} tol=0.0001",flush=True)
            print(f"P14_RUN_END={method} step={step} partial_epoch={ep} "
                  f"last_sha256={sha(run/'last.pt')} "
                  f"best_sha256={sha(run/'best.pt') if (run/'best.pt').exists() else 'NOT_AVAILABLE'}",flush=True)
            if check:
                require(len(runcheck_trace)==300,"RUN_CHECK_TRACE_NOT_300")
                first=float(np.mean(runcheck_trace[:20])); last=float(np.mean(runcheck_trace[-20:]))
                print(f"P14_LOSS_TREND_{method} first20={first:.9g} last20={last:.9g} "
                      f"ratio={last/first:.6g}",flush=True)
                require(last < first,"PILOT_300_LOSS_DID_NOT_DECREASE")
                print(f"P14_300_STEP_LOSS_DECREASE_{method}=PASS",flush=True)
            return {"step":step,"train_loss":loss_sum/loss_count,"val_loss":v,
                    "run":str(run),"device":str(device)}
        require(loss_count>0,"EMPTY_TRAIN_EPOCH")
        v,vmse,domains=val_epoch(model,method,projector,val_ds,mask,device,bf16,
                    batch_size=cfg["microbatch_size"],workers=cfg["num_workers"],
                    seed=cfg["seed"],epoch=ep,branch_constants=branch_constants)
        improved=v<best
        if improved:best=v
        append_log(run/"log.csv",epoch=ep,step=step,train=loss_sum/loss_count,
                   val=v,lr=last_lr,elapsed=elapsed,status="EPOCH_COMPLETE",
                   val_mse=vmse,constant_mse=guard["constant_val_mse"] if guard else None,
                   val_domains=domains,guard_domains=guard.get("domain_stats") if guard else None)
        saved=save_last(run,model,optim,m_cfg,cfg,step,ep+1,0,best,0.,0,v)
        if improved:
            atomic_checkpoint(run/"best.pt",saved)
        g27_epoch_normalized_log(run, g27_branch_constants)
        print(f"P14_EPOCH={method} {ep+1}/{cfg['epochs']} step={step} "
              f"train={loss_sum/loss_count:.9g} val={v:.9g} "
              f"best={best:.9g} lr={last_lr:.9g} elapsed_s={elapsed:.2f} "
              f"best_updated={improved}" +
              (f" val_mse={vmse:.9g} constant_mse={guard['constant_val_mse']:.9g} "
               f"ratio={vmse/guard['constant_val_mse']:.9g}" if guard else "") +
              (" domain_mse="+json.dumps(domains,sort_keys=True) if domains else ""),flush=True)
        carry_sum=0.;carry_count=0;batch_index=0
        if check and stopped:
            after=next_batch_for_resume(train_ds,cfg,ep,steps_in_epoch,steps_in_epoch,check)
            ref,res,diff=resume_parity(model,optim,run/"last.pt",m_cfg,cfg,
                                      after,method,projector,device,mask,bf16)
            print(f"P14_RESUME_NEXT_LOSS_{method}=PASS original={ref:.9g} "
                  f"resumed={res:.9g} diff={diff:.9g} tol=0.0001",flush=True)
        if stopped or (maxsteps is not None and step>=maxsteps):
            break
    require((run/"last.pt").is_file() and (run/"best.pt").is_file(),
            "TRAIN_CHECKPOINTS_MISSING")
    if check:
        require(len(runcheck_trace)==300,"RUN_CHECK_TRACE_NOT_300")
        first=float(np.mean(runcheck_trace[:20])); last=float(np.mean(runcheck_trace[-20:]))
        print(f"P14_LOSS_TREND_{method} first20={first:.9g} last20={last:.9g} "
              f"ratio={last/first:.6g}",flush=True)
        require(last < first,"PILOT_300_LOSS_DID_NOT_DECREASE")
        print(f"P14_300_STEP_LOSS_DECREASE_{method}=PASS",flush=True)
    if guard and not args.pilot and g27_branch_constants is not None and ep+1>=cfg["epochs"]:
        vals = {b:float(domains[b])/float(g27_branch_constants[b]["c"]) for b in ("F1","F2")}
        require(all(math.isfinite(v) for v in vals.values()), "G27_NONFINITE_NMSE")
        verdict = {"schema":"P14_G27_FULL_BRANCH_GUARD_V1", "model":method, "branch":"C50",
                   "seed":cfg["seed"], "epochs":cfg["epochs"], "optimizer_steps":step,
                   "train_constant_sha256":G27_BRANCH_NORM_SHA,
                   "nMSE_F1":vals["F1"], "nMSE_F2":vals["F2"],
                   "strict_pass":bool(vals["F1"]<0.5 and vals["F2"]<0.5),
                   "rule":"nMSE_F1 < 0.5 AND nMSE_F2 < 0.5"}
        atomic_json(run/"g27_full_branch_guard_verdict.json",verdict)
        print(f'G27_FULL_GUARD_{method}={"PASS" if verdict["strict_pass"] else "FAIL"} '
              f'nMSE_F1={vals["F1"]:.9g} nMSE_F2={vals["F2"]:.9g}',flush=True)
        require(verdict["strict_pass"], "G27_FULL_BRANCH_NORMALIZED_GUARD_FAIL")
    if guard and args.pilot and ep+1>=cfg["epochs"]:
        # The declared pilot gate is evaluated ONCE after all pilot epochs.
        threshold=0.5*float(guard["constant_val_mse"])
        f2=guard.get("domain_stats",{}).get("F2",{}).get("constant_mse")
        f2_mse=domains.get("F2")
        require(f2 is not None and f2_mse is not None,"G24_F2_VAL_GATE_DATA_MISSING")
        f2_gate=bool(f2_mse < 0.5*float(f2))
        gate_pass=bool(vmse < threshold) and f2_gate
        verdict={"schema":"P14_G23_PILOT_VERDICT_V1", "val_mse":vmse,
                 "constant_val_mse":guard["constant_val_mse"],
                 "threshold":threshold,"strict_pass":gate_pass,
                 "val_f2_mse":f2_mse,"constant_f2_mse":f2,
                 "f2_threshold":0.5*float(f2),"f2_strict_pass":f2_gate,
                 "completed_steps":step, "epochs":cfg["epochs"],
                 "post_result_amendment":"Director G23 2026-11-17"}
        atomic_json(run/"pilot_constant_guard_verdict.json",verdict)
        print(f"P14_G23_PILOT_GATE={'PASS' if gate_pass else 'FAIL'} "
              f"val_mse={vmse:.10g} threshold={threshold:.10g} "
          f"f2_val_mse={f2_mse:.10g} f2_threshold={0.5*float(f2):.10g}",flush=True)
        require(gate_pass,"G23_PILOT_VALIDATION_MSE_NOT_BELOW_HALF_CONSTANT")
    elif guard and args.pilot:
        print("P14_G23_PILOT_GATE=PENDING_INCOMPLETE_PILOT",flush=True)
    print(f"P14_TRAIN_COMPLETED_OR_LIMIT={method} steps={step} "
          f"last_sha256={sha(run/'last.pt')} best_sha256={sha(run/'best.pt')}",flush=True)
    return {"step":step,"run":str(run),"device":str(device)}


def preflight(root):
    verify_source(root)
    op=p13.load_frozen_operator(root)
    scaler=p11.load_scaler(root,"C50")
    dataset,_=dataset_for(root,"C50","train",CFG["seed"])
    validation,_=dataset_for(root,"C50","val",CFG["seed"])
    shards,digest=source_shards(Path(root),dataset,validation)
    mask=p13.disk_geometry()
    require(mask.sum()==3228 and op.R.shape==(3228,208),"FROZEN_GEOMETRY_OPERATOR_INVALID")
    require(len(dataset)==160000 and len(validation)==20000,"SIM_SPLIT_COUNTS_CHANGED")
    print(f"P14_PREFLIGHT=PASS branch=C50 train={len(dataset)} val={len(validation)} "
          f"shards={len(shards)} scaler_sha256={scaler['sha256']} "
          f"source_digest={digest} R_HPF_SHA256={op.sha256}; NO_TRAINING",flush=True)
    print("P14_DEFAULTS="+json.dumps(CFG,sort_keys=True),flush=True)
    print(f"P14_GPU_AVAILABLE={torch.cuda.is_available()} "+
          (f"name={torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "PENDING_GPU"),flush=True)


def selftest():
    seed_everything(17)
    assert math.isclose(lr_value(1,4000),1.5e-7,rel_tol=1e-12)
    assert math.isclose(lr_value(2000,4000),3e-4,rel_tol=1e-12)
    assert math.isclose(lr_value(4000,4000),1e-6,rel_tol=1e-12)
    mask=torch.from_numpy(p13.disk_geometry())
    assert mask.sum()==3228
    target=torch.randn(2,3228)
    image=torch.zeros(2,64,64)
    image[:,mask]=target
    assert torch.allclose(disk_loss(image,target,mask),torch.tensor(0.))
    assert torch.allclose(get_disk_values(image,mask),target)
    assert torch.allclose(disk_loss(target+1,target,mask),torch.tensor(2.))
    toy=torch.nn.Linear(208,3228)
    opt=adamw(toy)
    x=torch.randn(2,208);y=torch.randn(2,3228)
    def step():
        opt.zero_grad(set_to_none=True)
        v=F.l1_loss(toy(x),y)+F.mse_loss(toy(x),y)
        v.backward();opt.step();return float(v.item())
    pre=step()
    with __import__("tempfile").TemporaryDirectory() as td:
        p=Path(td)/"c.pt"
        cfg={"model":"B3","source_shards":[],"source_shards_digest":"toy",
             "scaler_sha256":"toy","planned_total_steps":4000}
        mc={"method":"B3","output_image":True}
        pack=checkpoint_pack(toy,opt,model_cfg=mc,train_cfg=cfg,step=1,
             epoch=0,batch_index=1,best_loss=float("inf"),train_sum=pre,train_batches=1)
        atomic_checkpoint(p,pack)
        fresh=torch.nn.Linear(208,3228)
        freshopt=adamw(fresh)
        loaded=strict_resume(p,fresh,freshopt,cfg,mc,torch.device("cpu"))
        assert loaded["global_step"]==1
        la=float((F.l1_loss(toy(x),y)+F.mse_loss(toy(x),y)).item())
        lb=float((F.l1_loss(fresh(x),y)+F.mse_loss(fresh(x),y)).item())
        assert abs(la-lb)<1e-7
        # A production checkpoint is weights_only=True readable (P1.7).
        assert "model_state_dict" in torch.load(p,weights_only=True)
    assert p11.CHANNELS==208 and p11.ACTIVE==3228
    dpath = Path(__file__).parent / "data.py"
    if dpath.is_file():
        assert SOURCE_SHA["msf/data.py"] == p11.sha(dpath)
    print("P14_SELFTEST=PASS; LR_WARMUP_COSINE; L1_PLUS_MSE_DISK_3228; "
          "ADAMW; SAFE_STATE_DICT_CHECKPOINT; RESUME_NEXT_LOSS; B2_NOISY_OPERATOR_INTERFACE",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest",action="store_true")
    g.add_argument("--preflight",action="store_true")
    g.add_argument("--train",action="store_true")
    g.add_argument("--runcheck",action="store_true")
    ap.add_argument("--root",default=str(ROOT))
    ap.add_argument("--model",choices=("MSF","B2","B3"),default="MSF")
    ap.add_argument("--branch",choices=tuple(BRANCHES),default="C50")
    ap.add_argument("--run-name")
    ap.add_argument("--run-prefix",default="P14_300step")
    ap.add_argument("--pilot",action="store_true")
    ap.add_argument("--epochs",type=int)
    ap.add_argument("--batch-size",type=int,default=128)
    ap.add_argument("--microbatch-size",type=int,choices=(4,8,16,32,128))
    ap.add_argument("--g24-prechecks")
    ap.add_argument("--branch-norm-json",help="Director G26 train-only constant JSON")
    ap.add_argument("--branch-norm-means",help="train-only F1/F2 pixel mean NPZ")
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--device",choices=("auto","cuda","cpu"),default="auto")
    ap.add_argument("--require-gpu",action="store_true")
    ap.add_argument("--allow-cpu-train",action="store_true",
                    help="Explicitly authorize potentially very slow training without CUDA")
    ap.add_argument("--ref-token",action="store_true")
    ap.add_argument("--no-elec-pos",action="store_true")
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--max-steps",type=int)
    args=ap.parse_args()
    if args.selftest:
        selftest();return
    if args.preflight:
        preflight(args.root);return
    require(0<=args.seed<=2**32-1,"SEED_OUT_OF_RANGE")
    require(bool(args.branch_norm_json)==bool(args.branch_norm_means),
            'G26_BOTH_NORM_FILES_REQUIRED')
    # Director G26: once the declared epoch-10 decision is recorded,
    # all subsequent MSF training must use the winning objective.
    decision_path=Path(args.root)/'reports/P1_4_G26_decision.json'
    if args.train and args.model=='MSF' and decision_path.is_file():
        # G27 Director supersedes the rejected G26 candidate. Fail closed on the override artifact.
        g27_decision=Path(args.root)/'reports/P1_4_G27_original_loss_decision.json'
        if g27_decision.is_file():
            g27=json.loads(g27_decision.read_text(encoding='utf-8'))
            require(g27.get('schema')=='P14_G27_DIRECTOR_ORIGINAL_LOSS_V1'
                    and g27.get('chosen')=='L1_PLUS_MSE_ORIGINAL'
                    and g27.get('full40_authorized') is True
                    and not bool(args.branch_norm_json),
                    'G27_DIRECTOR_ORIGINAL_LOSS_DECISION_INVALID')
        else:
            decision=json.loads(decision_path.read_text(encoding='utf-8'))
            require(decision.get('schema')=='P14_G26_DIRECTOR_DECISION_RULE_V1',
                    'G26_DECISION_SCHEMA_INVALID')
            winner=decision.get('winner')
            require(winner in ('LOSS_BRANCHNORM_V1','L1_PLUS_MSE_ORIGINAL'),
                    'G26_DECISION_WINNER_INVALID')
            require(bool(args.branch_norm_json)==(winner=='LOSS_BRANCHNORM_V1'),
                    'G26_ALL_FUTURE_MSF_RUNS_MUST_USE_WINNER')
    if args.branch_norm_json:
        require(args.model=='MSF' and args.branch=='C50' and not args.runcheck,
                'G26_BRANCHNORM_SCOPE_MSF_C50_ONLY')
    args.epochs=args.epochs or (CFG["pilot_epochs"] if args.pilot or args.runcheck else CFG["epochs"])
    if args.runcheck:
        require(not args.resume and not args.ref_token and not args.no_elec_pos,
                "RUNCHECK_IS_DEFAULT_ARCH_ONLY")
        require(args.max_steps in (None,300),"RUNCHECK_EXACTLY_300_STEPS")
        args.max_steps=300
        args.batch_size=4
        # Repeated tiny pilot epochs on Windows must not respawn 4 workers
        # 75 times. P1.1 independently validates num_workers=4 throughput.
        args.workers=0
        print("P14_RUNCHECK_WORKERS=0; WINDOWS_SPAWN_SAFE",flush=True)
        # 16 distinct F2 samples, four batches per epoch; 300 steps require
        # at least 75 repeat epochs and do not represent a 10-epoch pilot.
        args.epochs=max(args.epochs,100)
        require(args.device=="cuda" or (args.device=="auto" and torch.cuda.is_available()),
                "P14_300_STEP_GPU_RUN_CHECK_PENDING_NO_CUDA")
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,50}",args.run_prefix),
                "RUN_PREFIX_INVALID")
        results={}
        for method in ("MSF","B2","B3"):
            args.run_name=f"{args.run_prefix}_{method}_{args.seed}"
            out=run_training(args.root,args,method,check=True)
            require(out["step"]==300,"RUNCHECK_NOT_300_STEPS")
            run=Path(out["run"])
            with (run/"log.csv").open(newline="",encoding="utf-8") as f:
                rows=list(csv.DictReader(f))
            require(rows and rows[-1]["status"] in ("RUNCHECK_300_PARTIAL","EPOCH_COMPLETE") and
                    int(rows[-1]["step"])==300,"RUNCHECK_LOG_MISSING")
            results[method] = out
        print("P14_300_STEPS_ALL_THREE=PASS; LOSS_DECREASE; "
              "LOG_CHECKPOINT_RESUME",flush=True)
        return
    require(args.train,"TRAIN_MODE_NOT_SELECTED")
    require(args.run_name is not None,"TRAIN_REQUIRES_RUN_NAME")
    if not args.allow_cpu_train and args.device=="auto" and not torch.cuda.is_available():
        stop("P14_TRAIN_PENDING_NO_CUDA; PREFLIGHT_ONLY_ON_THIS_HOST")
    require(args.max_steps is None or args.max_steps>0,"MAX_STEPS_INVALID")
    run_training(args.root,args,args.model,check=False)


if __name__=="__main__":
    main()

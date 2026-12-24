#!/usr/bin/env python3
"""P1.3 B2/B3 baselines for MSF-EIT (B5; frozen Phase-0 inputs).

B3: V1 z[208] -> 3 x (Linear 1024, GELU, LayerNorm) -> L[3228].
B2: (R_gn_hpf @ v_raw_noisy)[64,64] / GLOBAL GN TRAIN std, plus mask
    -> four-level U-Net (base width 32, BatchNorm, ReLU) -> L[64,64].

The operator uses MATLAB column-major 1-based pixel indices; no filtering,
interpolation, or refit is applied after the frozen linear GN operator.
For B2, reconstruct from noisy frame differences, NEVER clean saved gn_hpf.
GN normalization is derived only from the selected TRAIN simulation branch;
store gn_std and its fit metadata in the model checkpoint. No real-data fit.

Contract for training:
    from msf.baselines import (B3MLP, B2UNet, GNVoltageProjector,
                               B2SimDataset, fit_gn_std, masked_mse)
    b2_data = B2SimDataset(SimShards(..., split='train', noise=True))
    gn = projector(batch['v_raw_noisy'])  # [B,64,64], outside = 0
    pred = b2(gn)                        # [B,64,64]
    loss = masked_mse(pred, batch['y'], projector.mask)

For infer.py compatibility: build_model({'method':'B3','output_image':True})
outputs the full 64x64 image, with exactly the same state_dict keys as B3
training mode. B2UNet.forward accepts [B,1,64,64] raw GN. Do not apply
external GN normalization to B2, because the model applies stored gn_std.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

# CLI: `py msf/baselines.py` otherwise puts msf/ (not project root) on sys.path.
if __package__ in (None, ""):
    sys.path.insert(0,str(Path(__file__).absolute().parent.parent))

ROOT_DEFAULT = Path(r"E:\Tuan\EIT\Deeplearning\MSF_EIT")
HPF_SHA = "98f06f8c90a76b477743682dccdcd1a566786937bb57d4ddb5e61128a6e09cb9"
CHANNELS, SIDE, ACTIVE, SEED = 208, 64, 3228, 42

# Scientific defaults from 08_ChiThi_Coder_Phase1.md P1.3.
CFG = {
    "B3": {"in_features": 208, "hidden": 1024, "layers": 3,
           "out_features": 3228, "activation": "GELU", "normalization": "LayerNorm"},
    "B2": {"in_channels": 2, "levels": 4, "base_channels": 32,
           "activation": "ReLU", "normalization": "BatchNorm2d"},
    "train": {"loss": "MSE_INSIDE_DISK", "seed": 42, "SNR_train_dB": [40,70],
              "SNR_val_test_dB": 50, "gn_noise": "R_GN_HPF_TIMES_V_RAW_NOISY"},
}


def stop(message: str):
    raise RuntimeError("P13_STOP: " + str(message))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def disk_geometry():
    xy = (np.arange(SIDE, dtype=np.float64) + 0.5)*2/SIDE - 1
    xx, yy = np.meshgrid(xy, xy)
    mask = xx*xx + yy*yy <= 1.0
    if mask.shape != (64,64) or int(mask.sum()) != ACTIVE:
        stop("DISK_GEOMETRY_MISMATCH")
    return mask


class B3MLP(nn.Module):
    """B3 direct voltage MLP. Train outputs 3228; optional image for P1.7."""
    def __init__(self, *, output_image=False):
        super().__init__()
        self.output_image = bool(output_image)
        stages = []
        dim = CHANNELS
        for _ in range(3):
            stages.extend((nn.Linear(dim,1024), nn.GELU(), nn.LayerNorm(1024)))
            dim = 1024
        stages.append(nn.Linear(1024,ACTIVE))
        self.net = nn.Sequential(*stages)
        self.register_buffer("disk_mask", torch.from_numpy(disk_geometry()), persistent=False)

    def forward(self, z):
        if z.ndim != 2 or z.shape[1] != CHANNELS or not torch.is_floating_point(z):
            stop("B3_INPUT_NOT_BATCH_X_208")
        out = self.net(z)
        if not self.output_image:
            return out
        image = out.new_zeros((len(z),SIDE,SIDE))
        return image.masked_scatter(self.disk_mask.unsqueeze(0).expand(len(z),-1,-1), out)


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.stack = nn.Sequential(
            nn.Conv2d(c_in,c_out,3,padding=1,bias=False),
            nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out,c_out,3,padding=1,bias=False),
            nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.stack(x)


class B2UNet(nn.Module):
    """B2, four encoder/decoder resolution levels + 512-channel bottleneck.

    Input is RAW gn_hpf (B,64,64) or (B,1,64,64), NaNs outside disk
    allowed. The 2-channel tensor is constructed internally: GN / gn_std
    and the exact disk indicator. A checkpoint MUST persist gn_std.
    """
    def __init__(self, gn_std: float, *, output_image=True):
        super().__init__()
        scale = float(gn_std)
        if not math.isfinite(scale) or scale <= 0:
            stop("B2_GN_TRAIN_STD_REQUIRED_POSITIVE")
        self.register_buffer("gn_std", torch.tensor(scale,dtype=torch.float32))
        self.register_buffer("disk_mask", torch.from_numpy(disk_geometry()), persistent=False)
        widths = (32,64,128,256)
        self.down = nn.ModuleList()
        curr = 2
        for width in widths:
            self.down.append(ConvBlock(curr,width))
            curr = width
        self.pool = nn.MaxPool2d(2)
        self.middle = ConvBlock(widths[-1],widths[-1]*2)
        curr = widths[-1]*2
        self.up_transpose = nn.ModuleList()
        self.up = nn.ModuleList()
        for width in reversed(widths):
            self.up_transpose.append(nn.ConvTranspose2d(curr,width,2,stride=2))
            self.up.append(ConvBlock(width*2,width))
            curr = width
        self.head = nn.Conv2d(32,1,1)

    def forward(self, gn_hpf):
        if gn_hpf.ndim == 4 and gn_hpf.shape[1] == 1:
            gn_hpf = gn_hpf[:,0]
        if gn_hpf.ndim != 3 or gn_hpf.shape[-2:] != (SIDE,SIDE):
            stop("B2_GN_INPUT_NOT_BATCH_64_64")
        mask = self.disk_mask.to(device=gn_hpf.device)
        inside = gn_hpf[:,mask]
        if not torch.isfinite(inside).all():
            stop("B2_GN_NONFINITE_INSIDE_DISK")
        # Outside may contain NaN and must be filled before any convolution.
        clean = torch.where(mask[None],gn_hpf,torch.zeros_like(gn_hpf))
        x = torch.stack((clean / self.gn_std,mask.expand(len(gn_hpf),-1,-1).to(clean.dtype)),dim=1)
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.middle(x)
        for trans,block,skip in zip(self.up_transpose,self.up,reversed(skips)):
            x = trans(x)
            if x.shape[-2:] != skip.shape[-2:]:
                stop("B2_SKIP_SHAPE_MISMATCH")
            x = block(torch.cat((skip,x),dim=1))
        out = self.head(x)[:,0]
        return torch.where(mask[None],out,torch.zeros_like(out))


@dataclass(frozen=True)
class OperatorData:
    R: np.ndarray
    disk_mask: np.ndarray
    idx_matlab_1based: np.ndarray
    sha256: str


def validate_operator(R, mask, indices, *, digest="TEST_OPERATOR") -> OperatorData:
    R=np.asarray(R, dtype=np.float64)
    mask=np.asarray(mask, dtype=bool)
    indices=np.asarray(indices, dtype=np.int64).reshape(-1)
    if R.shape != (ACTIVE, CHANNELS) or mask.shape != (SIDE,SIDE):
        stop("R_HPF_SHAPE_MISMATCH")
    if not np.array_equal(mask,disk_geometry()):
        stop("R_HPF_DISK_MISMATCH")
    expected=np.flatnonzero(mask.ravel(order="F")) + 1
    if indices.shape != (ACTIVE,) or not np.array_equal(indices,expected):
        stop("R_HPF_MATLAB_PIXEL_ORDER_MISMATCH")
    if not np.isfinite(R).all():
        stop("R_HPF_NONFINITE")
    return OperatorData(R,mask,indices,str(digest))


def load_frozen_operator(root=ROOT_DEFAULT) -> OperatorData:
    """No fallback, no regeneration: the locked P0.2b HPF operator only."""
    from msf.data import manifest_latest, frozen_file
    root=Path(root)
    path=root/"ref"/"R_gn_hpf.npz"
    if not path.is_file() or sha256(path)!=HPF_SHA:
        stop("R_HPF_LOCKED_SHA_MISMATCH")
    frozen_file(path,manifest_latest(root))
    with np.load(path,allow_pickle=False) as f:
        if not {"R","disk_mask","linear_index_matlab_1based"}.issubset(f.files):
            stop("R_HPF_NPZ_SCHEMA_MISSING")
        return validate_operator(f["R"],f["disk_mask"],f["linear_index_matlab_1based"],digest=HPF_SHA)


class GNVoltageProjector(nn.Module):
    """GPU-compatible frozen GN linear transform, physically ordered pixels."""
    def __init__(self, operator: OperatorData):
        super().__init__()
        op=validate_operator(operator.R,operator.disk_mask,operator.idx_matlab_1based,digest=operator.sha256)
        r,c=np.unravel_index(op.idx_matlab_1based-1,(SIDE,SIDE),order="F")
        idx_c=(r*SIDE+c).astype(np.int64)
        if not np.array_equal(np.sort(idx_c),np.flatnonzero(op.disk_mask.ravel())):
            stop("GN_PROJECTOR_F_TO_C_INDEX_MISMATCH")
        self.register_buffer("R",torch.from_numpy(np.array(op.R,dtype=np.float32,order="C")))
        self.register_buffer("idx_c",torch.from_numpy(idx_c))
        self.register_buffer("mask",torch.from_numpy(op.disk_mask),persistent=False)
        self.operator_sha256=op.sha256

    def forward(self, v_raw_noisy):
        if v_raw_noisy.ndim != 2 or v_raw_noisy.shape[1] != CHANNELS:
            stop("GN_PROJECTOR_RAW_NOT_B_X_208")
        if not torch.isfinite(v_raw_noisy).all():
            stop("GN_PROJECTOR_NONFINITE_VOLTAGES")
        # R is constant in the graph; no voltage scaling or clipping for B2.
        inside=F.linear(v_raw_noisy,self.R)
        pixels=inside.new_zeros((inside.shape[0],SIDE*SIDE))
        pixels=pixels.scatter(1,self.idx_c.expand(len(inside),-1),inside)
        return pixels.reshape(-1,SIDE,SIDE)


def masked_mse(pred, labels, disk_mask=None):
    """Identical MSE target domain for B2 / B3 / MSF, 3228 valid pixels."""
    if pred.ndim==2 and pred.shape[1]==ACTIVE:
        values=pred
    elif pred.ndim in (3,4):
        if pred.ndim==4 and pred.shape[1]==1:
            pred=pred[:,0]
        if pred.ndim!=3 or pred.shape[1:] != (SIDE,SIDE):
            stop("B2_LOSS_PRED_SHAPE_INVALID")
        mask = torch.from_numpy(disk_geometry()) if disk_mask is None else disk_mask
        mask=torch.as_tensor(mask, dtype=torch.bool, device=pred.device)
        if mask.shape!=(SIDE,SIDE) or int(mask.sum())!=ACTIVE:
            stop("LOSS_MASK_INVALID")
        values=pred[:,mask]
    else:
        stop("LOSS_PRED_SHAPE_INVALID")
    if labels.shape!=values.shape or not torch.isfinite(labels).all() or not torch.isfinite(values).all():
        stop("LOSS_TARGET_NONFINITE_OR_SHAPE_MISMATCH")
    return F.mse_loss(values,labels)


class B2SimDataset(Dataset):
    """Wrap P1.1 SimShards or Mixed without recovering FD from clipped V1.

    Uses exact P1.1 sample_noise() including two independent frame noises,
    per-frame train SNR and fixed val/test SNR. GN recomputation occurs in
    GNVoltageProjector, in the training step, not in this worker.
    """
    def __init__(self, source):
        from msf.data import SimShards, Mixed
        if not isinstance(source,(SimShards,Mixed)):
            stop("B2_DATASET_SOURCE_MUST_BE_P11_SIM_OR_MIXED")
        self.source=source

    def __len__(self):
        return len(self.source)

    def set_epoch(self, epoch):
        self.source.set_epoch(epoch)

    def __getitem__(self,index):
        from msf.data import sample_noise, v1
        from msf.data import Mixed
        dataset=self.source
        if isinstance(dataset,Mixed):
            j=int(dataset.order[index])
            dataset=dataset.f1 if j<len(dataset.f1) else dataset.f2
            index=j if dataset is self.source.f1 else j-len(self.source.f1)
        ref,obj,raw,p,data,local=dataset.clean_frames(index)
        if dataset.noise:
            raw,desired,actual=sample_noise(ref,obj,train=dataset.split=="train",
                seed=dataset.seed,epoch=dataset.epoch,
                source_tag=dataset.source_tag,p=p)
        else:
            desired=actual=np.array([float("nan"),float("nan")])
        label=np.asarray(data["L64"][local],dtype=np.float32)
        if not np.array_equal(np.isfinite(label),dataset.mask):
            stop("B2_LABEL_DISK_MASK_INVALID")
        imask=data["id64"]
        case=(str(data["case_id"][local]) if data["case_id"] is not None
            else f"{dataset.pool}_{p:06d}")
        return {
            "z":v1(raw,dataset.scaler),
            "v_raw_noisy":np.asarray(raw,dtype=np.float32),
            "y":label[dataset.mask].copy(),
            "id64":np.asarray(imask[local][dataset.mask],dtype=np.uint8).copy()
                    if imask is not None else np.zeros(ACTIVE,dtype=np.uint8),
            "meta":{"system_id":dataset.pool,"p":p,"case_id":case,
                    "has_id64":imask is not None,
                    "noise_snr_ref_db":float(desired[0]),
                    "noise_snr_obj_db":float(desired[1]),
                    "measured_snr_ref_db":float(actual[0]),
                    "measured_snr_obj_db":float(actual[1]),
                    "v_def":"td"},
        }


@dataclass(frozen=True)
class GNStdProfile:
    gn_std: float
    gn_mean: float
    n_pixels: int
    n_samples: int
    branch: str
    source: str
    operator_sha256: str
    scaler_sha256: str
    member_digest: str

    def checkpoint_metadata(self):
        return {
            "gn_std":self.gn_std,
            "gn_mean":self.gn_mean,
            "gn_fit_n_pixels":self.n_pixels,
            "gn_fit_n_samples":self.n_samples,
            "gn_fit_branch":self.branch,
            "gn_fit_source":self.source,
            "gn_operator_sha256":self.operator_sha256,
            "gn_scaler_sha256":self.scaler_sha256,
            "gn_fit_member_digest":self.member_digest,
            "gn_std_ddof":0,
            "gn_std_fitted_clean":True,
            "gn_input_reconstructed_noisy":True,
        }


def _selected_training_rows(n, wanted):
    # Same selection as P0.6 V1, see msf/data.py P1.1 runcheck.
    if n!=80000 or not (0<wanted<=n):
        stop("GN_NORM_BRANCH_COUNTS_UNEXPECTED")
    if wanted==n:
        return np.ones(n,dtype=bool)
    rng=np.random.default_rng(SEED)
    keep=np.zeros(n,dtype=bool)
    keep[rng.permutation(n)[:wanted]]=True
    return keep


def fit_gn_std(root=ROOT_DEFAULT, branch="C50", *, verify_sha=True) -> GNStdProfile:
    """Global population std on CLEAN gn_hpf, simulation TRAIN only.

    Uses EXACT frozen P0.6 branch membership, including 75/25 subsets.
    Not allowed to fit val/test/real or noisy GN. No artifacts are written.
    """
    from msf.data import FITTING, manifest_latest, frozen_file, load_scaler, disk_mask
    root=Path(root)
    if branch not in FITTING:
        stop("GN_UNKNOWN_TRAIN_BRANCH")
    s=load_scaler(root,branch)
    geom=disk_mask(root)
    if not np.array_equal(geom,disk_geometry()):
        stop("GN_SCALE_DISK_MASK_INVALID")
    latest=manifest_latest(root) if verify_sha else None
    # Even a preflight without SHA is not approved for production.
    if not verify_sha:
        stop("GN_FIT_SHA_VERIFICATION_REQUIRED")
    n_pixels=0
    n_samples=0
    sum_x=0.0
    sum_x2=0.0
    digest=hashlib.sha256()
    for pool,wanted in FITTING[branch]:
        paths=sorted((root/"data_tok"/pool).glob("*.npz"))
        if len(paths)!=20:
            stop("GN_FIT_SHARD_COUNT_NOT_20 " + pool)
        keep=_selected_training_rows(80000,wanted)
        rank=0
        for path in paths:
            frozen_file(path,latest)
            with np.load(path,allow_pickle=False) as f:
                if not {"gn_hpf","split","source_index"}.issubset(f.files):
                    stop("GN_FIT_SOURCE_MISSING_KEYS " + path.name)
                sp=np.asarray(f["split"]).astype(str)
                pp=np.asarray(f["source_index"],dtype=np.int64)
                if sp.shape!=(5000,) or pp.shape!=(5000,) or int(np.count_nonzero(sp=="train"))!=4000:
                    stop("GN_FIT_SOURCE_SPLIT_INVALID " + path.name)
                if not np.array_equal(sp,np.where(pp%10==8,"val",np.where(pp%10==9,"test","train"))):
                    stop("GN_FIT_SOURCE_P_SPLIT_INVALID " + path.name)
                mask_local=np.flatnonzero(sp=="train")
                selected=mask_local[keep[rank:rank+len(mask_local)]]
                rank+=len(mask_local)
                gn=np.asarray(f["gn_hpf"][selected],dtype=np.float64)
                if gn.shape!=(len(selected),SIDE,SIDE):
                    stop("GN_FIT_SOURCE_IMAGE_SHAPE_INVALID " + path.name)
                if not np.isfinite(gn[:,geom]).all() or not np.isnan(gn[:,~geom]).all():
                    stop("GN_FIT_NONFINITE_OR_OUTSIDE_CHANGED " + path.name)
                x=gn[:,geom]
                n_samples+=len(selected)
                n_pixels+=x.size
                sum_x+=float(np.sum(x,dtype=np.float64))
                sum_x2+=float(np.sum(x*x,dtype=np.float64))
                digest.update(pool.encode("ascii") + b"\0" + path.name.encode("utf-8") + b"\0")
                digest.update(np.asarray(pp[selected],dtype="<i8").tobytes())
        if rank!=80000:
            stop("GN_FIT_POOL_COUNT_NOT_80K " + pool)
    if n_samples != sum(k for _,k in FITTING[branch]) or n_pixels!=n_samples*ACTIVE:
        stop("GN_FIT_MEMBERSHIP_COUNT_MISMATCH")
    mean=sum_x/n_pixels
    var=sum_x2/n_pixels - mean*mean
    if not math.isfinite(var) or var<=0:
        stop("GN_FIT_VARIANCE_INVALID")
    result=GNStdProfile(math.sqrt(var),mean,n_pixels,n_samples,branch,
                        "SIM_TRAIN_CLEAN_GN_HPF",HPF_SHA,s["sha256"],digest.hexdigest())
    print(f"P13_GN_TRAIN_STD_BRANCH={branch} value={result.gn_std:.12g} "
          f"mean={result.gn_mean:.12g} train_samples={n_samples} "
          f"train_pixels={n_pixels} ddof=0 | PASS",flush=True)
    print(f"P13_GN_FIT_MEMBER_DIGEST={result.member_digest}",flush=True)
    return result


def build_model(config: dict) -> nn.Module:
    """P1.7 factory contract. B2 requires a pre-fitted GN TRAIN std."""
    if not isinstance(config,dict):
        stop("MODEL_CONFIG_NOT_DICT")
    method=str(config.get("method", "")).upper()
    if method=="B3":
        return B3MLP(output_image=bool(config.get("output_image",False)))
    if method=="B2":
        if "gn_std" not in config or config.get("gn_operator_sha256") != HPF_SHA:
            stop("B2_CHECKPOINT_MISSING_LOCKED_GN_STD_OR_OPERATOR_SHA")
        if config.get("gn_fit_source") != "SIM_TRAIN_CLEAN_GN_HPF":
            stop("B2_CHECKPOINT_GN_FIT_SOURCE_NOT_TRAIN_SIM")
        if config.get("gn_std_ddof") != 0:
            stop("B2_CHECKPOINT_GN_STD_DDOF_NOT_ZERO")
        return B2UNet(float(config["gn_std"]))
    stop("METHOD_NOT_B2_OR_B3")


def _import_p11(root):
    # msf.data must be importable from project root even if this source is
    # executed as `py msf/baselines.py` rather than `python -m msf.baselines`.
    from msf.data import SimShards, load_scaler
    return SimShards,load_scaler


def _synthetic_selftest():
    torch.set_num_threads(min(torch.get_num_threads(),4))
    torch.manual_seed(42)
    mask=disk_geometry()
    assert mask.sum()==ACTIVE
    indices=np.flatnonzero(mask.ravel(order="F"))+1
    R=np.zeros((ACTIVE,CHANNELS),dtype=np.float64)
    for k in range(ACTIVE):
        R[k,k%CHANNELS]=(k+1)/ACTIVE
    op=validate_operator(R,mask,indices)
    gn_projector=GNVoltageProjector(op)
    v=torch.arange(CHANNELS,dtype=torch.float32)[None]
    got=gn_projector(v).detach().numpy()[0]
    expected=np.zeros(SIDE*SIDE,dtype=np.float32)
    expected[indices-1]=(R @ v.numpy().reshape(-1)).astype(np.float32)
    expected=expected.reshape(SIDE,SIDE,order="F")
    assert np.allclose(got,expected,atol=1e-5,rtol=1e-5)
    assert np.all(got[~mask]==0)
    try:
        validate_operator(R,mask,indices[::-1]);raise AssertionError("index mismatch not stopped")
    except RuntimeError as e:
        assert "P13_STOP" in str(e)
    b3=B3MLP()
    z=torch.randn(2,CHANNELS)
    y=b3(z)
    assert y.shape==(2,ACTIVE) and torch.isfinite(y).all()
    assert F.mse_loss(y,torch.ones_like(y)).isfinite()
    b3.output_image=True
    yi=b3(z)
    assert yi.shape==(2,SIDE,SIDE) and torch.allclose(yi[:,b3.disk_mask],y)
    assert torch.all(yi[:,~b3.disk_mask]==0)
    b3.output_image=False
    b3_infer=build_model({"method":"B3","output_image":True})
    b3_infer.load_state_dict(b3.state_dict(),strict=True)
    with torch.no_grad():
        assert torch.allclose(b3_infer(z)[:,mask],b3(z),atol=1e-6)
    # U-Net finite gradients + masking + explicit GN std normalization.
    b2=B2UNet(gn_std=0.25)
    raw=got.copy()
    raw[~mask]=np.nan
    inp=torch.from_numpy(np.stack((raw,raw.copy()),axis=0))
    b2.train()
    yp=b2(inp)
    assert yp.shape==(2,SIDE,SIDE) and torch.isfinite(yp).all()
    with torch.no_grad():
        assert torch.equal(b2.eval()(inp[:,None]),b2(inp))
    b2.train()
    assert torch.all(yp[:,~b2.disk_mask]==0)
    loss=masked_mse(yp,torch.ones((2,ACTIVE)))
    loss.backward()
    assert b2.down[0].stack[0].weight.grad is not None
    assert torch.isfinite(b2.down[0].stack[0].weight.grad).all()
    with torch.no_grad():
        state=b2.state_dict()
        assert "gn_std" in state and abs(float(state["gn_std"])-.25)<1e-6
    class Probe:
        # Exact branch membership selection and reproducibility without disk IO.
        pass
    # Integration contract with P1.1: B2 must use the SAME noisy frames,
    # not a clipped/reconstructed approximation of z or saved clean GN.
    from msf.data import SimShards, sample_noise, v1
    fake=object.__new__(SimShards)
    fake.pool="F2"
    fake.split="train"
    fake.scaler={"mean":np.zeros(CHANNELS),"std":np.ones(CHANNELS),"sha256":"TEST_ONLY"}
    fake.source_tag=2
    fake.seed=42
    fake.epoch=0
    fake.noise=True
    fake.mask=mask
    a_ref=np.linspace(.5,1.5,CHANNELS,dtype=np.float64)
    a_obj=a_ref+.25
    a_raw=a_obj-a_ref
    a_l=np.ones((1,SIDE,SIDE),dtype=np.float32)
    a_l[:,~mask]=np.nan
    def fake_frames(_):
        return a_ref,a_obj,a_raw,1,{"L64":a_l,"id64":None,"case_id":None},0
    fake.clean_frames=fake_frames
    fake.offset=np.array([0],dtype=np.int16)
    wrap=B2SimDataset(fake)
    entry=wrap[0]
    expected_raw=sample_noise(a_ref,a_obj,train=True,seed=42,epoch=0,source_tag=2,p=1)[0]
    assert np.array_equal(entry["v_raw_noisy"],expected_raw.astype(np.float32))
    assert np.array_equal(entry["z"],v1(expected_raw,fake.scaler))
    assert entry["y"].shape==(ACTIVE,) and entry["meta"]["system_id"]=="F2"
    fake.split="val"
    first=wrap[0]["v_raw_noisy"]
    fake.epoch=99
    assert np.array_equal(first,wrap[0]["v_raw_noisy"])
    a=_selected_training_rows(80000,60000)
    b=_selected_training_rows(80000,60000)
    assert np.array_equal(a,b) and a.sum()==60000
    config={"method":"B2","gn_std":.25,"gn_operator_sha256":HPF_SHA,
            "gn_fit_source":"SIM_TRAIN_CLEAN_GN_HPF","gn_std_ddof":0}
    assert isinstance(build_model(config),B2UNet)
    try:
        build_model({"method":"B2","gn_std":.25})
        raise AssertionError("unverified B2 fit allowed")
    except RuntimeError as e:
        assert "P13_STOP" in str(e)
    print("P13_SELFTEST=PASS; B3_208_3228; B2_UNET64_2CH; "
          "GN_MATLAB_F_ORDER; NAN_OUTSIDE_ZERO; MASKED_LOSS; "
          "GN_STD_CHECKPOINT; TRAIN_SUBSET_DETERMINISTIC; "
          "B2_R_NOISY_PATH; NO_REAL_FIT",flush=True)


def _overfit(model, features, targets, mask, *, steps, device, lr, label):
    """Full-batch 16 fixed F2 TRAIN samples, MSE loss masked identically."""
    model=model.to(device).train()
    x=features.to(device)
    y=targets.to(device)
    mask=mask.to(device)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    torch.manual_seed(SEED)
    with torch.no_grad():
        # For BatchNorm, train-mode loss definition is held fixed.
        baseline=float(masked_mse(model(x),y,mask).item())
    if not math.isfinite(baseline) or baseline<=0:
        stop(label+"_OVERFIT_BASE_LOSS_INVALID")
    log_every=max(1,steps//5)
    for step in range(1,steps+1):
        opt.zero_grad(set_to_none=True)
        loss=masked_mse(model(x),y,mask)
        if not torch.isfinite(loss):
            stop(label+"_OVERFIT_LOSS_NONFINITE")
        loss.backward()
        opt.step()
        if step % log_every==0 or step==1:
            print(f"P13_{label}_OVERFIT_STEP={step}/{steps} loss={loss.item():.9g}",flush=True)
    with torch.no_grad():
        final=float(masked_mse(model(x),y,mask).item())
    ratio=baseline/max(final,1e-30)
    print(f"P13_{label}_OVERFIT_INITIAL={baseline:.9g} FINAL={final:.9g} "
          f"REDUCTION_X={ratio:.6g} STEPS={steps}",flush=True)
    return ratio


def audit_frozen_gn_identity(root: Path, operator: OperatorData):
    """Independent check of clean R identity and noisy-FD B2 requirement."""
    from msf.data import manifest_latest, frozen_file, sample_noise
    paths=sorted((Path(root)/"data_tok"/"F2").glob("*.npz"))
    if len(paths)!=20:
        stop("GN_CLEAN_AUDIT_F2_SHARD_COUNT_INVALID")
    frozen_file(paths[0],manifest_latest(root))
    with np.load(paths[0],allow_pickle=False) as f:
        if not {"split","source_index","v_ref","v_obj","v_raw","gn_hpf"}.issubset(f.files):
            stop("GN_CLEAN_AUDIT_REQUIRED_KEYS_MISSING")
        split=np.asarray(f["split"]).astype(str)
        ids=np.flatnonzero(split=="train")[:16]
        if len(ids)!=16:
            stop("GN_CLEAN_AUDIT_NOT_16_TRAIN")
        ps=np.asarray(f["source_index"],dtype=np.int64)[ids]
        refs=np.asarray(f["v_ref"],dtype=np.float64)[ids]
        objs=np.asarray(f["v_obj"],dtype=np.float64)[ids]
        raws=np.asarray(f["v_raw"],dtype=np.float64)[ids]
        saved=np.asarray(f["gn_hpf"],dtype=np.float64)[ids]
    if not np.array_equal(np.isfinite(saved),np.broadcast_to(operator.disk_mask,saved.shape)):
        stop("GN_CLEAN_AUDIT_SAVED_MASK_INVALID")
    if np.max(np.abs((objs-refs)-raws))>5e-6:
        stop("GN_CLEAN_AUDIT_FD_IDENTITY_FAILED")
    predicted=(operator.R @ raws.T).T
    stored=np.stack([im.ravel(order="F")[operator.idx_matlab_1based-1] for im in saved])
    rel=float(np.linalg.norm(predicted-stored)/max(np.linalg.norm(stored),1e-30))
    print(f"P13_GN_CLEAN_R_VS_LOCKED_F2_16_RELERR={rel:.10g}",flush=True)
    if rel>1e-5:
        stop("GN_CLEAN_R_VS_FROZEN_SOURCE_RELERR_GT1E_5")
    noisy=np.stack([sample_noise(refs[i],objs[i],train=True,seed=SEED,epoch=0,
                    source_tag=2,p=int(ps[i]))[0] for i in range(16)])
    if not np.isfinite(noisy).all():
        stop("GN_NOISY_FD_NONFINITE")
    noisy_gn=(operator.R @ noisy.T).T
    noise_norm=float(np.linalg.norm(noisy_gn-predicted))
    if not noise_norm>0 or not np.isfinite(noise_norm):
        stop("GN_NOISY_PROJECTION_NOT_DIFFERENT_FROM_CLEAN")
    # Independently reconstruct the full grid in MATLAB F order.
    mapped=np.zeros((16,SIDE,SIDE),dtype=np.float64)
    for i in range(16):
        flat=np.zeros(SIDE*SIDE,dtype=np.float64)
        flat[operator.idx_matlab_1based-1]=noisy_gn[i]
        mapped[i]=flat.reshape(SIDE,SIDE,order="F")
    projector=GNVoltageProjector(operator)
    with torch.no_grad():
        projected=projector(torch.from_numpy(noisy.astype(np.float32))).numpy()
    grid_rel=float(np.linalg.norm(projected-mapped)/max(np.linalg.norm(mapped),1e-30))
    if grid_rel>1e-5:
        stop("GN_NOISY_MATLAB_PIXEL_MAPPING_FAILED")
    print(f"P13_GN_NOISY_TWO_FRAMES_16=PASS CLEAN_TO_NOISY_DELTA_L2={noise_norm:.9g} "
          f"F_TO_C_RELERR={grid_rel:.9g}",flush=True)


def runcheck(root,branch="C50",steps=500,device="auto",skip_overfit=False,
             fit_std=False):
    root=Path(root)
    op=load_frozen_operator(root)
    print(f"P13_R_GN_HPF_SHA256={op.sha256} | PASS",flush=True)
    audit_frozen_gn_identity(root,op)
    print(f"P13_B3_PARAMS={sum(p.numel() for p in B3MLP().parameters())}",flush=True)
    print(f"P13_B2_PARAMS={sum(p.numel() for p in B2UNet(1.).parameters())}",flush=True)
    d3=B3MLP().eval()
    d2=B2UNet(1.).eval()
    with torch.no_grad():
        assert d3(torch.randn(4,208)).shape==(4,3228)
        assert d2(torch.randn(4,64,64)).shape==(4,64,64)
    print("P13_FORWARD_B3_4x3228=PASS; B2_4x64x64=PASS",flush=True)
    print("P13_NOISY_GN_FORMULA=R_GN_HPF_TIMES_NOISY_FD; NO_SAVED_CLEAN_GN_FOR_INPUT",flush=True)
    if device=="auto":
        device="cuda" if torch.cuda.is_available() else "cpu"
    if device=="cuda" and not torch.cuda.is_available():
        stop("CUDA_REQUESTED_BUT_UNAVAILABLE")
    print(f"P13_RUN_DEVICE={device}",flush=True)
    if skip_overfit and not fit_std:
        print("P13_RUN_CHECK=PREFLIGHT_PASS; OVERFIT_SKIPPED; GN_STD_FIT_SKIPPED",flush=True)
        return
    profile=fit_gn_std(root,branch)
    print("P13_GN_STD_FIT=PASS; CHECKPOINT_METADATA="+json.dumps(profile.checkpoint_metadata(),sort_keys=True),flush=True)
    if skip_overfit:
        print("P13_RUN_CHECK=PREFLIGHT_AND_GN_STD_PASS; OVERFIT_SKIPPED",flush=True)
        return
    SimShards,load_scaler=_import_p11(root)
    scaler=load_scaler(root,branch)
    src=SimShards(root,"F2","train",scaler=scaler,seed=SEED,epoch=0,noise=True)
    ds=B2SimDataset(src)
    # Use fixed 16 F2 TRAIN cases and fixed noisy voltage realization.
    batch=[ds[i] for i in range(16)]
    z=torch.from_numpy(np.stack([a["z"] for a in batch]))
    raw=torch.from_numpy(np.stack([a["v_raw_noisy"] for a in batch]))
    yy=torch.from_numpy(np.stack([a["y"] for a in batch]))
    projector=GNVoltageProjector(op).to(device)
    with torch.no_grad():
        gn=projector(raw.to(device)).detach()
    if not torch.isfinite(gn).all():
        stop("PROJECTED_GN_HAS_NONFINITE")
    print("P13_OVERFIT_16_F2_TRAIN_NOISY_GN=PASS",flush=True)
    # B3 and B2 use same 16 F2 labels and same voltage noise instances.
    q3=_overfit(B3MLP(),z,yy,projector.mask,steps=steps,device=device,lr=1e-3,label="B3")
    q2=_overfit(B2UNet(profile.gn_std),gn,yy,projector.mask,
                steps=steps,device=device,lr=3e-4,label="B2")
    if q3<=10 or q2<=10:
        stop(f"OVERFIT_LESS_THAN_10X_B3={q3:.4g}_B2={q2:.4g}")
    print("P13_OVERFIT_BOTH_REDUCTION_GT10=PASS",flush=True)
    print("P13_FULL_RUN_CHECK_PASS; NO_CHECKPOINT_WRITTEN; NO_REAL_FIT",flush=True)


def main():
    p=argparse.ArgumentParser(description="P1.3 frozen B2/B3 models and run-check")
    p.add_argument("--selftest",action="store_true")
    p.add_argument("--runcheck",action="store_true")
    p.add_argument("--root",type=Path,default=ROOT_DEFAULT)
    p.add_argument("--branch",default="C50",choices=("A","B","C50","C75","C25","C_noelec","C_nobone"))
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    p.add_argument("--overfit-steps",type=int,default=500)
    p.add_argument("--skip-overfit",action="store_true")
    p.add_argument("--fit-gn-std",action="store_true",
                   help="Fit train-only GN std even with --skip-overfit; no file written")
    a=p.parse_args()
    if a.overfit_steps<=0 or a.overfit_steps>10000:
        stop("OVERFIT_STEPS_INVALID")
    if a.selftest:
        _synthetic_selftest()
    if a.runcheck:
        runcheck(a.root,a.branch,a.overfit_steps,a.device,a.skip_overfit,a.fit_gn_std)
    if not (a.selftest or a.runcheck):
        p.print_help()


if __name__ == "__main__":
    main()

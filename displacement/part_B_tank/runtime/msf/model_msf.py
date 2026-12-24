#!/usr/bin/env python3
"""P1.2 MSF-EIT: permutation-equivariant token set -> continuous spatial field.

Default architecture is frozen in CFG.  Input z is a 208-channel V1-scaled
voltage difference from P1.1.  Do not refit a scaler in this module.

Output conventions:
    model(z)         -> (B,64,64), with zero outside the disk (P1.7 masks NaN)
    model(z, xy)     -> (B,Q), xy is normalized x-right/y-up in the unit disk
    model(z,xy,channel_ids=permutation) permutes all channel features together

The reference-token ablation requires the ORIGINAL unscaled v_ref via v_ref=.
REF_SCALE_V1 = v_ref / mean(abs(v_ref)) PER FRAME; no fitted constants.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

# Frozen default architecture. Override only via an explicit saved configuration.
CFG = {
    "channels": 208,
    "electrodes": 16,
    "d_model": 256,
    "latents": 128,
    "heads": 8,
    "self_blocks": 6,
    "decoder_blocks": 2,
    "ff_mult": 4,
    "fourier_bands": 6,
    "dropout": 0.0,
    "query_chunk": 512,
    "no_elec_pos": False,
    "ref_token": False,
}
ROOT_DEFAULT = Path(r"E:\Tuan\EIT\Deeplearning\MSF_EIT")


def stop(msg: str):
    raise RuntimeError("P12_STOP: " + str(msg))


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dense_query_geometry(n: int = 64):
    """Pixel centers as P1.1/P1.7: row 0 is positive y; mask has 3228 voxels."""
    coord = (np.arange(n, dtype=np.float32) + 0.5) * (2.0 / n) - 1.0
    xx, yy = np.meshgrid(coord, -coord)
    mask = (xx**2 + yy**2) <= 1.0
    return np.stack((xx[mask], yy[mask]), axis=-1), mask


def load_geometry(root=ROOT_DEFAULT, expected_protocol_sha=None, expected_j2_sha=None):
    root = Path(root)
    proto_path, geo_path = root / "ref" / "protocol_adj208.npz", root / "ref" / "j2c2_info.npz"
    if not proto_path.is_file() or not geo_path.is_file():
        stop("LOCKED_PROTOCOL_OR_J2C2_MISSING")
    psha, gsha = sha(proto_path), sha(geo_path)
    if expected_protocol_sha is not None and expected_protocol_sha.lower() != psha:
        stop("PROTOCOL_CONFIG_SHA_MISMATCH")
    if expected_j2_sha is not None and expected_j2_sha.lower() != gsha:
        stop("J2C2_CONFIG_SHA_MISMATCH")
    with np.load(proto_path, allow_pickle=False) as f:
        if not {"inj", "meas"}.issubset(f.files):
            stop("PROTOCOL_INJ_MEAS_MISSING")
        inj, meas = np.asarray(f["inj"]), np.asarray(f["meas"])
    with np.load(geo_path, allow_pickle=False) as f:
        if "elec_angle_rad" not in f.files:
            stop("J2C2_ANGLE_MISSING")
        angle = np.asarray(f["elec_angle_rad"], np.float64).reshape(-1)
        if "disk_mask" not in f.files:
            stop("J2C2_DISK_MASK_MISSING")
        mask = np.asarray(f["disk_mask"], dtype=bool)
    check_geometry(inj, meas, angle)
    _, expected_mask = dense_query_geometry(64)
    if mask.shape != (64,64) or not np.array_equal(mask, expected_mask) or mask.sum() != 3228:
        stop("LOCKED_DISK_MASK_NOT_3228_OR_COORDS_MISMATCH")
    return inj, meas, angle, psha, gsha


def check_geometry(inj, meas, angle):
    inj, meas, angle = np.asarray(inj), np.asarray(meas), np.asarray(angle)
    if inj.shape != (208,2) or meas.shape != (208,2) or angle.shape != (16,):
        stop("PROTOCOL_208x2_ANGLES16_SCHEMA")
    if not np.issubdtype(inj.dtype, np.integer) or not np.issubdtype(meas.dtype, np.integer):
        stop("PROTOCOL_ENDPOINTS_NOT_INTEGER")
    if np.any(inj < 0) or np.any(inj >= 16) or np.any(meas < 0) or np.any(meas >= 16):
        stop("PROTOCOL_ELECTRODES_OUT_OF_RANGE")
    if not np.all(np.isfinite(angle)):
        stop("J2C2_ANGLES_NONFINITE")
    for k in range(208):
        if inj[k,0] == inj[k,1] or meas[k,0] == meas[k,1]:
            stop("PROTOCOL_DEGENERATE_PAIR")
        if set(inj[k]) & set(meas[k]):
            stop("PROTOCOL_MEAS_TOUCHES_INJECTOR")
    circular_error = lambda t: np.angle(np.exp(1j*t))
    if abs(circular_error(angle[0]-math.pi/2)) > 1e-4:
        stop("J2C2_E1_NOT_TOP")
    if np.max(np.abs(circular_error(np.diff(angle) + math.pi/8))) > 1e-4:
        stop("J2C2_NOT_CLOCKWISE")


def channel_angles(inj: np.ndarray, meas: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """[sinθ+,cosθ+, sinθ-,cosθ-, ...] for drive and measurement endpoints."""
    endpoints = np.concatenate((inj, meas), axis=1)
    a = angle[endpoints]
    return np.stack((np.sin(a), np.cos(a)), axis=-1).reshape(208,8).astype(np.float32)


class FeedForward(nn.Module):
    def __init__(self, d, factor=4, dropout=0.0):
        super().__init__()
        h = d * factor
        self.net = nn.Sequential(nn.Linear(d,h),nn.GELU(),nn.Dropout(dropout),
                                 nn.Linear(h,d),nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class CrossAttentionBlock(nn.Module):
    """Pre-LN cross-attention and x4-MLP residual block."""
    def __init__(self, d, heads, factor, dropout):
        super().__init__()
        self.norm_query = nn.LayerNorm(d)
        self.norm_context = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d,heads,dropout=dropout,batch_first=True)
        self.norm_ff = nn.LayerNorm(d)
        self.ff = FeedForward(d,factor,dropout)

    def forward(self, query, context):
        q = self.norm_query(query)
        kv = self.norm_context(context)
        query = query + self.attn(q,kv,kv,need_weights=False)[0]
        return query + self.ff(self.norm_ff(query))


class SelfAttentionBlock(nn.Module):
    def __init__(self, d, heads, factor, dropout):
        super().__init__()
        self.norm_attn = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d,heads,dropout=dropout,batch_first=True)
        self.norm_ff = nn.LayerNorm(d)
        self.ff = FeedForward(d,factor,dropout)

    def forward(self, x):
        t = self.norm_attn(x)
        x = x + self.attn(t,t,t,need_weights=False)[0]
        return x + self.ff(self.norm_ff(x))


class MSFEIT(nn.Module):
    """Learnable latents with no hidden channel positional encoding.

    All electrode angles are copied from the frozen J2C2 geometry at init.
    Use channel_ids when externally permuting z: the ids follow their tokens.
    """
    def __init__(self, *, root=ROOT_DEFAULT, config: Optional[dict]=None,
                 inj: Optional[np.ndarray]=None, meas: Optional[np.ndarray]=None,
                 angles: Optional[np.ndarray]=None):
        super().__init__()
        cfg = {**CFG, **(config or {})}
        unknown = set(cfg) - set(CFG)
        if unknown:
            stop("UNKNOWN_CONFIG_KEYS " + repr(unknown))
        if any(cfg[k] != CFG[k] for k in ("channels","electrodes")):
            stop("LOCKED_208_CHANNELS_16_ELECTRODES")
        d, heads = int(cfg["d_model"]), int(cfg["heads"])
        if d % heads or d < 8 or int(cfg["latents"]) < 1 or int(cfg["fourier_bands"]) < 1:
            stop("INVALID_ARCHITECTURE_DIMENSIONS")
        if int(cfg["decoder_blocks"]) != 2 or int(cfg["self_blocks"]) < 1:
            stop("INVALID_CROSS_OR_SELF_BLOCK_COUNTS")
        if not 0 <= float(cfg["dropout"]) < 1:
            stop("INVALID_DROPOUT")
        if int(cfg["query_chunk"]) < 1:
            stop("INVALID_QUERY_CHUNK")
        self.config = cfg
        self.no_elec_pos = bool(cfg["no_elec_pos"])
        self.ref_token = bool(cfg["ref_token"])
        self.query_chunk = int(cfg["query_chunk"])

        if any(x is not None for x in (inj,meas,angles)):
            if any(x is None for x in (inj,meas,angles)):
                stop("GEOMETRY_MUST_PROVIDE_ALL_THREE_ARRAYS")
            check_geometry(inj,meas,angles)
            self.geometry_sha = None
        else:
            inj,meas,angles,psha,gsha = load_geometry(root)
            self.geometry_sha = {"protocol_sha256":psha,"j2c2_sha256":gsha}

        feature = channel_angles(np.asarray(inj),np.asarray(meas),np.asarray(angles))
        self.register_buffer("channel_trig",torch.from_numpy(feature),persistent=True)
        coords, mask = dense_query_geometry(64)
        self.register_buffer("coords64",torch.from_numpy(coords),persistent=True)
        self.register_buffer("mask64",torch.from_numpy(mask),persistent=True)

        self.token_mlp = nn.Sequential(nn.Linear(9,d),nn.GELU(),nn.Linear(d,d))
        if self.no_elec_pos:
            # Ablation: angles are replaced by a learned channel-ID embedding.
            self.channel_embedding = nn.Embedding(208,d)
            self.scalar_projection = nn.Sequential(nn.Linear(1,d),nn.GELU(),nn.Linear(d,d))
        else:
            self.channel_embedding = None
            self.scalar_projection = None
        if self.ref_token:
            self.token_type = nn.Embedding(2,d)
        else:
            self.token_type = None

        nlat = int(cfg["latents"])
        self.latents = nn.Parameter(torch.randn(nlat,d)*.02)
        factor,dropout = int(cfg["ff_mult"]),float(cfg["dropout"])
        self.encoder_cross = CrossAttentionBlock(d,heads,factor,dropout)
        self.encoder_self = nn.ModuleList([
            SelfAttentionBlock(d,heads,factor,dropout)
            for _ in range(int(cfg["self_blocks"]))
        ])
        fdim = 2+4*int(cfg["fourier_bands"])
        if fdim != 26 and int(cfg["fourier_bands"]) == CFG["fourier_bands"]:
            stop("FOURIER_DIMENSION_ERROR")
        self.query_mlp = nn.Sequential(nn.Linear(fdim,d),nn.GELU(),nn.Linear(d,d))
        self.decoder_cross = nn.ModuleList([
            CrossAttentionBlock(d,heads,factor,dropout)
            for _ in range(int(cfg["decoder_blocks"]))
        ])
        self.decoder_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d,128),
                                          nn.GELU(),nn.Linear(128,1))

    @staticmethod
    def ref_scale_v1(v_ref: Tensor) -> Tensor:
        """REF_SCALE_V1, per-frame scale without fitting on any dataset."""
        if v_ref.ndim != 2 or v_ref.shape[1] != 208 or not torch.isfinite(v_ref).all():
            stop("REFERENCE_FRAME_INVALID")
        m = v_ref.abs().mean(dim=1,keepdim=True)
        if bool(torch.any(m <= 0)):
            stop("REFERENCE_FRAME_HAS_ZERO_MEAN_ABS")
        return v_ref/m

    def _ids(self, channel_ids: Optional[Tensor], batch: int, device) -> Tensor:
        if channel_ids is None:
            return torch.arange(208,device=device,dtype=torch.long).expand(batch,-1)
        ids = channel_ids.to(device=device,dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0).expand(batch,-1)
        if ids.shape != (batch,208):
            stop("CHANNEL_IDS_MUST_BE_208_OR_Bx208")
        if ids.min() < 0 or ids.max() >= 208:
            stop("CHANNEL_IDS_OUT_OF_RANGE")
        # Every channel must occur once; repeated/missing IDs would break parity.
        expected = torch.arange(208,device=device).expand(batch,-1)
        if not torch.equal(ids.sort(dim=1).values, expected):
            stop("CHANNEL_IDS_NOT_PERMUTATION")
        return ids

    def _embed_token(self, scalar: Tensor, ids: Tensor, typ: int) -> Tensor:
        if self.no_elec_pos:
            tok = self.scalar_projection(scalar.unsqueeze(-1)) + self.channel_embedding(ids)
        else:
            trig = self.channel_trig[ids]
            tok = self.token_mlp(torch.cat((scalar.unsqueeze(-1),trig),dim=-1))
        if self.ref_token:
            typ_ids = torch.full_like(ids,typ)
            tok = tok + self.token_type(typ_ids)
        return tok

    def encode(self, z: Tensor, *, channel_ids: Optional[Tensor]=None,
               v_ref: Optional[Tensor]=None) -> Tensor:
        if z.ndim != 2 or z.shape[1] != 208:
            stop("MODEL_Z_NOT_Bx208")
        if not torch.isfinite(z).all():
            stop("MODEL_Z_NONFINITE")
        b = z.shape[0]
        ids = self._ids(channel_ids,b,z.device)
        tokens = self._embed_token(z,ids,0)
        if self.ref_token:
            if v_ref is None:
                stop("REF_TOKEN_REQUIRES_RAW_V_REF; P17_MUST_PASS_REFERENCE_FRAME")
            if v_ref.shape != z.shape or v_ref.device != z.device:
                stop("REF_FRAME_BATCH_OR_DEVICE_MISMATCH")
            scaled_ref = self.ref_scale_v1(v_ref.float())
            tokens = torch.cat((tokens,self._embed_token(scaled_ref,ids,1)),dim=1)
        elif v_ref is not None:
            stop("V_REF_SUPPLIED_BUT_REF_TOKEN_DISABLED")
        latent = self.latents.unsqueeze(0).expand(b,-1,-1)
        latent = self.encoder_cross(latent,tokens)
        for block in self.encoder_self:
            latent = block(latent)
        return latent

    def fourier(self, xy: Tensor) -> Tensor:
        if xy.ndim != 3 or xy.shape[-1] != 2 or not torch.isfinite(xy).all():
            stop("QUERY_COORDS_INVALID")
        if torch.any(xy.abs() > 1.000001):
            stop("QUERY_COORDS_OUTSIDE_UNIT_SQUARE")
        scale = (2.0**torch.arange(int(self.config["fourier_bands"]),
                  device=xy.device,dtype=xy.dtype)) * math.pi
        x,y = xy[...,0:1],xy[...,1:2]
        return torch.cat((xy,torch.sin(x*scale),torch.cos(x*scale),
                          torch.sin(y*scale),torch.cos(y*scale)),dim=-1)

    def decode(self, latent: Tensor, xy: Tensor, chunk: Optional[int]=None) -> Tensor:
        if xy.ndim == 2:
            xy = xy.unsqueeze(0).expand(latent.shape[0],-1,-1)
        if xy.ndim != 3 or xy.shape[0] != latent.shape[0] or xy.shape[-1] != 2:
            stop("QUERY_NOT_BxQx2")
        chunk = int(chunk or self.query_chunk)
        pieces = []
        for first in range(0,xy.shape[1],chunk):
            q = self.query_mlp(self.fourier(xy[:,first:first+chunk,:]))
            for block in self.decoder_cross:
                q = block(q,latent)
            pieces.append(self.decoder_head(q).squeeze(-1))
        if not pieces:
            stop("NO_QUERY_POINTS")
        return torch.cat(pieces,dim=1)

    def forward(self, z: Tensor, xy: Optional[Tensor]=None, *,
                channel_ids: Optional[Tensor]=None, v_ref: Optional[Tensor]=None,
                query_chunk: Optional[int]=None) -> Tensor:
        latent = self.encode(z,channel_ids=channel_ids,v_ref=v_ref)
        if xy is not None:
            return self.decode(latent,xy,query_chunk)
        active = self.decode(latent,self.coords64,query_chunk)
        dense = torch.zeros((z.shape[0],64,64),dtype=active.dtype,device=z.device)
        dense[:,self.mask64] = active
        return dense

    def nparams(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(config: dict):
    """P1.7 state_dict factory; geometry and ablations explicit in checkpoint cfg."""
    cfg = dict(config)
    root = cfg.pop("root",ROOT_DEFAULT)
    protocol_sha = cfg.pop("protocol_sha256",None)
    j2c2_sha = cfg.pop("j2c2_sha256",None)
    if protocol_sha is not None or j2c2_sha is not None:
        inj, meas, angles, psha, gsha = load_geometry(
            root,expected_protocol_sha=protocol_sha,expected_j2_sha=j2c2_sha)
        model = MSFEIT(root=root,config=cfg,inj=inj,meas=meas,angles=angles)
        model.geometry_sha = {"protocol_sha256":psha,"j2c2_sha256":gsha}
        return model
    return MSFEIT(root=root,config=cfg)


def sample_geometry():
    """Only used for self-tests when locked reference files are unavailable."""
    inj,meas=[],[]
    for i in range(16):
        drive=(i,(i+1)%16)
        for j in range(16):
            pair=(j,(j+1)%16)
            if set(drive)&set(pair):
                continue
            inj.append(drive);meas.append(pair)
    return np.asarray(inj,np.int64),np.asarray(meas,np.int64),


def toy_geometry():
    inj,meas=sample_geometry()
    angle=np.pi/2-np.arange(16)*np.pi/8
    assert inj.shape == meas.shape == (208,2)
    return inj,meas,angle


def selftest():
    torch.manual_seed(23)
    inj,meas,ang=toy_geometry()
    features=channel_angles(inj,meas,ang)
    assert features.shape == (208,8)
    assert np.allclose(features[0,:2],[1,0],atol=1e-6)
    xy,mask=dense_query_geometry()
    assert xy.shape == (3228,2) and mask.sum() == 3228
    # Minimal network for fast CPU self-tests. The locked architecture is tested in runcheck.
    testcfg={"d_model":32,"latents":12,"heads":4,"self_blocks":2,
             "ff_mult":2,"query_chunk":77}
    m=MSFEIT(config=testcfg,inj=inj,meas=meas,angles=ang).eval()
    x=torch.linspace(-1,1,208).repeat(4,1)
    query=torch.as_tensor(xy)
    with torch.no_grad():
        pred=m(x,query)
        assert pred.shape==(4,3228) and torch.isfinite(pred).all()
        dense=m(x)
        assert dense.shape==(4,64,64)
        assert torch.allclose(dense[:,m.mask64],pred,atol=3e-6,rtol=1e-6)
        assert torch.all(dense[:,~m.mask64]==0)
        # Channel identifiers MUST accompany their permuted values.
        perm=torch.randperm(208)
        before=m(x,query[:30]);after=m(x[:,perm],query[:30],channel_ids=perm)
        error=(before-after).abs().max().item()
        assert error < 1e-5, f"token permutation changed output: {error}"
        assert m.fourier(query[None]).shape == (1,3228,26)
        # A new query grid has native resolution: no interpolation.
        q256,_=dense_query_geometry(256)
        query256=torch.as_tensor(q256[:63])
        assert m(x[:1],query256).shape == (1,63)
        m2=MSFEIT(config={**testcfg,"no_elec_pos":True},inj=inj,meas=meas,angles=ang).eval()
        v=m2(x,query[:32]);w=m2(x[:,perm],query[:32],channel_ids=perm)
        assert (v-w).abs().max().item()<1e-5
        m3=MSFEIT(config={**testcfg,"ref_token":True},inj=inj,meas=meas,angles=ang).eval()
        vref=torch.ones_like(x)+x*.1
        v=m3(x,query[:32],v_ref=vref)
        w=m3(x[:,perm],query[:32],channel_ids=perm,v_ref=vref[:,perm])
        assert (v-w).abs().max().item()<1e-5
        assert torch.allclose(m3.ref_scale_v1(vref).abs().mean(1),torch.ones(4),atol=1e-6)
        try:
            m3(x,query[:32])
        except RuntimeError as exc:
            assert "REF_TOKEN_REQUIRES" in str(exc)
        else:
            raise AssertionError("Ref-token ablation accepted missing reference")
    m.train()
    loss=m(x[:1],query[:30]).square().mean()
    loss.backward()
    assert torch.isfinite(m.token_mlp[0].weight.grad).all()
    print(f"P12_SELFTEST=PASS; TOKENS_9; FOURIER_26; QUERY_3228; PERM_MAXERR={error:.3e}; DENSE64; QUERY256_NATIVE; ABLATIONS; GRADIENT")


def gpu_benchmark(model: MSFEIT, *, effective_batch=64, microbatch=4,
                  query_chunk=512):
    """Time one optimizer step with effective batch 64 and bounded VRAM.

    Benchmarks measured on *synthetic random inputs*, not a trained model.
    Microbatch gradients are summed with the exact effective-batch denominator.
    """
    if not torch.cuda.is_available():
        print("P12_GPU_BENCH=NOT_AVAILABLE_NO_CUDA")
        return False
    if effective_batch % microbatch:
        stop("BENCH_BATCH_NOT_DIVISIBLE")
    model.cuda().train()
    coords=torch.as_tensor(dense_query_geometry()[0],device="cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    torch.cuda.synchronize()
    t0=time.perf_counter()
    opt.zero_grad(set_to_none=True)
    for _ in range(effective_batch//microbatch):
        v=torch.randn(microbatch,208,device="cuda")
        x=model(v,coords,query_chunk=query_chunk)
        target=torch.zeros_like(x)
        loss=F.mse_loss(x,target)*(microbatch/effective_batch)
        loss.backward()
    torch.cuda.synchronize()
    fb=time.perf_counter()-t0
    opt.step()
    torch.cuda.synchronize()
    print(f"P12_GPU_BENCH_FORWARD_BACKWARD_SECONDS={fb:.4f} effective_batch={effective_batch} microbatch={microbatch} queries=3228 samples_per_s={effective_batch/fb:.3f}")
    print("P12_GPU_BENCH=PASS; SYNTHETIC_INPUTS_NOT_MODEL_PERFORMANCE")
    return True


def overfit_f2(root, *, steps=500, n=16, lr=5e-4, train_queries=512,
               eval_chunk=512, seed=42, device="cuda"):
    """Diagnostic overfit: exactly 16 frozen F2 TRAIN samples, clean voltages.

    Each SGD step samples a subset of query pixels. Baseline/final losses are
    independently evaluated on all 3228 disk points. No data split leakage,
    scaler refit, checkpoint saving, or model selection is performed.
    """
    if device.startswith("cuda") and not torch.cuda.is_available():
        stop("GPU_OVERFIT_REQUESTED_BUT_CUDA_NOT_AVAILABLE")
    from data import SimShards,load_scaler  # P1.1 in the same msf/ folder
    torch.manual_seed(int(seed))
    ds=SimShards(root=root,pool="F2",split="train",branch="B",noise=False)
    if len(ds)<n:
        stop("NOT_ENOUGH_F2_TRAIN_SAMPLES")
    # Disperse over 20 shards to avoid accidentally choosing one narrow slice.
    selected=np.linspace(0,len(ds)-1,n,dtype=np.int64)
    samples=[ds[int(i)] for i in selected]
    z=torch.from_numpy(np.stack([x["z"] for x in samples])).to(device)
    y=torch.from_numpy(np.stack([x["y"] for x in samples])).to(device)
    model=MSFEIT(root=root).to(device)
    xy=torch.as_tensor(dense_query_geometry()[0],device=device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.0)
    generator=torch.Generator(device="cpu").manual_seed(int(seed))
    def whole_loss():
        model.eval()
        with torch.inference_mode():
            pred=model(z,xy,query_chunk=eval_chunk)
            return float(F.mse_loss(pred,y).cpu())
    baseline=whole_loss()
    if baseline<=0 or not math.isfinite(baseline):
        stop("OVERFIT_BASELINE_INVALID")
    for step in range(1,steps+1):
        model.train()
        ids=torch.randperm(xy.shape[0],generator=generator)[:train_queries].to(device)
        pred=model(z,xy[ids],query_chunk=eval_chunk)
        loss=F.mse_loss(pred,y[:,ids])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step==1 or step==steps:
            print(f"P12_OVERFIT_STEP={step}/{steps} train_subset_mse={float(loss.detach().cpu()):.8g}",flush=True)
    final=whole_loss()
    ratio=baseline/max(final,1e-30)
    print(f"P12_OVERFIT16_F2_TRAIN_FULL3228_MSE_START={baseline:.8g} FINAL={final:.8g} RATIO={ratio:.5f}",flush=True)
    if ratio <= 10:
        stop("OVERFIT16_REDUCTION_NOT_ABOVE_10X")
    print("P12_OVERFIT16_500_STEPS=PASS" if steps==500 else "P12_OVERFIT16_CUSTOM_STEPS=PASS")


def runcheck(root, *, device="auto", benchmark=True, overfit=True,
             overfit_steps=500, microbatch=4):
    root=Path(root)
    inj,meas,angle,psha,gsha=load_geometry(root)
    torch.manual_seed(42)
    model=MSFEIT(root=root)
    params=model.nparams()
    if not 5_000_000 <= params <= 8_000_000:
        stop(f"PARAM_COUNT_OUTSIDE_5_TO_8_MILLION: {params}")
    print(f"P12_DEFAULT_PARAMS={params} | PASS")
    print(f"P12_GEOMETRY_PROTOCOL_SHA256={psha}")
    print(f"P12_GEOMETRY_J2C2_SHA256={gsha}")
    print(f"P12_ARCH=TOKEN_9to256to256 LATENT_128x256 ENC_1CROSS_6SELF DEC_2CROSS_FF_HEAD_256to128to1 | PASS")
    print(f"P12_DEFAULT_CONFIG={json.dumps(model.config,sort_keys=True)}")
    if device=="auto":
        device="cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    inputs=torch.zeros((4,208),device=device)
    coords=torch.as_tensor(dense_query_geometry()[0],device=device)
    with torch.inference_mode():
        output=model(inputs,coords)
        if output.shape != (4,3228) or not torch.isfinite(output).all():
            stop("DEFAULT_4x3228_FORWARD_FAILED")
        perm=torch.randperm(208,device=device)
        a=model(inputs[:1],coords[:128]);b=model(inputs[:1,perm],coords[:128],channel_ids=perm)
        maxerr=float((a-b).abs().max().cpu())
    print(f"P12_DEFAULT_FORWARD_B4x3228=PASS shape={tuple(output.shape)}")
    print(f"P12_PERMUTATION_MAXERR={maxerr:.9g} expected<1e-5")
    if maxerr>=1e-5:
        stop("PERMUTATION_INVARIANCE_FAILED")
    if (benchmark or overfit) and not torch.cuda.is_available():
        print("P12_GPU_AND_OVERFIT=PENDING_NO_CUDA",flush=True)
        stop("CUDA_REQUIRED_FOR_P12_FULL_RUN_CHECK; USE_GPU_HOST_OR_EXPLICIT_SKIP_FLAGS")
    if benchmark:
        gpu_benchmark(model,effective_batch=64,microbatch=microbatch)
    if overfit:
        overfit_f2(root,steps=overfit_steps,device="cuda")
    if benchmark and overfit and overfit_steps==500:
        print("P12_FULL_RUN_CHECK_PASS; GPU_B64_EFFECTIVE; F2_OVERFIT16_500_STEPS")
    else:
        print("P12_PARTIAL_RUN_CHECK_PASS; SKIPPED_OR_NONDEFAULT_GATES_NOT_CLEARED")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",default=str(ROOT_DEFAULT))
    parser.add_argument("--selftest",action="store_true")
    parser.add_argument("--runcheck",action="store_true")
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    parser.add_argument("--skip-benchmark",action="store_true")
    parser.add_argument("--skip-overfit",action="store_true")
    parser.add_argument("--overfit-steps",type=int,default=500)
    parser.add_argument("--microbatch",type=int,default=4)
    args=parser.parse_args()
    if args.selftest:
        selftest()
    elif args.runcheck:
        runcheck(args.root,device=args.device,benchmark=not args.skip_benchmark,
                 overfit=not args.skip_overfit,overfit_steps=args.overfit_steps,
                 microbatch=args.microbatch)
    else:
        parser.print_help()


if __name__=="__main__":
    main()

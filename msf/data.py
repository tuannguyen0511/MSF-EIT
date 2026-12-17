#!/usr/bin/env python3
"""P1.1 | frozen V1 voltage dataset, simulations only (B5).

One dataset item: {'z': float32[208], 'y': float32[3228],
'id64': uint8[3228], 'meta': {system_id,p,case_id,has_id64, ...}}.
An absent optional id64 is represented by a zero placeholder and has_id64=False;
training code MUST use has_id64 before using it as supervision.
Noise: independent Gaussian on the two ORIGINAL frames, before subtraction.
No scaler fit, no real-data training, no source file writes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset, DataLoader

ROOT_DEFAULT = Path(r"E:\Tuan\EIT\Deeplearning\MSF_EIT")
CHANNELS, SIDE, ACTIVE, CLIP = 208, 64, 3228, 8.0
SHARD_N = 5000
SEED = 42
SPLITS = ("train", "val", "test")
DOMAINS = ("F1", "F2", "F2_noelec", "F2_nobone")
MANIFEST_FIELDS = ["path", "sha256", "p", "timestamp", "step"]
FITTING = {
    "A": (("F1",80000),), "B": (("F2",80000),),
    "C50": (("F1",80000),("F2",80000)),
    "C75": (("F1",60000),("F2",20000)),
    "C25": (("F1",20000),("F2",60000)),
    "C_noelec": (("F1",80000),("F2_noelec",80000)),
    "C_nobone": (("F1",80000),("F2_nobone",80000)),
}
SCALER_SHA = {
    "V1_A_F1.npz": "7727d7ba131c1ca41d30ed8b9ef04bd77557b1d2169bc9b1851fc777e0c69923",
    "V1_B_F2.npz": "891463755c96f5479ecd8b024735f85cbd4818b3ebdecd8ba2666de229ef6a61",
    "V1_C_F1F2_50.npz": "d5147d1293fc65f0dace11b75abec215af7332df96d10540ed2303581a19aad2",
    "V1_C_F1F2_75.npz": "049bf69f9aa8828e72a578ba4c31b03020e8cfd0c96e9dd4f73d10e3d7860190",
    "V1_C_F1F2_25.npz": "d75b0ff669fd30c24aeb4955a690e17aad8571e167ae4dfecacd72faf92ef8cc",
    "V1_C_noelec.npz": "2ae1d0f71f82a2ec0d4af591d422b42fb025715f2525d0f4806f44b346890e8b",
    "V1_C_nobone.npz": "ee8031a5c9c08c50a7df00b68183a658d9c51078f2e4bebdfa7d1095f738ad3a",
}


def fail(reason):
    raise RuntimeError("P11_STOP: " + str(reason))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def keypath(path):
    return str(path).replace("/", "\\").casefold()


def manifest_latest(root):
    latest = {}
    with (Path(root) / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != MANIFEST_FIELDS:
            fail("MANIFEST_HEADER_INVALID")
        for row in reader:
            h = row["sha256"].strip().lower()
            if len(h) != 64 or set(h) - set("0123456789abcdef"):
                fail("MANIFEST_SHA_FORMAT")
            latest[keypath(row["path"])] = h
    return latest


def frozen_file(path, latest):
    expected = latest.get(keypath(path))
    if expected is None or sha(path) != expected:
        fail("SHARD_NOT_IN_LOCKED_MANIFEST " + str(path))


def load_scaler(root, branch="C50", config_sha=None):
    names = {
        "A":"V1_A_F1.npz", "B":"V1_B_F2.npz",
        "C50":"V1_C_F1F2_50.npz", "C75":"V1_C_F1F2_75.npz",
        "C25":"V1_C_F1F2_25.npz", "C_noelec":"V1_C_noelec.npz",
        "C_nobone":"V1_C_nobone.npz",
    }
    if branch not in names:
        fail("UNKNOWN_SCALER_BRANCH " + branch)
    path = Path(root) / "scalers" / names[branch]
    expected = SCALER_SHA[path.name]
    if config_sha is not None and config_sha.lower() != expected:
        fail("CONFIG_SCALER_SHA_DIFFERS_FROM_FROZEN " + branch)
    if not path.is_file() or sha(path) != expected:
        fail("SCALER_SHA_MISMATCH " + str(path))
    with np.load(path, allow_pickle=False) as f:
        if not {"mean","std","clip","ddof","n_fit"}.issubset(f.files):
            fail("SCALER_SCHEMA_INVALID")
        m = np.asarray(f["mean"], dtype=np.float64)
        s = np.asarray(f["std"], dtype=np.float64)
        if m.shape != (CHANNELS,) or s.shape != (CHANNELS,) or not np.isfinite(m).all() or not np.isfinite(s).all() or (s<=0).any():
            fail("SCALER_CHANNELS_INVALID")
        if float(f["clip"].item()) != CLIP or int(f["ddof"].item()) != 0:
            fail("SCALER_V1_RULE_CHANGED")
    return {"mean":m, "std":s, "sha256":expected, "branch":branch}


def disk_mask(root):
    path = Path(root) / "ref" / "j2c2_info.npz"
    if not path.is_file():
        fail("J2C2_DISK_MASK_MISSING")
    with np.load(path, allow_pickle=False) as f:
        mask = np.asarray(f["disk_mask"], dtype=bool)
    if mask.shape != (SIDE,SIDE) or int(mask.sum()) != ACTIVE:
        fail("J2C2_DISK_MASK_NOT_3228")
    return mask


def v1(raw, scaler):
    x = np.asarray(raw, dtype=np.float64)
    if x.shape[-1] != CHANNELS or not np.isfinite(x).all():
        fail("V_RAW_INVALID")
    return np.clip((x-scaler["mean"])/scaler["std"], -CLIP, CLIP).astype(np.float32)


def sample_noise(ref, obj, *, train, seed, epoch, source_tag, p):
    """Return noisy FD and measured/drawn frame SNR. Stable across workers."""
    ref = np.asarray(ref, np.float64)
    obj = np.asarray(obj, np.float64)
    if ref.shape != (CHANNELS,) or obj.shape != (CHANNELS,):
        fail("FRAMES_NOT_208")
    # Validation/test explicitly seed from the globally unique p (and domain ID).
    rng = np.random.default_rng(np.random.SeedSequence(
        [int(seed) if train else 0, int(epoch) if train else 0,
         int(source_tag), int(p)]))
    desired = rng.uniform(40.0, 70.0, 2) if train else np.array([50.,50.])
    rms = np.array([np.sqrt(np.mean(ref*ref)), np.sqrt(np.mean(obj*obj))])
    sd = rms * np.power(10., -desired/20.)
    noise_ref = rng.normal(0., sd[0], CHANNELS)
    noise_obj = rng.normal(0., sd[1], CHANNELS)
    raw = (obj + noise_obj) - (ref + noise_ref)
    actual = 20*np.log10(np.maximum(rms,1e-300)/np.maximum(
        [np.sqrt(np.mean(noise_ref**2)), np.sqrt(np.mean(noise_obj**2))],1e-300))
    return raw, desired, actual


class SimShards(Dataset):
    """Read-only, one-shard cached, Windows DataLoader-spawn-safe dataset."""
    def __init__(self, root=ROOT_DEFAULT, pool="F1", split="train", *, scaler=None,
                 branch="C50", config_sha=None, seed=SEED, epoch=0, noise=True,
                 verify_sha=True):
        self.root = Path(root)
        if pool not in DOMAINS or split not in SPLITS:
            fail("UNAPPROVED_SIM_DOMAIN_OR_SPLIT")
        self.pool, self.split = pool, split
        self.scaler = scaler if scaler is not None else load_scaler(root, branch, config_sha)
        self.mask = disk_mask(root)
        self.seed, self.epoch = int(seed), int(epoch)
        self.noise = bool(noise)
        self.source_tag = DOMAINS.index(pool) + 1
        self.paths = sorted((self.root/"data_tok"/pool).glob("*.npz"))
        if not self.paths:
            fail("SHARDS_MISSING " + pool)
        self._verified = set()
        self._latest = manifest_latest(root) if verify_sha else None
        self._cache_shard, self._cache = None, None
        shard_ids, offsets = [], []
        self.groups = []
        for j, path in enumerate(self.paths):
            if self._latest is not None:
                frozen_file(path, self._latest)
                self._verified.add(j)
            with np.load(path, allow_pickle=False) as z:
                if str(z["system_id"].item()) != pool:
                    fail("SHARD_SYSTEM_ID_MISMATCH " + path.name)
                sp = np.asarray(z["split"]).astype(str)
                if sp.shape != (SHARD_N,) or Counter(sp.tolist()) != Counter(train=4000,val=500,test=500):
                    fail("SHARD_SPLIT_SCHEMA " + path.name)
                if "source_index" in z.files:
                    p = np.asarray(z["source_index"], np.int64)
                    required = np.where(p%10==8,"val",np.where(p%10==9,"test","train"))
                    if p.shape != (SHARD_N,) or not np.array_equal(required,sp):
                        fail("SHARD_P_SPLIT_INVALID " + path.name)
                selected = np.flatnonzero(sp == split)
                begin = len(offsets)
                shard_ids.extend([j]*len(selected))
                offsets.extend(selected.tolist())
                self.groups.append(np.arange(begin,len(offsets),dtype=np.int32))
        self.shard_id=np.asarray(shard_ids, np.int16)
        self.offset=np.asarray(offsets,np.int16)
        self.groups=[g for g in self.groups if len(g)]

    def __len__(self):
        return len(self.offset)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_cache_shard"], state["_cache"] = None, None
        return state

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _load_shard(self, j):
        if self._cache_shard == j:
            return self._cache
        path = self.paths[j]
        if self._latest is not None and j not in self._verified:
            frozen_file(path, self._latest)
            self._verified.add(j)
        with np.load(path,allow_pickle=False) as f:
            required = {"v_ref","v_obj","v_raw","L64","source_index"}
            if not required.issubset(f.files):
                fail("SHARD_REQUIRED_KEYS " + path.name)
            result = {k: np.asarray(f[k]) for k in required}
            result["id64"] = np.asarray(f["id64"]) if "id64" in f.files else None
            result["case_id"] = np.asarray(f["case_id"]) if "case_id" in f.files else None
        if any(result[k].shape != (SHARD_N,CHANNELS) for k in ("v_ref","v_obj","v_raw")):
            fail("SHARD_VOLTAGE_SHAPE " + path.name)
        if result["L64"].shape != (SHARD_N,SIDE,SIDE):
            fail("SHARD_L64_SHAPE " + path.name)
        if result["id64"] is not None and result["id64"].shape != (SHARD_N,SIDE,SIDE):
            fail("SHARD_ID64_SHAPE " + path.name)
        self._cache_shard,self._cache=j,result
        return result

    def clean_frames(self, index):
        j, local = int(self.shard_id[index]), int(self.offset[index])
        d = self._load_shard(j)
        ref = np.asarray(d["v_ref"][local],dtype=np.float64)
        obj = np.asarray(d["v_obj"][local],dtype=np.float64)
        raw = np.asarray(d["v_raw"][local],dtype=np.float64)
        bound = 4*np.finfo(np.float32).eps*(np.abs(ref)+np.abs(obj)+np.abs(raw))+1e-14
        if not np.isfinite(raw).all() or np.any(np.abs((obj-ref)-raw)>bound):
            fail("CLEAN_VRAW_IDENTITY " + self.paths[j].name)
        p = int(d["source_index"][local])
        return ref,obj,raw,p,d,local

    def __getitem__(self, index):
        ref,obj,raw,p,d,local = self.clean_frames(index)
        if self.noise:
            raw,desired,actual=sample_noise(ref,obj,train=self.split=="train",
                seed=self.seed,epoch=self.epoch,source_tag=self.source_tag,p=p)
        else:
            desired=actual=np.array([float("nan"),float("nan")])
        y64 = np.asarray(d["L64"][local],dtype=np.float32)
        if not np.array_equal(np.isfinite(y64),self.mask):
            fail("LABEL_L64_NAN_DISK_MISMATCH")
        id64 = d["id64"]
        has_id64 = id64 is not None
        if has_id64:
            imask = np.asarray(id64[local][self.mask],dtype=np.uint8).copy()
        else:
            imask = np.zeros(ACTIVE,dtype=np.uint8)
        case = (str(d["case_id"][local]) if d["case_id"] is not None
                else f"{self.pool}_{p:06d}")
        return {"z":v1(raw,self.scaler),"y":y64[self.mask].copy(),"id64":imask,
                "meta":{"system_id":self.pool,"p":p,"case_id":case,
                        "has_id64":has_id64,"noise_snr_ref_db":float(desired[0]),
                        "noise_snr_obj_db":float(desired[1]),
                        "measured_snr_ref_db":float(actual[0]),
                        "measured_snr_obj_db":float(actual[1])}}


class Mixed(Dataset):
    """Deterministic without-replacement F1/F2 mixed epoch; mix=F1 fraction."""
    def __init__(self, f1:SimShards, f2:SimShards, mix=0.5, seed=SEED, epoch=0):
        if f1.split!=f2.split or f1.pool!="F1" or not f2.pool.startswith("F2"):
            fail("MIXED_REQUIRES_F1_AND_F2_SAME_SPLIT")
        if f1.scaler["sha256"] != f2.scaler["sha256"]:
            fail("MIXED_MISMATCHED_SCALERS")
        self.f1,self.f2=f1,f2
        self.mix,self.seed=float(mix),int(seed)
        if not 0 <= self.mix <= 1:
            fail("MIX_NOT_0_TO_1")
        self.set_epoch(epoch)

    def set_epoch(self, epoch):
        self.epoch=int(epoch)
        self.f1.set_epoch(epoch)
        self.f2.set_epoch(epoch)
        a,b=len(self.f1),len(self.f2)
        if self.mix==0: na,nb=0,b
        elif self.mix==1: na,nb=a,0
        else:
            total=math.floor(min(a/self.mix,b/(1-self.mix)))
            na=int(round(total*self.mix));nb=total-na
            if na>a or nb>b or min(na,nb)<1:
                fail("MIXED_COUNTS_INFEASIBLE")
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,self.epoch,77]))
        def locality_order(ds,count):
            groups=[g.copy() for g in ds.groups]
            rng.shuffle(groups)
            shuffled=[]
            for g in groups:
                rng.shuffle(g)
                shuffled.append(g)
            return np.concatenate(shuffled)[:count] if count else np.empty(0,dtype=np.int32)
        ia,ib=locality_order(self.f1,na),locality_order(self.f2,nb)
        order=np.empty(na+nb,dtype=np.int32)
        used_a=used_b=0
        for start in range(0,len(order),128):
            end=min(start+128,len(order))
            # Cumulative fraction enforces <=1 sample discrepancy per prefix block.
            count_a=int(round(end*na/len(order)))-int(round(start*na/len(order)))
            count_b=(end-start)-count_a
            block=np.r_[ia[used_a:used_a+count_a],
                         ib[used_b:used_b+count_b]+len(self.f1)]
            if len(block)!=end-start:
                fail("MIXED_BALANCED_BLOCK_INVALID")
            rng.shuffle(block)
            order[start:end]=block
            used_a+=count_a;used_b+=count_b
        if used_a!=na or used_b!=nb or len(np.unique(order))!=len(order):
            fail("MIXED_REPLACEMENT_OR_COUNT_INVALID")
        self.order=order
        self.n_f1,self.n_f2=na,nb

    def __len__(self):
        return len(self.order)

    def __getitem__(self, index):
        j=int(self.order[index])
        return self.f1[j] if j<len(self.f1) else self.f2[j-len(self.f1)]


def selftest():
    # Analytic V1, exact known labels and Gaussian differences.
    scaler={"mean":np.full(CHANNELS,2.),"std":np.full(CHANNELS,0.5),"sha256":"s"}
    assert np.array_equal(v1(np.full(CHANNELS,4.),scaler),np.full(CHANNELS,4.,np.float32))
    assert np.array_equal(v1(np.full(CHANNELS,100.),scaler),np.full(CHANNELS,8.,np.float32))
    ref=np.full(CHANNELS,2.);obj=np.full(CHANNELS,5.)
    x,s,a=sample_noise(ref,obj,train=True,seed=42,epoch=3,source_tag=1,p=17)
    x2,s2,a2=sample_noise(ref,obj,train=True,seed=42,epoch=3,source_tag=1,p=17)
    assert np.array_equal(x,x2) and np.array_equal(s,s2) and (s>=40).all() and (s<=70).all()
    assert not np.array_equal(x,sample_noise(ref,obj,train=True,seed=42,epoch=4,source_tag=1,p=17)[0])
    assert np.array_equal(sample_noise(ref,obj,train=False,seed=1,epoch=0,source_tag=1,p=17)[0],
                          sample_noise(ref,obj,train=False,seed=99,epoch=99,source_tag=1,p=17)[0])
    assert np.all(sample_noise(ref,obj,train=False,seed=0,epoch=0,source_tag=1,p=17)[1]==50)
    # Synthetic dataset checks: split, optional id64, deterministic balanced mixed order.
    with tempfile.TemporaryDirectory() as tmp:
        r=Path(tmp)
        (r/"ref").mkdir();(r/"data_tok").mkdir()
        xy=(np.arange(SIDE)+.5)*2/SIDE-1
        xx,yy=np.meshgrid(xy,xy)
        mask=(xx*xx+yy*yy)<=1
        assert mask.sum()==ACTIVE
        np.savez(r/"ref"/"j2c2_info.npz",disk_mask=mask)
        manifest=[]
        for domain in ("F1","F2"):
            folder=r/"data_tok"/domain;folder.mkdir()
            p=np.arange(1,SHARD_N+1,dtype=np.int32)
            split=np.where(p%10==8,"val",np.where(p%10==9,"test","train"))
            ref=np.broadcast_to(np.linspace(.5,1.5,CHANNELS,dtype=np.float32),(SHARD_N,CHANNELS))
            obj=ref+np.float32(.2 if domain=="F1" else .4)
            L=np.ones((SHARD_N,SIDE,SIDE),dtype=np.float32)
            L[:,~mask]=np.nan
            f=folder/(domain+"_000001_005000.npz")
            np.savez_compressed(f,system_id=domain,split=split,source_index=p,
                v_ref=ref,v_obj=obj,v_raw=obj-ref,L64=L)
            manifest.append((str(f),sha(f),SHARD_N,"","test"))
        with (r/"manifest.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.writer(f);w.writerow(MANIFEST_FIELDS);w.writerows(manifest)
        aa=SimShards(r,"F1","train",scaler=scaler,noise=False)
        bb=SimShards(r,"F2","train",scaler=scaler,noise=False)
        assert len(aa)==len(bb)==4000
        sample=aa[0]
        assert sample["z"].shape==(CHANNELS,) and sample["y"].shape==(ACTIVE,)
        assert sample["id64"].shape==(ACTIVE,) and sample["meta"]["has_id64"]==False
        assert np.max(np.abs(aa.clean_frames(0)[2]-.2))<1e-6
        m=Mixed(aa,bb,.5)
        assert len(m)==8000 and m.n_f1==m.n_f2==4000
        m2=Mixed(aa,bb,.5)
        assert np.array_equal(m.order,m2.order)
        m.set_epoch(1);assert not np.array_equal(m.order,m2.order)
        n=Mixed(aa,bb,.75)
        assert abs(n.n_f1/len(n)-.75)<.0002 and n.n_f1==4000
    print("P11_SELFTEST=PASS; FD_IDENTITY; V1_208; SPLIT; MIX_50_75; WORKER_SEEDS; ID64_OPTIONAL; NO_REAL_FIT",flush=True)


def runcheck(root,branch="C50",mix=.5,workers=4,benchmark_samples=2048):
    root=Path(root)
    s=load_scaler(root,branch)
    a=SimShards(root,"F1","train",scaler=s,noise=True)
    b=SimShards(root,"F2","train",scaler=s,noise=True)
    if len(a)!=80000 or len(b)!=80000:
        fail("TRAIN_COUNT_NOT_80K_EACH")
    print("P11_TRAIN_F1=80000; F2=80000 | PASS",flush=True)
    # Exact membership used by the locked P0.6 fit, including C75/C25.
    n=0;total=np.zeros(CHANNELS);ssq=np.zeros(CHANNELS)
    clipped_n=0;clip_total=np.zeros(CHANNELS);clip_ssq=np.zeros(CHANNELS)
    for pool,wanted in FITTING[branch]:
        paths=sorted((root/"data_tok"/pool).glob("*.npz"))
        if len(paths)!=20:
            fail("FIT_SOURCE_SHARD_COUNT " + pool)
        ranks=np.zeros(80000,dtype=bool)
        if wanted==80000:
            ranks[:]=True
        else:
            rng=np.random.default_rng(SEED)
            ranks[rng.permutation(80000)[:wanted]]=True
        rank=0
        latest=manifest_latest(root)
        for path in paths:
            # Verify source SHA before using its statistics.
            frozen_file(path,latest)
            with np.load(path,allow_pickle=False) as f:
                split=np.asarray(f["split"]).astype(str)
                raw=np.asarray(f["v_raw"])[split=="train"].astype(np.float64)
            count=len(raw)
            selected=raw[ranks[rank:rank+count]]
            rank+=count
            z=(selected-s["mean"])/s["std"]
            if not np.isfinite(z).all():fail("RUN_CHECK_NONFINITE_RAW")
            zclip=np.clip(z,-CLIP,CLIP)
            n+=len(selected);total+=z.sum(axis=0);ssq+=(z*z).sum(axis=0)
            clip_total+=zclip.sum(axis=0);clip_ssq+=(zclip*zclip).sum(axis=0)
            clipped_n+=np.count_nonzero(np.abs(z)>CLIP)
        if rank!=80000:
            fail("FIT_SOURCE_TRAIN_COUNT " + pool)
    expected_n=sum(wanted for _,wanted in FITTING[branch])
    if n!=expected_n:fail("FIT_UNION_COUNT")
    mu=total/n;std=np.sqrt(np.maximum(ssq/n-mu**2,0))
    cmu=clip_total/n;cstd=np.sqrt(np.maximum(clip_ssq/n-cmu**2,0))
    target=float(np.mean(np.abs(mu))); med=float(np.median(std))
    ct=float(np.mean(np.abs(cmu))); cmed=float(np.median(cstd))
    good=target<1e-3 and .99<=med<=1.01
    print(f"P11_{branch}_FIT_SAMPLES={n} expected={expected_n}; "+("PASS" if n==expected_n else "FAIL"),flush=True)
    print(f"P11_{branch}_FIT_CLEAN_MEAN_ABS_MEANZ={target:.9g} expected<0.001; "+("PASS" if target<1e-3 else "FAIL"),flush=True)
    print(f"P11_{branch}_FIT_CLEAN_MEDIAN_STD={med:.9g} expected[0.99,1.01]; "+("PASS" if .99<=med<=1.01 else "FAIL"),flush=True)
    print(f"P11_CLIPPED_MEAN_ABSMEANZ={ct:.9g} MEDIAN_STD={cmed:.9g} CLIPPED_PCT={100*clipped_n/(n*CHANNELS):.7g} DESCRIPTIVE",flush=True)
    if not good:fail("FIT_STANDARDIZATION_GATE")
    for ds in (a,b):
        for i in (0,1,63,1499,len(ds)-1):
            ref,obj,raw,_,_,_=ds.clean_frames(i)
            bound=4*np.finfo(np.float32).eps*(np.abs(ref)+np.abs(obj)+np.abs(raw))+1e-14
            if not np.all(np.abs((obj-ref)-raw)<=bound):fail("CLEAN_VRAW_IDENTITY_GATE")
    print("P11_NO_NOISE_VRAW_IDENTITY=PASS",flush=True)
    m=Mixed(a,b,mix=mix,seed=SEED)
    nfirst=min(10000,len(m));fraction=np.mean(m.order[:nfirst]<len(a))
    print(f"P11_MIX_FIRST_{nfirst}_F1={fraction:.6f} target={mix:.6f} tol=0.02",flush=True)
    if abs(fraction-mix)>.02:fail("MIX_FIRST_10000_GATE")
    twin=Mixed(SimShards(root,"F1","train",scaler=s,noise=True),
               SimShards(root,"F2","train",scaler=s,noise=True),mix=mix,seed=SEED)
    if not np.array_equal(m.order,twin.order):fail("MIX_SEED_NONDETERMINISTIC")
    print(f"P11_MIX_SEED_REPRO=PASS; EPOCH_N={len(m)} F1={m.n_f1} F2={m.n_f2}",flush=True)
    intended=[];measured=[]
    # First 1000 independent frames: separate seed per sample, per voltage frame.
    for k in range(1000):
        ds=m.f1 if m.order[k]<len(a) else m.f2
        idx=int(m.order[k] if ds is a else m.order[k]-len(a))
        r,o,_,p,_,_=ds.clean_frames(idx)
        _,drawn,actual=sample_noise(r,o,train=True,seed=SEED,epoch=0,source_tag=ds.source_tag,p=p)
        intended.extend(drawn);measured.extend(actual)
    intended=np.asarray(intended);measured=np.asarray(measured)
    if np.any((intended<40)|(intended>70)):fail("DRAWN_SNR_OUTSIDE_UNIFORM_RANGE")
    # Empirical 208-channel RMS fluctuates around specified nominal SNR.
    deviation=measured-intended
    print(f"P11_SNR_DRAWN_1000x2=[{intended.min():.4f},{intended.max():.4f}] expected[40,70] PASS",flush=True)
    print(f"P11_SNR_MEASURED_1000x2=[{measured.min():.4f},{measured.max():.4f}] "+
          f"WITHIN_40_70_PCT={100*np.mean((measured>=40)&(measured<=70)):.4f} "+
          f"RMS_ERROR_DB={np.sqrt(np.mean(deviation**2)):.6f} DESCRIPTIVE_GAUSSIAN_FINITE_N",flush=True)
    # Quantitative bound on measurement deviation, not a change of 40-70 dB draw.
    if np.sqrt(np.mean(deviation**2))>1.3:fail("GAUSSIAN_SNR_EMPIRICAL_RMS_DEVIATION")
    # Noise on val/test is independent of epoch and worker execution order.
    av=SimShards(root,"F1","val",scaler=s,noise=True,epoch=0)
    v0=av[0]["z"].copy();av.set_epoch(53)
    if not np.array_equal(v0,av[0]["z"]):fail("VALIDATION_FIXED_50DB_NOT_REPRODUCIBLE")
    if av[0]["meta"]["noise_snr_ref_db"]!=50 or av[0]["meta"]["noise_snr_obj_db"]!=50:
        fail("VALIDATION_SNR_NOT_50DB")
    print("P11_VAL_50DB_EPOCH_INDEPENDENT=PASS",flush=True)
    data=SimShards(root,"F1","train",scaler=s,noise=True)
    # num_workers=4 verifies Windows spawn and read-only shard caching.
    loader=DataLoader(data,batch_size=32,shuffle=False,num_workers=workers,
                      persistent_workers=False,pin_memory=False)
    start=time.perf_counter();read=0
    for batch in loader:
        if batch["z"].shape[-1]!=CHANNELS or batch["y"].shape[-1]!=ACTIVE:
            fail("DATALOADER_BAD_SHAPE")
        read+=len(batch["z"])
        if read>=benchmark_samples:break
    elapsed=max(time.perf_counter()-start,1e-9)
    print(f"P11_LOADER_WORKERS={workers} samples={read} seconds={elapsed:.3f} rate_samples_per_s={read/elapsed:.2f} PASS",flush=True)
    print("P11_RUN_CHECK_PASS; READ_ONLY_F1F2; NO_SCALER_REFIT; NO_CHECKPOINT",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--selftest",action="store_true")
    p.add_argument("--runcheck",action="store_true")
    p.add_argument("--root",default=str(ROOT_DEFAULT))
    p.add_argument("--branch",default="C50")
    p.add_argument("--mix",type=float,default=.5)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--benchmark-samples",type=int,default=2048)
    args=p.parse_args()
    if not (args.selftest or args.runcheck):p.error("Specify --selftest or --runcheck")
    if args.selftest:selftest()
    if args.runcheck:runcheck(args.root,args.branch,args.mix,args.workers,args.benchmark_samples)


if __name__=="__main__":
    main()

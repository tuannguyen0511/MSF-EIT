"""MSF-T T1b implementation derived from SHA-verified msf/train.py. No executable training loop."""
from __future__ import annotations
import csv, hashlib, json, math, os, random, re
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from msf import data as p11, model_msf as p12, baselines as p13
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
# MSF-T T1b: only simulation input/loss/validation primitives. No train CLI.
MSFT_DOMAINS = ('F1','F2','F2W')
SOURCE_TAG = {'F1':1,'F2':2,'F2W':5}
R_SIM = 12.5650935818076
EPOCHS = 20
SEED = 42
NORM_SHA = 'ff746827fd481dcd38873fd5a3763d5493c932127d38bc3e782454c32ea801f4'
INDEX_NAMES = {d:f'{d}_val_indices.txt' for d in MSFT_DOMAINS}
F2_IDX_SHA = '385beefed409c54b2298383c63ef84059aae2541280160be6d632ff02f49c2a3'

def load_norm(root):
    p=Path(root)/'reports/_P14_G26_branchnorm/branch_norm.json'
    require(sha(p)==NORM_SHA,'MSFT_NORM_SHA')
    o=json.loads(p.read_text(encoding='utf-8-sig'))
    require(o['schema']=='LOSS_BRANCHNORM_V1' and set(o['domains'])=={'F1','F2'},'MSFT_NORM_SCHEMA')
    c={k:{v:float(o['domains'][k][v]) for v in ('a','c')} for k in ('F1','F2')}
    require(all(np.isfinite(v) and v>0 for z in c.values() for v in z.values()),'MSFT_NORM_INVALID')
    c['F2W']=dict(c['F2'])
    return c


def replay_noise(ref,obj,*,train,seed,epoch,source_tag,p):
    # Frozen data.sample_noise arithmetic, exposing the SAME noisy reference.
    ref=np.asarray(ref,np.float64);obj=np.asarray(obj,np.float64)
    require(ref.shape==obj.shape==(208,) and np.isfinite(ref).all() and np.isfinite(obj).all(),'MSFT_FRAME_SHAPE')
    rng=np.random.default_rng(np.random.SeedSequence([int(seed) if train else 0,int(epoch) if train else 0,int(source_tag),int(p)]))
    desired=rng.uniform(40.,70.,2) if train else np.array([50.,50.])
    rms=np.array([np.sqrt(np.mean(ref*ref)),np.sqrt(np.mean(obj*obj))])
    sd=rms*np.power(10.,-desired/20.)
    noise_ref=rng.normal(0.,sd[0],208);noise_obj=rng.normal(0.,sd[1],208)
    noisy_ref=ref+noise_ref
    raw=(obj+noise_obj)-noisy_ref
    return raw,noisy_ref,desired


def calibrated_input(raw,noisy_ref,scaler,*,train,seed,epoch,domain,p,enable_aug=True,R=R_SIM):
    raw=np.asarray(raw,np.float64);nr=np.asarray(noisy_ref,np.float64)
    require(raw.shape==nr.shape==(208,) and np.isfinite(raw).all() and np.isfinite(nr).all(),'MSFT_GAIN_SHAPE')
    require(domain in SOURCE_TAG,'MSFT_DOMAIN')
    norm=float(np.linalg.norm(nr));require(np.isfinite(norm) and norm>0 and np.isfinite(R) and R>0,'MSFT_GAIN_NORM')
    g=float(R/norm);base=g*raw;x=base.copy();applied=False;scale=1.;snr=-1.;actual_snr=-1.
    if train and enable_aug:
        # Independent augmentation RNG; does not change the frozen frame-noise draw.
        rng=np.random.default_rng(np.random.SeedSequence([int(seed),int(epoch),SOURCE_TAG[domain],int(p),0x4D534654]))
        if rng.random()<.5:
            applied=True;scale=float(rng.uniform(.9,1.1));gamma=rng.normal(1.,.02,208);snr=float(rng.uniform(40.,60.))
            # SNR refers to calibrated x BEFORE common/channel gain (RMS Gaussian convention).
            sd=float(np.linalg.norm(base)/np.sqrt(208.)*10.**(-snr/20.))
            n=rng.normal(0.,sd,208);x=scale*(gamma*base)+n
            nn=float(np.linalg.norm(n));bb=float(np.linalg.norm(base))
            if nn>0 and bb>0:actual_snr=float(20.*np.log10(bb/nn))
    require(np.isfinite(x).all(),'MSFT_AUG_NONFINITE')
    return dict(v_raw_noisy=raw.copy(),v_ref=nr.copy(),x_base=base,x=x,z=p11.v1(x,scaler),gain=g,
                aug_applied=applied,aug_scale=scale,aug_snr_db=snr,actual_aug_snr_db=actual_snr)


def input_from_frames(ref,obj,scaler,*,train,seed,epoch,domain,p,enable_aug=True,R=R_SIM):
    raw,nr,desired=replay_noise(ref,obj,train=train,seed=seed,epoch=epoch,source_tag=SOURCE_TAG[domain],p=p)
    q=calibrated_input(raw,nr,scaler,train=train,seed=seed,epoch=epoch,domain=domain,p=p,enable_aug=enable_aug,R=R)
    q['frame_snr_db']=desired
    return q


def inventory(root,domain):
    """Only simulation metadata; no TEST entries are returned. F2W gated by completed amendment 14."""
    root=Path(root);require(domain in MSFT_DOMAINS,'MSFT_DOMAIN_SCOPE')
    if domain=='F2W':
        mp=root/'data_tok/F2W/manifest_F2W.csv';ap=root/'lock/lock_amendment_14.json'
        require(ap.is_file(),'F2W_NOT_YET_LOCKED')
        am=json.loads(ap.read_text(encoding='utf-8-sig'))
        require(am.get('schema')=='MSF_T_T1A_ADDITIVE_V1' and am.get('parent_sha256')=='b6f99c697c6d8e7895f1028bb41935bfabb94c411edeba916d1147372c4bfa91','F2W_AMENDMENT_SCHEMA')
        require(am['files'].get(mp.relative_to(root).as_posix())==sha(mp),'F2W_MANIFEST_SHA')
        with mp.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        require(len(rows)==9,'F2W_SHARDS')
        paths=[];expected={}
        for row in rows:
            rel=row['path'];require(re.fullmatch(r'data_tok/F2W/F2W_\d{6}_\d{6}\.npz',rel) is not None,'F2W_PATH')
            h=row['sha256'];require(am['files'].get(rel)==h,'F2W_SHARD_NOT_LOCKED');paths.append(root/rel);expected[rel]=h
        require(len(expected)==9,'F2W_DUP_SHARD')
    else:
        latest=p11.manifest_latest(root);paths=sorted((root/'data_tok'/domain).glob('*.npz'));require(len(paths)==20,'MSFT_OLD_SHARD_COUNT')
        expected={p.relative_to(root).as_posix():latest.get(p11.keypath(p)) for p in paths}
    out={'train':[],'val':[]};seen=set();test_count=0
    for path in sorted(paths):
        rel=path.relative_to(root).as_posix();h=sha(path);require(h==expected[rel],'MSFT_SHARD_SHA '+rel)
        with np.load(path,allow_pickle=False) as z:
            require(str(z['system_id'].item())==domain,'MSFT_SHARD_DOMAIN')
            ix=np.asarray(z['source_index'],np.int64);sp=z['split'].astype(str);ids=z['case_id'].astype(str)
            require(ix.ndim==1 and ix.shape==sp.shape==ids.shape and len(set(ix.tolist()))==len(ix),'MSFT_INDEX_SCHEMA')
            if domain=='F2W':
                require(len(ix) in (2000,5000) and np.all((ix>=200001)&(ix<=242000)),'MSFT_F2W_IDS')
                required=np.where(ix<=240000,'train','val')
            else:
                require(len(ix)==5000 and Counter(sp.tolist())==Counter(train=4000,val=500,test=500),'MSFT_OLD_SPLITS')
                required=np.where(ix%10==8,'val',np.where(ix%10==9,'test','train'))
            require(np.array_equal(sp,required) and not seen.intersection(ix.tolist()),'MSFT_SPLIT_OR_DUPLICATE')
            seen.update(ix.tolist());test_count+=int(np.sum(sp=='test'))
            for split in out:
                out[split].extend(dict(domain=domain,split=split,source_index=int(ix[j]),case_id=str(ids[j]),source_path=rel,source_sha256=h,row=int(j)) for j in np.flatnonzero(sp==split))
        print('MSFT_METADATA_SHA_PASS='+rel,flush=True)
    require((len(out['train']),len(out['val']),test_count)==((40000,2000,0) if domain=='F2W' else (80000,10000,10000)),'MSFT_POOL_COUNTS')
    for split in out:out[split].sort(key=lambda e:e['source_index'])
    return out


class MSFTDataset(Dataset):
    """Explicit train/val entries; reads one verified simulation shard at a time."""
    def __init__(self,root,entries,split,scaler,*,seed=42,epoch=0,enable_aug=True,R=R_SIM):
        self.root=Path(root);self.entries=list(entries);self.split=split;self.scaler=scaler
        self.seed=int(seed);self.epoch=int(epoch);self.enable_aug=bool(enable_aug);self.R=float(R)
        self.mask=p11.disk_mask(root);self._cache=None;self._path=None
        require(split in ('train','val') and len(self.entries)>0,'MSFT_DATA_SCOPE')
        require(all(e['domain'] in MSFT_DOMAINS and e['split']==split for e in self.entries),'MSFT_ENTRY_SCOPE')
        require(len({(e['domain'],e['source_index']) for e in self.entries})==len(self.entries),'MSFT_ENTRY_DUP')
        self._verified=set()
    def __len__(self):return len(self.entries)
    def set_epoch(self,epoch):self.epoch=int(epoch)
    def __getstate__(self):
        state=self.__dict__.copy();state['_cache']=None;state['_path']=None;return state
    def _load(self,e):
        rel=e['source_path'];domain=e['domain']
        require(re.fullmatch(r'data_tok/'+domain+r'/[^/\\]+\.npz',rel) is not None,'MSFT_ENTRY_PATH')
        if self._path!=rel:
            p=self.root/rel
            if rel not in self._verified:
                require(sha(p)==e['source_sha256'],'MSFT_DATA_SHA '+rel);self._verified.add(rel)
            with np.load(p,allow_pickle=False) as z:
                require(str(z['system_id'].item())==domain,'MSFT_DATA_DOMAIN')
                keys=['v_ref','v_obj','v_raw','L64','source_index','case_id','split']
                if domain=='F2W':keys+=['mask']
                self._cache={k:z[k] for k in keys}
            self._path=rel
        return self._cache
    def clean_sample(self,index):
        e=self.entries[index];a=self._load(e);j=e['row'];p=int(a['source_index'][j]);domain=e['domain']
        require(p==e['source_index'] and str(a['split'][j])==self.split and str(a['case_id'][j])==e['case_id'],'MSFT_SAMPLE_PROVENANCE')
        ref=np.asarray(a['v_ref'][j],np.float64);obj=np.asarray(a['v_obj'][j],np.float64);raw=np.asarray(a['v_raw'][j],np.float64)
        bound=4*np.finfo(np.float32).eps*(np.abs(ref)+np.abs(obj)+np.abs(raw))+1e-14
        require(ref.shape==obj.shape==raw.shape==(208,) and np.isfinite(raw).all() and np.all(np.abs((obj-ref)-raw)<=bound),'MSFT_CLEAN_VRAW')
        y64=np.asarray(a['L64'][j],np.float32);require(y64.shape==(64,64) and np.array_equal(np.isfinite(y64),self.mask),'MSFT_Y_DISK')
        y=y64[self.mask].copy();target=np.abs(y)>.05
        if domain=='F2W':require(np.array_equal(np.asarray(a['mask'][j],bool),self.mask & (np.abs(y64)>.05)),'MSFT_F2W_MASK_PARITY')
        return e,ref,obj,y,target
    def __getitem__(self,index):
        e,ref,obj,y,target=self.clean_sample(index)
        q=input_from_frames(ref,obj,self.scaler,train=self.split=='train',seed=self.seed,epoch=self.epoch,domain=e['domain'],p=e['source_index'],enable_aug=self.enable_aug,R=self.R)
        return dict(x=q['x'].astype(np.float32),z=q['z'],y=y,target_mask=target,
                    meta=dict(system_id=e['domain'],p=e['source_index'],case_id=e['case_id'],gain=q['gain'],aug_applied=q['aug_applied'],aug_scale=q['aug_scale'],aug_snr_db=q['aug_snr_db'],actual_aug_snr_db=q['actual_aug_snr_db']))


def read_val_ids(folder,domain):
    p=Path(folder)/INDEX_NAMES[domain];reg=json.loads((Path(folder)/'val_indices_sha256.json').read_text(encoding='utf-8'))
    require(sha(p)==reg[domain],'MSFT_VAL_IDS_SHA')
    if domain=='F2':require(sha(p)==F2_IDX_SHA,'MSFT_F2_IDX_SHA')
    ids=[int(s) for s in p.read_text(encoding='ascii').splitlines()]
    require(len(ids)==len(set(ids))==2000 and ids==sorted(ids),'MSFT_VAL_IDS_SCHEMA')
    if domain=='F2W':require(ids==list(range(240001,242001)),'MSFT_F2W_IDS')
    return ids


def select_entries(entries,ids):
    m={e['source_index']:e for e in entries};require(len(m)==len(entries) and all(i in m for i in ids),'MSFT_FIXED_VAL_SCOPE')
    return [m[i] for i in ids]


def soft_dice_scores(pred,target,tags,constants,*,tau_ratio=.05):
    require(pred.ndim==2 and pred.shape==target.shape and pred.shape[1]==3228,'MSFT_SOFT_DICE_SHAPE')
    require(len(tags)==len(pred) and all(t in MSFT_DOMAINS for t in tags),'MSFT_SOFT_DICE_TAGS')
    require(np.isfinite(tau_ratio) and tau_ratio>0 and torch.isfinite(pred).all().item(),'MSFT_SOFT_DICE_INVALID')
    a=torch.as_tensor([constants[t]['a'] for t in tags],device=pred.device,dtype=pred.dtype)
    m=pred.abs().amax(dim=1).detach();m_eff=torch.maximum(m,.05*a)
    tau=tau_ratio*m_eff
    s=torch.sigmoid((pred.abs()-.5*m_eff[:,None])/tau[:,None]);gt=target.to(dtype=pred.dtype)
    score=(2.*(s*gt).sum(dim=1)+1.)/(s.sum(dim=1)+gt.sum(dim=1)+1.)
    return score,m_eff,m


def loss_components(pred,y,mask,tags,target,constants):
    x=get_disk_values(pred.float(),mask);y=y.float();target=target.bool()
    require(x.shape==y.shape==target.shape and torch.equal(target,y.abs()>.05),'MSFT_TARGET_MASK')
    # Exact original LOSS_BRANCHNORM_V1 implementation; F2W uses F2 constants.
    bn=branch_loss(pred,y,mask,['F2' if tag=='F2W' else tag for tag in tags],constants)
    score,_,_=soft_dice_scores(x,target,tags,constants)
    valid=target.any(dim=1)
    # Empty GT examples contribute zero, but remain in the full batch denominator.
    sd=((1.-score)*valid.to(score.dtype)).mean();total=bn+.5*sd
    require(torch.isfinite(total).item(),'MSFT_LOSS_NONFINITE')
    return dict(total=total,branchnorm=bn,sdice=sd,weighted_sdice=.5*sd,empty_gt=int((~valid).sum().item()))


def hard_dice(pred,target):
    # E1/THRESH_SWEEP strict abs half-max, without epsilon or peak floor.
    p=pred.to(torch.float64).abs();t=target.bool();q=p>.5*p.amax(dim=1,keepdim=True)
    den=q.sum(dim=1)+t.sum(dim=1);num=2*(q&t).sum(dim=1)
    return torch.where(den>0,num.to(torch.float64)/den.to(torch.float64),torch.full_like(den,float('nan'),dtype=torch.float64))


def prepare_msft_batch(method,projector,batch,device):
    require(method in ('MSF','B2','B3'),'MSFT_METHOD')
    y=batch['y'].to(device=device,dtype=torch.float32);target=batch['target_mask'].to(device=device,dtype=torch.bool)
    tags=list(batch['meta']['system_id'])
    if method=='B2':
        require(projector is not None,'MSFT_B2_PROJECTOR')
        x=batch['x'].to(device=device,dtype=torch.float32)
        with torch.autocast(device_type=device.type,enabled=False):feature=projector(x)
    else:feature=batch['z'].to(device=device,dtype=torch.float32)
    return feature,y,target,tags


def msft_forward(model,method,projector,batch,device,mask,constants):
    feature,y,target,tags=prepare_msft_batch(method,projector,batch,device)
    pred=model(feature,v_ref=None) if method=='MSF' else model(feature)
    parts=loss_components(pred,y,mask,tags,target,constants)
    return pred,parts


def msft_accumulated_backward(model,method,projector,batch,device,mask,constants,microbatch):
    n=len(batch['y']);require(n>0 and microbatch>0,'MSFT_MICROBATCH')
    sums={k:0. for k in ('total','branchnorm','sdice','weighted_sdice')};empty=0
    for start in range(0,n,microbatch):
        end=min(start+microbatch,n);_,parts=msft_forward(model,method,projector,slice_collated(batch,start,end),device,mask,constants)
        frac=(end-start)/n;(parts['total']*frac).backward()
        for k in sums:sums[k]+=float(parts[k].detach().item())*frac
        empty+=parts['empty_gt']
    return dict(sums,empty_gt=empty)


def checkpoint_score(per_domain):
    require(set(per_domain)==set(MSFT_DOMAINS),'MSFT_VAL_DOMAINS')
    means={}
    for domain in MSFT_DOMAINS:
        a=np.asarray(per_domain[domain],np.float64);require(a.shape==(2000,) and np.isfinite(a).all() and np.all((a>=0)&(a<=1)),'MSFT_VAL_DICE_UNDEFINED_OR_COUNT '+domain)
        means[domain]=float(a.mean())
    return float(np.mean(list(means.values()))),means


def select_checkpoint(epoch_records):
    require(len(epoch_records)==20 and {int(r['epoch']) for r in epoch_records}==set(range(1,21)),'MSFT_EPOCH_SET')
    require(all(np.isfinite(r['score']) and 0<=r['score']<=1 for r in epoch_records),'MSFT_EPOCH_SCORE')
    # Exact tie: earlier epoch wins. No threshold or test selection.
    return max(epoch_records,key=lambda r:(r['score'],-int(r['epoch'])))


def msft_validation(model,method,projector,datasets,device,mask,constants,indices_folder,*,batch_size=8):
    require(set(datasets)==set(MSFT_DOMAINS),'MSFT_VAL_DATASETS');was=model.training;model.eval();result={}
    try:
        with torch.inference_mode():
            for domain in MSFT_DOMAINS:
                ds=datasets[domain];ids=read_val_ids(indices_folder,domain)
                require(ds.split=='val' and [e['source_index'] for e in ds.entries]==ids and all(e['domain']==domain for e in ds.entries),'MSFT_VAL_IDS_CHANGED')
                v=[]
                for batch in DataLoader(ds,batch_size=batch_size,shuffle=False,num_workers=0):
                    require(not batch['meta']['aug_applied'].any().item(),'MSFT_EVAL_AUG')
                    feat,_,target,_=prepare_msft_batch(method,projector,batch,device)
                    pred=model(feat,v_ref=None) if method=='MSF' else model(feat)
                    v.extend(hard_dice(get_disk_values(pred.float(),mask),target).cpu().tolist())
                result[domain]=np.asarray(v,np.float64)
        score,means=checkpoint_score(result)
        return dict(score=score,means=means,per_case=result)
    finally:model.train(was)


def r1_lr(step,total_steps):
    require(1<=step<=total_steps and total_steps>500,'MSFT_R1_LR_STEP')
    return 1e-4*step/500 if step<=500 else 1e-6+(1e-4-1e-6)*(1+math.cos(math.pi*min(1.,(step-500)/(total_steps-500))))/2


def simulation_gate(msf_by_id,b2_by_id,indices_folder):
    # Inputs are {domain: {source_index: half_max_dice}}; pair by ID, not row order.
    vals={}
    for method,record in [('MSF',msf_by_id),('B2',b2_by_id)]:
        require(set(record)==set(MSFT_DOMAINS),'MSFT_GATE_DOMAINS');vals[method]={}
        for domain in MSFT_DOMAINS:
            ids=read_val_ids(indices_folder,domain);require(set(record[domain])==set(ids),'MSFT_GATE_IDS')
            vals[method][domain]=np.asarray([record[domain][p] for p in ids],np.float64)
        checkpoint_score(vals[method])
    diff=vals['MSF']['F1']-vals['B2']['F1'];rng=np.random.default_rng(42);boot=np.empty(10000)
    for start in range(0,10000,250):
        ii=rng.integers(0,2000,size=(250,2000));boot[start:start+250]=diff[ii].mean(axis=1)
    lo,hi=np.percentile(boot,[2.5,97.5]);f2=float(vals['MSF']['F2'].mean());f2w=float(vals['MSF']['F2W'].mean())
    checks=dict(F2_ge_060=bool(f2>=.60),F1_paired_lower_gt_minus002=bool(lo>-.02),F2_ge_MSF_G_0491=bool(f2>=.491))
    return dict(passed=all(checks.values()),checks=checks,F2=f2,F2W=f2w,F1_delta=float(diff.mean()),F1_ci=[float(lo),float(hi)])


if __name__=='__main__':
    raise SystemExit('T1B_IMPLEMENTATION_ONLY: no training entrypoint; Director T2 required')

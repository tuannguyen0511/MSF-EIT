"""PILOT S1 P0b executor. Epoch 0 only entry point; no writes to msf/ or lock/."""
from __future__ import annotations
import os, sys, csv, json, math, hashlib, time, runpy, gc, subprocess
from pathlib import Path
from collections import defaultdict
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.dont_write_bytecode=True
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy import ndimage as ndi

SEED=42; EPOCHS=6; BATCH=128; MICRO=32; STEPS=157; TOTAL=942; WARMUP=300
SMOKE_STEPS=20; VAL_PER_DOMAIN=50; MIN_LR=1e-6
GPU='GPU-f5e070d7-a2ce-f28d-0514-1fce2f53d002'
SPEC='e159fbd71ceb65dec19ff4860d6e447d40f492bc3e2e4690b14e59c44a655d58'
CK={'B2':('runs/P14_B2_RETRAIN_G27_EPOCHS_C50_S42/epoch_036.pt','954812067abda7e5bba55bbca0bace1cdf88ca10f1542e5ad72ebad160210e11'), 'MSF':('runs/P14_R1R2_R1_C50_S42/epoch_019.pt','cf37b3b6ec4e0212cc36e98d1d6e36358735045d2227f1bf1971cbf32d37b24c')}
CHAIN='results/P1_THRESH_SWEEP/runner.py'; A17='e3a4c341c4449e8d3effcb8ab0e2b813ba255b37437303bfe4135ccf970e3a63'
OLD='reports/_MSF_T_T1b_impl'; T2='runs/P1_MSF_T_T2/B3/epoch_004'
FIX={CHAIN:'2ac84d5a45a2f4c67a1c0d01e07a482c76caf401289b88ee9fdfa63cc04c2a43',
 'msf/model_msf.py':'b7b22b38227f48087920d664e098a95ed09a2ac44a0e8176cff0ac9f1d6745e9',
 'msf/baselines.py':'ef9ad40f8f8a0e2a1242c6d1909b504652039ba1522d18f0f7763174fa29d2b8',
 'msf/train.py':'0bcf8312f0690ecb402945ecbc591cc2e644477d40788a33d687ca24823e5de1',
 'msf/data.py':'383e3e808614ac88c230f733c23c9e8d93cb69573610a07f5f3e5ca37f288fef',
 'scalers/V1_C_F1F2_50.npz':'d5147d1293fc65f0dace11b75abec215af7332df96d10540ed2303581a19aad2',
 'ref/R_gn_hpf.npz':'98f06f8c90a76b477743682dccdcd1a566786937bb57d4ddb5e61128a6e09cb9',
 'ref/j2c2_info.npz':'07d8d0b068ae7db1483ca5f5bd47a73ea5944653cd6cc1c1a76f5250daa5dd06',
 'ref/protocol_adj208.npz':'65af7f333889dcbdaa408c736360a72bcdaef48e452b5483fb51474f5faea43d',
 'manifest.csv':'ddc557f10396324f67178f465a1f8e2f83fb3c4b6c5b8dfa83bc77f8f7fb77d9',
 OLD+'/train_msft.py':'eb4dbf5c6259703584ea4c274aa3846178b1cba1f24f2c6255ac6978f91c6918',
 OLD+'/F1_val_indices.txt':'3e9373873507d3ab94f8d4781e7657e0e0b607e6fc5b0bc15935676b30beda08',
 OLD+'/F2_val_indices.txt':'385beefed409c54b2298383c63ef84059aae2541280160be6d632ff02f49c2a3',
 'reports/_P14_G26_branchnorm/branch_norm.json':'ff746827fd481dcd38873fd5a3763d5493c932127d38bc3e782454c32ea801f4',
 'results/P1_MSF_G/G1/identity.json':'12b342f24d0a003cc524283003bf7bc5e74c5f7212248c7c922c7d05c623afde',
 T2+'/receipt.json':'eb024df50aec117287a390587636ff4a6cfb38277e04f6f85a4d73d9cc879aaa',
 **dict(CK.values())}

def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,s):
    with Path(p).open('x',encoding='utf-8',newline='\n') as f: f.write(s)
def jout(p,obj): put(p,json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
def cwrite(p,rows):
    need(bool(rows),'EMPTY_CSV')
    with Path(p).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def check(root,k,h):
    p=root/k; need(p.is_file() and not p.is_symlink() and sha(p)==h,'SHA_FAIL '+k); return p

def classes(b,m):
    class PB2S(b.B2UNet):
        # Two 1x1 output channels via separate parallel convolutions. Preserves old
        # head keys and permits independent LR without masking optimizer state.
        def __init__(self,gn_std):
            super().__init__(gn_std)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(SEED);self.support_head=nn.Conv2d(32,1,1)
        def forward(self,gn_hpf):
            if gn_hpf.ndim==4 and gn_hpf.shape[1]==1: gn_hpf=gn_hpf[:,0]
            need(gn_hpf.ndim==3 and gn_hpf.shape[-2:]==(64,64),'B2_INPUT')
            mask=self.disk_mask.to(gn_hpf.device)
            need(torch.isfinite(gn_hpf[:,mask]).all().item(),'B2_NONFINITE')
            clean=torch.where(mask[None],gn_hpf,torch.zeros_like(gn_hpf))
            x=torch.stack((clean/self.gn_std,mask.expand(len(gn_hpf),-1,-1).to(clean.dtype)),dim=1)
            skips=[]
            for block in self.down:
                x=block(x);skips.append(x);x=self.pool(x)
            x=self.middle(x)
            for trans,block,skip in zip(self.up_transpose,self.up,reversed(skips)):
                x=trans(x);need(x.shape[-2:]==skip.shape[-2:],'B2_SKIP');x=block(torch.cat((skip,x),dim=1))
            y=self.head(x)[:,0];s=self.support_head(x)[:,0]
            return torch.where(mask[None],y,torch.zeros_like(y)),torch.where(mask[None],s,torch.zeros_like(s))
    class PMSFS(m.MSFEIT):
        def __init__(self,**kw):
            super().__init__(**kw);d=int(self.config['d_model'])
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(SEED)
                self.support_head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,128),nn.GELU(),nn.Linear(128,1))
        def decode_pair(self,latent,xy,chunk=None):
            if xy.ndim==2:xy=xy.unsqueeze(0).expand(latent.shape[0],-1,-1)
            need(xy.ndim==3 and xy.shape[0]==latent.shape[0] and xy.shape[-1]==2,'MSF_QUERY')
            y=[];s=[];chunk=int(chunk or self.query_chunk)
            for first in range(0,xy.shape[1],chunk):
                q=self.query_mlp(self.fourier(xy[:,first:first+chunk,:]))
                for block in self.decoder_cross:q=block(q,latent)
                y.append(self.decoder_head(q).squeeze(-1));s.append(self.support_head(q).squeeze(-1))
            need(bool(y),'MSF_EMPTY_QUERY')
            return torch.cat(y,1),torch.cat(s,1)
        def forward(self,z,xy=None,*,channel_ids=None,v_ref=None,query_chunk=None):
            latent=self.encode(z,channel_ids=channel_ids,v_ref=v_ref)
            if xy is not None:return self.decode_pair(latent,xy,query_chunk)
            pair=self.decode_pair(latent,self.coords64,query_chunk);out=[]
            for active in pair:
                dense=active.new_zeros((len(z),64,64));dense[:,self.mask64]=active;out.append(dense)
            return tuple(out)
    return PB2S,PMSFS

def load_body(model,state):
    status=model.load_state_dict(state,strict=False)
    expected={k for k in model.state_dict() if k.startswith('support_head.')}
    need(bool(expected) and set(status.missing_keys)==expected and not status.unexpected_keys,'CHECKPOINT_KEYS')
    new=model.state_dict(); need(set(new)-expected==set(state),'BODY_KEY_SET')
    need(all(torch.equal(new[k].cpu(),v.cpu()) for k,v in state.items()),'BODY_TENSOR_PARITY')
    return sorted(expected),len(state)

def rates(step):
    need(1<=step<=TOTAL,'LR_STEP')
    def one(top):
        if step<=WARMUP:return top*step/WARMUP
        return MIN_LR+(top-MIN_LR)*(1+math.cos(math.pi*(step-WARMUP)/(TOTAL-WARMUP)))/2
    return one(1e-4),one(1e-3)
def decision(maxima):
    need(len(maxima)==2 and all(math.isfinite(v) and 0<=v<=1 for v in maxima),'DECISION_INPUT')
    best=max(maxima)
    return 'GO' if best>=.90 else 'GRAY' if best>=.88 else 'STOP'

def support_loss(logits,target):
    # Training ROI is the full disk, not the eroded evaluation ROI_m.
    target=target.float();p=logits.sigmoid()
    bce=F.binary_cross_entropy_with_logits(logits,target,reduction='mean')
    sd=(2*(p*target).sum(1)+1)/(p.sum(1)+target.sum(1)+1)
    return bce,1-sd.mean()
def loss_parts(yhat,logits,y,mask,tags,norm,branch_loss):
    image=branch_loss(yhat,y,mask,tags,norm)
    bce,sd=support_loss(logits[:,mask],y.abs()>.05)
    return dict(total=image+bce+sd,image=image,bce=bce,one_minus_softdice=sd)

CROSS=ndi.generate_binary_structure(2,1)
def eroded(disk):return ndi.binary_erosion(disk,structure=CROSS,iterations=2,border_value=0)
def clean(mask):
    labs,n=ndi.label(mask,structure=CROSS);count=np.bincount(labs.ravel(),minlength=n+1);keep=count>=4;keep[0]=False;return keep[labs]
def dice(a,b):
    den=int(a.sum())+int(b.sum());return 1.0 if den==0 else 2*int((a&b).sum())/den
def metrics(image,support,truth,disk,roi):
    need(image.shape==support.shape==truth.shape==disk.shape==(64,64),'METRIC_SHAPE')
    need(np.isfinite(image[disk]).all() and np.isfinite(truth[disk]).all(),'METRIC_NONFINITE')
    gt=(np.abs(truth)>.05)&disk;gt_m=gt&roi
    # Locked strict absolute half-max, no erosion or cleanup; explicit pilot empty rule.
    av=np.abs(image.astype(np.float64));half=(av>.5*av[disk].max())&disk
    return dict(D_mask=dice(clean(support.astype(bool)&roi),gt_m),D_imgB=dice(clean((np.abs(image)>.05)&roi),gt_m),D_half=dice(half,gt))

def selftest(b,m):
    torch.set_num_threads(2);torch.manual_seed(42)
    disk=b.disk_geometry();roi=eroded(disk);need(roi.sum()<disk.sum(),'ROI_EROSION')
    y=np.zeros((64,64),np.float32);y[20:23,20:23]=.4;y[38:41,38:41]=-.4
    s=(torch.from_numpy(np.where(np.abs(y)>.05,20.,-20.).astype(np.float32)).sigmoid()>.5).numpy();p=metrics(y,s,y,disk,roi);need(all(v==1. for v in p.values()),'GT_ORACLE')
    z=np.zeros_like(y);need(all(v==1. for v in metrics(z,z.astype(bool),z,disk,roi).values()),'EMPTY_ORACLE')
    q=s.copy();q[28,28]=True;need(metrics(y,q,y,disk,roi)['D_mask']==1.,'CLEAN_SINGLE')
    need(clean(np.eye(4,dtype=bool)).sum()==0,'FOUR_CONNECTED')
    # Actual GT containing <4-pixel components need not achieve 1 after cleaning.
    tiny=z.copy();tiny[30,30]=1;need(metrics(tiny,tiny!=0,tiny,disk,roi)['D_mask']==0.,'GT_CLEAN_CONVENTION')
    need(np.allclose(rates(300),(1e-4,1e-3)) and np.allclose(rates(TOTAL),(1e-6,1e-6)),'LR_TEST')
    need([decision(a) for a in ((.90,.1),(.88,.2),(.879,.87))]==['GO','GRAY','STOP'],'DECISION_TEST')
    P,Q=classes(b,m);inj,meas,angles=m.toy_geometry();cfg=dict(d_model=32,latents=12,heads=4,self_blocks=1,ff_mult=2,query_chunk=77)
    for old,new,x,xy in [(b.B2UNet(.25),P(.25),torch.randn(1,64,64),None),(m.MSFEIT(config=cfg,inj=inj,meas=meas,angles=angles),Q(config=cfg,inj=inj,meas=meas,angles=angles),torch.randn(1,208),torch.zeros(1,17,2))]:
        keys,n=load_body(new,old.state_dict());old.eval();new.eval()
        with torch.no_grad():
            a=old(x) if xy is None else old(x,xy);v,s=new(x) if xy is None else new(x,xy)
        need(torch.equal(a,v),'SYNTH_BODY_OUTPUT_PARITY');need(s.shape==v.shape and torch.isfinite(s).all().item(),'SUPPORT_SHAPE')
        new.train();v,s=new(x) if xy is None else new(x,xy);bb,dd=support_loss(s.reshape(1,-1),torch.zeros_like(s).reshape(1,-1));loss=v.square().mean()+bb+dd;loss.backward();need(torch.isfinite(loss).item() and all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in new.parameters()),'SYNTH_GRAD')
    print('PILOT_SELFTEST=PASS GT_D_MASK=1.0 EMPTY_DICE=1.0 BODY_OUTPUT_PARITY=PASS',flush=True)

def snapshots(root):
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(list((root/'msf').rglob('*'))+list((root/'lock').glob('*.json'))) if p.is_file()}

def val_ids(root,out):
    receipt=read(root/T2/'receipt.json');need(receipt['metrics']['epoch']==4,'T2_RECEIPT_EPOCH')
    path=check(root,T2+'/val_cases.csv',receipt['files']['val_cases.csv'])
    with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    need(len(rows)==6000,'T2_VAL_TOTAL');v={}
    for dom in ('F1','F2'):
        r=[x for x in rows if x['domain']==dom];ids=[int(x['source_index']) for x in r]
        frozen=[int(x) for x in (root/OLD/f'{dom}_val_indices.txt').read_text(encoding='ascii').splitlines()]
        need(len(ids)==len(set(ids))==2000 and ids==frozen and all(i%10==8 for i in ids),'T2_VAL_ID_PARITY '+dom)
        v[dom]={int(x['source_index']):x['case_id'] for x in r}
        put(out/f'{dom}_val_ids.txt','\n'.join(map(str,ids))+'\n')
        print(f'{dom}_VAL_IDS=2000 SHA256={sha(out/f"{dom}_val_ids.txt")}',flush=True)
    return v,sha(path)

class Cache(torch.utils.data.Dataset):
    def __init__(self,old,root,entries,split,sc,R,d):
        self.old=old;self.entries=entries;self.split=split;self.sc=sc;self.R=R;self.d=d
        self.refs=np.empty((len(entries),208),np.float64);self.objs=np.empty_like(self.refs);self.ys=np.empty((len(entries),3228),np.float32)
        ds=old['MSFTDataset'](root,entries,split,sc,seed=42,epoch=0,enable_aug=False,R=R)
        for i in sorted(range(len(entries)),key=lambda j:(entries[j]['source_path'],entries[j]['row'])):
            e,a,b,y,_=ds.clean_sample(i);self.refs[i]=a;self.objs[i]=b;self.ys[i]=y
        del ds
    def __len__(self):return len(self.entries)
    def __getitem__(self,i):
        e=self.entries[i];a=self.refs[i];b=self.objs[i];train=self.split=='train';dom=e['domain'];p=e['source_index']
        q=self.old['input_from_frames'](a,b,self.sc,train=train,seed=42,epoch=0,domain=dom,p=p,enable_aug=False,R=self.R)
        raw,desired,_=self.d.sample_noise(a,b,train=train,seed=42,epoch=0,source_tag=1 if dom=='F1' else 2,p=p)
        need(np.array_equal(q['v_raw_noisy'],raw) and np.array_equal(q['frame_snr_db'],desired) and not q['aug_applied'],'NOISE_PARITY')
        return dict(x=q['x'].astype(np.float32),z=q['z'],y=self.ys[i],case_id=e['case_id'],domain=dom,source_index=p,gain=q['gain'])

def init_model(root,b,m,t,method,device,make_optimizer=True):
    t.seed_everything(42);path,h=CK[method];check(root,path,h)
    ck=torch.load(root/path,map_location='cpu',weights_only=True);cfg=ck['model_config'];P,Q=classes(b,m)
    if method=='B2':
        need(ck['schema']=='P14_B2_RETRAIN_EPOCH_V1' and ck['epoch']==36 and cfg['method']=='B2','B2_ORIGINAL_SCHEMA')
        original=b.build_model(cfg);new=P(float(cfg['gn_std']))
        feature=torch.zeros(1,64,64,device=device)
    else:
        original,expected=t.make_model(root,'MSF')
        need(ck['schema']=='P14_R1R2_EPOCH_CKPT_V1' and ck['epoch']==19 and ck['variant']=='R1' and cfg==expected,'MSF_ORIGINAL_SCHEMA')
        new=Q(root=root,config=original.config);feature=torch.zeros(1,208,device=device)
    state=ck['model_state_dict'];original.load_state_dict(state,strict=True);missing,n=load_body(new,state)
    print(f'{method} CHECKPOINT_BODY_KEYS={n}/{n} MISSING_KEYS={json.dumps(missing)} UNEXPECTED_KEYS=[]',flush=True)
    new=new.to(device=device,dtype=torch.float32).eval();original=original.to(device=device,dtype=torch.float32).eval()
    with torch.inference_mode():
        a=original(feature);y,s=new(feature);err=float((a-y).abs().max().item())
        need(torch.equal(a,y) and torch.isfinite(s).all().item(),'ORIGINAL_IMAGE_FORWARD_PARITY')
    print(f'{method} ORIGINAL_BODY_FORWARD_MAXERR={err} PASS',flush=True);del ck,state,original,feature,a,y,s;torch.cuda.empty_cache()
    body=[p for k,p in new.named_parameters() if not k.startswith('support_head.')];head=list(new.support_head.parameters())
    need(len({id(x) for x in body+head})==len(list(new.parameters())),'PARAMETER_GROUPS')
    opt=torch.optim.AdamW([dict(params=body,lr=1e-4),dict(params=head,lr=1e-3)],betas=(.9,.999),weight_decay=.01) if make_optimizer else None
    return new,opt,dict(missing_keys=missing,body_keys=n,body_forward_maxerr=err,body_params=sum(p.numel() for p in body),support_params=sum(p.numel() for p in head))

def finite(xs,label):
    xs=list(xs);need(bool(xs) and all(x is not None for x in xs),label)
    groups=defaultdict(list)
    for x in xs:groups[x.device].append(torch.isfinite(x).all())
    need(all(bool(torch.stack(flags).all().item()) for flags in groups.values()),label)
def evaluate(model,method,projector,ds,device,disk,mask,roi):
    rows=[];model.eval();torch.cuda.synchronize();start=time.perf_counter()
    with torch.inference_mode():
        for batch in torch.utils.data.DataLoader(ds,batch_size=32,shuffle=False,num_workers=0):
            f=batch['x' if method=='B2' else 'z'].to(device)
            if method=='B2':f=projector(f)
            image,logits=model(f);finite([image,logits],'VAL_NONFINITE')
            support=(logits.sigmoid()>.5).cpu().numpy();im=image.cpu().numpy();targets=batch['y'].numpy()
            for i in range(len(im)):
                gt=np.zeros((64,64),np.float32);gt[disk]=targets[i]
                row=dict(method=method,domain=batch['domain'][i],case_id=batch['case_id'][i],source_index=int(batch['source_index'][i]),gain=float(batch['gain'][i]),**metrics(im[i],support[i],gt,disk,roi))
                need(all(math.isfinite(row[k]) for k in ('D_mask','D_imgB','D_half')),'VAL_METRIC_NONFINITE');rows.append(row)
    torch.cuda.synchronize();return rows,time.perf_counter()-start

def run_smoke(root,out,method,b,m,t,projector,train,vals,device,disk,norm):
    model,opt,info=init_model(root,b,m,t,method,device);mask=torch.from_numpy(disk).to(device);roi=eroded(disk)
    torch.cuda.reset_peak_memory_stats();model.train();steps=[];dig=hashlib.sha256();torch.cuda.synchronize();start=time.perf_counter()
    for step,batch in enumerate(torch.utils.data.DataLoader(train,batch_size=BATCH,shuffle=False,num_workers=0),1):
        need(step<=SMOKE_STEPS and len(batch['y'])==BATCH,'SMOKE_STEP_SCOPE');need(set(batch['domain'])=={'F1'},'TRAIN_SCOPE')
        lr=rates(step);opt.param_groups[0]['lr'],opt.param_groups[1]['lr']=lr;opt.zero_grad(set_to_none=True)
        sums={k:0. for k in ('total','image','bce','one_minus_softdice')}
        for first in range(0,BATCH,MICRO):
            sl=slice(first,first+MICRO);y=batch['y'][sl].to(device);f=batch['x' if method=='B2' else 'z'][sl].to(device)
            if method=='B2': f=projector(f)
            image,logits=model(f);p=loss_parts(image,logits,y,mask,['F1']*len(y),norm,t.branch_loss)
            finite(p.values(),'NONFINITE_LOSS');(p['total']*(MICRO/BATCH)).backward()
            for k in sums:sums[k]+=float(p[k].detach().item())*MICRO/BATCH
        finite((p.grad for p in model.parameters()),'MISSING_OR_NONFINITE_GRAD');opt.step();finite(model.parameters(),'NONFINITE_PARAMETER')
        finite((x for s in opt.state.values() for x in s.values() if torch.is_tensor(x)),'NONFINITE_OPTIMIZER')
        dig.update(batch['x'].numpy().tobytes());dig.update(batch['z'].numpy().tobytes());dig.update('|'.join(batch['case_id']).encode());dig.update(batch['y'].numpy().tobytes())
        steps.append(dict(method=method,step=step,n=BATCH,body_lr=lr[0],support_lr=lr[1],**sums))
        print(f'P-{method}S STEP={step}/20 LOSS={sums["total"]:.8g} IMAGE={sums["image"]:.8g} BCE={sums["bce"]:.8g} 1-SD={sums["one_minus_softdice"]:.8g}',flush=True)
    torch.cuda.synchronize();sec=time.perf_counter()-start;need(len(steps)==20,'SMOKE_STEPS');rows=[];vtime={};means={}
    for dom,ds in vals.items():
        rr,secs=evaluate(model,method,projector,ds,device,disk,mask,roi);need(len(rr)==VAL_PER_DOMAIN and all(r['domain']==dom for r in rr),'SMOKE_VAL_COUNT')
        rows+=rr;vtime[dom]=secs;means[dom]={k:float(np.mean([r[k] for r in rr])) for k in ('D_mask','D_imgB','D_half')}
        print(f'P-{method}S VAL={dom} N={len(rr)} '+json.dumps(means[dom]),flush=True)
    result=dict(method=method,steps=20,train_n=2560,val_n=100,train_seconds=sec,val_seconds=vtime,estimated_epoch_train_seconds=sec/20*STEPS,estimated_epoch_val_seconds=sum(vtime.values())*2000/VAL_PER_DOMAIN,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,input_digest=dig.hexdigest(),metrics=means,first_loss=steps[0]['total'],last_loss=steps[-1]['total'],**info)
    cwrite(out/f'{method}_smoke_steps.csv',steps);cwrite(out/f'{method}_smoke_val.csv',rows);jout(out/f'{method}_smoke.json',result)
    print('SMOKE_RESULT='+json.dumps(result,sort_keys=True),flush=True);del model,opt,mask;gc.collect();torch.cuda.empty_cache();return result

def main(root):
    root=root.resolve();need(root.name.lower()=='msf_eit','ROOT');out=root/'reports/_PILOT_S1';need(Path(__file__).resolve()==out/'pilot_runner.py','INSTALL_PATH');need(not (out/'smoke_started.json').exists(),'SMOKE_ALREADY_ATTEMPTED_STOP')
    check(root,'reports/DIRECTOR_SPEC_PILOT_S1.md',SPEC);check(root,'lock/lock_amendment_17.json',A17)
    for k,h in FIX.items():check(root,k,h);print(f'SHA256 {k}={h}',flush=True)
    eff,parents=runpy.run_path(str(root/CHAIN))['chain'](root);need(len(parents)==17 and parents['lock_amendment_17.json']==A17,'CHAIN17')
    for k,h in FIX.items():need(k not in eff or eff[k]==h,'LOCK_REGISTRY_CONFLICT '+k)
    for k,h in CK.values():need(eff.get(k)==h,'ORIGINAL_CHECKPOINT_NOT_LOCKED '+k)
    need(eff.get(T2+'/receipt.json')==FIX[T2+'/receipt.json'],'T2_RECEIPT_NOT_LOCKED')
    contract='results/P1_MSF_G/G2_freeze/contract.json';need(contract in eff,'G2_CONTRACT_MISSING');c=read(check(root,contract,eff[contract]));need(all(c['checkpoints'][k]==list(v) for k,v in CK.items()),'G2_CHECKPOINT_PARITY')
    gi=read(root/'results/P1_MSF_G/G1/identity.json');R=float(c['R_sim']);need(abs(R-float(gi['R_sim']))<1e-12 and gi['n_train']==160000,'GAIN_IDENTITY')
    before=snapshots(root);sys.path.insert(0,str(root))
    from msf import data as d,train as t,baselines as b,model_msf as m
    for mod in (d,t,b,m):need(Path(mod.__file__).resolve().parent==root/'msf','IMPORT_PATH')
    try:
        need(os.environ.get('CUDA_VISIBLE_DEVICES')==GPU,'GPU_UUID_ENV')
        gpu=subprocess.check_output(['nvidia-smi','-i',GPU,'--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip();print('GPU_INVENTORY='+gpu,flush=True)
        gparts=[x.strip() for x in gpu.split(',')];need(len(gparts)==5 and gparts[0]==GPU and int(gparts[3])<=512 and int(gparts[4])<=5,'GPU_NOT_IDLE')
        selftest(b,m);torch.set_num_threads(4);t.seed_everything(42)
        need(torch.cuda.is_available() and torch.cuda.device_count()==1,'CUDA_DEVICE')
        device=torch.device('cuda:0');need(torch.cuda.get_device_capability(device)==(5,2) and 'M6000' in torch.cuda.get_device_name(device),'GPU_TYPE')
        old=runpy.run_path(str(root/OLD/'train_msft.py'));norm=old['load_norm'](root);sc=d.load_scaler(root,'C50');need(sc['sha256']==FIX['scalers/V1_C_F1F2_50.npz'],'SCALER_ID');disk=d.disk_mask(root);need(np.array_equal(disk,b.disk_geometry()) and disk.sum()==3228,'DISK')
        jout(out/'smoke_started.json',dict(spec_sha256=SPEC,runner_sha256=sha(__file__),scope='SMOKE_ONLY',R_sim=R,steps_per_model=20,val_per_model=100,train_full=False))
        vals,vcsha=val_ids(root,out);inv={dom:old['inventory'](root,dom) for dom in ('F1','F2')}
        alltrain=inv['F1']['train'][:20000];need(len(alltrain)==20000 and all(e['source_index']%10<8 for e in alltrain),'F1_TRAIN_IDS');put(out/'F1_train_ids.txt','\n'.join(str(e['source_index']) for e in alltrain)+'\n');print('F1_TRAIN_IDS=20000 SHA256='+sha(out/'F1_train_ids.txt'),flush=True)
        ventries={dom:old['select_entries'](inv[dom]['val'],list(v)) for dom,v in vals.items()};need(all(e['case_id']==vals[dom][e['source_index']] for dom,es in ventries.items() for e in es),'T2_CASE_ID_PARITY')
        # Fixed smoke subset and order, common to both models; no outcome-based selection.
        idx=np.random.default_rng(42).permutation(20000)[:2560];tr=[alltrain[int(i)] for i in idx];va={dom:es[:VAL_PER_DOMAIN] for dom,es in ventries.items()}
        cwrite(out/'smoke_ids.csv',[dict(role='train' if e['split']=='train' else 'val',**e) for e in tr+va['F1']+va['F2']]);
        config=dict(seed=42,epochs=6,batch=128,microbatch=32,accumulation=4,steps_per_epoch=157,total_steps=942,warmup=300,body_lr=1e-4,support_lr=1e-3,min_lr=1e-6,optimizer='AdamW',betas=[.9,.999],weight_decay=.01,precision='FP32',train_n=20000,val_n={'F1':2000,'F2':2000},smoke_train_n=2560,smoke_val_n={'F1':50,'F2':50},R_sim=R,augmentation=False,loss='locked L_BRANCHNORM_V1 + full-disk BCE + 1 - per-case SoftDice(eps=1)',selection='F1 D_mask only; GO >=0.90, GRAY [0.88,0.90), STOP <0.88 for both; no gate evaluated in smoke',val_csv_sha256=vcsha,source_sha256=FIX,id_sha256={p.name:sha(p) for p in out.glob('*_ids.txt')})
        jout(out/'config.json',config);begin=time.perf_counter();train=Cache(old,root,tr,'train',sc,R,d);vds={dom:Cache(old,root,es,'val',sc,R,d) for dom,es in va.items()};cache_seconds=time.perf_counter()-begin
        proj=b.GNVoltageProjector(b.load_frozen_operator(root)).to(device).eval();results=[]
        for method in ('B2','MSF'):results.append(run_smoke(root,out,method,b,m,t,proj,train,vds,device,disk,norm))
        need(results[0]['input_digest']==results[1]['input_digest'],'INPUT_DIGEST_MISMATCH');need(before==snapshots(root),'FROZEN_FILES_CHANGED')
        report=['# PILOT S1 — Smoke-only execution','', 'Technical smoke PASS. Full six-epoch training not started. No pilot GO/GRAY/STOP decision from smoke metrics.','',f'Spec SHA-256: `{SPEC}`',f'Runner SHA-256: `{sha(__file__)}`',f'R_sim: {R:.16g}',f'T2 source validation CSV SHA-256: `{vcsha}`','', '## Inputs and fixed IDs','', '| File | SHA-256 |','|---|---|']
        report += [f'| `{k}` | `{h}` |' for k,h in FIX.items()]
        report += ['', '| ID file | N | SHA-256 |','|---|---:|---|']+[f'| {k} | {n} | `{sha(out/k)}` |' for k,n in [('F1_train_ids.txt',20000),('F1_val_ids.txt',2000),('F2_val_ids.txt',2000)]]
        report += ['', '## Smoke results','', '| Model | Body state keys | Missing keys | Support parameters | First loss | Last loss | Estimated train h/epoch | Estimated val h/epoch |','|---|---:|---|---:|---:|---:|---:|---:|']
        for r in results:report.append(f"| P-{r['method']}S | {r['body_keys']} | {', '.join(r['missing_keys'])} | {r['support_params']} | {r['first_loss']:.6f} | {r['last_loss']:.6f} | {r['estimated_epoch_train_seconds']/3600:.4f} | {r['estimated_epoch_val_seconds']/3600:.4f} |")
        report += ['', '| Model | Domain | N | D_mask | D_imgB | D_half |','|---|---|---:|---:|---:|---:|']
        for r in results:
            for dom,v in r['metrics'].items():report.append(f"| P-{r['method']}S | {dom} | 50 | {v['D_mask']:.6f} | {v['D_imgB']:.6f} | {v['D_half']:.6f} |")
        report += ['',f'Cache construction seconds: {cache_seconds:.3f}. Epoch estimates extrapolate 20 warmup steps to 157 steps and 50 validation cases per domain to 2,000; exclude checkpoint I/O and full cache setup.', 'All losses, gradients and parameters finite. Both initial image forwards identical to originals. Input digest parity PASS. GT D_mask self-test = 1.0 on intact synthetic support; both-empty Dice = 1.0. Real GT small components can be removed by required prediction cleanup, so GT oracle is not universally 1.0.','Training support loss uses disk ROI (3,228 pixels), per-case SoftDice then mean. ROI_m is only for D_mask and D_imgB. D_half is strict abs > 0.5 max on disk, with pilot both-empty rule 1.0.','B2 parallel 1x1 heads are equivalent to a two-channel last convolution; separate parameters preserve the original state keys and enable distinct LRs. Warmup linear from zero to peak LR at step 300, then cosine to 1e-6 at step 942. AdamW default betas (0.9, 0.999).','No new checkpoint saved. No full training, F1/F2 test samples, F2 train samples, F2W or real data used. Mixed-split compressed shards are read as containers; only selected train/val rows are used. Frozen msf/ and lock/ bytes unchanged.','', 'PILOT_S1_SMOKE=PASS','FULL_TRAINING=NO','STOP_FOR_DIRECTOR']
        put(out/'PILOT_S1_SMOKE.md','\n'.join(report)+'\n');jout(out/'smoke_result.json',dict(status='PASS',results=results,cache_seconds=cache_seconds,report_sha256=sha(out/'PILOT_S1_SMOKE.md'),full_training=False))
        print('PILOT_S1_SMOKE=PASS FULL_TRAINING=NO STOP_FOR_DIRECTOR',flush=True);print('REPORT_SHA256='+sha(out/'PILOT_S1_SMOKE.md'),flush=True)
    finally:
        need(before==snapshots(root),'MSF_OR_LOCK_CHANGED');print('MSF_AND_LOCK_UNCHANGED=PASS',flush=True)

# P0b: immutable baseline before optimization. Reusable by a later authorized P1.
SMOKE_SHA='faadfa9425bb6e987287a6ee964a83a14b0932e69884fbb96a99e907bcc9c8b6'
SMOKE_RESULT_SHA='d6b8c3ea8489c875939c247d80785813796502c6f5914ec72b8ea351ae8019be'
ID_SHA={'F1_train_ids.txt':'9e8917db39c3202dc3647ab77c6eedc3a67e8cd80229d019cd2500d2d9c1f879','F1_val_ids.txt':FIX[OLD+'/F1_val_indices.txt'],'F2_val_ids.txt':FIX[OLD+'/F2_val_indices.txt']}
REF={('B2','F1'):(.88,.56),('B2','F2'):(.69,.47),('MSF','F1'):(.84,.53),('MSF','F2'):(.79,.49)}

def epoch0(root,method,b,m,t,projector,vals,device,disk):
    model,opt,info=init_model(root,b,m,t,method,device,make_optimizer=False)
    need(opt is None,'EPOCH0_OPTIMIZER_CREATED')
    before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    roi=eroded(disk);mask=torch.from_numpy(disk).to(device);rows=[];summary=[]
    for dom in ('F1','F2'):
        ds=vals[dom];need(len(ds)==2000 and ds.split=='val','EPOCH0_SCOPE')
        rr,secs=evaluate(model,method,projector,ds,device,disk,mask,roi)
        need(len(rr)==2000 and all(r['domain']==dom and r['source_index']%10==8 for r in rr),'EPOCH0_COUNT')
        for r in rr:
            r['D_mask']='';r['epoch']=0;r['optimizer_steps']=0
        rows.extend(rr)
        a,h=(float(np.mean([r[k] for r in rr])) for k in ('D_imgB','D_half'))
        ra,rh=REF[method,dom]
        q=dict(epoch=0,method=method,domain=dom,n=len(rr),optimizer_steps=0,D_mask='',D_imgB=a,D_half=h,reference_D_imgB=ra,reference_D_half=rh,delta_D_imgB=a-ra,delta_D_half=h-rh,val_seconds=secs)
        summary.append(q);print('EPOCH0_METRICS='+json.dumps(q),flush=True)
    need(all(torch.equal(v.detach().cpu(),before[k]) for k,v in model.state_dict().items()),'EPOCH0_STATE_CHANGED')
    need(not model.training and all(p.grad is None for p in model.parameters()),'EPOCH0_TRAIN_STATE')
    print(method+' EPOCH0_STATE_UNCHANGED=PASS OPTIMIZER_STEPS=0',flush=True)
    del before,model;gc.collect();torch.cuda.empty_cache();return rows,summary

def trigger(rows):
    r=next(r for r in rows if r['method']=='B2' and r['domain']=='F2')
    return any(abs(float(r[k]))>.08+1e-12 for k in ('delta_D_imgB','delta_D_half'))

def maxerr(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    need(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),'AUDIT_ARRAY')
    return float(np.max(np.abs(a-b)))

def b2_audit(root,out,b,m,t,d,ds,sc,R,disk,eff,device):
    # Exact G2a reference helpers on five fixed F2 VAL cases, not test.
    need(len(ds)==2000 and ds.split=='val','AUDIT_SCOPE')
    keys=['results/P1_MSF_G/G2_freeze/runner.py','results/P1_MSF_G/G1/runner.py','results/P1_MSF_R/R0/input_v1r.py']
    for k in keys:
        need(k in eff,'AUDIT_NOT_LOCKED '+k);check(root,k,eff[k]);print('AUDIT_SOURCE_SHA '+k+'='+eff[k],flush=True)
    contract=read(root/'results/P1_MSF_G/G2_freeze/contract.json');need(eff[keys[0]]==contract['runner_sha256'],'G2A_RUNNER_PARITY')
    u=runpy.run_path(str(root/keys[2]));g1=runpy.run_path(str(root/keys[1]));g1['selftest']()
    inds=list(range(5));raw=[];nr=[];px=[];pg=[];rawdiff=[];nrdiff=[];gt=[]
    for i in inds:
        e=ds.entries[i];need(e['domain']=='F2' and e['split']=='val' and e['source_index']%10==8,'AUDIT_F2_VAL_ONLY')
        # Read original source row independently of cache.
        p=check(root,e['source_path'],e['source_sha256'])
        with np.load(p,allow_pickle=False) as z:
            j=e['row'];need(str(z['split'][j])=='val' and int(z['source_index'][j])==e['source_index'] and str(z['case_id'][j])==e['case_id'],'AUDIT_ID')
            a=np.asarray(z['v_ref'][j],np.float64);o=np.asarray(z['v_obj'][j],np.float64);y=z['L64'][j].copy()
        need(np.array_equal(a,ds.refs[i]) and np.array_equal(o,ds.objs[i]) and np.array_equal(y[disk],ds.ys[i]),'AUDIT_CACHE_PARITY')
        _,rr,nn,des=u['noisy_ratio'](a,o,train=False,seed=42,epoch=0,source_tag=2,p=e['source_index'])
        q=ds.old['input_from_frames'](ds.refs[i],ds.objs[i],sc,train=False,seed=42,epoch=0,domain='F2',p=e['source_index'],enable_aug=False,R=R)
        need(np.array_equal(des,[50.,50.]),'AUDIT_NOISE_50')
        raw.append(rr);nr.append(nn);px.append(ds[i]['x']);pg.append(q['gain']);rawdiff.append(maxerr(rr,q['v_raw_noisy']));nrdiff.append(maxerr(nn,q['v_ref']));gt.append(y)
    gg,gx=g1['gain'](np.stack(raw),np.stack(nr),R);gx=gx.astype(np.float32);px=np.stack(px)
    op=b.load_frozen_operator(root);cp=b.GNVoltageProjector(op).eval();gp=b.GNVoltageProjector(op).to(device).eval()
    ck=torch.load(root/CK['B2'][0],map_location='cpu',weights_only=True);cfg=ck['model_config'];ref=b.build_model(cfg).eval();ref.load_state_dict(ck['model_state_dict'],strict=True)
    pilot,_,_=init_model(root,b,m,t,'B2',torch.device('cpu'),make_optimizer=False)
    scale=float(ref.gn_std);need(scale==float(pilot.gn_std) and scale==float(torch.tensor(cfg['gn_std'],dtype=torch.float32)),'AUDIT_GN_STD')
    capture={}
    def hook(name):
        def capture_input(mod,args):capture[name]=args[0].detach().cpu().numpy().copy()
        return capture_input
    hr=ref.down[0].register_forward_pre_hook(hook('reference'));hp=pilot.down[0].register_forward_pre_hook(hook('pilot_cpu'))
    with torch.inference_mode():
        rg=cp(torch.from_numpy(gx));pp=cp(torch.from_numpy(px));ry=ref(rg).numpy();py=pilot(pp)[0].numpy()
    hr.remove();hp.remove();rg=rg.numpy();pp=pp.numpy()
    # Compare real evaluation device on its normal first batch of 32, not just 5.
    pilot=pilot.to(device).eval();hg=pilot.down[0].register_forward_pre_hook(hook('pilot_gpu'))
    batch=np.stack([ds[i]['x'] for i in range(32)])
    with torch.inference_mode():
        gpu_gn=gp(torch.from_numpy(batch).to(device));gpu_y=pilot(gpu_gn)[0][:5].cpu().numpy();gpu_gn=gpu_gn[:5].cpu().numpy()
    hg.remove()
    # Independent MATLAB-column-major R mapping, check physical orientation.
    idx=op.idx_matlab_1based-1;ind=[]
    for x in gx:
        flat=np.zeros(4096,np.float64);flat[idx]=op.R@x.astype(np.float64);ind.append(flat.reshape(64,64,order='F'))
    ind=np.stack(ind);rows=[]
    for i,eidx in enumerate(inds):
        e=ds.entries[eidx]
        row=dict(case_id=e['case_id'],source_index=e['source_index'],source_sha256=e['source_sha256'],reference_gain=float(gg[i]),pilot_gain=float(pg[i]),gn_std=scale,raw_noise_max_abs=rawdiff[i],noisy_ref_max_abs=nrdiff[i],calibrated_voltage_max_abs=maxerr(gx[i],px[i]),gn_cpu_max_abs=maxerr(rg[i],pp[i]),gn_cpu_vs_independent_matlab_max_abs=maxerr(rg[i],ind[i]),gn_cpu_vs_independent_matlab_rel_l2=float(np.linalg.norm(rg[i]-ind[i])/max(np.linalg.norm(ind[i]),1e-30)),normalized_input_cpu_max_abs=maxerr(capture['reference'][i],capture['pilot_cpu'][i]),output_cpu_max_abs=maxerr(ry[i],py[i]),gn_gpu_vs_reference_max_abs=maxerr(gpu_gn[i],rg[i]),normalized_input_gpu_vs_reference_max_abs=maxerr(capture['pilot_gpu'][i],capture['reference'][i]),output_gpu_vs_reference_max_abs=maxerr(gpu_y[i],ry[i]))
        rows.append(row);print('B2_F2_AUDIT='+json.dumps(row),flush=True)
    cwrite(out/'P0b_B2_F2_parity.csv',rows)
    np.savez_compressed(out/'P0b_B2_F2_parity_images.npz',case_ids=np.array([r['case_id'] for r in rows]),reference_gn=rg,pilot_cpu_gn=pp,pilot_gpu_gn=gpu_gn,reference_output=ry,pilot_cpu_output=py,pilot_gpu_output=gpu_y,reference_normalized=capture['reference'],pilot_cpu_normalized=capture['pilot_cpu'],pilot_gpu_normalized=capture['pilot_gpu'][:5],gt=np.stack(gt),disk=disk)
    maxima={k:max(r[k] for r in rows) for k in rows[0] if 'max_abs' in k or 'rel_l2' in k}
    print('B2_F2_AUDIT_MAXIMA='+json.dumps(maxima),flush=True)
    return maxima

def p0b_main(root):
    root=root.resolve();out=root/'reports/_PILOT_S1';need(root.name.lower()=='msf_eit' and Path(__file__).resolve()==out/'pilot_runner.py','INSTALL_PATH')
    check(root,'reports/DIRECTOR_SPEC_PILOT_S1.md',SPEC);check(root,'lock/lock_amendment_17.json',A17)
    for k,h in FIX.items():check(root,k,h)
    check(root,'reports/_PILOT_S1/pilot_runner_smoke_original.py',SMOKE_SHA)
    check(root,'reports/_PILOT_S1/smoke_result.json',SMOKE_RESULT_SHA)
    for k,h in ID_SHA.items():check(root,'reports/_PILOT_S1/'+k,h)
    need(read(out/'smoke_result.json')['status']=='PASS','SMOKE_NOT_PASS')
    for k in ('metrics.csv','P0b_started.json','P0b_val_cases.csv','P0b_result.json','P0b_report.md','P0b_B2_F2_parity.csv','P0b_B2_F2_parity_images.npz','P0b_smoke_matched.csv'):need(not (out/k).exists(),'P0B_OUTPUT_EXISTS '+k)
    eff,parents=runpy.run_path(str(root/CHAIN))['chain'](root);need(len(parents)==17 and parents['lock_amendment_17.json']==A17,'CHAIN17')
    for k,h in FIX.items():need(k not in eff or eff[k]==h,'LOCK_REGISTRY_CONFLICT '+k)
    for k,h in CK.values():need(eff.get(k)==h,'ORIGINAL_CHECKPOINT_NOT_LOCKED')
    contract='results/P1_MSF_G/G2_freeze/contract.json';need(contract in eff,'G2_CONTRACT_MISSING');c=read(check(root,contract,eff[contract]));need(all(c['checkpoints'][k]==list(v) for k,v in CK.items()),'G2_CHECKPOINT_PARITY');R=float(c['R_sim']);need(abs(R-float(read(root/'results/P1_MSF_G/G1/identity.json')['R_sim']))<1e-12,'GAIN_IDENTITY')
    before=snapshots(root);protected={p.name:sha(p) for p in out.iterdir() if p.is_file()};sys.path.insert(0,str(root))
    from msf import data as d,train as t,baselines as b,model_msf as m
    try:
        for mod in (d,t,b,m):need(Path(mod.__file__).resolve().parent==root/'msf','IMPORT_PATH')
        need(os.environ.get('CUDA_VISIBLE_DEVICES')==GPU,'GPU_UUID_ENV');gpu=subprocess.check_output(['nvidia-smi','-i',GPU,'--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip();print('GPU_INVENTORY='+gpu,flush=True);gparts=[x.strip() for x in gpu.split(',')];need(len(gparts)==5 and gparts[0]==GPU and int(gparts[3])<=512 and int(gparts[4])<=5,'GPU_NOT_IDLE')
        torch.set_num_threads(4);t.seed_everything(42);need(torch.cuda.is_available() and torch.cuda.device_count()==1,'CUDA_DEVICE');device=torch.device('cuda:0');need(torch.cuda.get_device_capability(device)==(5,2) and 'M6000' in torch.cuda.get_device_name(device),'GPU_TYPE')
        old=runpy.run_path(str(root/OLD/'train_msft.py'));sc=d.load_scaler(root,'C50');need(sc['sha256']==FIX['scalers/V1_C_F1F2_50.npz'],'SCALER_ID');disk=d.disk_mask(root);need(np.array_equal(disk,b.disk_geometry()) and disk.sum()==3228,'DISK')
        receipt=read(root/T2/'receipt.json');vc=check(root,T2+'/val_cases.csv',receipt['files']['val_cases.csv']);need(eff.get(T2+'/receipt.json')==FIX[T2+'/receipt.json'],'T2_RECEIPT_NOT_LOCKED')
        with vc.open(encoding='utf-8-sig',newline='') as f:vr=list(csv.DictReader(f))
        need(len(vr)==6000,'T2_VAL_TOTAL');ventries={}
        for dom in ('F1','F2'):
            ids=[int(x) for x in (out/f'{dom}_val_ids.txt').read_text().splitlines()];dr=[r for r in vr if r['domain']==dom];need(len(ids)==len(set(ids))==2000 and ids==[int(r['source_index']) for r in dr] and all(i%10==8 for i in ids),'VAL_ID_PARITY')
            inv=old['inventory'](root,dom);es=old['select_entries'](inv['val'],ids);need([e['case_id'] for e in es]==[r['case_id'] for r in dr],'VAL_CASE_PARITY');ventries[dom]=es;del inv
        jout(out/'P0b_started.json',dict(runner_sha256=sha(__file__),scope='EPOCH0_VAL_ONLY',optimizer_steps=0,reference= {m+'_'+d:list(v) for (m,d),v in REF.items()},deviation_limit=.08))
        vals={dom:Cache(old,root,es,'val',sc,R,d) for dom,es in ventries.items()};proj=b.GNVoltageProjector(b.load_frozen_operator(root)).to(device).eval();rows=[];summary=[]
        for method in ('B2','MSF'):
            rr,ss=epoch0(root,method,b,m,t,proj,vals,device,disk);rows+=rr;summary+=ss
        need(len(rows)==8000 and len(summary)==4,'EPOCH0_TOTAL');cwrite(out/'metrics.csv',summary);cwrite(out/'P0b_val_cases.csv',rows)
        # Same-case pre/post-smoke comparison: no extra inference, read locked-by-log CSVs.
        lookup={(r['method'],r['domain'],r['case_id']):r for r in rows};matched=[]
        for method,h in [('B2','d490b8e75217cf55a4db4d41428186a071f7ec35f837c096a93bd2f0fcf9b347'),('MSF','3fa22f7d55e59c12591e4235fe4cb36e47097f513ce1bb763573a67d92fbd1f6')]:
            sp=check(root,'reports/_PILOT_S1/'+method+'_smoke_val.csv',h)
            with sp.open(encoding='utf-8-sig',newline='') as f:sr=list(csv.DictReader(f))
            need(len(sr)==100 and len({(r['domain'],r['case_id']) for r in sr})==100,'SMOKE_MATCH_COUNT')
            for dom in ('F1','F2'):
                dr=[r for r in sr if r['domain']==dom];need(len(dr)==50,'SMOKE_MATCH_DOMAIN')
                aa=[lookup[method,dom,r['case_id']] for r in dr];need(all(int(a['source_index'])==int(b0['source_index']) and abs(float(a['gain'])-float(b0['gain']))<1e-12 for a,b0 in zip(aa,dr)),'SMOKE_MATCH_INPUT')
                for k in ('D_imgB','D_half'):
                    pre=float(np.mean([a[k] for a in aa]));post=float(np.mean([float(r[k]) for r in dr]));q=dict(method=method,domain=dom,n=50,metric=k,epoch0=pre,smoke_step20=post,delta=post-pre);matched.append(q);print('MATCHED_SMOKE='+json.dumps(q),flush=True)
        cwrite(out/'P0b_smoke_matched.csv',matched)
        bad=trigger(summary);audit=None
        print('B2_F2_DEVIATION_EXCEEDS_0.08='+str(bad).upper(),flush=True)
        if bad:audit=b2_audit(root,out,b,m,t,d,vals['F2'],sc,R,disk,eff,device)
        label='A_BASELINE_MISMATCH_REQUIRES_REVIEW' if bad else 'B_TRAINING_ASSOCIATED_CHANGE_CONSISTENT'
        need(before==snapshots(root) and all(sha(out/k)==h for k,h in protected.items()),'PROTECTED_CHANGED')
        report=['# PILOT S1 P0b — Epoch 0','',f'Runner SHA-256: `{sha(__file__)}`','No optimizer created or stepped. Original checkpoints, fixed val lists and smoke artifacts preserved. D_mask intentionally blank at epoch 0.','', '| Model | Domain | N | D_imgB | D_half | Delta imgB vs test reference | Delta half vs test reference |','|---|---|---:|---:|---:|---:|---:|']
        for r in summary:report.append(f"| P-{r['method']}S | {r['domain']} | {r['n']} | {r['D_imgB']:.9f} | {r['D_half']:.9f} | {r['delta_D_imgB']:+.9f} | {r['delta_D_half']:+.9f} |")
        report+=['',f'Operational disposition: {label}. Both B2 F2 endpoints checked; absolute deviation > 0.08 triggers audit.', 'Approximate reference values originate from a different test population. A mismatch alone does not establish an input-path defect. A match is consistent with training-associated change, not proof; smoke used only 50 F2 val cases. F2 is not a model selection endpoint.']
        report+=['','## Same-case smoke comparison (50 per domain)','| Model | Domain | Metric | Epoch 0 | Step 20 | Delta |','|---|---|---|---:|---:|---:|']
        for r in matched:report.append(f"| {r['method']} | {r['domain']} | {r['metric']} | {r['epoch0']:.9f} | {r['smoke_step20']:.9f} | {r['delta']:+.9f} |")
        if audit is not None:report+=['','Five fixed F2 validation cases, first five in source-index order. G2a reference reconstructed with original R0 noise helper, G1 gain, frozen operator and original B2 CPU model. Pilot compared on CPU and GPU; independent MATLAB column-major GN mapping also checked. No test inference.','', '```json',json.dumps(audit,indent=2),'```']
        report+=['','P1=HOLD','STOP_FOR_DIRECTOR'];put(out/'P0b_report.md','\n'.join(report)+'\n');jout(out/'P0b_result.json',dict(status='COMPLETE',disposition=label,trigger=bad,summary=summary,matched_smoke=matched,audit=audit,optimizer_steps=0,full_training=False,runner_sha256=sha(__file__),metrics_sha256=sha(out/'metrics.csv'),case_csv_sha256=sha(out/'P0b_val_cases.csv'),report_sha256=sha(out/'P0b_report.md')))
        print('P0B_COMPLETE '+label+' OPTIMIZER_STEPS=0 P1=HOLD STOP_FOR_DIRECTOR',flush=True)
    finally:
        need(before==snapshots(root) and all(sha(out/k)==h for k,h in protected.items()),'PROTECTED_CHANGED');print('MSF_LOCK_AND_SMOKE_UNCHANGED=PASS',flush=True)

if __name__=='__main__':
    need(len(sys.argv)==3 and sys.argv[1]=='--epoch0','USAGE: pilot_runner.py --epoch0 ROOT; P1 NOT AUTHORIZED')
    p0b_main(Path(sys.argv[2]))

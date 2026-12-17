"""PILOT S1 smoke-only executor. No full-run entry point; no writes to msf/ or lock/."""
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

def init_model(root,b,m,t,method,device):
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
    opt=torch.optim.AdamW([dict(params=body,lr=1e-4),dict(params=head,lr=1e-3)],betas=(.9,.999),weight_decay=.01)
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

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--selftest':
        sys.path.insert(0,str(Path(sys.argv[2]).resolve()));from msf import baselines as b,model_msf as m;selftest(b,m)
    else:
        need(len(sys.argv)==2,'USAGE: pilot_runner.py ROOT (SMOKE ONLY)');main(Path(sys.argv[1]))

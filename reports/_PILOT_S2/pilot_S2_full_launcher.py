"""Authorized S2 full: immutable smoke runner functions; val-only report sweep."""
from __future__ import annotations
import os,sys,csv,json,hashlib,time,runpy,copy,gc,subprocess,math
from pathlib import Path
from collections import defaultdict
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
import numpy as np
import torch
RUNNER='1c8949dc33679e272788b704def51e6458e3cd35d77ae7206fc3e94a29888579'
REG='65653bbdcc5c399aa1ad17a3d1b884c8c3ff9b3461e7bee475d3479eec85b169'
CONFIG='f1efd53f1d58125f96b803c9a595805ad92fc35551ceaa272d1c1400ac34405d'
SMOKE='a10f9024f865a2ac7fa366709a8e563b45fcf318b457b97972b02ce98509d458'
REVIEW='reports/DIRECTOR_REVIEW_PILOT_S2_SMOKE.md'
MET=('D_mask','D_imgB','D_half'); LOSS=('total','image','bce','one_minus_softdice'); DOM=('F1','F2'); METHODS=('B2','MSF'); SNRS=(40,50,60,70)
BINS=('<0.05','[0.05,0.18)','[0.18,0.40)','[0.40,1)','>=1')
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1048576),b''):h.update(x)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def check(p,h):
    p=Path(p);need(p.is_file() and not p.is_symlink() and sha(p)==h,'SHA_FAIL '+str(p));return p
def put(p,s):
    with Path(p).open('x',encoding='utf-8',newline='\n') as f:f.write(s)
def jout(p,d):put(p,json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
def cwrite(p,rs):
    need(bool(rs),'EMPTY_CSV '+str(p))
    with Path(p).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]),lineterminator='\n');w.writeheader();w.writerows(rs)
def orders(n=160000):
    rng=np.random.default_rng(42);return [rng.permutation(n) for _ in range(20)]
def contrast_bin(x):
    need(math.isfinite(x) and x>=0,'CONTRAST_VALUE');return BINS[int(np.searchsorted([.05,.18,.40,1.],x,side='right'))]
def boot(d):
    d=np.asarray(d,np.float64);n=len(d)
    if not n:return dict(n=0,mean_delta='',ci_low='',ci_high='')
    need(np.isfinite(d).all(),'BOOT_NONFINITE');rng=np.random.default_rng(42);a=[]
    for start in range(0,10000,256):
        a.extend(d[rng.integers(0,n,size=(min(256,10000-start),n))].mean(axis=1))
    lo,hi=np.quantile(a,[.025,.975]);return dict(n=n,mean_delta=float(d.mean()),ci_low=float(lo),ci_high=float(hi))
def pair(a,b,metric):
    # MSF minus B2, exact membership and same gain/noise when available.
    def key(x):return (x['domain'],x['case_id'],int(x['source_index']))
    aa={key(x):x for x in a};bb={key(x):x for x in b};need(len(aa)==len(a)==len(b)==len(bb) and set(aa)==set(bb),'PAIRED_MEMBERSHIP')
    need(all(abs(float(aa[k]['gain'])-float(bb[k]['gain']))<1e-12 for k in aa),'PAIRED_GAIN')
    return boot([float(bb[k][metric])-float(aa[k][metric]) for k in sorted(aa)])
def classify(r,b2,msf,f2,lo):
    v=r['decision'](b2,msf,f2,lo);return 'LIMITED' if v=='UNSPECIFIED_DIRECTOR_REVIEW' else v
def nominal_noise(a,b,domain,p,snr):
    # Same independent N(0,1) reference/object arrays at every SNR and for both models.
    # offset uniquely identifies domain + source_index; separate from primary noisy view.
    seed=42+int(p)+(100000 if domain=='F2' else 0)
    rng=np.random.default_rng(seed);eps=rng.standard_normal((2,208));scale=10.**(-snr/20.)
    nr=a+eps[0]*np.sqrt(np.mean(a*a))*scale;no=b+eps[1]*np.sqrt(np.mean(b*b))*scale
    return no-nr,nr,seed
class Sweep(torch.utils.data.Dataset):
    def __init__(self,base,snr):self.base=base;self.snr=snr;self.view='noisy'
    def __len__(self):return len(self.base)
    def __getitem__(self,i):
        s=self.base;e=s.entries[i];dom=e['domain'];p=e['source_index'];raw,nr,seed=nominal_noise(s.refs[i],s.objs[i],dom,p,self.snr)
        q=s.old['calibrated_input'](raw,nr,s.sc,train=False,seed=42,epoch=0,domain=dom,p=p,enable_aug=False,R=s.R)
        return dict(x=q['x'].astype(np.float32),z=q['z'],y=s.ys[i],case_id=e['case_id'],domain=dom,source_index=p,gain=q['gain'],frame_snr_db=np.array([self.snr,self.snr],np.float64))
def meta_val(root,ve):
    group=defaultdict(list);out={}
    for es in ve.values():
        for e in es:group[e['source_path']].append(e)
    for rel,es in group.items():
        check(root/rel,es[0]['source_sha256']);dom=es[0]['domain']
        with np.load(root/rel,allow_pickle=False) as z:
            n=z['N_active' if dom=='F1' else 'inc_n'];rat=z['cond_ratio_objects' if dom=='F1' else 'inc_k'];bone=None if dom=='F1' else z['bone_present'];ids=z['case_id'].astype(str);ix=z['source_index'];sp=z['split'].astype(str)
            for e in es:
                j=e['row'];p=e['source_index'];need(sp[j]=='val' and int(ix[j])==p and ids[j]==e['case_id'],'META_ID');k=int(n[j]);need(float(n[j])==k and 1<=k<=(4 if dom=='F1' else 5),'META_COUNT')
                # F2 dispersion k is the nominal relative two-frame inclusion factor,
                # not absolute reference conductivity. Static bone separate, not a k object.
                v=np.asarray(rat[j][:k],np.float64);need(len(v)==k and np.isfinite(v).all() and (v>0).all(),'META_RATIO')
                # Use stored nominal ratios, converted to float64; no rounding or threshold adjustment.
                c=float(np.min(np.abs(v-1.)));cb=contrast_bin(c)
                out[(dom,e['case_id'])]=dict(domain=dom,case_id=e['case_id'],source_index=p,inc_n=k,bone_present='NA' if bone is None else ('yes' if bool(bone[j]) else 'no'),min_abs_contrast=c,contrast_bin=cb,active_ratios=json.dumps(v.tolist()),source_sha256=e['source_sha256'])
    need(len(out)==4000,'META_TOTAL');return out
def table(rs,cols):
    def fmt(v):return f'{v:.9f}' if isinstance(v,float) else str(v)
    return ['| '+' | '.join(cols)+' |','|'+ '|'.join(['---']*len(cols))+'|']+['| '+' | '.join(fmt(x.get(k,'')) for k in cols)+' |' for x in rs]
def selftest():
    oo=orders();need(len(oo)==20 and all(np.array_equal(np.sort(x),np.arange(160000)) for x in oo),'ORDER');need(np.array_equal(oo[0][:2560],np.random.default_rng(42).permutation(160000)[:2560]),'SMOKE_ORDER')
    need([contrast_bin(v) for v in [0,.05,.18,.4,1]]==list(BINS),'BINS');q=boot([.2]*10);need(abs(q['ci_low']-.2)<1e-12 and abs(q['ci_high']-.2)<1e-12 and boot([])['n']==0,'BOOT')
    a=np.ones(208);b=2*a;_,nr,s=nominal_noise(a,b,'F1',8,40);_,nr2,s2=nominal_noise(a,b,'F1',8,60);need(s==s2==50 and np.allclose((nr-a)/10,nr2-a) and nominal_noise(a,b,'F2',8,40)[2]!=s,'NOISE')
    need(pair([],[],'D_mask')['n']==0,'EMPTY_PAIR');a=[dict(domain='F1',case_id='a',source_index=8,gain=1.,D_mask=.6)];b0=[dict(domain='F1',case_id='a',source_index=8,gain=1.,D_mask=.7)];need(abs(pair(a,b0,'D_mask')['mean_delta']-.1)<1e-12,'PAIRED_SIGN');print('S2_FULL_SELFTEST=PASS',flush=True)
def main(root):
    start_all=time.perf_counter();root=root.resolve();base=root/'reports/_PILOT_S2';full=base/'full';report=root/'reports/PILOT_S2_report.md'
    need(root.name.lower()=='msf_eit' and not full.exists() and not report.exists(),'FULL_OUTPUT_EXISTS_OR_ROOT');runner=check(base/'pilot_runner.py',RUNNER)
    rev=root/REVIEW;need(rev.is_file() and not rev.is_symlink(),'DIRECTOR_REVIEW_MISSING');review=rev.read_text(encoding='utf-8-sig');need(bool(review.strip()),'REVIEW_EMPTY');review_sha=sha(rev);print('DIRECTOR_REVIEW_SHA256='+review_sha+'\n=== DIRECTOR REVIEW SOURCE ===\n'+review+'\n=== END DIRECTOR REVIEW SOURCE ===',flush=True)
    registry=read(check(base/'output_sha256.json',REG));need(all(Path(k).name==k for k in registry),'SMOKE_REGISTRY_PATH')
    for k,h in registry.items():check(base/k,h)
    cfg=read(check(base/'config.json',CONFIG));smoke=read(check(base/'smoke_result.json',SMOKE));need(smoke['status']=='PASS' and smoke['input_digest_parity'] and not smoke['full_training'] and all(x==0 for x in smoke['gate_deviations'].values()),'SMOKE_GATE')
    r=runpy.run_path(str(runner));need([r[k] for k in ('EPOCHS','BATCH','MICRO','STEPS','TOTAL','WARMUP')]==[20,128,32,1250,25000,500],'RUNNER_CONSTANTS')
    need(all(cfg[k]==v for k,v in dict(seed=42,epochs=20,batch=128,microbatch=32,steps_per_epoch=1250,total_steps=25000,warmup=500,body_lr=1e-4,support_lr=1e-3,min_lr=1e-6,optimizer='AdamW',betas=[.9,.999],weight_decay=.01,precision='FP32',train_counts={'F1':80000,'F2':80000},val_counts={'F1':2000,'F2':2000},views=['noisy','clean'],nominal_val_frame_snr_db=[50,50],augmentation=False).items()),'CONFIG')
    for k,h in r['FIX'].items():check(root/k,h)
    check(root/'reports/DIRECTOR_SPEC_PILOT_S1.md',r['SPEC']);check(root/'lock/lock_amendment_17.json',r['A17']);check(root/r['REVIEW'],cfg['review_sha256']);check(root/'reports/_PILOT_S1/pilot_runner.py',r['S1_SHA']);check(root/'reports/_PILOT_S1/P0b_result.json',r['P0B_SHA'])
    eff,parents=runpy.run_path(str(root/r['CHAIN']))['chain'](root);need(len(parents)==17 and parents['lock_amendment_17.json']==r['A17'],'CHAIN17')
    for k,h in r['FIX'].items():need(k not in eff or eff[k]==h,'LOCK_CONFLICT '+k)
    for k,h in r['CK'].values():need(eff.get(k)==h,'CHECKPOINT_LOCK')
    cp='results/P1_MSF_G/G2_freeze/contract.json';contract=read(check(root/cp,eff[cp]));R=float(contract['R_sim']);need(R==cfg['R_sim'] and all(contract['checkpoints'][k]==list(v) for k,v in r['CK'].items()),'GAIN_CK_CONTRACT')
    protected={p.name:sha(p) for p in base.iterdir() if p.is_file()};before=r['s2_snapshot'](root)
    sys.path.insert(0,str(root));from msf import data as d,train as t,baselines as b,model_msf as m
    try:
        for mod in (d,t,b,m):need(Path(mod.__file__).resolve().parent==root/'msf','IMPORT_PATH')
        gpu=r['GPU'];need(os.environ.get('CUDA_VISIBLE_DEVICES')==gpu,'GPU_ENV');g=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip();gg=[x.strip() for x in g.split(',')];need(len(gg)==5 and gg[0]==gpu and int(gg[3])<=512 and int(gg[4])<=5,'GPU_NOT_IDLE');print('GPU_INVENTORY='+g,flush=True)
        r['selftest'](b,m);torch.set_num_threads(4);t.seed_everything(42);need(torch.cuda.is_available() and torch.cuda.device_count()==1,'CUDA');device=torch.device('cuda:0');need(torch.cuda.get_device_capability(device)==(5,2) and 'M6000' in torch.cuda.get_device_name(device),'GPU_TYPE')
        old=runpy.run_path(str(root/r['OLD']/'train_msft.py'));norm=old['load_norm'](root);sc=d.load_scaler(root,'C50');need(sc['sha256']==r['FIX']['scalers/V1_C_F1F2_50.npz'],'SCALER');disk=d.disk_mask(root);need(np.array_equal(disk,b.disk_geometry()) and disk.sum()==3228,'DISK');mask=torch.from_numpy(disk).to(device);roi=r['eroded'](disk)
        ids={k:[int(x) for x in check(base/k,h).read_text().splitlines()] for k,h in cfg['id_sha256'].items()};rec=read(root/r['T2']/'receipt.json');need(eff.get(r['T2']+'/receipt.json')==r['FIX'][r['T2']+'/receipt.json'],'T2_RECEIPT');vr=rows(check(root/r['T2']/'val_cases.csv',rec['files']['val_cases.csv']));need(len(vr)==6000,'T2_VAL_COUNT')
        inv={dom:old['inventory'](root,dom) for dom in DOM};tr=[];ve={}
        for dom in DOM:
            es=inv[dom]['train'];need([e['source_index'] for e in es]==ids[f'{dom}_train_ids.txt']==[i for i in range(1,100001) if i%10<8],'TRAIN_ID_PARITY');tr+=es
            ii=ids[f'{dom}_val_ids.txt'];dr=[x for x in vr if x['domain']==dom];need(len(ii)==len(set(ii))==2000 and ii==[int(x['source_index']) for x in dr] and all(i%10==8 for i in ii),'VAL_ID_PARITY');ve[dom]=old['select_entries'](inv[dom]['val'],ii);need([e['case_id'] for e in ve[dom]]==[x['case_id'] for x in dr],'VAL_CASE_PARITY')
        need(len(tr)==160000 and len({(e['domain'],e['source_index']) for e in tr})==160000,'TRAIN_UNIQUE');del inv;meta=meta_val(root,ve)
        oo=orders();sm_ids=rows(base/'smoke_ids.csv');need([(e['domain'],e['case_id'],int(e['source_index'])) for e in sm_ids if e['role']=='train']==[(tr[i]['domain'],tr[i]['case_id'],tr[i]['source_index']) for i in oo[0][:2560]],'SMOKE_ORDER_PARITY')
        full.mkdir();jout(full/'started.json',dict(runner_sha256=RUNNER,launcher_sha256=sha(__file__),config_sha256=CONFIG,smoke_registry_sha256=REG,review_sha256=review_sha,epoch_order='successive default_rng(42) permutations; zero-based noise epoch',selection='equal mean noisy F1/F2 D_mask, epochs 1..20, earliest tie',decision_gap='LIMITED',sweep_seed='42 + source_index + 100000*I(F2); shared standardized noise across SNR and methods',contrast='F1 cond_ratio_objects; F2 inc_k; static bone excluded from k minimum; <0.05 reported separately',device=g,torch=torch.__version__))
        cwrite(full/'val_metadata.csv',list(meta.values()));print('CACHE_START',flush=True);ts=time.perf_counter();train=r['Cache'](old,root,tr,'train',sc,R,d);vals={}
        for dom in DOM:
            x=r['Cache'](old,root,ve[dom],'val',sc,R,d);y=copy.copy(x);y.view='clean';vals[dom+'_noisy']=x;vals[dom+'_clean']=y
        cache_seconds=time.perf_counter()-ts;print(f'CACHE_COMPLETE seconds={cache_seconds:.3f}',flush=True);proj=b.GNVoltageProjector(b.load_frozen_operator(root)).to(device).eval();summary=[];best={};digs={};times={};base_metrics=rows(base/'metrics.csv')
        def evaluate_epoch(model,method,ep,step,loss):
            allrows=[];esum=[]
            for key,ds in vals.items():
                rr,sec=r['evaluate'](model,method,proj,ds,device,disk,mask,roi);need(len(rr)==2000 and [x['source_index'] for x in rr]==ids[f'{key[:2]}_val_ids.txt'],'VAL_COUNT_ORDER')
                for x in rr:x.update(epoch=ep,optimizer_steps=step)
                q=dict(epoch=ep,method=method,domain=key[:2],view=ds.view,n=2000,optimizer_steps=step,**{k:float(np.mean([x[k] for x in rr])) for k in MET},**{'train_'+k:('' if loss is None else loss[k]) for k in LOSS},val_seconds=sec);allrows+=rr;esum.append(q);print('EPOCH_METRICS='+json.dumps(q),flush=True)
            if ep==0:
                prev=rows(base/f'{method}_epoch0_cases.csv');need(len(prev)==len(allrows)==8000,'EPOCH0_COUNT')
                for a,z in zip(prev,allrows):need(all(str(a[k])==str(z[k]) for k in ('domain','view','case_id','source_index')) and all(abs(float(a[k])-z[k])<1e-12 for k in (*MET,'gain')),'EPOCH0_CASE_PARITY')
                print(method+'_EPOCH0_PARITY=PASS',flush=True)
            cwrite(full/f'{method}_epoch_{ep:02d}_val.csv',allrows);return esum
        for method in METHODS:
            if method=='MSF':need(read(full/'B2_complete.json')['epochs']==20,'B2_NOT_COMPLETE')
            st=time.perf_counter();print('FULL_START='+method,flush=True);model,opt,info=r['init_model'](root,b,m,t,method,device);initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};summary+=evaluate_epoch(model,method,0,0,None);need(all(torch.equal(v.detach().cpu(),initial[k]) for k,v in model.state_dict().items()),'EPOCH0_STATE');del initial;step=0;best_score=-1.;method_digs=[]
            for ep,order in enumerate(oo,1):
                model.train();train.epoch=ep-1;loader=torch.utils.data.DataLoader(torch.utils.data.Subset(train,order.tolist()),batch_size=128,shuffle=False,num_workers=0);dig=hashlib.sha256();seen=[];step_rows=[];total={k:0. for k in LOSS};torch.cuda.synchronize();ts=time.perf_counter()
                for batch in loader:
                    step+=1;need(len(batch['y'])==128 and set(batch['domain'])<=set(DOM),'TRAIN_BATCH');lr=r['rates'](step);opt.param_groups[0]['lr'],opt.param_groups[1]['lr']=lr;opt.zero_grad(set_to_none=True);sums={k:0. for k in LOSS}
                    for first in range(0,128,32):
                        sl=slice(first,first+32);y=batch['y'][sl].to(device);f=batch['x' if method=='B2' else 'z'][sl].to(device);f=proj(f) if method=='B2' else f;im,z=model(f);parts=r['loss_parts'](im,z,y,mask,list(batch['domain'][sl]),norm,t.branch_loss);r['finite'](parts.values(),f'NONFINITE_LOSS {method} ep={ep} step={step} micro={first//32}');(parts['total']*.25).backward()
                        for k in LOSS:sums[k]+=float(parts[k].detach().item())*.25
                    r['finite']((p.grad for p in model.parameters()),f'NONFINITE_GRAD {method} ep={ep} step={step}');opt.step();r['finite'](model.parameters(),'NONFINITE_PARAMETER');r['finite']((x for s in opt.state.values() for x in s.values() if torch.is_tensor(x)),'NONFINITE_OPTIMIZER');r['finite']((v for v in model.buffers() if torch.is_floating_point(v)),'NONFINITE_BUFFER')
                    for k in LOSS:total[k]+=sums[k]*128
                    seen+=list(zip(batch['domain'],batch['source_index'].tolist()));dig.update(batch['x'].numpy().tobytes());dig.update(batch['z'].numpy().tobytes());dig.update('|'.join(batch['case_id']).encode());dig.update(batch['y'].numpy().tobytes());step_rows.append(dict(epoch=ep,step=step,n=128,body_lr=lr[0],support_lr=lr[1],**sums))
                    if len(step_rows)%100==0 or len(step_rows)==1250:print(f'{method} EPOCH={ep}/20 STEP={len(step_rows)}/1250 GLOBAL_STEP={step} LOSS={sums["total"]:.8g}',flush=True)
                    if ep==1 and len(step_rows)==20:need(dig.hexdigest()==next(x['input_digest'] for x in smoke['results'] if x['method']==method),'SMOKE_INPUT_DIGEST')
                torch.cuda.synchronize();train_sec=time.perf_counter()-ts;need(step==ep*1250 and len(step_rows)==1250 and seen==[(tr[i]['domain'],tr[i]['source_index']) for i in order],'EPOCH_COVERAGE');digest=dig.hexdigest();method_digs.append(digest)
                if method=='MSF':need(digest==digs['B2'][ep-1],'INPUT_DIGEST_MISMATCH')
                loss={k:total[k]/160000 for k in LOSS};esum=evaluate_epoch(model,method,ep,step,loss);summary+=esum;score=float(np.mean([q['D_mask'] for q in esum if q['view']=='noisy']));stem=f'{method}_epoch_{ep:02d}';cp=full/(stem+'.pt');need(not cp.exists(),'CK_EXISTS');torch.save(dict(method=method,epoch=ep,global_step=step,model_state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer_state_dict=opt.state_dict(),runner_sha256=RUNNER,config_sha256=CONFIG),cp);cwrite(full/(stem+'_steps.csv'),step_rows);h=sha(cp);jout(full/(stem+'_receipt.json'),dict(epoch=ep,steps=step,train_n=160000,train_seconds=train_sec,input_digest=digest,score=score,summary=esum,files={p.name:sha(p) for p in (cp,full/(stem+'_steps.csv'),full/(stem+'_val.csv'))}));
                if score>best_score:best_score=score;best[method]=dict(epoch=ep,score=score,checkpoint=cp.name,sha256=h,metrics=esum)
                print(f'{method}_EPOCH_COMPLETE={ep}/20 SCORE={score:.9f} CHECKPOINT_SHA256={h} INPUT_DIGEST={digest}',flush=True)
            need(step==25000 and len(method_digs)==20,'TRAIN_COMPLETE');digs[method]=method_digs;times[method]=time.perf_counter()-st;jout(full/f'{method}_complete.json',dict(epochs=20,steps=step,best=best[method],input_digests=method_digs,seconds=times[method],**info));print(f'FULL_COMPLETE={method} EPOCHS=20 STEPS=25000',flush=True);del model,opt;gc.collect();torch.cuda.empty_cache()
        need(len(summary)==168 and digs['B2']==digs['MSF'],'FULL_COUNTS');cwrite(full/'metrics.csv',summary)
        # Independent selection audit from all committed receipts, not sweep outputs.
        for method in METHODS:
            candidates=[]
            for ep in range(1,21):
                stem=f'{method}_epoch_{ep:02d}';receipt=read(full/(stem+'_receipt.json'));need(receipt['epoch']==ep and receipt['steps']==ep*1250 and receipt['train_n']==160000 and receipt['input_digest']==digs[method][ep-1],'RECEIPT_IDENTITY')
                for name,h in receipt['files'].items():check(full/name,h)
                q=receipt['summary'];need(len(q)==4 and {(x['domain'],x['view']) for x in q}=={(dom,view) for dom in DOM for view in ('noisy','clean')},'RECEIPT_VIEWS')
                score=float(np.mean([x['D_mask'] for x in q if x['view']=='noisy']));need(score==receipt['score'],'RECEIPT_SCORE');candidates.append((score,ep))
            score,ep=max(candidates,key=lambda x:(x[0],-x[1]));need(ep==best[method]['epoch'] and score==best[method]['score'],'SELECTION_REPRODUCTION')
        print('ALL_40_EPOCH_RECEIPTS_AND_SELECTION=PASS',flush=True)
        def selected_rows(method):
            z=best[method];stem=f'{method}_epoch_{z["epoch"]:02d}';rec=read(full/(stem+'_receipt.json'));return rows(check(full/(stem+'_val.csv'),rec['files'][stem+'_val.csv']))
        sr={k:selected_rows(k) for k in METHODS};pb=[]
        for dom in DOM:
            for metric in MET:
                a,b0=([x for x in sr[k] if x['domain']==dom and x['view']=='noisy'] for k in METHODS);pb.append(dict(domain=dom,metric=metric,**pair(a,b0,metric)))
        cwrite(full/'primary_paired_bootstrap.csv',pb)
        def val(method,dom,view):return next(q['D_mask'] for q in best[method]['metrics'] if q['domain']==dom and q['view']==view)
        b1,m1,m2=val('B2','F1','noisy'),val('MSF','F1','noisy'),val('MSF','F2','noisy');lo=next(q['ci_low'] for q in pb if q['domain']=='F2' and q['metric']=='D_mask');decision=classify(r,b1,m1,m2,lo)
        frozen=dict(best=best,decision=decision,criteria=dict(B2_F1=b1,B2_F2=val('B2','F2','noisy'),MSF_F1=m1,MSF_F2=m2,F1_difference=m1-b1,F2_ci_lower=lo,noninferiority=m1>=b1-.01,F2_superiority=lo>0,F1_floor=m1>=.92,F2_floor=m2>=.85),clean_F1={k:dict(D_mask=val(k,'F1','clean'),target_095=val(k,'F1','clean')>=.95) for k in METHODS},bootstrap=pb,selection='epochs 1..20, equal F1/F2 noisy D_mask, earliest tie',sweep_used_for_selection=False);jout(full/'selection_frozen.json',frozen);freeze_sha=sha(full/'selection_frozen.json');print('SELECTION_FROZEN='+json.dumps(frozen),flush=True)
        # F2 selected noisy strata, no further model selection.
        strata=[]
        for k in METHODS:
            a=[x for x in sr[k] if x['domain']=='F2' and x['view']=='noisy']
            for field,levels in [('bone_present',['yes','no']),('inc_n',list(range(1,6)))]:
                for lv in levels:
                    ss=[x for x in a if meta[('F2',x['case_id'])][field]==lv];strata.append(dict(method=k,field=field,level=lv,n=len(ss),**{m0:float(np.mean([float(x[m0]) for x in ss])) if ss else '' for m0 in MET}))
        cwrite(full/'F2_strata.csv',strata)
        # One-time noise sweep authorization barrier. Primary choice sealed before any sweep forward.
        for k in METHODS:check(full/best[k]['checkpoint'],best[k]['sha256'])
        jout(full/'sweep_started.json',dict(selection_sha256=freeze_sha,snrs=list(SNRS),scope='VAL_ONLY_REPORT_ONLY_ONCE'));sweep_ts=time.perf_counter();sweep={}
        for method in METHODS:
            model,_,_=r['init_model'](root,b,m,t,method,device,make_optimizer=False);z=best[method];ck=torch.load(check(full/z['checkpoint'],z['sha256']),map_location='cpu',weights_only=True);need(ck['method']==method and ck['epoch']==z['epoch'] and ck['runner_sha256']==RUNNER and ck['config_sha256']==CONFIG,'SELECTED_CK_SCHEMA');model.load_state_dict(ck['model_state_dict'],strict=True);del ck;model.eval();before_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};out=[]
            for snr in SNRS:
                for dom in DOM:
                    rr,sec=r['evaluate'](model,method,proj,Sweep(vals[dom+'_noisy'],snr),device,disk,mask,roi);need(len(rr)==2000 and [x['source_index'] for x in rr]==ids[f'{dom}_val_ids.txt'],'SWEEP_SCOPE')
                    for x in rr:x.update(snr_db=snr,noise_seed=42+x['source_index']+(100000 if dom=='F2' else 0),contrast_bin=meta[(dom,x['case_id'])]['contrast_bin'],min_abs_contrast=meta[(dom,x['case_id'])]['min_abs_contrast'],epoch=z['epoch'])
                    out+=rr;print(f'SWEEP_COMPLETE {method} {dom} SNR={snr} N={len(rr)} seconds={sec:.3f}',flush=True)
            need(len(out)==16000 and all(torch.equal(v.detach().cpu(),before_state[k]) for k,v in model.state_dict().items()),'SWEEP_STATE');cwrite(full/f'{method}_noise_sweep_cases.csv',out);sweep[method]=out;del model,before_state;gc.collect();torch.cuda.empty_cache()
        sweep_sum=[];sweep_ci=[]
        for dom in DOM:
            for snr in SNRS:
                for cb in ('all',*BINS):
                    aa={k:[x for x in sweep[k] if x['domain']==dom and x['snr_db']==snr and (cb=='all' or x['contrast_bin']==cb)] for k in METHODS}
                    for metric in MET:
                        a,b0=(aa[k] for k in METHODS);q=pair(a,b0,metric);sweep_ci.append(dict(domain=dom,snr_db=snr,contrast_bin=cb,metric=metric,**q));sweep_sum.append(dict(domain=dom,snr_db=snr,contrast_bin=cb,metric=metric,n=len(a),B2=float(np.mean([x[metric] for x in a])) if a else '',MSF=float(np.mean([x[metric] for x in b0])) if b0 else '',**{k:q[k] for k in ('mean_delta','ci_low','ci_high')}))
                need(sum(x['n'] for x in sweep_sum if x['domain']==dom and x['snr_db']==snr and x['contrast_bin']!='all' and x['metric']=='D_mask')==2000,'SWEEP_BIN_PARTITION')
        cwrite(full/'noise_sweep_summary.csv',sweep_sum);cwrite(full/'noise_sweep_paired_bootstrap.csv',sweep_ci);check(full/'selection_frozen.json',freeze_sha);sweep_seconds=time.perf_counter()-sweep_ts
        need(before==r['s2_snapshot'](root) and all(sha(base/k)==h for k,h in protected.items()) and sha(rev)==review_sha,'PROTECTED_CHANGED')
        result=dict(status='DONE',decision=decision,selection_sha256=freeze_sha,best=best,criteria=frozen['criteria'],clean_F1=frozen['clean_F1'],epochs_per_model=20,steps_per_model=25000,input_digest_parity=True,cache_seconds=cache_seconds,method_seconds=times,sweep_seconds=sweep_seconds,elapsed_seconds=time.perf_counter()-start_all,test_inference=False,real_data_read=False,sweep_report_only=True);jout(full/'result.json',result)
        reg={p.relative_to(root).as_posix():sha(p) for p in sorted(full.rglob('*')) if p.is_file()};reg[runner.relative_to(root).as_posix()]=RUNNER;reg[Path(__file__).resolve().relative_to(root).as_posix()]=sha(__file__);reg[REVIEW]=review_sha
        lines=['# PILOT S2 full report','','Simulation validation feasibility study. Immutable S2-0 runner; original checkpoints; 20 epochs sequential B2 then MSF. No test/real data inference. Epoch 0 random support is descriptive. All 20 training input digests matched. Selection and decision frozen before report-only sweep.','', '## Epoch trajectory']+table(summary,['method','epoch','domain','view','n',*MET,'train_total','val_seconds'])+['','## Selection and decision',f'Decision: **{decision}**',json.dumps(frozen['criteria'],sort_keys=True),f'Selection SHA256: {freeze_sha}', 'Clean F1 target 0.95: '+json.dumps(frozen['clean_F1']), '']+table([dict(method=k,epoch=z['epoch'],score=z['score'],sha256=z['sha256']) for k,z in best.items()],['method','epoch','score','sha256'])+['','## Primary paired bootstrap (MSF minus B2; 10,000 case resamples; seed 42; percentile 95% CI)']+table(pb,['domain','metric','n','mean_delta','ci_low','ci_high'])+['','## F2 selected noisy strata']+table(strata,['method','field','level','n',*MET])+['','## Noise sweep (report only)','Nominal frame SNR 40/50/60/70 dB on both frames; shared standard Gaussian draws across methods and SNR levels, independent reference/object vectors. Seed = 42 + source_index + 100000 for F2. Sweep 50 dB uses different noise draws than primary 50 dB; not used for decisions. F1 contrast = min |cond_ratio_objects-1|; F2 = min |inc_k-1| (relative dispersion), static bone not a k object. Below 0.05 reported separately including k=1. Empty bins NA. Bootstrap is paired by scene within each domain/SNR/bin, nominal percentile CI, no multiplicity correction.']+table(sweep_sum,['domain','snr_db','contrast_bin','metric','n','B2','MSF','mean_delta','ci_low','ci_high'])+['','## Runtime',json.dumps({k:result[k] for k in ('cache_seconds','method_seconds','sweep_seconds','elapsed_seconds')}),'','## SHA256']+table([dict(file=k,sha256=v) for k,v in sorted(reg.items())],['file','sha256'])+['','Report and closed execution log hashed externally, no self-referential digest.','PILOT_S2_FULL=DONE','STOP_FOR_DIRECTOR'];put(report,'\n'.join(lines)+'\n');reg[report.relative_to(root).as_posix()]=sha(report);jout(full/'output_sha256.json',reg);print('REPORT_SHA256='+sha(report),flush=True);print('PILOT_DECISION='+decision,flush=True);print('PILOT_S2_FULL=DONE\nSTOP_FOR_DIRECTOR',flush=True)
    finally:
        need(before==r['s2_snapshot'](root) and all(sha(base/k)==h for k,h in protected.items()) and sha(rev)==review_sha,'PROTECTED_CHANGED');print('MSF_LOCK_S1_S2_SMOKE_UNCHANGED=PASS',flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--selftest']:selftest()
    else:
        try:
            need(len(sys.argv)==3 and sys.argv[1]=='--authorized-full','USAGE --authorized-full ROOT');selftest();main(Path(sys.argv[2]))
        except BaseException as exc:
            print('PILOT_S2_FULL=FAILED_OR_INCOMPLETE ERROR='+repr(exc)+'\nAUTOMATIC_RETRY=NO\nSTOP_FOR_DIRECTOR',flush=True);raise

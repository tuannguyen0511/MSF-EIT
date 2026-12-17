"""Director-authorized S3 FULL orchestration; frozen HF2 scientific functions only."""
from __future__ import annotations
import os,sys,json,csv,hashlib,math,runpy,time,traceback,subprocess,gc,shutil
from pathlib import Path
from decimal import Decimal as D
from collections import Counter
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
BASE='reports/_PILOT_S3'; HF2=BASE+'/S3_1_HF2'; SMOKE=BASE+'/SMOKE'; OUT=BASE+'/FULL'; S2='reports/_PILOT_S2'; REPORT='reports/PILOT_S3_report.md'; REVIEW='reports/DIRECTOR_REVIEW_PILOT_S3_SMOKE.md'
RUNNER_SHA='7b5f791feffcab670a1dc1cf3428b130c09795a0fba20528a987f0aac52a6ba1'
CONFIG_SHA='f5dbdedb4f550fc1860c305c6c59b1a90fb240f6ac39ceeccf793ee98e76488e'
SMOKE_SHA='c2c48fd42ed05d4629362600f6e3983ddc5339b539f674590f4e5c183105faa9'
GPU='GPU-f5e070d7-a2ce-f28d-0514-1fce2f53d002'
SELECTED={'B2':(19,'eb46a9ad66c680d86d32deff8431fd475490b0babbabc12dbd3f3a9c55835c78'),'MSF':(20,'6269bdeb4a6cfb505d4e6a738a5364b5578ead00bdb4b3198bc2fe6fb4a66348')}
DOM=('F1','F2'); MET=('D_mask','D_imgB','D_half'); ARMS=('B0-rows','B2-zero','B2-FA','MSF-intact','MSF-FA'); FA=('B2-FA','MSF-FA'); FIXED=('B0-rows','B2-zero','MSF-intact')
PIN={HF2+'/pilot_s3_1_hf2.py':RUNNER_SHA,HF2+'/config.json':CONFIG_SHA,SMOKE+'/pilot_s3_smoke_launcher.py':SMOKE_SHA,SMOKE+'/output_sha256.json':'ce9951ad3d251f0cfa525f6ac353f1b1414875890bd6eddd3495f5db6e21b9dc',SMOKE+'/final_receipt.json':'db3fc737fcd3ae16520c1d03776b38463aa77efac07671d0d77c0199aa36ae1b',SMOKE+'/SMOKE_execution.log':'ac6d608cd5855682f1755db1becb4e3a0129cc77035799e148979d1ea96dc7c6','reports/PILOT_S3_SMOKE.md':'4188c88362de61fa2d0c134dacf0c8ab040d26ec1fe35c1409aaccf55b32a711','reports/PILOT_S2_report.md':'6ac6b47f7cdcd5c5d05182b5abeeb9092a5fbeaaf9e61fd498c8d66e75680270',S2+'/full/output_sha256.json':'0011216bb827012500d99d9014d242d96250bc46077fce2331f14fd1e03033ab',S2+'/full/final_receipt.json':'3f4de6a95ded640c3fead48462f0f8827ebad61fabfe215e8f430fe3dcf7aa13',S2+'/full/selection_frozen.json':'bbbec0b8959305a950f8bc4f180ef1ee4c13d506b5ab4668a6d387615be44efc',S2+'/full/result.json':'32ce66917dd9e07a14970048642c9e0bd70e309a8c3a27fd602a096bf6a36ce5','reports/DIRECTOR_SPEC_PILOT_S3.md':'2a54584f6082bee9ae0c1005658a4a178b8f935d3e6795a0a66e9f936bf0ce88','reports/DIRECTOR_REVIEW_PILOT_S3_1_CONVENTIONS.md':'f5c9afbbba0389e567ead10d0ecd928a1788de049f1b7cf3b099c771e3435628','reports/DIRECTOR_REVIEW_PILOT_S3_1_COMPLETE.md':'553a5f99e2ecff3fdab2b0518000e8c55dc20f2cb4046f337b717655f43b80b5'}
for method,(ep,h) in SELECTED.items():PIN[S2+f'/full/{method}_epoch_{ep:02d}.pt']=h

def need(ok,msg):
    if not bool(ok):raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()
def check(p,h):
    p=Path(p);need(p.is_file() and not p.is_symlink() and sha(p)==h,'SHA_FAIL '+str(p));return p
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,s):
    with Path(p).open('x',encoding='utf-8',newline='\n') as f:f.write(s)
def js(p,o):put(p,json.dumps(o,indent=2,sort_keys=True,allow_nan=False)+'\n')
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def cwrite(p,rr):
    need(bool(rr),'EMPTY_CSV '+str(p))
    with Path(p).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n');w.writeheader();w.writerows(rr)
def table(rr):
    if not rr:return ['Not completed.']
    keys=list(rr[0]);return ['| '+' | '.join(keys)+' |','|'+'|'.join(['---']*len(keys))+'|']+['| '+' | '.join(str(z.get(k,'')) for k in keys)+' |' for z in rr]
def key(e):return e['domain'],int(e['source_index']),e['case_id']
def valid_registry(root,reg):
    need(isinstance(reg,dict) and bool(reg),'EMPTY_REGISTRY')
    for p,h in reg.items():
        q=(root/p).resolve();need(root in q.parents,'REGISTRY_PATH '+p);check(q,h)

def audit_eval(rr,entries,pairs,fi,arm,ep):
    """Exact membership, ordered fault IDs, nominal SNR, finite bounded scores."""
    need(len(rr)==len(entries)*25,'EVAL_ROW_COUNT '+arm)
    n=0
    for e in entries:
        k=key(e);expected=list(range(17))+list(pairs[k]);need(len(set(expected))==25,'EXPECTED_FAULTS')
        for fid in expected:
            z=rr[n];n+=1
            need(z['arm']==arm and int(z['epoch'])==ep and key(z)==k and int(z['fault_id'])==fid,'EVAL_ID_ORDER '+arm+' '+str(n))
            need(int(z['fault_count'])==len(fi.sets[fid]) and int(z['n_active'])==int((~fi.bad[fid]).sum()),'EVAL_MASK')
            need(all(math.isfinite(float(z[m])) and 0<=float(z[m])<=1 for m in MET) and math.isfinite(float(z['gain'])) and float(z['gain'])>0 and float(z['frame_snr_ref_db'])==float(z['frame_snr_obj_db'])==50.,'EVAL_VALUE')
            if arm=='B0-rows':need(float(z['D_mask'])==float(z['D_imgB']),'B0_METRIC')
    return n

def audit_train(path,entries,order,ep,s,expected_faults,smoke_prefix=None):
    """Streaming exact sample-order/fault check against frozen RNG, no second training."""
    n=len(order);batch=s['BATCH'];need(n==s['N'] and n%batch==0 and len(expected_faults)==n,'TRAIN_AUDIT_N');count=Counter();h=hashlib.sha256();loss=0.;steps=0;first=last=None;minloss=float('inf');maxloss=-float('inf')
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);i=0
        for z in reader:
            need(i<n,'TRAIN_EXTRA_ROW');e=entries[int(order[i])];g=(ep-1)*n+i;step=g//batch+1;k=int(z['fault_id']);lr=s['rates'](step)
            need(key(z)==key(e) and int(z['epoch'])==ep and int(z['step'])==step and int(z['global_sample_index'])==g and k==int(expected_faults[i]),'TRAIN_ID_FAULT '+str(g))
            need(float(z['body_lr'])==lr[0] and float(z['head_lr'])==lr[1],'TRAIN_LR')
            v=[float(z[m]) for m in ('loss','image','bce','one_minus_softdice')];snr=[float(z[m]) for m in ('snr_ref_db','snr_obj_db')];need(all(math.isfinite(x) for x in v+snr) and all(40<=x<=70 for x in snr),'TRAIN_NONFINITE_OR_SNR')
            sig=(key(z),g,k,*snr)
            if ep==1 and smoke_prefix is not None and i<len(smoke_prefix):need(sig==smoke_prefix[i],'SMOKE_PREFIX_DRAW')
            h.update(repr(sig).encode()+b'\n');count[0 if k==0 else 1 if k<17 else 2]+=1
            if i%batch==0:
                steps+=1;loss+=v[0];first=v[0] if first is None else first;last=v[0];minloss=min(minloss,v[0]);maxloss=max(maxloss,v[0]);batchloss=v
            else:need(v==batchloss,'STEP_LOSS_REPEAT')
            i+=1
    need(i==n and steps==n//batch,'TRAIN_ROW_COUNT');return dict(epoch=ep,rows=i,steps=steps,none=count[0],single=count[1],double=count[2],draw_audit_sha256=h.hexdigest(),mean_loss=loss/steps,first_loss=first,last_loss=last,min_loss=minloss,max_loss=maxloss)

def gate_details(res,decision):
    m0,m1,b,s2=map(lambda x:D(str(x)),(res['M0'],res['M1'],res['Bbest1'],res['S2_MSF_F1']));lo=D(str(res['F1_delta_CI']['ci_low']));f2=D(str(res['F2_delta_CI']['mean_delta']));gap=m1-b
    a=m1>=m0-D('.03');bpass=gap>=D('.03') and lo>0;c=m0>=s2-D('.01');fs=f2>0;stop=gap<D('.01') or lo<=0
    label='STOP' if stop else 'GO' if a and bpass and c and fs else 'GRAY';need(label==res['label']==decision(float(m1),float(m0),float(b),float(lo),float(s2),float(f2)),'DECISION_RECHECK')
    return dict(M0_minus_M1=float(m0-m1),M1_minus_Bbest1=float(gap),F1_paired_mean_delta=res['F1_delta_CI']['mean_delta'],F1_ci95_low=float(lo),F1_ci95_high=res['F1_delta_CI']['ci_high'],a=bool(a),b=bool(bpass),c=bool(c),F2_sign=bool(fs),F2_delta=float(f2),STOP_precedence=bool(stop),label=label)

def main(root):
    root=root.resolve();out=root/OUT;report=root/REPORT
    need(root.name.lower()=='msf_eit' and Path(__file__).resolve().parent==out and not report.exists() and not (out/'started.json').exists(),'INSTALL_OR_PREVIOUS_ATTEMPT')
    start=time.perf_counter();stages=[];prior={};prot=None;p0=None;best={};digests={};epoch_rows=[];train_audits=[];runtime=[];summary=[];ci=[];curves=[];drops=[];res=None;gates=None;binding={};gpu_used=False;train_started=False;ok=False
    def note(stage,**kw):
        stages.append(dict(stage=stage,status='PASS',**kw));print(stage+'=PASS '+json.dumps(kw,allow_nan=False),flush=True)
    try:
        for p,h in PIN.items():check(root/p,h)
        # Full authorization is separate; do not alter the SMOKE_ONLY frozen config.
        release=read(out/'DIRECTOR_FULL_RELEASE.json');need(release==dict(schema='PILOT_S3_FULL_RELEASE',authorized_scope='FULL',full_execution_authorized=True,runner_sha256=RUNNER_SHA,config_sha256=CONFIG_SHA,smoke_report_sha256=PIN['reports/PILOT_S3_SMOKE.md'],selected={m:dict(epoch=e,sha256=h) for m,(e,h) in SELECTED.items()},no_tuning=True,test_inference=False,real_data=False),'FULL_RELEASE')
        for p in (REVIEW,'reports/DIRECTOR_SPEC_PILOT_S3.md','reports/DIRECTOR_REVIEW_PILOT_S3_1_CONVENTIONS.md'):
            q=root/p;need(q.is_file() and not q.is_symlink(),'DIRECTOR_FILE_MISSING '+p);text=q.read_text(encoding='utf-8-sig');need(bool(text.strip()),'DIRECTOR_FILE_EMPTY '+p);prior[q]=sha(q);print('=== '+p+' SHA256='+sha(q)+' ===\n'+text,flush=True)
        sm=runpy.run_path(str(root/SMOKE/'pilot_s3_smoke_launcher.py'))
        for p,h in sm['FIX'].items():check(root/p,h)
        cfg=read(root/HF2/'config.json');need(cfg['runner_sha256']==RUNNER_SHA and cfg['execution_authorized'] is True and cfg['authorized_scope']=='SMOKE_ONLY' and cfg['full_execution_authorized'] is False and not cfg['blockers'],'FROZEN_CONFIG_SCOPE')
        for k,v in dict(seed=42,epochs=8,steps_per_epoch=1250,total_steps=10000,batch=128,microbatch=32,warmup=300,body_lr=1e-4,head_lr=1e-3,min_lr=1e-6,optimizer='AdamW',weight_decay=.01,betas=[.9,.999],precision='FP32',B0_support_rule='abs_image_gt_0.05',test_split=False,real_data=False,fault_probabilities=[.5,.3,.2],val_fault_counts=[1,16,8],training_order=list(FA),fixed_eval_once=list(FIXED),bootstrap=dict(n=10000,seed=42,unit='case',ci='paired percentile 95%')).items():need(cfg[k]==v,'CONFIG '+k)
        for p,h in cfg['source_sha256'].items():check(root/p,h)
        hf2reg=read(root/HF2/'output_sha256.json');need(len(hf2reg)==12,'HF2_REG_COUNT');valid_registry(root,hf2reg)
        smreg=read(root/SMOKE/'output_sha256.json');need(len(smreg)==28,'SMOKE_REG_COUNT');valid_registry(root,smreg)
        smr=read(root/SMOKE/'result.json');smreceipt=read(root/SMOKE/'final_receipt.json');need(smr['status']=='PASS' and not smr['full_training'] and not smr['weights_saved'] and not smr['real_data'] and not smr['test_inference'] and smreceipt['status']=='PASS' and smreceipt['verified_output_count']==28 and smreceipt['output_registry_sha256']==PIN[SMOKE+'/output_sha256.json'] and smreceipt['closed_log_sha256']==PIN[SMOKE+'/SMOKE_execution.log'],'SMOKE_SCOPE')
        need(len(smr['epoch0'])==12 and all(z['delta']==z['case_maxerr']==0 and z['status']=='PASS' for z in smr['epoch0']),'SMOKE_PARITY');need(all(z['status']=='PASS' for z in smr['stages']),'SMOKE_STAGES')
        s=runpy.run_path(str(root/HF2/'pilot_s3_1_hf2.py'));import numpy as np,torch
        need([s[k] for k in ('EPOCHS','N','BATCH','MICRO','STEPS','TOTAL','WARMUP')]==[8,160000,128,32,1250,10000,300],'LOCKED_CONSTANTS');r,p0,full,scfg=s['verified'](root);prot=p0['protect'](root)
        selected,expected,binding,s2reg,selected_metrics=sm['s2_completion'](root,s)
        for m,(ep,h) in SELECTED.items():need(binding[m]['epoch']==ep and binding[m]['sha256']==h and smreceipt['selected_checkpoints'][m]==binding[m],'SELECTED_MISMATCH '+m)
        prior.update({root/k:h for k,h in {**PIN,**sm['FIX'],**cfg['source_sha256'],**hf2reg,**smreg,**s2reg}.items()})
        for folder in (root/BASE,root/S2,root/'reports/_PILOT_S1'):
            for p in folder.rglob('*'):
                if p.is_file() and out not in p.parents and p not in prior:prior[p]=sha(p)
        for p in ('reports/PILOT_S3_P0.md','reports/PILOT_S3_P0b.md','reports/PILOT_S3_P0b_HF1.md','reports/PILOT_S3_P0b_HF2.md','reports/PILOT_S3_P0b_HF3.md','reports/PILOT_S3_1_HF1.md'):
            q=root/p
            if q not in prior:prior[q]=sha(q)
        # Protect release and installed package too, not any changing output.
        for p in out.iterdir():
            if p.is_file():prior[p]=sha(p)
        js(out/'S2_selected_binding.json',dict(selected=binding,runner_sha256=RUNNER_SHA,config_sha256=CONFIG_SHA,full_release_sha256=sha(out/'DIRECTOR_FULL_RELEASE.json'),director_review_sha256=sha(root/REVIEW),S2_report_sha256=PIN['reports/PILOT_S2_report.md'],smoke_report_sha256=PIN['reports/PILOT_S3_SMOKE.md']))
        cwrite(out/'S2_selected_metrics.csv',selected_metrics);note('FULL_AUTHORIZATION_AND_S2_SMOKE_SHA',selected=binding,protected_files=len(prior))
        # 160k train + 4k val, exactly the same membership as S2; metadata only for other splits.
        sys.path.insert(0,str(root));from msf import data as d,train as t,baselines as b,model_msf as m
        for mod in (d,t,b,m):need(Path(mod.__file__).resolve().parent==root/'msf','IMPORT_PATH')
        old=runpy.run_path(str(root/r['OLD']/'train_msft.py'));fi=s['FaultInputs'](root,p0,d,b);norm=old['load_norm'](root);need(fi.sc['sha256']==r['FIX']['scalers/V1_C_F1F2_50.npz'] and fi.gains[0]==cfg['intact_R_sim'],'GAIN_SCALER')
        ids={k:[int(x) for x in check(root/S2/k,h).read_text().splitlines()] for k,h in scfg['id_sha256'].items()};tr=[];vals=[]
        for dom in DOM:
            inv=old['inventory'](root,dom);te=inv['train'];need([e['source_index'] for e in te]==ids[f'{dom}_train_ids.txt'] and len(te)==80000,'TRAIN_MEMBERSHIP');tr.extend(te);vv=old['select_entries'](inv['val'],ids[f'{dom}_val_ids.txt']);need(len(vv)==2000 and [key(e) for e in vv]==[key(e) for e in expected['B2'][dom][0]]==[key(e) for e in expected['MSF'][dom][0]],'VAL_MEMBERSHIP');vals.extend(vv)
        need([key(e) for e in vals]==[key(e) for e in rows(root/BASE/'val_membership.csv')],'P0_VAL_MEMBERSHIP');need(len(tr)==len(set(map(key,tr)))==160000 and len(vals)==len(set(map(key,vals)))==4000 and not(set(map(key,tr))&set(map(key,vals))),'MEMBERSHIP_UNIQUE');pairs=s['load_pairs'](root,vals);del inv,te,vv
        note('MEMBERSHIP',train=160000,val=4000,pairs=32000)
        # Operational disk guard only; not a scientific threshold.
        free=shutil.disk_usage(out).free;need(free>=10*2**30,'DISK_FREE_LT_10_GiB');print('DISK_FREE_GiB='+str(free/2**30),flush=True)
        ts=time.perf_counter();dc=s['DataCache'](root,old,r,d,fi.sc,scfg['R_sim'],tr,'train');vc=s['DataCache'](root,old,r,d,fi.sc,scfg['R_sim'],vals,'val');note('CPU_CACHE',seconds=time.perf_counter()-ts)
        orders=list(s['order_stream']());need(len(orders)==8 and all(len(o)==160000 for o in orders),'ORDER_COUNT')
        # Independent expected fault IDs, reusing the locked function; one sequence shared by both arms.
        expected_faults=np.fromiter((s['draw_fault'](i) for i in range(8*160000)),dtype=np.int16,count=8*160000);need(expected_faults.shape==(1280000,),'FAULT_STREAM')
        js(out/'fault_stream_audit.json',dict(count=1280000,sha256=hashlib.sha256(expected_faults.tobytes()).hexdigest(),counts=np.bincount(expected_faults,minlength=137).tolist()))
        # GPU release only after all integrity and membership gates.
        need(not torch.cuda.is_initialized(),'CUDA_ALREADY_INITIALIZED');os.environ['CUDA_VISIBLE_DEVICES']=GPU;g=subprocess.check_output(['nvidia-smi','-i',GPU,'--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip();gg=[x.strip() for x in g.split(',')];need(len(gg)==5 and gg[0]==GPU and int(gg[3])<=512 and int(gg[4])<=5,'GPU_NOT_IDLE '+g);print('GPU_INVENTORY='+g,flush=True)
        torch.set_num_threads(4);t.seed_everything(42);need(torch.cuda.is_available() and torch.cuda.device_count()==1,'CUDA');device=torch.device('cuda:0');need(torch.cuda.get_device_capability(device)==(5,2) and 'M6000' in torch.cuda.get_device_name(device) and torch.__version__.startswith('2.0.1') and torch.version.cuda=='11.7','GPU_ENV');gpu_used=True
        js(out/'started.json',dict(mode='FULL',runner_sha256=RUNNER_SHA,config_sha256=CONFIG_SHA,full_release_sha256=sha(out/'DIRECTOR_FULL_RELEASE.json'),director_review_sha256=sha(root/REVIEW),GPU=GPU,torch=torch.__version__,selected=binding,epochs_per_FA_arm=8,steps_per_FA_arm=10000,test_inference=False,real_data=False,smoke_weights_used=False))
        # Recheck no-fault parity with exact smoke method before any optimizer. Not a selection criterion.
        parity=[]
        for method in ('B2','MSF'):
            arm=method+'-FA';t.seed_everything(42);model=s['create_model'](root,r,p0,b,m,method,selected,method=='MSF').to(device);q,sec=sm['epoch0'](model,arm,vc,fi,r,s,device,expected[method],out);parity.extend(q);runtime.append(dict(arm=arm,phase='epoch0',seconds=sec,**sm['memory'](torch,device)));del model;fi.device_ops.clear();gc.collect();torch.cuda.empty_cache()
        cwrite(out/'epoch0_parity.csv',parity);need(len(parity)==12 and all(z['delta']==z['case_maxerr']==0 for z in parity),'EPOCH0_PARITY');note('EPOCH0_PARITY',comparisons=12,max_delta=0)
        selected_rows={};audit_by_arm={}
        for arm,method in zip(FA,('B2','MSF')):
            t.seed_everything(42);fi.device_ops.clear();gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(device);model=s['create_model'](root,r,p0,b,m,method,selected,method=='MSF').to(device);train_started=True;ts=time.perf_counter()
            # Direct frozen function: exact optimizer, noise, sampler, epoch order, evaluation, checkpoint selection.
            best[arm],digests[arm]=s['train_arm'](model,arm,dc,vc,fi,r,t,norm,pairs,device,out,CONFIG_SHA,b0_support_rule=cfg['B0_support_rule'])
            torch.cuda.synchronize();runtime.append(dict(arm=arm,phase='train8_eval8',seconds=time.perf_counter()-ts,**sm['memory'](torch,device)));del model;fi.device_ops.clear();gc.collect();torch.cuda.empty_cache()
            # Audit closed epoch artifacts; no additional model evaluation or tuning.
            candidates=[];aud=[];prefix=[(key(z),int(z['global_sample_index']),int(z['fault_id']),float(z['snr_ref_db']),float(z['snr_obj_db'])) for z in rows(root/SMOKE/(arm+'_steps.csv'))];need(len(prefix)==2560,'SMOKE_PREFIX_N')
            for ep in range(1,9):
                stem=f'{arm}_epoch_{ep:02d}';rec=read(out/(stem+'_receipt.json'));need(rec['epoch']==ep and rec['step']==ep*1250 and rec['input_digest']==digests[arm][ep-1],'EPOCH_RECEIPT');need(set(rec['files'])=={stem+'.pt',stem+'_steps.csv',stem+'_val.csv'},'EPOCH_FILES')
                for name,h in rec['files'].items():check(out/name,h)
                a=audit_train(out/(stem+'_steps.csv'),tr,orders[ep-1],ep,s,expected_faults[(ep-1)*160000:ep*160000],prefix);aud.append(a['draw_audit_sha256']);train_audits.append(dict(arm=arm,**a,input_digest=rec['input_digest'],epoch_seconds=rec['seconds']))
                rr=rows(out/(stem+'_val.csv'));audit_eval(rr,vals,pairs,fi,arm,ep);_,means,score=s['aggregate'](rr);need(score==rec['score'] and {f'{dd}_{k}':v.tolist() for (dd,k),v in means.items()}==rec['means'],'EPOCH_METRIC_RECHECK');candidates.append((score,ep))
                for dd in DOM:
                    for k in range(3):epoch_rows.append(dict(arm=arm,epoch=ep,domain=dd,fault_count=k,n=2000,rows=2000*[1,16,8][k],score=score,**dict(zip(MET,map(float,means[(dd,k)])))))
                print('EPOCH_AUDIT='+json.dumps(dict(arm=arm,epoch=ep,score=score,input_digest=rec['input_digest'],checkpoint_sha256=rec['files'][stem+'.pt'],seconds=rec['seconds']),allow_nan=False),flush=True);del rr
            score,ep=max(candidates,key=lambda x:(x[0],-x[1]));need(ep==best[arm]['epoch'] and score==best[arm]['score'] and best[arm]['checkpoint']==f'{arm}_epoch_{ep:02d}.pt','SELECTION_RECHECK');check(out/best[arm]['checkpoint'],best[arm]['sha256']);selected_rows[arm]=rows(out/best[arm]['val_csv']);audit_by_arm[arm]=aud;note('TRAIN_AND_EVAL_'+arm,epochs=8,steps=10000,train_rows=1280000,eval_rows=800000,selected=best[arm])
        need(digests[FA[0]]==digests[FA[1]] and audit_by_arm[FA[0]]==audit_by_arm[FA[1]] and len(digests[FA[0]])==8,'SHARED_TRAIN_DIGEST');note('SHARED_TRAIN_DRAW',epochs=8,samples_per_arm=1280000);js(out/'selection_frozen.json',dict(best=best,input_digests=digests,selection='frozen weighted D_mask; earliest exact tie',smoke_weights_used=False))
        del dc,tr,orders,expected_faults;gc.collect()
        for arm,method in zip(FIXED,(None,'B2','MSF')):
            t.seed_everything(42);fi.device_ops.clear();gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(device);model=None if method is None else s['create_model'](root,r,p0,b,m,method,selected,method=='MSF').to(device).eval();ts=time.perf_counter();rr=s['evaluate'](model,arm,vc,fi,r,pairs,device,0,out/(arm+'_val.csv'),b0_support_rule=cfg['B0_support_rule']);torch.cuda.synchronize();runtime.append(dict(arm=arm,phase='fixed_eval',seconds=time.perf_counter()-ts,**sm['memory'](torch,device)));audit_eval(rr,vals,pairs,fi,arm,0);selected_rows[arm]=rr;note('FIXED_EVAL_'+arm,rows=len(rr));del rr,model;fi.device_ops.clear();gc.collect();torch.cuda.empty_cache()
        # Same paired case-level bootstrap, comparator and decision code as locked HF2.
        ts=time.perf_counter();res,summary,ci,curves,drops=s['summarize'](selected_rows,full,selected['MSF']['F1_noisy_D_mask']);gates=gate_details(res,s['decision']);runtime.append(dict(arm='all',phase='paired_bootstrap_and_summary',seconds=time.perf_counter()-ts,peak_allocated_MiB='',peak_reserved_MiB=''))
        need(len(epoch_rows)==96 and len(train_audits)==16 and len(summary)==30 and len(ci)==72 and len(curves)==160 and len(drops)==30 and sum(z['rows'] for z in epoch_rows)==1600000 and sum(z['rows'] for z in train_audits)==2560000,'FINAL_COUNTS');note('FINAL_COUNTS',train_rows=2560000,eval_rows=1900000,epoch_summary=96,selected_summary=30,bootstrap_rows=72,electrode_rows=160,drop_rows=30)
        note('FROZEN_DECISION_CALCULATED',label=res['label'],best_F1_baseline=res['best_F1_baseline']);ok=True
    except Exception as e:
        stages.append(dict(stage='FULL',status='FAIL',error=repr(e)));print('FULL=FAIL '+repr(e),flush=True);traceback.print_exc()
    finally:
        try:
            need(bool(prior) and prot is not None and p0['protect'](root)==prot,'PROTECTED_SNAPSHOT');need(all(p.is_file() and sha(p)==h for p,h in prior.items()),'PROTECTED_CHANGED');note('PROTECTED_INTEGRITY',files=len(prior),source_files=len(prot))
        except Exception as e:ok=False;stages.append(dict(stage='INTEGRITY',status='FAIL',error=repr(e)));print('INTEGRITY=FAIL '+repr(e),flush=True)
        status='DONE' if ok and all(z['status']=='PASS' for z in stages) else 'FAIL';label=res['label'] if status=='DONE' else None
        for name,rr in [('epoch_metrics.csv',epoch_rows),('training_audit.csv',train_audits),('selected_summary.csv',summary),('paired_bootstrap.csv',ci),('electrode_curves.csv',curves),('robustness_drop.csv',drops),('runtime.csv',runtime)]:
            if rr:cwrite(out/name,rr)
        if status=='DONE':js(out/'decision.json',dict(**res,gates=gates))
        elapsed=time.perf_counter()-start;result=dict(status=status,decision=label,stages=stages,selected_S2=binding,best=best,input_digests=digests,decision_values=res if status=='DONE' else None,gates=gates if status=='DONE' else None,elapsed_seconds=elapsed,GPU=gpu_used,full_training_started=train_started,epochs_per_FA_arm=8 if status=='DONE' else None,steps_per_FA_arm=10000 if status=='DONE' else None,smoke_weights_used=False,test_inference=False,real_data=False)
        js(out/'result.json',result)
        reg={p.relative_to(root).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
        selrows=[dict(arm=a,**v) for a,v in best.items()];lines=['# PILOT S3 full report','',f'Status: {status}. Frozen HF2 scientific functions. Separate Director FULL release; original SMOKE_ONLY config unchanged. Fresh S2 selected initialization; no smoke weights, test inference or real data.',f'Runner SHA256: {RUNNER_SHA}',f'Config SHA256: {CONFIG_SHA}',f'Launcher SHA256: {sha(__file__)}','S2 selected binding: '+json.dumps(binding),'','## Epoch metrics (1–8, noisy 50 dB)']+table(epoch_rows)+['','## Training audit']+table(train_audits)+['','## Selected checkpoints']+table(selrows)+['','## Selected five-arm metrics']+table(summary)+['','## Decision (STOP → GO → GRAY)','```json',json.dumps(dict(decision=res,gates=gates) if status=='DONE' else dict(status='NOT_RELEASED'),indent=2),'```','Bbest1 selected on F1 single faults; same comparator used for F2 sign. B0 D_mask = D_imgB. Paired bootstrap uses scene-level means, 10000 draws, seed 42. Smoke results do not enter selection or decision.','','## Paired bootstrap']+table(ci)+['','## Single-electrode curves (electrode index 0-based)']+table(curves)+['','## Robustness drop: intact minus single-fault']+table(drops)+['','## Runtime and GPU memory']+table(runtime)+['',f'Elapsed before final hashing: {elapsed:.3f} s.','## Stages','```json',json.dumps(stages,indent=2),'```','## SHA256 output inventory']+[f'- `{p}`: `{h}`' for p,h in reg.items()]+['','Report and closed execution log hashed externally.',f'PILOT_S3_FULL={status}']+([f'PILOT_S3_DECISION={label}'] if label else ['PILOT_S3_DECISION=NOT_ISSUED'])+['STOP_FOR_DIRECTOR'];put(report,'\n'.join(lines)+'\n');reg[REPORT]=sha(report);js(out/'output_sha256.json',reg);valid_registry(root,reg)
        print('REPORT_SHA256='+sha(report)+'\nOUTPUT_REGISTRY_SHA256='+sha(out/'output_sha256.json')+'\nPILOT_S3_FULL='+status+'\nPILOT_S3_DECISION='+(label or 'NOT_ISSUED')+'\nSTOP_FOR_DIRECTOR',flush=True)
    return 0 if status=='DONE' else 2

if __name__=='__main__':
    need(len(sys.argv)==3 and sys.argv[1]=='--full','FULL_CLI');raise SystemExit(main(Path(sys.argv[2])))

"""MSF-EIT R2, F2 validation only. CPU FP32, fixed 2000 scenes."""
import csv, io, json, math, re, runpy, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from scipy.ndimage import label
RUN='2ac84d5a45a2f4c67a1c0d01e07a482c76caf401289b88ee9fdfa63cc04c2a43'
EXT='f3cba83b931b7eb9ac5b80937480731679f44f968f009d3175115f8377bf4666'
IDX='385beefed409c54b2298383c63ef84059aae2541280160be6d632ff02f49c2a3'
CK='96eb89b9e69eaf9221fc47381d793281598f3cc7dd37237de10affcb4452b61f'
SC='8420d5828e3913d7144375cdd97b371d7050a869e617ec54c382d6001d525817'
PARENTS={4:'69817b2269ab128d603abba62c19bbb8abbfc7fdd07bf0419e219d43163aa3da',5:'841eea4e8014fe3267a7b43d3d3888c3e807eef3102072abca6785be5060fe90',6:'53d22256506d0670d2c8ffb0be94368976625649c73ff00e511bcce45dd7c1d5',7:'de59730ceefc7fab19f14a4fa6c08738be88e5d3b40a347377ba8fb379033a69',8:'ab63c3ca122d4156d3c70d42446e1095f47f98c56e3c28d43fc80c46860a9191'}
FS=tuple(i/100 for i in (1,2,3,4,5,6,8,*range(10,61,5)))
MS=('MSF','MSF-R')
def need(x,msg):
    if not x:raise RuntimeError(msg)
def maxima(a):
    v=a.mean(axis=0);return np.flatnonzero(v==v.max()).tolist()
def csvread(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def metric(ns,img,truth,disk,f):
    # Identical Step 2 scorer and independently checked background/component masks.
    v,_=ns['sweep'](img,truth,disk,f);gt=np.zeros_like(disk);gt[disk]=np.abs(truth[disk])>.05;bg=disk&~gt
    vabs=np.abs(img[disk].astype(np.float64));pred=np.zeros_like(disk);pred[disk]=vabs>f*float(vabs.max());fp=int((pred&bg).sum());nb=int(bg.sum());nc=int(v['pred_components'])
    need(int(pred.sum())==v['pred_pixels'] and nc==label(pred,structure=np.ones((3,3),np.uint8))[1],'MASK_PARITY')
    return dict(dice=v['dice'],iou=v['iou'],ar=v['ar'],pred_pixels=v['pred_pixels'],gt_pixels=v['gt_pixels'],pred_components=nc,false_positive_pixels=fp,background_pixels=nb,background_positive_fraction=fp/nb if nb else math.nan)
def groups(x):return ['all','bone' if x['bone_present'] else 'no_bone',f'n{x["inc_n"]}' if x['inc_n']<4 else 'n4plus']+(['easy'] if x['easy'] else [])+(['no_k1_no_S1'] if x['no_k1_no_S1'] else [])
def main(root):
    root=root.resolve();sys.path.insert(0,str(root));base=root/'results/P1_THRESH_SWEEP';out=root/'results/P1_MSF_R/R2';report=root/'reports/P1_MSF_R_val.md'
    import hashlib
    need(hashlib.sha256((base/'runner.py').read_bytes()).hexdigest()==RUN,'STEP1_RUNNER_SHA')
    s=runpy.run_path(str(base/'runner.py'));sha=s['sha'];verify=s['verify'];read=s['read'];publish=s['publish'];cb=s['cb'];jb=s['jb'];rel=s['rel']
    eff,parents=s['chain'](root)
    for i,h in PARENTS.items():need(parents.get(f'lock_amendment_{i}.json')==h,'AMENDMENT_SHA_'+str(i))
    def frozen(p,expected=None):
        k=rel(root,p);need(k in eff,'UNLOCKED '+k);h=eff[k];need(expected is None or h==expected,'REGISTRY_SHA '+k);verify(p,h);return h
    need(not out.exists() and not report.exists(),'R2_OUTPUT_EXISTS_STOP')
    review=root/'reports/DIRECTOR_REVIEW_MSF_R1.md';need(review.is_file(),'DIRECTOR_REVIEW_MISSING');review_sha=sha(review);print('DIRECTOR_REVIEW_SHA256='+review_sha,flush=True)
    frozen(base/'val_ext/runner.py',EXT);ext=runpy.run_path(str(base/'val_ext/runner.py'));need(ext['FS']==FS,'GRID_PARITY')
    ns,orig,variant=s['scorer'](root/'code/_executor_p1_e1_r1_v1/e1.py');s['selftest'](ns,orig);frozen(base/'e1_threshold_function.py');need((base/'e1_threshold_function.py').read_text(encoding='utf-8')==variant,'SCORER_PARITY')
    for k in ('manifest.csv','msf/data.py','msf/train.py','msf/model_msf.py','msf/baselines.py','msf/lock.py'):frozen(root/k)
    verify(root/'ref/j2c2_info.npz','07d8d0b068ae7db1483ca5f5bd47a73ea5944653cd6cc1c1a76f5250daa5dd06');verify(root/'ref/protocol_adj208.npz','65af7f333889dcbdaa408c736360a72bcdaef48e452b5483fb51474f5faea43d')
    frozen(base/'selected_indices.txt',IDX);frozen(base/'selected_cases.csv');frozen(base/'identity.json');frozen(base/'val_ext/cases.csv');frozen(base/'val_ext/summary.csv');frozen(base/'val_ext/bootstrap.csv')
    entries=csvread(base/'selected_cases.csv');need(len(entries)==2000,'ENTRY_COUNT')
    for e in entries:
        e['source_index']=int(e['source_index']);e['row']=int(e['row']);need(re.fullmatch(r'[A-Za-z0-9_-]+',e['case_id']) is not None,'CASE_ID')
    need([e['source_index'] for e in entries]==list(range(8,20000,10)) and len({e['case_id'] for e in entries})==2000,'INDEX_ORDER')
    need((base/'selected_indices.txt').read_text().splitlines()==[str(e['source_index']) for e in entries],'INDEX_LIST')
    old=[r for r in csvread(base/'val_ext/cases.csv') if r['method']=='MSF'];oldmap={(r['case_id'],float(r['f'])):r for r in old};need(len(old)==len(oldmap)==36000,'MSF_OLD_ROWS')
    cp=root/'runs/P1_MSF_R_R1_C50_S42/R1/epoch_020/checkpoint.pt';sp=root/'scalers/V1R_C_F1F2_50.npz';up=root/'results/P1_MSF_R/R0/input_v1r.py'
    frozen(cp,CK);frozen(sp,SC);frozen(up);done=root/'runs/P1_MSF_R_R1_C50_S42/completion.json';frozen(done);completion=read(done);need(completion['selected']['checkpoint_sha256']==CK and completion['selected']['epoch']==20 and completion['epochs']==60 and completion['scaler_sha256']==SC,'R1_SELECTION')
    print('CHECKPOINT_SHA=PASS; V1R_SHA=PASS; SELECTED_INDEX_SHA256='+IDX,flush=True)
    from msf import data as d,train as t
    import torch
    u=runpy.run_path(str(up));sc={}
    with np.load(sp,allow_pickle=False) as z:
        sc={k:z[k] for k in ('mean','std')};need(int(z['n_fit'])==160000 and int(z['ddof'])==0 and float(z['clip'])==8,'SCALER_SCHEMA')
    need(all(v.shape==(208,) and np.isfinite(v).all() for v in sc.values()) and (sc['std']>0).all(),'SCALER_FINITE')
    torch.set_num_threads(4);t.seed_everything(42);dev=torch.device('cpu');disk=d.disk_mask(root);need(disk.shape==(64,64) and disk.sum()==3228,'DISK');maskt=torch.from_numpy(disk)
    ck=t.checkpoint_read(cp);model,cfg=t.make_model(root,'MSF');need(ck['schema']=='MSF_R_EPOCH_V1' and ck['variant']=='R1' and ck['epoch']==20 and ck['model_config']==cfg and ck['run_config']['scaler_sha256']==SC and ck['run_config']['seed']==42,'CK_SCHEMA');need(abs(ck['S']-.153739916971)<1e-10,'CK_S');model.load_state_dict(ck['model_state_dict'],strict=True);model.to(dev,dtype=torch.float32).eval();del ck
    latest=d.manifest_latest(root);truths={};meta={};imgs={};proofs={};identitysha=sha(base/'identity.json')
    # Verify all original comparator images and proofs before new forward passes.
    for e in entries:
        cid=e['case_id'];p=base/'images/MSF'/(cid+'.npy');q=Path(str(p)+'.proof.json');h=frozen(p);frozen(q);pr=read(q)
        need(pr['output_sha256']==h and pr['identity_sha256']==identitysha and pr['method']=='MSF' and all(pr[k]==v for k,v in e.items()) and pr['checkpoint_sha256']==s['CK']['MSF'][1],'MSF_PROOF '+cid)
        imgs[cid]=np.load(p,allow_pickle=False);ns['image_check'](imgs[cid],disk);proofs[cid]=h
    identity=dict(schema='MSF_R_R2_V1',checkpoint_sha256=CK,scaler_sha256=SC,input_module_sha256=sha(up),index_sha256=IDX,review_sha256=review_sha,step2_sha256=EXT,seed=42,noise_db=50,device='CPU',precision='FP32',batch_size=8,thresholds=FS,runner_sha256=sha(Path(__file__)),torch_version=str(torch.__version__),numpy_version=np.__version__)
    # Only selected F2 shards and selected VAL rows are used. No test or real scoring.
    publish(out/'identity.json',jb(identity));publish(out/'runner.py',Path(__file__).read_bytes());publish(out/'director_review.md',review.read_bytes());verify(out/'director_review.md',review_sha);publish(out/'selected_indices.txt',(base/'selected_indices.txt').read_bytes())
    new={};newhash={}
    for path in sorted({e['source_path'] for e in entries}):
        need(re.fullmatch(r'data_tok/F2/[^/]+\.npz',path) is not None,'SOURCE_SCOPE');es=[e for e in entries if e['source_path']==path];p=root/path;d.frozen_file(p,latest);h=sha(p)
        with np.load(p,allow_pickle=False) as z:
            need(str(z['system_id'].item())=='F2','DOMAIN');spl=z['split'].astype(str);ix=z['source_index'];ids=z['case_id'].astype(str)
            a={k:z[k] for k in ('L64','id64','inc_k','inc_L_value','inc_n','bone_present','v_ref','v_obj')}
            for e in es:
                j=e['row'];cid=e['case_id'];need(e['source_sha256']==h and spl[j]=='val' and int(ix[j])==e['source_index'] and ids[j]==cid,'VAL_PROVENANCE');truth=a['L64'][j].copy();ns['image_check'](truth,disk);truths[cid]=truth
                ids64,ks,ls,bone=ns['f2_meta'](a,j,disk);n=len(ks);rs=[math.sqrt(int((ids64==k).sum())/math.pi) for k in range(1,n+1)]
                meta[cid]=dict(bone_present=int(bone),inc_n=n,inc_k_json=json.dumps(ks.tolist()),radius_px_json=json.dumps(rs),easy=int(n==1 and rs[0]>=5 and abs(ks[0]-1)>.3),no_k1_no_S1=int(np.all(ks!=1) and all(ns['size_group'](r)!='S1' for r in rs)))
            for start in range(0,len(es),8):
                batch=es[start:start+8];zz=[]
                for e in batch:
                    j=e['row'];kw=dict(train=False,seed=42,epoch=0,source_tag=2,p=e['source_index']);r,raw,nr,des=u['noisy_ratio'](a['v_ref'][j],a['v_obj'][j],**kw);raw0,des0,_=d.sample_noise(a['v_ref'][j],a['v_obj'][j],**kw);need(np.array_equal(raw,raw0) and np.array_equal(des,des0) and np.array_equal(des,[50.,50.]),'NOISE_PARITY');zz.append(u['v1r'](raw,nr,sc))
                with torch.inference_mode():values=t.get_disk_values(model(torch.from_numpy(np.stack(zz)),v_ref=None),maskt).cpu().numpy()
                need(values.shape==(len(batch),3228) and np.isfinite(values).all(),'OUTPUT_SHAPE_FINITE')
                for q,e in enumerate(batch):
                    cid=e['case_id'];img=np.full((64,64),np.nan,dtype=np.float32);img[disk]=values[q];ns['image_check'](img,disk);p=out/'images'/(cid+'.npy');buf=io.BytesIO();np.save(buf,img,allow_pickle=False);publish(p,buf.getvalue());newhash[cid]=sha(p);new[cid]=img;publish(Path(str(p)+'.proof.json'),jb(dict(e,method='MSF-R',output_sha256=newhash[cid],identity_sha256=sha(out/'identity.json'),checkpoint_sha256=CK,scaler_sha256=SC)))
                if len(new)%100==0:print(f'INFERENCE_PROGRESS={len(new)}/2000',flush=True)
    need(len(new)==2000,'INFERENCE_COUNT');print('INFERENCE_COMPLETE=2000; MSF_REINFERENCE=NO',flush=True)
    counts=Counter(g for x in meta.values() for g in groups(x));need(dict(counts)==dict(all=2000,bone=1621,no_bone=379,n1=285,n2=509,n3=494,n4plus=712,easy=21,no_k1_no_S1=528),'STRATA_CHANGED')
    rows=[];buckets=defaultdict(list);dice=np.full((2000,2,len(FS)),np.nan);parity=0
    for i,e in enumerate(entries):
        cid=e['case_id'];truth=truths[cid]
        for j,m in enumerate(MS):
            img=imgs[cid] if j==0 else new[cid];h=proofs[cid] if j==0 else newhash[cid]
            for k,f in enumerate(FS):
                r=dict(**e,**meta[cid],method=m,f=f,image_sha256=h,**metric(ns,img,truth,disk,f))
                if j==0:
                    o=oldmap[cid,f];need(o['image_sha256']==h,'MSF_IMAGE_SHA')
                    for key in ('dice','iou','ar','pred_pixels','gt_pixels','pred_components','false_positive_pixels','background_pixels','background_positive_fraction','bone_present','inc_n','easy','no_k1_no_S1'):
                        x,y=float(r[key]),float(o[key]);need(x==y or (math.isnan(x) and math.isnan(y)),'STEP2_PARITY '+cid+' '+key)
                    parity+=1
                dice[i,j,k]=r['dice'];rows.append(r)
                for g in groups(meta[cid]):buckets[g,m,f].append(r)
        if (i+1)%100==0:print(f'SCORING_PROGRESS={i+1}/2000 ROWS={len(rows)}/72000',flush=True)
    need(len(rows)==72000 and parity==36000 and np.isfinite(dice).all(),'SCORING_COUNT');print('MSF_STEP2_PARITY=36000/36000 PASS',flush=True)
    summary=[]
    for g in s['STRATA']:
        for m in MS:
            for f in FS:
                rr=buckets[g,m,f];need(len(rr)==counts[g],'STRATUM_COUNT');o=dict(stratum=g,method=m,f=f,n_scenes=len(rr))
                for key,suffix,fn in [('dice','mean',np.mean),('iou','mean',np.mean),('ar','median',np.median),('pred_components','median',np.median),('pred_components','p90',lambda v:np.percentile(v,90)),('background_positive_fraction','mean',np.mean)]:
                    v=np.array([x[key] for x in rr]);v=v[np.isfinite(v)];o[key+'_valid_n']=len(v);o[key+'_'+suffix]=float(fn(v)) if len(v) else ''
                summary.append(o)
    full=[maxima(dice[:,j,:]) for j in range(2)];even=[maxima(dice[::2,j,:]) for j in range(2)];odd=[maxima(dice[1::2,j,:]) for j in range(2)];half=FS.index(.5);need(full[0]==[FS.index(.1)],'ORIGINAL_MSF_STAR_PARITY')
    need(abs(dice[:,0,half].mean()-.48976701)<1e-8 and abs(dice[:,0,full[0][0]].mean()-.75444310)<1e-8,'ORIGINAL_MSF_MEAN_PARITY')
    # Preserve every tied maximum, as in Step 2; do not invent a tie breaker.
    ix=np.random.default_rng(42).integers(0,2000,size=(10000,2000),dtype=np.int32);boot=[]
    for mode,j,k in [('half',half,half)]+[('star',full[0][0],k) for k in full[1]]:
        delta=dice[:,1,k]-dice[:,0,j];ci=np.percentile(delta[ix].mean(axis=1),[2.5,97.5]);boot.append(dict(comparison='MSF-R - MSF',mode=mode,f_MSF=FS[j],f_MSF_R=FS[k],dice_MSF=float(dice[:,0,j].mean()),dice_MSF_R=float(dice[:,1,k].mean()),delta=float(delta.mean()),ci95_lower=float(ci[0]),ci95_upper=float(ci[1]),n=2000,draws=10000,seed=42))
    gate=dict(S=float(completion['selected']['S']),S_pass=bool(completion['selected']['S']<=.17827),half_dice=float(dice[:,1,half].mean()),star_dice=float(dice[:,1,full[1][0]].mean()),half_pass=bool(dice[:,1,half].mean()>=.4698),star_pass=bool(dice[:,1,full[1][0]].mean()>=.7344));gate['simulation_gate_pass']=all(gate[k] for k in ('S_pass','half_pass','star_pass'))
    selection=dict(method='MSF-R',f_star_candidates=[FS[k] for k in full[1]],f_star=FS[full[1][0]] if len(full[1])==1 else None,even=[FS[k] for k in even[1]],odd=[FS[k] for k in odd[1]],original_MSF_f_star=.1,original_MSF_even=[FS[k] for k in even[0]],original_MSF_odd=[FS[k] for k in odd[0]],boundary_lower=0 in full[1],boundary_upper=len(FS)-1 in full[1],checkpoint_sha256=CK,scaler_sha256=SC,index_sha256=IDX,gate=gate,real_or_test_used=False,R3_authorized=False)
    lines=['# MSF-R R2 — F2 VAL only','Post-diagnostic revision; real domains previously opened. New inference only MSF-R, 2000 selected validation scenes. Original MSF saved images rescored with exact Step 2 parity. CPU FP32 batch 8. No training, test or real evaluation. Mixed-split NPZ shards are hashed and decompressed as containers; only the 2000 selected validation rows enter the numerical analysis.','Review SHA256: '+review_sha,'Checkpoint SHA256: '+CK,'V1R SHA256: '+SC,'Selected index SHA256: '+IDX,'Scoring: exact Step 2; all strata and metrics unchanged. Background FP is mean scene fraction; components 8-connected. Even/odd are zero-based list positions. Paired percentile CI conditional on observed validation maxima, no selection adjustment.','## Selection and simulation gate',json.dumps(selection,indent=2),'## Paired bootstrap', '| Mode | f MSF | f MSF-R | Dice MSF | Dice MSF-R | Delta | 95% CI |','|---|---:|---:|---:|---:|---:|---|']
    for r in boot:lines.append(f'| {r["mode"]} | {r["f_MSF"]} | {r["f_MSF_R"]} | {r["dice_MSF"]:.9f} | {r["dice_MSF_R"]:.9f} | {r["delta"]:.9f} | [{r["ci95_lower"]:.9f}, {r["ci95_upper"]:.9f}] |')
    for g in s['STRATA']:
        lines+=['','## '+g+' (n='+str(counts[g])+')','| f | Method | Mean Dice | Median AR | CC median | CC P90 | Background FP mean |','|---:|---|---:|---:|---:|---:|---:|']
        for r in summary:
            if r['stratum']==g:lines.append(f'| {r["f"]:.2f} | {r["method"]} | {r["dice_mean"]} | {r["ar_median"]} | {r["pred_components_median"]} | {r["pred_components_p90"]} | {r["background_positive_fraction_mean"]} |')
    lines+=['','No R3 execution. Tied f* candidates, if any, require Director resolution before application.']
    publish(out/'cases.csv',cb(rows));publish(out/'summary.csv',cb(summary));publish(out/'bootstrap.csv',cb(boot));publish(out/'frozen_threshold.json',jb(selection));publish(report,('\n'.join(lines)+'\n').encode())
    eff2,parents2=s['chain'](root);need(parents2==parents,'CHAIN_CHANGED');files={rel(root,p):sha(p) for p in out.rglob('*') if p.is_file()};files[rel(root,report)]=sha(report);need(not set(files)&set(eff2),'NOT_ADDITIVE');dest=root/'lock'/f'lock_amendment_{len(parents)+1}.json';need(not dest.exists(),'AMENDMENT_EXISTS');obj=dict(schema='MSF_R_R2_ADDITIVE_V1',authority='Director R2',base_sha256=s['BASE'],parent_sha256=list(parents.values())[-1],previous_amendments=parents,files=files);publish(dest,jb(obj));need(read(dest)==obj,'AMENDMENT_READBACK')
    for k,h in files.items():verify(root/k,h)
    print('\n'.join(lines));print(f'ADDITIVE_AMENDMENT_PASS files={len(files)} PATH={rel(root,dest)} SHA256={sha(dest)}');print('REPORT_SHA256='+sha(report));print('FROZEN_THRESHOLD_SHA256='+sha(out/'frozen_threshold.json'));print('SIMULATION_GATE='+('PASS' if gate['simulation_gate_pass'] else 'FAIL'));print('THRESHOLD_UNIQUE='+str(selection['f_star'] is not None));print('MSF_R_R2_EXECUTION_PASS TEST_INFERENCE=NO REAL_INFERENCE=NO TRAINING=NO R3=HOLD',flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))

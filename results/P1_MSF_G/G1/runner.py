"""G1 only: frozen model scalar reference gain, voltage audit and F2 VAL gate."""
import csv,io,json,math,re,runpy,sys,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
SPEC='0ee7f0267e5341e36770f7d060b221c4bc9b2abe07fda9fd15211686661ccb25'
RUN='2ac84d5a45a2f4c67a1c0d01e07a482c76caf401289b88ee9fdfa63cc04c2a43'
EXT='f3cba83b931b7eb9ac5b80937480731679f44f968f009d3175115f8377bf4666'
R2='291fece83435e2ea6c28aa13ca29cee0462ea74c26f57cacd466879e67b25232'
IDX='385beefed409c54b2298383c63ef84059aae2541280160be6d632ff02f49c2a3'
FREEZE='c94e501d7ab22be1e82434f5823c2cba67223d003cb2d22629a16ff8f264b212'
PARENTS={4:'69817b2269ab128d603abba62c19bbb8abbfc7fdd07bf0419e219d43163aa3da',5:'841eea4e8014fe3267a7b43d3d3888c3e807eef3102072abca6785be5060fe90',6:'53d22256506d0670d2c8ffb0be94368976625649c73ff00e511bcce45dd7c1d5',7:'de59730ceefc7fab19f14a4fa6c08738be88e5d3b40a347377ba8fb379033a69',8:'ab63c3ca122d4156d3c70d42446e1095f47f98c56e3c28d43fc80c46860a9191',9:'f8a8bee4acba275a7f57a7249fabecc2748ff4bc22d3b14c8c79f67e9db8c474'}
F={'B2':.08,'B3':.30,'MSF':.10}
def need(x,msg):
    if not x: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def gain(raw,ref,R):
    raw=np.asarray(raw,np.float64);ref=np.asarray(ref,np.float64)
    need(raw.shape==ref.shape and raw.shape[-1]==208 and np.isfinite(raw).all() and np.isfinite(ref).all(),'VOLTAGE_INVALID')
    n=np.linalg.norm(ref,axis=-1);need(np.isfinite(R) and R>0 and np.isfinite(n).all() and (n>0).all(),'NORM_INVALID')
    g=R/n;x=raw*np.expand_dims(g,-1);need(np.isfinite(x).all(),'GAIN_NONFINITE');return g,x
def selftest():
    ref=np.arange(1,209,dtype=float);raw=ref*.1;R=np.linalg.norm(ref);g,x=gain(raw,ref,R);need(g==1 and np.array_equal(x,raw),'UNIT_GAIN')
    g,x=gain(raw*4,ref*4,R);need(g==.25 and np.array_equal(x,raw),'COMMON_GAIN_INVARIANCE')
    g,x=gain(np.stack([raw,raw*4]),np.stack([ref,ref*4]),R);need(np.allclose(g,[1,.25]) and np.allclose(x,np.stack([raw,raw])),'BATCH_GAIN')
    try:gain(raw,np.zeros(208),R)
    except RuntimeError:pass
    else:raise RuntimeError('ZERO_NORM_ACCEPTED')
    print('G1_GAIN_SELFTEST=PASS',flush=True)
def main(root):
    root=root.resolve();sys.path.insert(0,str(root));base=root/'results/P1_THRESH_SWEEP';out=root/'results/P1_MSF_G/G1';report=root/'reports/P1_MSF_G_val.md';spec=root/'reports/DIRECTOR_DECISION_MSF_R2_AND_MSF_G.md'
    need(sha(spec)==SPEC,'DIRECTOR_SPEC_SHA');need(sha(base/'runner.py')==RUN,'STEP1_SHA');s=runpy.run_path(str(base/'runner.py'));verify=s['verify'];read=s['read'];pub=s['publish'];cb=s['cb'];jb=s['jb'];rel=s['rel'];eff,parents=s['chain'](root)
    for i,h in PARENTS.items():need(parents.get(f'lock_amendment_{i}.json')==h,'PARENT_SHA '+str(i))
    used={}
    def frozen(p,expected=None):
        k=rel(root,p);need(k in eff,'UNLOCKED '+k);h=eff[k];need(expected is None or h==expected,'REGISTRY_SHA '+k);verify(p,h);used[k]=h;return h
    need(not out.exists() and not report.exists(),'G1_OUTPUT_EXISTS_STOP');selftest()
    frozen(base/'runner.py',RUN);frozen(base/'val_ext/runner.py',EXT);ext=runpy.run_path(str(base/'val_ext/runner.py'));need(all(f in ext['FS'] for f in [.5,*F.values()]),'GRID')
    r2=root/'results/P1_MSF_R/R2/runner.py';frozen(r2,R2);r=runpy.run_path(str(r2));csvread=r['csvread'];metric=r['metric']
    ep=root/'code/_executor_p1_e1_r1_v1/e1.py';verify(ep,s['E1']);ns,orig,variant=s['scorer'](ep);s['selftest'](ns,orig);frozen(base/'e1_threshold_function.py');need((base/'e1_threshold_function.py').read_text(encoding='utf-8')==variant,'SCORER_PARITY')
    for k in ('manifest.csv','msf/data.py','msf/train.py','msf/infer.py','msf/model_msf.py','msf/baselines.py','msf/lock.py'):frozen(root/k)
    for k,h in [('ref/j2c2_info.npz','07d8d0b068ae7db1483ca5f5bd47a73ea5944653cd6cc1c1a76f5250daa5dd06'),('ref/protocol_adj208.npz','65af7f333889dcbdaa408c736360a72bcdaef48e452b5483fb51474f5faea43d'),('ref/R_gn_hpf.npz',s['R'])]:verify(root/k,h);used[k]=h
    frozen(root/'scalers/V1_C_F1F2_50.npz',s['SC']);fr=base/'apply/frozen_thresholds.json';frozen(fr,FREEZE);need(all(read(fr)['thresholds'][m]==f for m,f in F.items()),'FSTAR_CHANGED')
    for p in ('selected_cases.csv','identity.json','val_ext/cases.csv'):frozen(base/p)
    frozen(base/'selected_indices.txt',IDX);entries=csvread(base/'selected_cases.csv');need(len(entries)==2000,'ENTRY_COUNT')
    for e in entries:e['source_index']=int(e['source_index']);e['row']=int(e['row']);need(re.fullmatch(r'[A-Za-z0-9_-]+',e['case_id']) is not None,'CASE_ID')
    need([e['source_index'] for e in entries]==list(range(8,20000,10)) and len({e['case_id'] for e in entries})==2000,'INDEX_ORDER');need((base/'selected_indices.txt').read_text().splitlines()==[str(e['source_index']) for e in entries],'INDEX_LIST')
    old={(a['case_id'],a['method'],float(a['f'])):a for a in csvread(base/'val_ext/cases.csv') if a['method'] in F and float(a['f']) in (.5,F[a['method']])};need(len(old)==12000,'OLD_ROWS')
    up=root/'results/P1_MSF_R/R0/input_v1r.py';frozen(up);u=runpy.run_path(str(up))
    from msf import data as d,train as t,baselines as b
    import torch
    torch.set_num_threads(4);t.seed_everything(42);sc=d.load_scaler(root,'C50');need(sc['sha256']==s['SC'],'V1');latest=d.manifest_latest(root)
    # No labels in voltage audit. NPZ containers include other splits but only train/val rows are processed.
    sim={};norms=[];val={};selected={e['source_index']:e for e in entries};selected_raw={}
    for pool,tag in [('F1',1),('F2',2)]:
        paths=sorted((root/'data_tok'/pool).glob('*.npz'));need(len(paths)==20,'SHARD_COUNT');seen=set();counts=Counter();rr=[];nr=[]
        for p in paths:
            d.frozen_file(p,latest);k=rel(root,p);h=sha(p);used[k]=h
            with np.load(p,allow_pickle=False) as a:
                need(str(a['system_id'].item())==pool,'POOL');ix=a['source_index'];sp=a['split'].astype(str);ids=a['case_id'].astype(str);ref=a['v_ref'];obj=a['v_obj']
                need(ix.shape==sp.shape==ids.shape==(5000,) and ref.shape==obj.shape==(5000,208),'SHAPE');need(Counter(sp)==Counter(train=4000,val=500,test=500) and np.array_equal(sp,np.where(ix%10==8,'val',np.where(ix%10==9,'test','train'))),'SPLIT');need(len(set(map(int,ix)))==5000 and not seen.intersection(map(int,ix)),'DUP_INDEX');seen.update(map(int,ix));counts.update(sp)
                n=np.linalg.norm(ref[sp=='train'].astype(np.float64),axis=1);need(np.isfinite(n).all() and (n>0).all(),'TRAIN_NORM');norms.append(n)
                for j in np.flatnonzero(sp=='val'):
                    idx=int(ix[j]);kw=dict(train=False,seed=42,epoch=0,source_tag=tag,p=idx);_,raw,noisy,des=u['noisy_ratio'](ref[j],obj[j],**kw);raw0,des0,_=d.sample_noise(ref[j],obj[j],**kw);need(np.array_equal(raw,raw0) and np.array_equal(des,des0) and np.array_equal(des,[50.,50.]),'NOISE_PARITY');rr.append(raw);nr.append(noisy)
                    if pool=='F2' and idx in selected:
                        e=selected[idx];need(e['source_path']==k and e['source_sha256']==h and e['row']==j and e['case_id']==ids[j],'VAL_PROVENANCE');selected_raw[idx]=(raw,noisy)
            print('VOLTAGE_AUDIT_SHARD='+k,flush=True)
        need(counts==Counter(train=80000,val=10000,test=10000),'POOL_COUNTS');val[pool+'_val']=(np.stack(rr),np.stack(nr))
    norms=np.concatenate(norms);need(len(norms)==160000 and len(selected_raw)==2000,'FIT_OR_SELECTED_COUNT');R=float(np.median(norms));print(f'R_SIM={R:.15g} N=160000 F1=80000 F2=80000',flush=True)
    for domain,pool,suffix,n in [('kit4','kit4','',22),('deng','deng','',79),('lymph_fd','lymph','_fd.npz',35),('lymph_wfd','lymph','_wfd.npz',35)]:
        keys=sorted(k for k in eff if k.startswith('data_tok/'+pool+'/') and k.endswith('.npz') and (not suffix or k.endswith(suffix)) and k.count('/')==2);need(len(keys)==n,'REAL_COUNT '+domain);rr=[];nr=[]
        for k in keys:
            frozen(root/k)
            with np.load(root/k,allow_pickle=False) as a:
                raw=np.asarray(a['v_raw'],np.float64);ref=np.asarray(a['v_ref'],np.float64);need(raw.shape==ref.shape==(208,),'REAL_SHAPE');rr.append(raw);nr.append(ref)
        val[domain]=(np.stack(rr),np.stack(nr))
    stats=[]
    for domain,(raw,ref) in val.items():
        g,x=gain(raw,ref,R);z=np.abs((x-sc['mean'])/sc['std']);need(np.isfinite(z).all(),'Z_NONFINITE');stats.append(dict(domain=domain,frames=len(g),g_median=float(np.median(g)),g_min=float(g.min()),g_max=float(g.max()),median_abs_z=float(np.median(z)),p99_abs_z=float(np.percentile(z,99)),pct_abs_z_gt_8=float(100*np.mean(z>8))));print(json.dumps(stats[-1]),flush=True)
    del val
    # Only now load frozen models. Real voltages never enter model calls.
    disk=d.disk_mask(root);need(disk.sum()==3228 and np.array_equal(disk,b.disk_geometry()),'DISK');op=b.load_frozen_operator(root);need(op.sha256==s['R'] and np.array_equal(op.disk_mask,disk),'OPERATOR');maskt=torch.from_numpy(disk);proj=b.GNVoltageProjector(op).eval();models={}
    for m,(k,h) in s['CK'].items():
        frozen(root/k,h);ck=torch.load(root/k,map_location='cpu',weights_only=True)
        if m=='B2':
            cfg=ck['model_config'];need(ck['schema']=='P14_B2_RETRAIN_EPOCH_V1' and ck['epoch']==36 and cfg['method']=='B2','B2_SCHEMA');model=b.build_model(cfg)
        else:
            model,cfg=t.make_model(root,m);need((ck['epoch']==40 and ck['config']==cfg) if m=='B3' else (ck['schema']=='P14_R1R2_EPOCH_CKPT_V1' and ck['epoch']==19 and ck['variant']=='R1' and ck['model_config']==cfg),'MODEL_SCHEMA '+m)
        model.load_state_dict(ck['model_state_dict'],strict=True);models[m]=model.to(dtype=torch.float32).eval();print('CHECKPOINT_SHA='+m+' PASS',flush=True)
    del ck
    truth={};oldimgs={};oldhash={};identitysha=sha(base/'identity.json')
    for path in sorted({e['source_path'] for e in entries}):
        need(re.fullmatch(r'data_tok/F2/[^/]+\.npz',path) is not None,'SOURCE_SCOPE');es=[e for e in entries if e['source_path']==path];verify(root/path,used[path])
        with np.load(root/path,allow_pickle=False) as a:
            yy=a['L64'];sp=a['split'].astype(str);ix=a['source_index'];ids=a['case_id'].astype(str)
            for e in es:
                j=e['row'];cid=e['case_id'];need(sp[j]=='val' and int(ix[j])==e['source_index'] and ids[j]==cid,'LABEL_SCOPE');truth[cid]=yy[j].copy();ns['image_check'](truth[cid],disk)
    # Re-score all original comparators at frozen thresholds before new inference.
    for e in entries:
        cid=e['case_id']
        for m,f in F.items():
            p=base/'images'/m/(cid+'.npy');q=Path(str(p)+'.proof.json');h=frozen(p);frozen(q);pr=read(q);need(pr['output_sha256']==h and pr['identity_sha256']==identitysha and pr['method']==m and all(pr[k]==v for k,v in e.items()) and pr['checkpoint_sha256']==s['CK'][m][1],'OLD_PROOF');img=np.load(p,allow_pickle=False);ns['image_check'](img,disk);oldhash[cid,m]=h
            for f0 in (.5,f):
                v=metric(ns,img,truth[cid],disk,f0);o=old[cid,m,f0];need(o['image_sha256']==h,'OLD_IMAGE_SHA')
                for k,x in v.items():
                    y=float(o[k]);need(x==y or (math.isnan(x) and math.isnan(y)),'OLD_METRIC_PARITY '+cid+' '+m+' '+k)
    print('ORIGINAL_SCORING_PARITY=12000/12000 PASS',flush=True)
    identity=dict(schema='MSF_G_G1_V1',R_sim=R,n_train=160000,spec_sha256=SPEC,runner_sha256=sha(Path(__file__)),index_sha256=IDX,scaler_sha256=s['SC'],operator_sha256=s['R'],checkpoints=s['CK'],thresholds=F,threshold_manifest_sha256=FREEZE,seed=42,noise_db=50,device='CPU',precision='FP32',batch_size=8,torch_version=str(torch.__version__),numpy_version=np.__version__)
    pub(out/'identity.json',jb(identity));pub(out/'runner.py',Path(__file__).read_bytes());pub(out/'director_decision.md',spec.read_bytes());pub(out/'selected_indices.txt',(base/'selected_indices.txt').read_bytes());pub(out/'voltage_statistics.csv',cb(stats));rows=[]
    for start in range(0,2000,8):
        batch=entries[start:start+8];raw,ref=map(np.stack,zip(*(selected_raw[e['source_index']] for e in batch)));g,x=gain(raw,ref,R);z=torch.from_numpy(d.v1(x,sc));v=torch.from_numpy(x.astype(np.float32))
        with torch.inference_mode():
            gn=proj(v);pred={'B2':models['B2'](gn),'B3':models['B3'](z),'MSF':models['MSF'](z,v_ref=None)};vals={m:t.get_disk_values(a,maskt).cpu().numpy() for m,a in pred.items()}
        for m,a in vals.items():need(a.shape==(len(batch),3228) and np.isfinite(a).all(),'PRED_INVALID '+m)
        for j,e in enumerate(batch):
            cid=e['case_id']
            for m,f in F.items():
                img=np.full((64,64),np.nan,np.float32);img[disk]=vals[m][j];ns['image_check'](img,disk);p=out/'images'/m/(cid+'.npy');buf=io.BytesIO();np.save(buf,img,allow_pickle=False);pub(p,buf.getvalue());h=sha(p);pub(Path(str(p)+'.proof.json'),jb(dict(e,method=m,g=float(g[j]),output_sha256=h,checkpoint_sha256=s['CK'][m][1],identity_sha256=sha(out/'identity.json'),original_image_sha256=oldhash[cid,m])))
                for f0 in (.5,f):
                    new=metric(ns,img,truth[cid],disk,f0);o=old[cid,m,f0];delta=new['dice']-float(o['dice']);need(math.isfinite(delta),'DICE_NONFINITE');rows.append(dict(**e,method=m,f=f0,g=float(g[j]),original_image_sha256=oldhash[cid,m],calibrated_image_sha256=h,**{'original_'+k:float(o[k]) for k in new},**{'calibrated_'+k:x for k,x in new.items()},delta_dice=delta))
        if (start+len(batch))%100==0 or start+len(batch)==2000:print(f'G1_PROGRESS={start+len(batch)}/2000 ROWS={len(rows)}',flush=True)
    need(len(rows)==12000,'ROW_COUNT');summary=[]
    for m,f in F.items():
        for f0 in (.5,f):
            rr=[a for a in rows if a['method']==m and a['f']==f0];need(len(rr)==2000,'PAIR_COUNT');a=float(np.mean([x['original_dice'] for x in rr]));b0=float(np.mean([x['calibrated_dice'] for x in rr]));delta=float(np.mean([x['delta_dice'] for x in rr]));need(abs(delta-(b0-a))<1e-12,'DELTA_PARITY');summary.append(dict(method=m,f=f0,n=2000,original_dice=a,calibrated_dice=b0,delta_dice=delta,abs_delta=abs(delta),gate_pass=abs(delta)<=.005))
    gate=all(x['gate_pass'] for x in summary);pub(out/'cases.csv',cb(rows));pub(out/'summary.csv',cb(summary));pub(out/'source_sha256.json',jb(used));lines=['# MSF-G G1 — simulation gate','', 'Post-diagnostic method revision; real domains previously opened. MSF-R remains stopped. No real labels or inference, no test inference/scoring, no training.','R_sim = median clean reference L2 norm, pooled equal F1/F2 training only. Noise replay uses R0 noisy reference and exact frozen sample_noise parity. V1 statistics before clipping.',f'R_sim={R:.15g}; N=160000 (F1=80000; F2=80000).','Director prior predictions (not measured): KIT4 ~19, Deng ~3.0, lymph fd ~1.6.','', '| Domain | N | Median g | Min g | Max g | Median abs z | P99 abs z | % abs z > 8 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in stats:lines.append('| {domain} | {frames} | {g_median:.9g} | {g_min:.9g} | {g_max:.9g} | {median_abs_z:.9g} | {p99_abs_z:.9g} | {pct_abs_z_gt_8:.9g} |'.format(**x))
    lines+=['','| Method | f | Original Dice | Calibrated Dice | Delta | Absolute delta | Gate |','|---|---:|---:|---:|---:|---:|---|']
    for x in summary:lines.append('| {method} | {f} | {original_dice:.9f} | {calibrated_dice:.9f} | {delta_dice:+.9f} | {abs_delta:.9f} | {gate_pass} |'.format(**x))
    lines+=['',f'SIMULATION_GATE={"PASS" if gate else "FAIL"}','All six comparisons require absolute mean paired Dice difference <=0.005. No threshold selection.','Original scorer parity 12000/12000; 6000 original images reused; 6000 new images. CPU FP32. B2 frozen GN projector and checkpoint gn_std.','Selected index SHA256: '+IDX,'Director specification SHA256: '+SPEC,'V1 SHA256: '+s['SC'],'Frozen threshold SHA256: '+FREEZE,'G2=HOLD. R3=HOLD.']
    pub(report,('\n'.join(lines)+'\n').encode());verify(spec,SPEC);verify(ep,s['E1']);
    for k,h in used.items():verify(root/k,h)
    eff2,parents2=s['chain'](root);need(parents2==parents,'CHAIN_CHANGED');files={rel(root,p):sha(p) for p in out.rglob('*') if p.is_file()};files[rel(root,report)]=sha(report);need(not set(files)&set(eff2),'NOT_ADDITIVE');dest=root/'lock'/f'lock_amendment_{len(parents)+1}.json';need(not dest.exists(),'AMENDMENT_EXISTS');obj=dict(schema='MSF_G_G1_ADDITIVE_V1',authority='Director G1',base_sha256=s['BASE'],parent_sha256=list(parents.values())[-1],previous_amendments=parents,files=files);pub(dest,jb(obj));need(read(dest)==obj,'AMENDMENT_READBACK')
    for k,h in files.items():verify(root/k,h)
    print('\n'.join(lines));print(f'ADDITIVE_AMENDMENT_PASS files={len(files)} PATH={rel(root,dest)} SHA256={sha(dest)}');print('REPORT_SHA256='+sha(report));print('MSF_G_G1_EXECUTION_PASS TEST_INFERENCE=NO REAL_INFERENCE=NO TRAINING=NO G2=HOLD R3=HOLD',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--selftest':selftest()
    else:main(Path(sys.argv[1]))

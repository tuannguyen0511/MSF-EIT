"""F2 validation-only threshold diagnostic; no threshold selection."""
import ast, csv, hashlib, io, json, math, os, re, sys
from pathlib import Path
from collections import Counter
import numpy as np
BASE='8238627ca1bf9f94792a44dd261e95dc9481dc5d2c0ed17a587c0da1e54aa7f9'
PARENTS=['0381a53cd5d2c5f378b16d051fd4dfc8856f09257ac2471f677ea777a750905e','be08836486cb52b2d54ba8de2868a0b25c636891aef60492208c341bd16e3788','ef1da5a50aac0121d62512a4498ad733d7ca53a898c74e06620b103b6fe78d69']
E1='b7d0a29ca6b73ea0861095879e82f353db0c906e90ccb7eb243c82cc84e5510a'
SC='d5147d1293fc65f0dace11b75abec215af7332df96d10540ed2303581a19aad2'
R='98f06f8c90a76b477743682dccdcd1a566786937bb57d4ddb5e61128a6e09cb9'
MS=('B0','B2','B3','MSF'); FS=tuple(i/100 for i in range(10,61,5))
CK={'B2':('runs/P14_B2_RETRAIN_G27_EPOCHS_C50_S42/epoch_036.pt','954812067abda7e5bba55bbca0bace1cdf88ca10f1542e5ad72ebad160210e11'),'B3':('runs/P14_G27_B3_C50_ORIGINAL_FULL40_S42/last.pt','8ba4eafa5df0d5630f3a9856eb20997f5e24c7d6a4bb9528f44bf6e766b56517'),'MSF':('runs/P14_R1R2_R1_C50_S42/epoch_019.pt','cf37b3b6ec4e0212cc36e98d1d6e36358735045d2227f1bf1971cbf32d37b24c')}
STRATA=('all','bone','no_bone','n1','n2','n3','n4plus','easy','no_k1_no_S1')
def need(x,msg):
    if not x: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def verify(p,h):need(Path(p).is_file() and not Path(p).is_symlink() and sha(p)==h,'SHA_FAIL '+str(p))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def jb(o):return (json.dumps(o,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def publish(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():need(p.read_bytes()==b,'EXISTING_CONFLICT '+str(p));return
    with p.open('xb') as f:f.write(b)
def cb(rows):
    s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows);return s.getvalue().encode()
def rel(root,p):return p.relative_to(root).as_posix()
def chain(root):
    # Metadata-only chain audit. Do not open historical test/real data or results.
    lock=root/'lock';verify(lock/'lock.json',BASE);eff=read(lock/'lock.json')['files'].copy();parents={};prev=None
    paths=sorted(lock.glob('lock_amendment_*.json'),key=lambda p:int(p.stem.rsplit('_',1)[1]))
    need(len(paths)>=3,'MISSING_AMENDMENTS')
    for i,p in enumerate(paths,1):
        need(p.name==f'lock_amendment_{i}.json','CHAIN_GAP');h=sha(p);a=read(p)
        if i<=3:need(h==PARENTS[i-1],'PARENT_SHA '+p.name)
        if i==1:
            for k in a['renames']:eff.pop(k)
        else:
            need(a.get('base_sha256')==BASE and a.get('parent_sha256')==prev,'CHAIN_SCHEMA '+p.name)
            need(all(k not in eff or eff[k]==v for k,v in a['files'].items()),'NONADDITIVE_PARENT')
        eff.update(a['files']);parents[p.name]=h;prev=h
    return eff,parents

def scorer(path):
    from scipy.ndimage import label
    from scipy.optimize import linear_sum_assignment
    verify(path,E1);src=path.read_text(encoding='utf-8');tree=ast.parse(src)
    ns=dict(np=np,math=math,label=label,linear_sum_assignment=linear_sum_assignment,need=need,sha=sha)
    nodes={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    for name in ('image_check','f2_meta','size_group','raw_arrays','segmentation'):
        exec(compile(ast.Module(body=[nodes[name]],type_ignores=[]),str(path),'exec'),ns)
    original=ns['segmentation'];s=ast.get_source_segment(src,nodes['segmentation']);need(s.count('v>.5*float(v.max())')==1,'E1_THRESHOLD_ANCHOR')
    s=s.replace('def segmentation(pic,truth,disk):','def sweep(pic,truth,disk,f):').replace('v>.5*float(v.max())','v>f*float(v.max())')
    exec(compile(s,str(path),'exec'),ns)
    return ns,original,s

def selftest(ns,orig):
    y,x=np.ogrid[:64,:64];disk=(x-31.5)**2+(y-31.5)**2<=32**2
    rng=np.random.default_rng(42);truth=np.where(disk,0.,np.nan);truth[30:35,30:35]=1
    for pic in (np.where(disk,rng.normal(size=(64,64)),np.nan),truth.copy(),np.where(disk,0.,np.nan)):
        a,_=orig(pic,truth,disk);b,_=ns['sweep'](pic,truth,disk,.5)
        for k in ('dice','iou','ar'):need(a[k]==b[k] or (math.isnan(a[k]) and math.isnan(b[k])),'HALFMAX_PARITY')
    pic=truth.copy();pic[29,30]=.5
    need(ns['sweep'](pic,truth,disk,.5)[0]['ar']==1,'STRICT_TIE')
    need(ns['sweep'](pic,truth,disk,.45)[0]['ar']==26/25,'THRESHOLD_CHANGE')
    print('E1_HALFMAX_PARITY_SELFTEST=PASS',flush=True)

def main(root):
    root=root.resolve();sys.path.insert(0,str(root));out=root/'results/P1_THRESH_SWEEP';report=root/'reports/P1_THRESH_SWEEP_val.md'
    eff,parents=chain(root);need(not report.exists(),'REPORT_ALREADY_EXISTS')
    epath=root/'code/_executor_p1_e1_r1_v1/e1.py';ns,orig,variant=scorer(epath);selftest(ns,orig)
    for k in ('manifest.csv','msf/data.py','msf/infer.py','msf/train.py','msf/baselines.py','msf/model_msf.py','msf/lock.py','ref/j2c2_info.npz'):
        verify(root/k,eff[k])
    from msf import data as d, baselines as b, train as t, infer, lock
    import torch
    lock.verify_approved(root);latest=d.manifest_latest(root)
    paths=sorted((root/'data_tok/F2').glob('*.npz'));need(len(paths)==20,'F2_SHARD_COUNT');entries=[]
    for p in paths:
        d.frozen_file(p,latest);h=sha(p)
        with np.load(p,allow_pickle=False) as z:
            need(str(z['system_id'].item())=='F2','DOMAIN');sp=z['split'].astype(str);idx=z['source_index'];ids=z['case_id'].astype(str)
            need(sp.shape==idx.shape==ids.shape==(5000,) and Counter(sp)==Counter(train=4000,val=500,test=500),'SHARD_SCHEMA')
            need(np.array_equal(sp,np.where(idx%10==8,'val',np.where(idx%10==9,'test','train'))),'SPLIT_RULE')
            entries.extend(dict(source_index=int(idx[j]),case_id=str(ids[j]),source_path=rel(root,p),source_sha256=h,row=int(j)) for j in np.flatnonzero(sp=='val'))
    need(len(entries)==len({e['source_index'] for e in entries})==len({e['case_id'] for e in entries})==10000,'VAL_INVENTORY')
    entries=sorted(entries,key=lambda e:e['source_index'])[:2000];need([e['source_index'] for e in entries]==list(range(8,20000,10)),'FIRST_2000_INDEX_RULE')
    for e in entries:need(re.fullmatch(r'[A-Za-z0-9_-]+',e['case_id']) is not None,'CASE_ID')
    idxpath=out/'selected_indices.txt';publish(idxpath,(''.join(str(e['source_index'])+'\n' for e in entries)).encode());publish(out/'selected_cases.csv',cb(entries));print('SELECTED_INDICES='+','.join(str(e['source_index']) for e in entries));print('SELECTED_INDEX_SHA256='+sha(idxpath));print('F2_VAL_SELECTED=2000 F2_VAL_AVAILABLE=10000',flush=True)
    disk=d.disk_mask(root);need(disk.sum()==3228 and np.array_equal(disk,b.disk_geometry()),'DISK');sc=d.load_scaler(root,'C50');need(sc['sha256']==SC,'SCALER');op=b.load_frozen_operator(root);need(op.sha256==R and np.array_equal(op.disk_mask,disk),'GN_OPERATOR')
    torch.set_num_threads(4);t.seed_everything(42);dev=torch.device('cpu');proj=b.GNVoltageProjector(op).to(dev).eval();models={}
    for m,(p,h) in CK.items():
        need(eff[p]==h,'CK_REGISTRY');verify(root/p,h);ck=torch.load(root/p,map_location='cpu',weights_only=True)
        if m=='B2':
            cfg=ck['model_config'];need(ck['schema']=='P14_B2_RETRAIN_EPOCH_V1' and ck['epoch']==36 and cfg['method']=='B2','B2_SCHEMA');model=b.build_model(cfg)
        else:
            model,cfg=t.make_model(root,m);need((ck['epoch']==40 and ck['config']==cfg) if m=='B3' else (ck['schema']=='P14_R1R2_EPOCH_CKPT_V1' and ck['epoch']==19 and ck['variant']=='R1' and ck['model_config']==cfg),'MODEL_SCHEMA '+m)
        model.load_state_dict(ck['model_state_dict'],strict=True);models[m]=model.to(dev,dtype=torch.float32).eval();print('CHECKPOINT_SHA='+m+' PASS',flush=True)
    identity=dict(schema='P1_THRESH_SWEEP_VAL_V1',runner_sha256=sha(Path(__file__)),e1_sha256=E1,scaler_sha256=SC,operator_sha256=R,index_sha256=sha(idxpath),seed=42,noise_db=50,device='CPU',precision='FP32',torch_version=str(torch.__version__),numpy_version=np.__version__,batch_size=8,thresholds=FS,checkpoints=CK,manifest_sha256=sha(root/'manifest.csv'))
    publish(out/'identity.json',jb(identity));publish(out/'runner.py',Path(__file__).read_bytes());publish(out/'e1_threshold_function.py',variant.encode())
    meta={};truths={};done=0
    for path in sorted({e['source_path'] for e in entries}):
        es=[e for e in entries if e['source_path']==path];g=dict(path=path,sha256=es[0]['source_sha256'],n=5000);a=ns['raw_arrays'](root,g,'F2')
        for e in es:
            j=e['row'];cid=e['case_id'];ids,ks,ls,bone=ns['f2_meta'](a,j,disk);n=len(ks);rs=[math.sqrt(int((ids==k).sum())/math.pi) for k in range(1,n+1)];truth=a['L64'][j].copy();ns['image_check'](truth,disk);truths[cid]=truth
            meta[cid]=dict(bone_present=int(bone),inc_n=n,inc_k_json=json.dumps(ks.tolist()),radius_px_json=json.dumps(rs),easy=int(n==1 and rs[0]>=5 and abs(ks[0]-1)>.3),no_k1_no_S1=int(np.all(ks!=1) and all(ns['size_group'](r)!='S1' for r in rs)))
        for start in range(0,len(es),8):
            batch=es[start:start+8];raw=[];ys=[]
            for e in batch:
                j=e['row'];p=e['source_index'];v,des,_=d.sample_noise(a['v_ref'][j],a['v_obj'][j],train=False,seed=42,epoch=0,source_tag=2,p=p);need(np.array_equal(des,[50.,50.]),'NOISE');raw.append(v);ys.append(truths[e['case_id']][disk])
            inp={'z':torch.from_numpy(d.v1(np.stack(raw),sc)),'v_raw_noisy':torch.from_numpy(np.stack(raw).astype(np.float32)),'y':torch.from_numpy(np.stack(ys).astype(np.float32))}
            pred=infer.images(t,disk,models,proj,inp,dev)
            for q,e in enumerate(batch):
                for m in MS:
                    img=pred[m][0][q];ns['image_check'](img,disk);p=out/'images'/m/(e['case_id']+'.npy');buf=io.BytesIO();np.save(buf,img,allow_pickle=False);publish(p,buf.getvalue());proof=dict(e,method=m,output_sha256=sha(p),checkpoint_sha256=CK[m][1] if m in CK else None,identity_sha256=sha(out/'identity.json'),native_forward_max_abs_diff=pred[m][1]);publish(Path(str(p)+'.proof.json'),jb(proof))
            done+=len(batch)
            if done%100==0 or start+8>=len(es):print(f'INFERENCE_PROGRESS={done}/2000 IMAGES={done*4}/8000',flush=True)
    need(done==2000,'INFERENCE_COUNT');print('INFERENCE_COMPLETE=8000; SCORING_PHASE_START',flush=True)
    rows=[]
    for i,e in enumerate(entries,1):
        cid=e['case_id'];truth=truths[cid]
        for m in MS:
            p=out/'images'/m/(cid+'.npy');q=Path(str(p)+'.proof.json');pr=read(q);verify(p,pr['output_sha256']);img=np.load(p,allow_pickle=False);ns['image_check'](img,disk)
            for f in FS:
                v,_=ns['sweep'](img,truth,disk,f)
                rows.append(dict(**e,**meta[cid],method=m,f=f,image_sha256=pr['output_sha256'],dice=v['dice'],iou=v['iou'],ar=v['ar'],pred_pixels=v['pred_pixels'],gt_pixels=v['gt_pixels']))
        if i%100==0:print(f'SCORING_PROGRESS={i}/2000 ROWS={len(rows)}/88000',flush=True)
    need(len(rows)==88000,'SCORING_COUNT');publish(out/'cases.csv',cb(rows))
    def groups(x):return ['all','bone' if x['bone_present'] else 'no_bone',f'n{x["inc_n"]}' if x['inc_n']<4 else 'n4plus']+(['easy'] if x['easy'] else [])+(['no_k1_no_S1'] if x['no_k1_no_S1'] else [])
    counts=Counter(g for x in meta.values() for g in groups(x));print('STRATUM_COUNTS='+json.dumps(counts),flush=True)
    from collections import defaultdict
    buckets=defaultdict(list)
    for x in rows:
        for g in groups(x):buckets[g,x['method'],x['f']].append(x)
    summary=[]
    for g in STRATA:
        for m in MS:
            for f in FS:
                rr=buckets[g,m,f];need(len(rr)==counts[g],'STRATUM_COUNT');o=dict(stratum=g,method=m,f=f,n_scenes=len(rr))
                for k,fn in [('dice',np.mean),('iou',np.mean),('ar',np.median)]:
                    v=np.array([x[k] for x in rr]);v=v[np.isfinite(v)];o[k+'_valid_n']=len(v);o[k+('_median' if k=='ar' else '_mean')]=float(fn(v)) if len(v) else ''
                summary.append(o)
    publish(out/'summary.csv',cb(summary));mp={(r['stratum'],r['method'],r['f']):r for r in summary}
    lines=['# P1 THRESH SWEEP — F2 VAL only','','Diagnostic only. No threshold selection or application. CPU FP32, batch 8; inference saved before scoring. E1 exact segmentation function with only threshold coefficient parameterized; strict > f*peak is mathematically equivalent to peak normalization for nonzero peak. Zero peak preserves E1 empty prediction. GT |L| > 0.05 unchanged. Undefined metrics excluded individually; valid counts in CSV.','Scene filter no_k1_no_S1 excludes whole scenes containing any k=1 or any equivalent raster radius <2 px; no modification of GT. Easy uses E1 equivalent raster radius sqrt(area/pi).','Index SHA256: '+sha(idxpath),'E1 SHA256: '+E1,'','Scene counts: '+json.dumps(counts),'']
    for g in STRATA:
        lines+=['## '+g+' (n='+str(counts[g])+')','', '| f | B0 Dice | B2 Dice | B3 Dice | MSF Dice | B0 median AR | B2 median AR | B3 median AR | MSF median AR |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for f in FS:
            vals=[mp[g,m,f][k] for k in ('dice_mean','ar_median') for m in MS];lines.append('| '+f'{f:.2f}'+' | '+' | '.join(f'{v:.8f}' if v!='' else 'NA' for v in vals)+' |')
        lines+=['','Descriptive maxima (all exact ties; no selection):']
        for m in MS:
            vals=[(f,mp[g,m,f]['dice_mean']) for f in FS if mp[g,m,f]['dice_mean']!=''];mx=max((v for f,v in vals),default=None);lines.append(f'- {m}: max={mx}; f={[f for f,v in vals if v==mx]}')
        lines+=['']
    publish(report,('\n'.join(lines)+'\n').encode());need(len(list((out/'images').rglob('*.npy')))==8000 and len(list((out/'images').rglob('*.proof.json')))==8000,'OUTPUT_INVENTORY')
    eff2,parents2=chain(root);need(parents2==parents,'CHAIN_CHANGED');files={rel(root,p):sha(p) for p in sorted(out.rglob('*')) if p.is_file()};files[rel(root,report)]=sha(report);need(not set(files)&set(eff2),'NOT_ADDITIVE')
    dest=root/'lock'/f'lock_amendment_{len(parents)+1}.json';obj=dict(schema='MSF_EIT_THRESH_SWEEP_ADDITIVE_V1',authority='Director P1_THRESH_SWEEP step 1/3',base_sha256=BASE,parent_sha256=list(parents.values())[-1],previous_amendments=parents,files=files);need(not dest.exists(),'AMENDMENT_EXISTS')
    for k,h in files.items():verify(root/k,h)
    publish(dest,jb(obj));need(read(dest)==obj,'AMENDMENT_READBACK')
    for k,h in files.items():verify(root/k,h)
    print('\n'.join(lines));print(f'ADDITIVE_AMENDMENT_PASS files={len(files)} PATH={rel(root,dest)} SHA256={sha(dest)}');print('REPORT_SHA256='+sha(report));print('IMAGES=8000 PROOFS=8000 CASE_ROWS=88000 SUMMARY_ROWS=396');print('TEST_USED=NO REAL_DATA_USED=NO TRAINING=NO THRESHOLD_SELECTED=NO');print('P1_THRESH_SWEEP_STEP1_PASS',flush=True)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--selftest':
        ns,orig,_=scorer(Path(sys.argv[2]));selftest(ns,orig)
    else:main(Path(sys.argv[1]))

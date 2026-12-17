"""G2a: simulation test only. Freeze before reading test arrays; no real inference."""
import csv, hashlib, io, json, math, re, runpy, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
R=12.5650935818076
G1='5046b238fdb1055436df5096ecc0bdfaf33802955039d2f1be79990a6aafc8d7'
A10='bf0b9e256fa35e90d26bca9e7a5465e031de1c55cc71ba41f9858b44c3144e38'
REPORT='fecf97351a675c6f1b30796d7c720bb15f871d87e13677e1780de77a72e080c9'
STEP1='2ac84d5a45a2f4c67a1c0d01e07a482c76caf401289b88ee9fdfa63cc04c2a43'
STEP2='f3cba83b931b7eb9ac5b80937480731679f44f968f009d3175115f8377bf4666'
STEP3='d8484d7eadb40c2e07fa153ec9c073429d507889ddac51b9b41ddaddfb601c91'
R2='291fece83435e2ea6c28aa13ca29cee0462ea74c26f57cacd466879e67b25232'
FREEZE='c94e501d7ab22be1e82434f5823c2cba67223d003cb2d22629a16ff8f264b212'
E1MAN='c5c9e9df2db835b4157709e84f613a3fd25237698ed046cc67eb70fb61c07d21'
FS=dict(B0=.65,B1=.5,B2=.08,B3=.30,MSF=.10)
LEARN=('B2','B3','MSF')
def need(x,msg):
    if not x: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def main(root):
    root=root.resolve();need(root.name.lower()=='msf_eit','ROOT');sys.path.insert(0,str(root))
    base=root/'results/P1_THRESH_SWEEP';gbase=root/'results/P1_MSF_G/G1';out=root/'results/P1_MSF_G/G2a';freeze=root/'results/P1_MSF_G/G2_freeze';report=root/'reports/P1_MSF_G_test_sim.md'
    need(not out.exists() and not freeze.exists() and not report.exists(),'G2A_ALREADY_STARTED_STOP')
    need(sha(base/'runner.py')==STEP1,'STEP1_SHA');s=runpy.run_path(str(base/'runner.py'));verify=s['verify'];read=s['read'];pub=s['publish'];jb=s['jb'];cb=s['cb'];rel=s['rel'];eff,parents=s['chain'](root)
    need(len(parents)==10 and parents.get('lock_amendment_10.json')==A10,'CHAIN_10')
    used={}
    def locked(p,h=None):
        k=rel(root,p);need(k in eff,'NOT_LOCKED '+k);need(h is None or eff[k]==h,'LOCK_SHA '+k);verify(p,eff[k]);used[k]=eff[k];return eff[k]
    def checked(p,h):verify(p,h);used[rel(root,p)]=h
    locked(gbase/'runner.py',G1);g1=runpy.run_path(str(gbase/'runner.py'));g1['selftest']();locked(root/'reports/P1_MSF_G_val.md',REPORT);need('SIMULATION_GATE=PASS' in (root/'reports/P1_MSF_G_val.md').read_text(encoding='utf-8'),'G1_GATE')
    locked(gbase/'identity.json');gi=read(gbase/'identity.json');need(abs(gi['R_sim']-R)<1e-12 and gi['n_train']==160000 and gi['scaler_sha256']==s['SC'],'G1_IDENTITY')
    review=root/'reports/DIRECTOR_REVIEW_MSF_G1.md';need(review.is_file(),'DIRECTOR_REVIEW_MISSING');rv=review.read_bytes();need(len(rv)>0,'EMPTY_REVIEW');print('DIRECTOR_REVIEW_SHA256='+sha(review));print(rv.decode('utf-8-sig'))
    locked(base/'runner.py',STEP1);locked(base/'val_ext/runner.py',STEP2);locked(base/'apply/runner.py',STEP3);st3=runpy.run_path(str(base/'apply/runner.py'));csvread=st3['csvread'];boot=st3['boot'];equal=st3['equal'];need(np.allclose(boot([.5]*10,[.4]*10)[:3],.1),'BOOT_SELFTEST');print('BOOT_SELFTEST=PASS')
    ep=root/'code/_executor_p1_e1_r1_v1/e1.py';checked(ep,s['E1']);ns,orig,variant=s['scorer'](ep);s['selftest'](ns,orig);locked(base/'e1_threshold_function.py');need((base/'e1_threshold_function.py').read_text(encoding='utf-8')==variant,'SCORER_PARITY')
    r2=root/'results/P1_MSF_R/R2/runner.py';locked(r2,R2);metric=runpy.run_path(str(r2))['metric']
    up=root/'results/P1_MSF_R/R0/input_v1r.py';locked(up);u=runpy.run_path(str(up))
    for k in ('manifest.csv','msf/data.py','msf/train.py','msf/infer.py','msf/model_msf.py','msf/baselines.py','msf/lock.py'):locked(root/k)
    for k,h in [('ref/j2c2_info.npz','07d8d0b068ae7db1483ca5f5bd47a73ea5944653cd6cc1c1a76f5250daa5dd06'),('ref/protocol_adj208.npz','65af7f333889dcbdaa408c736360a72bcdaef48e452b5483fb51474f5faea43d'),('ref/R_gn_hpf.npz',s['R'])]:checked(root/k,h)
    locked(root/'scalers/V1_C_F1F2_50.npz',s['SC']);fr=base/'apply/frozen_thresholds.json';locked(fr,FREEZE);need(read(fr)['thresholds']==FS,'THRESHOLDS')
    for m,(k,h) in s['CK'].items():locked(root/k,h)
    epm=root/'reports/P1_E1_sim_manifest.json';checked(epm,E1MAN)
    # Additive lock records new frozen contract and runner; already locked inputs remain unchanged.
    contract=dict(schema='MSF_G_G2_FREEZE_V1',R_sim=R,formula='g=R_sim/||v_ref||_2; v_cal=g*v_raw',noise='frozen sample_noise test 50 dB; noisy reference from R0',thresholds=FS,checkpoints=s['CK'],scaler_sha256=s['SC'],threshold_manifest_sha256=FREEZE,dependencies=dict(used),review_sha256=hashlib.sha256(rv).hexdigest(),runner_sha256=sha(Path(__file__)),seed=42,bootstrap_draws=10000,device='CPU',batch_size=8,threads=4,scope='F1/F2 E1 test only',comparators=['B0','B2-G','B3-G','MSF-original'],q1_margin=-.02)
    pub(freeze/'contract.json',jb(contract));pub(freeze/'runner.py',Path(__file__).read_bytes());pub(freeze/'director_review.md',rv)
    def amend(n,files,par):
        dest=root/'lock'/f'lock_amendment_{n}.json';need(not dest.exists(),'AMENDMENT_EXISTS');obj=dict(schema='MSF_G_G2A_ADDITIVE_V1',authority='Director G2a',base_sha256=s['BASE'],parent_sha256=list(par.values())[-1],previous_amendments=par,files=files);
        if n==11:obj['frozen_contract']=contract
        pub(dest,jb(obj));need(read(dest)==json.loads(jb(obj)),'AMENDMENT_READBACK');
        for k,h in files.items():verify(root/k,h)
        print(f'ADDITIVE_AMENDMENT_PASS files={len(files)} PATH={rel(root,dest)} SHA256={sha(dest)}',flush=True);return sha(dest)
    ff={rel(root,p):sha(p) for p in freeze.iterdir()};need(not set(ff)&set(eff),'FREEZE_NOT_ADDITIVE');a11=amend(11,ff,parents);eff11,par11=s['chain'](root);need(par11.get('lock_amendment_11.json')==a11,'FREEZE_CHAIN');print('G2_FREEZE_PASS BEFORE_TEST_READ=YES',flush=True)
    from msf import data as d, train as t, baselines as b
    import torch
    torch.set_num_threads(4);t.seed_everything(42);sc=d.load_scaler(root,'C50');need(sc['sha256']==s['SC'],'SCALER');disk=d.disk_mask(root);need(disk.sum()==3228 and np.array_equal(disk,b.disk_geometry()),'DISK');op=b.load_frozen_operator(root);need(op.sha256==s['R'] and np.array_equal(op.disk_mask,disk),'OPERATOR');proj=b.GNVoltageProjector(op).eval();maskt=torch.from_numpy(disk);models={}
    for m,(k,h) in s['CK'].items():
        verify(root/k,h);ck=torch.load(root/k,map_location='cpu',weights_only=True)
        if m=='B2':
            cfg=ck['model_config'];need(ck['schema']=='P14_B2_RETRAIN_EPOCH_V1' and ck['epoch']==36 and cfg['method']=='B2','B2_SCHEMA');model=b.build_model(cfg)
        else:
            model,cfg=t.make_model(root,m);need((ck['epoch']==40 and ck['config']==cfg) if m=='B3' else (ck['schema']=='P14_R1R2_EPOCH_CKPT_V1' and ck['epoch']==19 and ck['variant']=='R1' and ck['model_config']==cfg),'MODEL_SCHEMA '+m)
        model.load_state_dict(ck['model_state_dict'],strict=True);models[m]=model.to(dtype=torch.float32).eval()
    del ck
    reg=read(epm);need(reg['expected_scenes']==dict(F1=10000,F2=10000),'E1_COUNTS');p=root/'results/tables/P1_E1_sim_scenes.csv';checked(p,reg['files'][rel(root,p)]);old={(r['domain'],r['case_id'],r['method']):r for r in csvread(p)};need(len(old)==100000,'E1_ROWS');latest=d.manifest_latest(root);seen=defaultdict(set);indices=defaultdict(set);rows=[];shards=0
    def dice(img,truth,f):
        ns['image_check'](img,disk);ns['image_check'](truth,disk)
        v=metric(ns,img,truth,disk,f)['dice'];need(math.isfinite(v),'DICE_NONFINITE');return v
    for rp,h in sorted(reg['receipts'].items()):
        p=root/rp;checked(p,h);rec=read(p);ident=rec['identity'];dom=ident['domain'];need(dom in ('F1','F2'),'E1_DOMAIN');need(all(ident[k]==v for k,v in reg['identity'].items()),'E1_RECEIPT_ID');src=ident['source'];need(re.fullmatch(r'data_tok/'+dom+r'/[^/]+\.npz',src) is not None,'TEST_SCOPE');sp=root/src;d.frozen_file(sp,latest);checked(sp,ident['source_sha256']);ip=p.parent/'images.npz';checked(ip,rec['files']['images.npz'])
        with np.load(ip,allow_pickle=False) as a:imgs=a['images'];ids=a['case_ids'].astype(str);need(a['methods'].astype(str).tolist()==['B0','B2','B3','MSF'],'E1_METHOD_ORDER')
        sr=ident['source_rows'];need(imgs.shape==(len(sr),4,64,64) and ids.tolist()==[x[2] for x in sr],'E1_IMAGE_SCHEMA')
        with np.load(sp,allow_pickle=False) as a:
            truth=a['L64'];split=a['split'].astype(str);ix=a['source_index'];cids=a['case_id'].astype(str);ref=a['v_ref'];obj=a['v_obj'];raws=[];refs=[];ys=[]
            for j,si,cid in sr:
                need(split[j]=='test' and int(ix[j])==si and si%10==9 and cids[j]==cid and cid not in seen[dom] and si not in indices[dom],'TEST_ID');seen[dom].add(cid);indices[dom].add(si);kw=dict(train=False,seed=42,epoch=0,source_tag=1 if dom=='F1' else 2,p=int(si));_,raw,nr,des=u['noisy_ratio'](ref[j],obj[j],**kw);r0,d0,_=d.sample_noise(ref[j],obj[j],**kw);need(np.array_equal(raw,r0) and np.array_equal(des,d0) and np.array_equal(des,[50.,50.]),'NOISE_PARITY');raws.append(raw);refs.append(nr);ys.append(truth[j].copy())
        g,x=g1['gain'](np.stack(raws),np.stack(refs),R);new={m:[] for m in LEARN}
        for start in range(0,len(sr),8):
            xx=x[start:start+8];z=torch.from_numpy(d.v1(xx,sc));v=torch.from_numpy(xx.astype(np.float32))
            with torch.inference_mode():
                pred={'B2':models['B2'](proj(v)),'B3':models['B3'](z),'MSF':models['MSF'](z,v_ref=None)};vals={m:t.get_disk_values(a,maskt).cpu().numpy() for m,a in pred.items()}
            for m,a in vals.items():
                need(a.shape==(len(xx),3228) and np.isfinite(a).all(),'PRED_INVALID');im=np.full((len(xx),64,64),np.nan,np.float32);im[:,disk]=a;new[m].append(im)
        new={m:np.concatenate(a) for m,a in new.items()}
        rr=[]
        for i,(j,si,cid) in enumerate(sr):
            row=dict(domain=dom,case_id=cid,source_index=si,source_path=src,source_sha256=ident['source_sha256'],g=float(g[i]));y=ys[i]
            for m in FS:
                r=old[dom,cid,m];need(r['source_sha256']==ident['source_sha256'] and int(r['source_index'])==si,'E1_SOURCE')
                if m=='B1':
                    # B1 keeps half-max at both endpoints; verify E1 image/proof without new inference.
                    bp=root/f'results/B1/{dom}/{cid}.npy';bq=Path(str(bp)+'.proof.json');bh=locked(bp);qh=locked(bq);need(rec['b1'][cid]==[bh,qh] and read(bq)['output_sha256']==bh and bh==r['image_sha256'],'B1_PROOF');im=np.load(bp,allow_pickle=False)
                else:
                    im=imgs[i,['B0','B2','B3','MSF'].index(m)];need(hashlib.sha256(np.ascontiguousarray(im,dtype=np.float32).tobytes()).hexdigest()==r['image_sha256'],'E1_IMAGE_SHA')
                a=dice(im,y,.5);need(equal(a,r['dice']),'E1_DICE_PARITY');row[m+'_half']=a;row[m+'_star']=a if FS[m]==.5 else dice(im,y,FS[m]);row[m+'_original_image_sha256']=r['image_sha256']
                if m in LEARN:
                    im=new[m][i];row[m+'G_half']=dice(im,y,.5);row[m+'G_star']=dice(im,y,FS[m])
            rr.append(row)
        # One archive per E1 receipt, proof anchors bytes, source rows and immutable contract.
        name=f'{dom}_{Path(src).stem}';dest=out/'shards'/name;buf=io.BytesIO();np.savez_compressed(buf,case_ids=ids,source_indices=np.array([r[1] for r in sr]),g=g,methods=np.array(LEARN),images=np.stack([new[m] for m in LEARN],axis=1));pub(dest/'images.npz',buf.getvalue());pub(dest/'cases.csv',cb(rr));pub(dest/'proof.json',jb(dict(source=src,source_sha256=ident['source_sha256'],e1_receipt_sha256=h,freeze_sha256=a11,images_sha256=sha(dest/'images.npz'),cases_sha256=sha(dest/'cases.csv'),n=len(rr))));rows.extend(rr);shards+=1;print(f'G2A_PROGRESS={dom} {len(seen[dom])}/10000 SHARDS={shards}',flush=True)
    need(len(rows)==20000 and shards==40 and all(indices[m]==set(range(9,100000,10)) for m in ('F1','F2')),'TEST_COUNTS')
    summary=[];boots=[];lines=['# MSF-G G2a — simulation test','Post-diagnostic revision. No real data accessed, no training, no threshold selection.','R_sim='+str(R),'Amendment 11 SHA256: '+a11,'Primary half-max; secondary frozen f*. B1 half-max retained for both. B2-G and B3-G receive the same gain as MSF-G.','| Domain | Method | N | Half-max Dice | Frozen f* Dice |','|---|---|---:|---:|---:|']
    for dom in ('F1','F2'):
        rr=sorted([r for r in rows if r['domain']==dom],key=lambda r:r['case_id']);need(len(rr)==10000,'DOMAIN_COUNT')
        for m in (*FS,'B2G','B3G','MSFG'):
            a=float(np.mean([r[m+'_half'] for r in rr]));b0=float(np.mean([r[m+'_star'] for r in rr]));summary.append(dict(domain=dom,method=m,n=len(rr),dice_half=a,dice_star=b0));lines.append(f'| {dom} | {m} | {len(rr)} | {a:.9f} | {b0:.9f} |')
        for m in ('B0','B2G','B3G','MSF','B2','B3'):
            for stage in ('half','star'):
                de,lo,hi,n=boot([r['MSFG_'+stage] for r in rr],[r[m+'_'+stage] for r in rr]);need(n==10000,'BOOT_N');boots.append(dict(domain=dom,comparison='MSFG - '+m,stage=stage,n=n,delta=de,ci95_lower=lo,ci95_upper=hi,draws=10000,seed=42))
    lines+=['','## Paired bootstrap (scene level)','| Domain | Comparison | Endpoint | Delta | 95% CI |','|---|---|---|---:|---|']
    for r in boots:lines.append(f'| {r["domain"]} | {r["comparison"]} | {r["stage"]} | {r["delta"]:.9f} | [{r["ci95_lower"]:.9f}, {r["ci95_upper"]:.9f}] |')
    q=next(r for r in boots if r['domain']=='F1' and r['comparison']=='MSFG - B2G' and r['stage']=='half');lines+=['','## F1 Q1 margin (primary)','Point delta >= -0.02: '+str(q['delta']>=-.02),'95% CI lower >= -0.02: '+str(q['ci95_lower']>=-.02),'Both reported separately; Director determines gate disposition. Secondary f* shown in bootstrap table. B2 and B3 without G denote the original uncalibrated models; these comparisons are supplemental.','G2b=HOLD; MSF-R R3=STOPPED.']
    pub(out/'cases.csv',cb(rows));pub(out/'summary.csv',cb(summary));pub(out/'bootstrap.csv',cb(boots));pub(report,('\n'.join(lines)+'\n').encode());pub(out/'source_sha256.json',jb(used))
    for k,h in used.items():verify(root/k,h)
    for k,h in ff.items():verify(root/k,h)
    eff2,par2=s['chain'](root);need(par2==par11,'CHAIN_CHANGED');files={rel(root,p):sha(p) for p in out.rglob('*') if p.is_file()};files[rel(root,report)]=sha(report);need(not set(files)&set(eff2),'NOT_ADDITIVE');amend(12,files,par2);print('\n'.join(lines));print('REPORT_SHA256='+sha(report));print('MSF_G_G2A_EXECUTION_PASS REAL_DATA=NO TRAINING=NO G2B=HOLD R3=STOPPED',flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))

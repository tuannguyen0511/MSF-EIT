#!/usr/bin/env python3
"""MSF-EIT DIAG_SCALE step 5. CPU FP32; only lymph inference and additive final lock."""
import csv, json, math, hashlib, os, re, sys, io
from pathlib import Path
from collections import defaultdict
import numpy as np
BASE='8238627ca1bf9f94792a44dd261e95dc9481dc5d2c0ed17a587c0da1e54aa7f9'
AM1='0381a53cd5d2c5f378b16d051fd4dfc8856f09257ac2471f677ea777a750905e'
AM2='be08836486cb52b2d54ba8de2868a0b25c636891aef60492208c341bd16e3788'
ALPHA='ad7864c79b9ab1ecd6d0e1086598fb7d5e135b4312a56c800b1df90980f8f52b'
SCALER='d5147d1293fc65f0dace11b75abec215af7332df96d10540ed2303581a19aad2'
R='98f06f8c90a76b477743682dccdcd1a566786937bb57d4ddb5e61128a6e09cb9'
OLD_ROI='336dbbbe4344ec43f7528a1d25d4c230beb94b7510bda3c889b5e62b28a129c6'
OLD_SUM='81085e30bf48c1da41bc2b41f20e0d4d855e32de5a7e6937f99acdb9f190a19f'
E5_SOURCE='2247e8c6e2ff54ceeba9df73c5a12341087873dd94d46c922cfc21f505932866'
METHODS=('B0','B0_LAP','B1','B2','B3','MSF')
CK={
 'B2':('runs/P14_B2_RETRAIN_G27_EPOCHS_C50_S42/epoch_036.pt','954812067abda7e5bba55bbca0bace1cdf88ca10f1542e5ad72ebad160210e11'),
 'B3':('runs/P14_G27_B3_C50_ORIGINAL_FULL40_S42/last.pt','8ba4eafa5df0d5630f3a9856eb20997f5e24c7d6a4bb9528f44bf6e766b56517'),
 'MSF':('runs/P14_R1R2_R1_C50_S42/epoch_019.pt','cf37b3b6ec4e0212cc36e98d1d6e36358735045d2227f1bf1971cbf32d37b24c')}

def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def verify(p,h):
    need(p.is_file() and not p.is_symlink() and sha(p)==h,'SHA_FAIL '+str(p))
def readj(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def readcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def new(p,content):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:f.write(content)
def jbytes(o):return (json.dumps(o,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n').encode()
def csvbytes(rows):
    s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows);return s.getvalue().encode()
def rel(root,p):return p.relative_to(root).as_posix()
def safe(root,r):
    p=root/r;need(not Path(r).is_absolute() and '..' not in Path(r).parts and p.resolve().is_relative_to(root) and not p.is_symlink(),'UNSAFE_PATH '+r);return p

# Exact E5 functions from the SHA-verified original source (technical alias repair did not change these).
def roi_full(image,geom,cavity,decoy):
    from msf import metrics as m
    core=m.roi_metrics(image,geom,cavity,decoy=decoy)
    d=geom.target[cavity]
    roi=d['decoy_valid'] if decoy else d['valid']
    target=d['decoy_target'] if decoy else d['gt']
    use=roi & np.isfinite(image)
    sign=float(core['peak_sign']);peak=float(core['peak_abs'])
    row,col=int(core['peak_row']),int(core['peak_col'])
    component=m.component_at_peak(sign*(image-float(core['mu_bg'])),use,(row,col),peak)
    n=int(component.sum());hit=int(np.count_nonzero(component & target));total=int(target.sum())
    precision=hit/n if n else 0.0;recall=hit/total if total else float('nan')
    need(abs(float(core['dice'])-(2*hit/(n+total) if n+total else float('nan')))<1e-12,'DICE_METRICS_DIFFERENT')
    return dict(hit=int(core['hit']),cnr=float(core['cnr']),abs_cnr=float(core['abs_cnr']),
                pe_mm=float(core['pe_mm']),dice=float(core['dice']),precision=float(precision),
                recall=float(recall),pred_pixels=n,overlap_pixels=hit,gt_pixels=total)

def number(x):return '' if x is None or not math.isfinite(float(x)) else float(x)

# E5 P2 loop: median of available finite decoy CNRs in the same frame;
# strict >, no valid denominator for a target with undefined CNR.
def with_p2(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['case_id'],r['method']].append(r)
    for rr in groups.values():
        need(len(rr)==4 and {int(r['cavity']) for r in rr}=={1,2,3,4},'FOUR_CAVITIES')
        decoys=[float(r['decoy_abs_cnr']) for r in rr if r['decoy_abs_cnr']!='']
        pivot=float(np.median(decoys)) if decoys else None
        for r in rr:
            r['p2']=int(float(r['abs_cnr'])>pivot) if pivot is not None and r['abs_cnr']!='' else ''
    return rows

def counts(rows):
    n=len(rows);need(n>0,'EMPTY_GROUP')
    p=[int(r['p2']) for r in rows if r['p2']!='']
    return (sum(int(float(r['hit'])) for r in rows),sum(int(float(r['decoy_hit'])) for r in rows),n,sum(p),len(p))

def check_original(rows,summary):
    need(len(rows)==1680 and len(summary)==72,'ORIGINAL_E5_COUNTS')
    with_p2(rows)
    for s in summary:
        sub=[r for r in rows if all(str(r[k])==str(s[k]) for k in ('definition','session','pct','method'))]
        want=tuple(int(s[k]) for k in ('p1_target_hit','p1_decoy_hit','n_targets_observed','p2','p2_valid'))
        need(counts(sub)==want,'ORIGINAL_P1_P2_PARITY')
    print('E5_ORIGINAL_P1_P2_PARITY=72/72 PASS',flush=True)

def chain(root):
    lock=root/'lock'; verify(lock/'lock.json',BASE)
    verify(lock/'lock_amendment_1.json',AM1);verify(lock/'lock_amendment_2.json',AM2)
    main=readj(lock/'lock.json')['files']; a1=readj(lock/'lock_amendment_1.json')
    effective=dict(main)
    for src,dst in a1['renames'].items():
        need(src in effective and not (root/src).exists(),'VOID_PATH_PRESENT');del effective[src]
    effective.update(a1['files'])
    paths=sorted(lock.glob('lock_amendment_*.json'),key=lambda p:int(re.fullmatch(r'lock_amendment_(\d+)\.json',p.name).group(1)))
    need([p.name for p in paths]==[f'lock_amendment_{i}.json' for i in range(1,len(paths)+1)],'AMENDMENT_CHAIN_GAP')
    parent=AM1
    for p in paths[1:]:
        a=readj(p);need(a.get('base_sha256')==BASE and a.get('parent_sha256')==parent and isinstance(a.get('files'),dict),'UNSUPPORTED_AMENDMENT_CHAIN '+str(p))
        for k,v in a['files'].items():
            need(k not in effective or effective[k]==v,'NONADDITIVE_AMENDMENT '+k)
            verify(safe(root,k),v)
        effective.update(a['files']);parent=sha(p)
    # Base checker handles amendment 1's authorized replacements.
    return main,effective,[(p.name,sha(p)) for p in paths]

def load_image(p,disk):
    x=np.load(p,allow_pickle=False)
    need(x.shape==(64,64) and x.dtype==np.float32 and np.array_equal(np.isfinite(x),disk) and np.isnan(x[~disk]).all(),'IMAGE_LAYOUT '+str(p))
    return x

def proof_path(p):
    q=Path(str(p)+'.proof.json');r=p.with_suffix('.proof.json')
    need(q.is_file()!=r.is_file(),'PROOF_MISSING_OR_AMBIGUOUS '+str(p));return q if q.is_file() else r

def check_diag(root,base,domain,cases,a,disk,main):
    # Verify all expected scaled images against the step's saved proofs.
    paths=[]
    for case,source in cases:
        for m,(ck,hs) in CK.items():
            p=base/domain/m/(case+'.npy');q=proof_path(p);pr=readj(q)
            need(pr.get('output_sha256')==sha(p) and pr.get('checkpoint_sha256')==hs and pr.get('alpha_sha256')==ALPHA and pr.get('alpha')==float(a['domains'][domain]['alpha_D']) and pr.get('scaler_sha256')==SCALER and pr.get('source_sha256')==main[source] and pr.get('method')==m and pr.get('case_id')==case,'DIAG_PROOF '+str(p))
            load_image(p,disk);paths.append(p)
    need(set(paths)==set((base/domain).rglob('*.npy')),'UNEXPECTED_DIAG_IMAGES '+domain)
    return len(paths)

def run_lymph(root,base,main,a,disk,old,metrics):
    import torch
    from msf import data as d, train as t, baselines as b
    entries=[];oldmap={(r['case_id'],r['method'],int(r['cavity'])):r for r in old}
    need(len(oldmap)==1680,'DUPLICATE_ORIGINAL_ROW')
    geom=metrics.load_geometry(root);need(np.array_equal(geom.disk,disk),'LYMPH_DISK_MISMATCH')
    for domain in ('lymph_fd','lymph_wfd'):
        definition=domain.split('_')[1]; dd=a['domains'][domain]; paths=sorted(dd['source_files']);need(len(paths)==35 and len(set(paths))==35,'LYMPH_COUNT')
        alpha=float(dd['alpha_D']);need(math.isfinite(alpha) and alpha>0,'ALPHA_INVALID')
        print(f'ALPHA_{domain.upper()}={alpha:.17g} ALPHA_RECOMPUTED=NO',flush=True)
        expected={r['source'] for r in old if r['definition']==definition};need(set(paths)==expected,'LYMPH_SOURCE_REGISTRY')
        for s in paths:
            p=safe(root,s);verify(p,main[s]);case=p.stem
            mm=re.fullmatch(r'lymph_(3|5|7|9)pct_([ab])_(50|60|70|80|90|100)k_(fd|wfd)',case);need(mm is not None,'LYMPH_NAME')
            pct,session,freq,df=mm.groups();need(df==definition,'VDEF_FILENAME')
            with np.load(p,allow_pickle=False) as f:
                need(str(f['case_id'].item())==case.rsplit('_',1)[0] and str(f['v_def'].item())==definition and str(f['system_id'].item())=='lymph' and str(f['split'].item())=='test','SOURCE_METADATA '+s)
                raw=np.asarray(f['v_raw'],np.float64);need(raw.shape==(208,) and np.isfinite(raw).all(),'RAW_SHAPE')
                need(np.array_equal(f['mask_id'],geom.mask),'GT64_MISMATCH '+s)
            for m in METHODS:
                op=root/'results/P1_OPTION_A_E3_E5_V1/lymph'/m/(case+'.npy');pr=readj(proof_path(op));h=sha(op)
                need(pr.get('output_sha256',pr.get('image_sha256'))==h and pr.get('case_id')==case and pr.get('method')==m and pr.get('source_sha256')==main[s] and pr.get('official_lock_sha256',pr.get('main_lock_sha256'))==BASE,'ORIGINAL_PROOF '+str(op))
                if m in CK:need(pr.get('checkpoint_sha256')==CK[m][1] and pr.get('scaler_sha256')==SCALER,'ORIGINAL_CHECKPOINT_PROOF')
                load_image(op,disk)
                for c in range(1,5):
                    r=oldmap[case,m,c];need(r['image_sha256']==h and r['source']==s and r['session']==session and r['pct']==pct and r['freq_khz']==freq and r['definition']==df,'ORIGINAL_ROW_IDENTITY')
            entries.append((domain,case,s,raw,alpha))
    need(len(entries)==70,'TOTAL_LYMPH_COUNT');print('LYMPH_SOURCE_SHA=70/70 ORIGINAL_IMAGE_PROOF_SHA=420/420 PASS',flush=True)
    for domain in ('lymph_fd','lymph_wfd'):need(not (base/domain).exists(),'OUTPUT_NAMESPACE_EXISTS '+domain)
    for p in (base/'lymph_cases.csv',base/'lymph_summary.csv',base/'step5_runner.py',base/'lymph_completion.json',root/'reports/P1_DIAG_SCALE_lymph.md'):need(not p.exists(),'OUTPUT_EXISTS '+str(p))
    torch.set_num_threads(4);t.seed_everything(42);torch.set_grad_enabled(False);dev=torch.device('cpu')
    scaler=d.load_scaler(root,branch='C50');need(scaler['sha256']==SCALER,'SCALER_SHA')
    op=b.load_frozen_operator(root);need(op.sha256==R and np.array_equal(op.disk_mask,disk),'GN_SHA_OR_DISK')
    projector=b.GNVoltageProjector(op).to(dev).eval();models={}
    for m,(rp,h) in CK.items():
        need(main[rp]==h,'CHECKPOINT_REGISTRY');verify(root/rp,h);print('PRELOAD_CHECKPOINT_SHA='+m+' '+h,flush=True)
        ck=torch.load(root/rp,map_location='cpu',weights_only=True)
        if m=='B2':
            cfg=ck['model_config'];need(ck.get('schema')=='P14_B2_RETRAIN_EPOCH_V1' and ck['epoch']==36 and cfg['method']=='B2','B2_SCHEMA');model=b.build_model(cfg)
        else:
            model,cfg=t.make_model(root,m)
            if m=='B3':need(ck['epoch']==40 and ck['config']==cfg,'B3_SCHEMA')
            else:need(ck.get('schema')=='P14_R1R2_EPOCH_CKPT_V1' and ck['variant']=='R1' and ck['epoch']==19 and ck['model_config']==cfg,'MSF_SCHEMA')
        model.load_state_dict(ck['model_state_dict'],strict=True);model.to(device=dev,dtype=torch.float32).eval()
        if m=='B2':need(np.isclose(float(model.gn_std.item()),float(cfg['gn_std']),rtol=1e-7,atol=0),'GN_STD');print('B2_GN_STD='+str(model.gn_std.item()),flush=True)
        models[m]=model;del ck
    maskt=torch.from_numpy(disk);after=[]
    with torch.inference_mode():
        for i,(domain,case,s,raw,alpha) in enumerate(entries,1):
            scaled=alpha*raw;z=torch.from_numpy(d.v1(scaled,scaler)[None]).to(dtype=torch.float32);v=torch.from_numpy(scaled.astype(np.float32)[None]);gn=projector(v)
            preds={'B2':models['B2'](gn),'B3':models['B3'](z),'MSF':models['MSF'](z,v_ref=None)}
            for m in METHODS:
                if m not in CK:
                    after.extend(dict(oldmap[case,m,c]) for c in range(1,5));continue
                vals=t.get_disk_values(preds[m],maskt);need(tuple(vals.shape)==(1,3228) and torch.isfinite(vals).all().item(),'PRED_SHAPE')
                img=np.full((64,64),np.nan,np.float32);img[disk]=vals[0].cpu().numpy();metrics.verify_image(img,geom,m)
                p=base/domain/m/(case+'.npy');p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as f:np.save(f,img,allow_pickle=False)
                pr={'schema':'P1_DIAG_SCALE_LYMPH_PROOF_V1','analysis':'post_hoc','domain':domain,'case_id':case,'method':m,'seed':42,'alpha':alpha,'alpha_sha256':ALPHA,'source_file':s,'source_sha256':main[s],'checkpoint_file':CK[m][0],'checkpoint_sha256':CK[m][1],'scaler_sha256':SCALER,'base_lock_sha256':BASE,'gn_operator_sha256':R if m=='B2' else None,'gn_std':float(models['B2'].gn_std.item()) if m=='B2' else None,'device':'cpu','precision':'float32','torch_version':str(torch.__version__),'finite_pixels':3228,'nan_pixels':868,'output_sha256':sha(p)}
                new(Path(str(p)+'.proof.json'),jbytes(pr));img=load_image(p,disk)
                for c in range(1,5):
                    r=dict(oldmap[case,m,c]);r['image_sha256']=sha(p)
                    r.update({k:number(v) for k,v in roi_full(img,geom,c,False).items()});r.update({'decoy_'+k:number(v) for k,v in roi_full(img,geom,c,True).items()});after.append(r)
            print(f'LYMPH_PROGRESS={i}/70 IMAGES={i*3}/210',flush=True)
    need(len(after)==1680,'AFTER_ROW_COUNT');with_p2(after)
    for domain in ('lymph_fd','lymph_wfd'):
        cs=[(c,s) for d,c,s,*_ in entries if d==domain];need(check_diag(root,base,domain,cs,a,disk,main)==105,'LYMPH_IMAGE_COUNT')
    paired=[];amap={(r['case_id'],r['method'],int(r['cavity'])):r for r in after};need(set(amap)==set(oldmap),'PAIRED_KEYS')
    fields=[k for k in old[0] if k not in ('case_id','source','pct','session','freq_khz','definition','method','cavity')]
    for key,r in oldmap.items():
        q=amap[key];row={k:v for k,v in r.items() if k not in fields}
        row.update({k+'_before':r[k] for k in fields});row.update({k+'_after':q[k] for k in fields});paired.append(row)
    summaries=[]
    for definition in ('fd','wfd'):
        for session,n in (('a',23),('b',12)):
            for m in METHODS:
                for pct in ('all',*(('3','5','7','9') if session=='a' else ('7','9'))):
                    for cav in ('all',1,2,3,4):
                        def select(rows):return [r for r in rows if r['definition']==definition and r['session']==session and r['method']==m and (pct=='all' or r['pct']==pct) and (cav=='all' or int(r['cavity'])==cav)]
                        x=counts(select(old));y=counts(select(after));need(x[2]==y[2],'GROUP_SIZE')
                        if pct=='all':need(x[2]==n*(4 if cav=='all' else 1),'MAIN_AUX_DENOMINATOR')
                        row={'definition':definition,'session':session,'method':m,'pct':pct,'cavity':cav}
                        for stage,values in (('before',x),('after',y)):
                            row.update({k+'_'+stage:v for k,v in zip(('hit','decoy_hit','observed','p2','p2_valid'),values)})
                        summaries.append(row)
    report=['# P1 DIAG_SCALE lymph — chẩn đoán hậu kiểm','', 'Post-hoc only; no model selection or training. 70 frames, 210 scaled CPU FP32 images. B0/B0_LAP/B1 unchanged. E5 roi_full exact source; E5 P2 finite-decoy median and strict >; no threshold changes. fd primary, wfd auxiliary. Main a: 23 per definition, supplementary b: 12; Cavity IDs 1–4 correspond to I–IV; 5%/100 kHz missing, not imputed. Frequency pairs are not independent biological replicates.','',f'E5 original source SHA: {E5_SOURCE}. Original 72 aggregate P1/P2 rows reproduced exactly before inference.','', 'P1 = target Hit and decoy Hit counts / observed. P2 = count / valid targets; denominator may differ.','']
    for df in ('fd','wfd'):
        for sess in ('a','b'):
            report += [f'## {df}, session {sess} ({"main" if sess=="a" else "supplementary"})','', '| Method | BSA % | Cavity | Hit original → after | Hit decoy original → after | P2 original → after |','|---|---|---|---|---|---|']
            for r in summaries:
                if r['definition']!=df or r['session']!=sess:continue
                fmt=lambda k,den: f"{r[k+'_before']}/{r[den+'_before']} → {r[k+'_after']}/{r[den+'_after']}"
                report.append(f"| {r['method']} | {r['pct']} | {r['cavity']} | {fmt('hit','observed')} | {fmt('decoy_hit','observed')} | {fmt('p2','p2_valid')} |")
            report.append('')
    outputs={base/'lymph_cases.csv':csvbytes(paired),base/'lymph_summary.csv':csvbytes(summaries),base/'step5_runner.py':Path(__file__).read_bytes()}
    for p,content in outputs.items():new(p,content)
    report += ['## Integrity']+[f'- {rel(root,p)}: {sha(p)}' for p in outputs]
    rp=root/'reports/P1_DIAG_SCALE_lymph.md';new(rp,('\n'.join(report)+'\n').encode());outputs[rp]=None
    receipt={'schema':'P1_DIAG_SCALE_LYMPH_COMPLETE_V1','alpha_sha256':ALPHA,'files':{rel(root,p):sha(p) for p in outputs},'images':210,'paired_rows':1680}
    for domain in ('lymph_fd','lymph_wfd'):
        for p in (base/domain).rglob('*'):
            if p.is_file():receipt['files'][rel(root,p)]=sha(p)
    new(base/'lymph_completion.json',jbytes(receipt));print('LYMPH_STEP5_PASS IMAGES=210 PAIRED_ROWS=1680',flush=True)

def finalize(root,base,main,effective,parents,a,disk):
    # Do not claim completion of the four-domain experiment without Step 4 outputs.
    receipt=readj(base/'lymph_completion.json');need(receipt['schema']=='P1_DIAG_SCALE_LYMPH_COMPLETE_V1' and receipt['alpha_sha256']==ALPHA and receipt['images']==210 and receipt['paired_rows']==1680,'LYMPH_RECEIPT')
    for k,v in receipt['files'].items():verify(safe(root,k),v)
    verify(base/'kit4_cases.csv','b2208e85a203ecd5013cf5f6301d50f13bb1308424379b2eb0eee527df4a368d')
    verify(root/'reports/P1_DIAG_SCALE_kit4.md','d89a0f796f6cad66ee2eb2f284d3663fb3fd3385fdaaed18fc68ccd64858e3dc')
    dendoc=root/'reports/P1_DIAG_SCALE_deng.md';dencsv=base/'deng_cases.csv'
    need(dendoc.is_file() and dencsv.is_file(),'STEP4_DENG_REPORT_OR_CSV_MISSING; LYMPH_COMPLETE; FINAL_LOCK_NOT_CREATED')
    reports=[root/'reports/P1_DIAG_SCALE_kit4.md',dendoc,root/'reports/P1_DIAG_SCALE_lymph.md']
    oldtables={'kit4':root/'results/tables/P1_E3_KIT4_quant_cases.csv','deng':root/'results/tables/P1_G3_Deng_79_scenes_rescored.csv'}
    verify(oldtables['kit4'],'f99ef4507bf927d1122235dad7d001d4281c07ec1f86edd8a9a299cf8844dee6');verify(oldtables['deng'],'9b4630eede16b3d9ab8c9260dd21f34228a6da9f0a43c53dcc8106c2198e10d7')
    lines=['# P1 DIAG_SCALE — chẩn đoán hậu kiểm','', 'Post-hoc diagnostic, not a primary result. No threshold tuning or model selection. All domain coefficients were fixed before inference from unlabeled frames and the 20,000 C50 simulation validation frames. CPU FP32 for KIT4 and lymph; consult Deng subreport for device. Domain-level normalization is not prospective validation.','',f'Reference median L2 = {a["ref"]:.12g}; n = {a["ref_n"]}. Alpha SHA256: {ALPHA}. Scaler SHA256: {SCALER}.','', '| Domain | Frames | Median L2 | Alpha | Median abs z before/after | P99 before/after | Clip % before/after |','|---|---:|---:|---:|---|---|---|']
    for domain in ('kit4','deng','lymph_fd','lymph_wfd'):
        q=a['domains'][domain];x=q['z_before'];y=q['z_after'];f=lambda k:f'{x[k]:.8g} / {y[k]:.8g}'
        lines.append(f'| {domain} | {q["n_frames"]} | {q["m_D"]:.10g} | {q["alpha_D"]:.12g} | {f("median_abs_z")} | {f("p99_abs_z")} | {f("pct_abs_z_gt_8")} |')
    for domain,n in (('kit4',22),('deng',79)):
        original=readcsv(oldtables[domain]);rows=readcsv(base/(domain+'_cases.csv'));methods=('B0','B1','B2','B3','MSF')
        oldmap={(r['case_id'],r['method']):r for r in original};mp={(r['case_id'],r['method']):r for r in rows};need(len(original)==len(rows)==len(oldmap)==len(mp)==n*5 and set(oldmap)==set(mp),'STEP4_OR_STEP3_CASE_KEYS '+domain)
        cases=sorted({k[0] for k in mp});srcs=[(c,f'data_tok/{domain}/eit_real_{c.rsplit("_",1)[1]}.npz') for c in cases]
        need(set(s for c,s in srcs)==set(a['domains'][domain]['source_files']),'DOMAIN_SOURCE_REGISTRY')
        need(check_diag(root,base,domain,srcs,a,disk,main)==n*3,'IMAGE_COUNT')
        for k,r in mp.items():
            need(abs(float(r['dice_before'])-float(oldmap[k]['dice']))<1e-8,'ORIGINAL_DICE_MISMATCH')
            if k[1] in ('B0','B1'):need(float(r['dice_after'])==float(r['dice_before']),'BASELINE_DICE_CHANGED')
            else:
                p=base/domain/k[1]/(k[0]+'.npy');need(r.get('after_image_sha256')==sha(p),'SCORE_IMAGE_SHA '+str(p))
                if 'after_proof_sha256' in r:need(r['after_proof_sha256']==sha(proof_path(p)),'SCORE_PROOF_SHA '+str(p))
        lines += ['',f'## {domain.upper()} — {n} paired cases','', '| Method | Dice original | Dice after | Delta | 95% paired CI |','|---|---:|---:|---:|---|']
        idx=np.random.default_rng(42).integers(0,n,size=(10000,n))
        for m in methods:
            x=np.array([float(mp[c,m]['dice_before']) for c in cases]);y=np.array([float(mp[c,m]['dice_after']) for c in cases]);need(np.isfinite(x).all() and np.isfinite(y).all(),'DICE_NONFINITE');d=y-x;lo,hi=np.quantile(d[idx].mean(1),[.025,.975]);lines.append(f'| {m} | {x.mean():.9g} | {y.mean():.9g} | {d.mean():.9g} | [{lo:.9g}, {hi:.9g}] |')
        d=np.array([float(mp[c,'MSF']['dice_after'])-float(mp[c,'B0']['dice_before']) for c in cases]);lo,hi=np.quantile(d[idx].mean(1),[.025,.975]);lines.append(f'\nMSF after − B0 original: {d.mean():.9g} [{lo:.9g}, {hi:.9g}]. 10,000 paired resamples, seed 42.\n')
    lines += ['## Lymph fd and wfd — aggregate P1/P2','', '| Definition | Session | Method | Hit original → after | Decoy Hit original → after | P2 original → after |','|---|---|---|---|---|---|']
    for r in readcsv(base/'lymph_summary.csv'):
        if r['pct']!='all' or r['cavity']!='all':continue
        f=lambda k,den:f"{r[k+'_before']}/{r[den+'_before']} → {r[k+'_after']}/{r[den+'_after']}"
        lines.append(f"| {r['definition']} | {r['session']} | {r['method']} | {f('hit','observed')} | {f('decoy_hit','observed')} | {f('p2','p2_valid')} |")
    lines += ['', 'Main a = 23 frames/92 cavities per definition; supplementary b = 12/48. P2 valid denominators shown; missing 5%/100 kHz not imputed. See lymph report for cavities I–IV and concentration strata.', '', '## Subreports and integrity']
    lines += [f'- {rel(root,p)}: {sha(p)}' for p in reports]
    lines += ['', 'The primary results remain unchanged. No scientific decision or checkpoint selection by Executor. Group C remains on hold.']
    # Verify all 513 images and proof pairs, including no extras inside image trees.
    for domain in ('lymph_fd','lymph_wfd'):
        cs=[(Path(s).stem,s) for s in a['domains'][domain]['source_files']];need(check_diag(root,base,domain,cs,a,disk,main)==105,'LYMPH_COUNT')
    need(len(list(base.rglob('*.npy')))==513,'TOTAL_DIAG_IMAGE_COUNT')
    need(len(list(base.rglob('*.proof.json')))==513,'TOTAL_DIAG_PROOF_COUNT')
    out=root/'reports/P1_DIAG_SCALE.md';need(not out.exists(),'FINAL_REPORT_EXISTS')
    # Guard concurrent amendment creation; require identical chain at commit.
    _,_,now=chain(root);need(now==parents,'LOCK_CHAIN_CHANGED_DURING_RUN')
    dest=root/'lock'/f'lock_amendment_{len(parents)+1}.json';need(not dest.exists(),'AMENDMENT_EXISTS')
    # No overwrite of any existing reports, models or prior locks.
    new(out,('\n'.join(lines)+'\n').encode())
    files={}
    for p in sorted(list(base.rglob('*'))+list((root/'reports').glob('P1_DIAG_SCALE*.md'))):
        need(not p.is_symlink(),'DIAG_SYMLINK '+str(p))
        if p.is_file():
            k=rel(root,p);v=sha(p);need(k not in effective or effective[k]==v,'AMENDMENT_OVERLAP '+k);files[k]=v
    obj={'schema':'MSF_EIT_DIAG_SCALE_ADDITIVE_V1','authority':'Director DIAG_SCALE step 5/5','base_sha256':BASE,'parent_sha256':parents[-1][1],'previous_amendments':dict(parents),'files':files}
    for k,v in files.items():verify(safe(root,k),v)
    _,_,now=chain(root);need(now==parents,'LOCK_CHAIN_CHANGED_BEFORE_COMMIT')
    new(dest,jbytes(obj));need(readj(dest)==obj,'AMENDMENT_READBACK')
    for k,v in files.items():verify(safe(root,k),v)
    print('\n'.join(lines),flush=True)
    print(f'DIAG_ADDITIVE_AMENDMENT_CHECK_PASS files={len(files)}\nAMENDMENT_PATH={rel(root,dest)} SHA256={sha(dest)}',flush=True)
    print(f'FINAL_REPORT={rel(root,out)} SHA256={sha(out)}',flush=True)
    print('TOTAL_DIAG_IMAGES=513 TOTAL_DIAG_PROOFS=513\nNEW_TRAINING=NO PRIMARY_RESULTS_OVERWRITTEN=NO ALPHA_RECOMPUTED=NO GROUP_C_STARTED=NO\nDIAG_SCALE_STEP5_PASS',flush=True)

def main(root):
    root=root.resolve();need(root.name.lower()=='msf_eit','PROJECT_ROOT');sys.dont_write_bytecode=True;sys.path.insert(0,str(root));os.environ['CUDA_VISIBLE_DEVICES']='-1'
    base=root/'results/P1_DIAG_SCALE';print('PROJECT_ID=MSF-EIT TASK_ID=DIAG_SCALE_STEP5 MODE=LYMPH_AND_FINALIZE CPU_FP32',flush=True)
    mainlock,effective,parents=chain(root)
    for k in ('msf/lock.py','msf/metrics.py','msf/data.py','msf/train.py','msf/baselines.py','msf/model_msf.py','ref/lymph_mask_id_paper1_gt.npz','data_thuctien/Lymphe/Phantom4Hole_GT_candidate_256.mat','scalers/V1_C_F1F2_50.npz'):
        verify(root/k,effective[k])
    from msf import lock as lk, metrics, data
    lk.check(root,'lock/lock.json');lk.verify_approved(root)
    verify(base/'alpha.json',ALPHA);a=readj(base/'alpha.json');need(a['ref_n']==20000 and a['scaler_sha256']==SCALER and a['base_lock_sha256']==BASE and a['labels_used'] is False,'ALPHA_SCHEMA')
    disk=data.disk_mask(root);need(disk.shape==(64,64) and disk.sum()==3228,'DISK_SCHEMA')
    op=root/'results/tables/P1_E5_lymph_ROI_70x6x4.csv';sp=root/'results/tables/P1_E5_lymph_Table2_P1P2.csv';verify(op,OLD_ROI);verify(sp,OLD_SUM)
    old=readcsv(op);check_original(old,readcsv(sp))
    if not (base/'lymph_completion.json').exists():run_lymph(root,base,mainlock,a,disk,old,metrics)
    else:print('LYMPH_RECEIPT_EXISTS; NO_REPEAT_INFERENCE',flush=True)
    finalize(root,base,mainlock,effective,parents,a,disk)

if __name__=='__main__':main(Path(sys.argv[1]))

"""B5 HF3: Route B only, Python SHA256. reduced-measurement EIDORS gate only. CPU, no training."""
import os,sys
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
import csv,json,re,runpy,subprocess,time,traceback,hashlib
from pathlib import Path
import numpy as np
from scipy import io,linalg
HF1_REG='8c9a81d1098998c1850e5464b710c41054444dcfa8496f8663d1d2b2df5c51af'
HF1_REPORT='8543aa3498854df72115f2c824ca4eeb26f2024acf631d73697f88077a71ed64'
HF1_PY='d15a7a972844aa8adda9ff1008fd8d53e0bd9296b37e36a72efb1aba3621197f'
HF1_M='35d3d3621c14f7528e7cda386a2b1e11f2ed44a44c90ffe558a1ffe0647d10b0'
HF1_LOG='17d22768ebe3b405c3a5005745ebce9968a8887d0644697de9a7530ae7016cb4'
HF1_RECEIPT='fbe272d8868af7fcd3e3606ed049eb8c0f4c1a67a8e5fa245a33892e2a1f60df'
P0_SHA='d24943a0ee91f42b39a9a0f5b85b6c4b73c0ea18fae491c7138531a901d12a90'
HF2_REG='909576f53b71744bd9e7378f9f19984eed0e2c73dcf2e48c2d6247d0a3fe2a2f'
HF2_REPORT='36825d79a84ed42a7fa726e985c43193013f3f590ec556239817c9ee70d7848f'
HF2_LOG='b14d87700a4d8278664f515a64dc6e4df290a68eb552014eef31cd4f796a624c'
HF2_RECEIPT='81581d5bfb7f61e8b03410b9c15c81e5be62fad97df569a5252e34911efa45f7'
HF2_PY='9c68d5d2d674a81671b943091f44425278a004fbc75b5ad251fd5959a14eac18'
HF2_M='536094e44bc0135949a102f951b4b680c9aa0d4371c2a5a5c4a40019770f5149'
TOL=1e-6
EROOT=Path(r'E:\Tuan\eidors-v3.12-ng\eidors-v3.12-ng')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def need(x,msg):
    if not bool(x):raise RuntimeError(msg)
def check(p,h):
    need(Path(p).is_file() and sha(p)==h,'SHA_FAIL '+str(p));return Path(p)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def js(p,x):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def csvout(p,rows):
    need(len(rows)>0,'EMPTY_CSV')
    with Path(p).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load_csv(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def source_key(p):
    return os.path.normcase(str(Path(p).resolve(strict=True)))

def snapshot_m(eroot,extra=()):
    # Cover dynamically resolved Jacobian implementation and helper evidence,
    # before MATLAB reveals which files it selected. No Java or MATLAB hashing.
    need(eroot.is_dir(),'EIDORS_ROOT_MISSING')
    def fail(e):raise e
    paths=[]
    for folder,dirs,files in os.walk(eroot,onerror=fail):
        paths.extend(Path(folder)/n for n in files if n.lower().endswith('.m'))
    need(bool(paths),'EIDORS_M_FILES_MISSING')
    paths.extend(map(Path,extra))
    return {k:sha(k) for k in sorted({source_key(p) for p in paths})}

def checked_evidence(raw,before,after):
    need(isinstance(raw,list) and bool(raw),'B_SOURCE_EVIDENCE_EMPTY')
    result=[];seen=set();found=False
    for r in raw:
        p=Path(r['path']);k=source_key(p)
        need(k not in seen and k in before and k in after and before[k]==after[k],'B_SOURCE_HASH_OR_PATH '+str(p));seen.add(k)
        lines=r.get('lines',[])
        if isinstance(lines,str):lines=[lines]
        text=p.read_text(encoding='utf-8-sig',errors='replace').splitlines()
        for line in lines:
            n,sep,content=line.partition(': ');need(sep and n.isdigit() and 1<=int(n)<=len(text) and text[int(n)-1]==content,'B_SOURCE_LINE_MISMATCH '+str(p))
            found=found or 'meas_pattern' in content
        result.append(dict(path=str(p),sha256=before[k],sha256_before=before[k],sha256_after=after[k],lines=lines))
    need(found,'B_SOURCE_MEAS_PATTERN_EVIDENCE')
    return result

def main(root):
    root=root.resolve();base=root/'reports/_PILOT_S3';old=base/'P0b_HF1';hf2=base/'P0b_HF2';out=base/'P0b_HF3';report=root/'reports/PILOT_S3_P0b_HF3.md'
    need(root.name.lower()=='msf_eit' and Path(__file__).resolve().parent==out,'INSTALL_PATH');need(not report.exists() and not (out/'started.json').exists(),'ALREADY_ATTEMPTED')
    start=time.perf_counter();stages=[];stage='PREFLIGHT';prior={};protected={};sources={};contract=None;route='NONE';p0=None
    def note(s,status,**kw):
        stages.append(dict(stage=s,status=status,**kw));print(s+'='+status+' '+json.dumps(kw,allow_nan=False),flush=True)
    try:
        review=root/'reports/DIRECTOR_REVIEW_PILOT_S3_P0b_HF2.md';need(review.is_file() and review.read_text(encoding='utf-8-sig').strip(),'REVIEW_MISSING');print('=== DIRECTOR REVIEW ===\n'+review.read_text(encoding='utf-8-sig')+'\n=== END DIRECTOR REVIEW ===',flush=True)
        check(old/'pilot_s3_p0b_hf1.py',HF1_PY);check(old/'pilot_s3_p0b_hf1_export.m',HF1_M);check(old/'output_sha256.json',HF1_REG);check(root/'reports/PILOT_S3_P0b_HF1.md',HF1_REPORT);check(old/'HF1_execution.log',HF1_LOG);check(old/'final_receipt.json',HF1_RECEIPT)
        for name,digest in [('pilot_s3_p0b_hf2.py',HF2_PY),('pilot_s3_p0b_hf2_export.m',HF2_M),('output_sha256.json',HF2_REG),('HF2_execution.log',HF2_LOG),('final_receipt.json',HF2_RECEIPT)]:check(hf2/name,digest)
        check(root/'reports/PILOT_S3_P0b_HF2.md',HF2_REPORT)
        check(root/'reports/DIRECTOR_REVIEW_PILOT_S3_P0b_HF1.md','5c9d4deeddbc980df080352e125cfb4ae43fa34adf0e8688e3e5130deb9aeb3d')
        r2=read(hf2/'output_sha256.json');need(len(r2)==13,'HF2_REGISTRY_COUNT')
        for name,digest in r2.items():check(root/name,digest)
        need(read(hf2/'result.json')['status']=='FAIL','HF2_STATUS')
        log2=(hf2/'matlab_gate.log').read_text(encoding='utf-8',errors='replace')
        for marker in ('DIAG_GET_RM J=208x6400 W=208x208 RtR=6400x6400','DIAG_AT_MULTIPLY RM=6400x208 dv=156x1','ROUTE_A_STRUCTURAL_FAIL set=1','ROUTE_A_STRUCTURAL_FAIL set=2','ROUTE_A_RESULT pass=0 unsupported=1 numeric_fail=0','ROUTE_B_AUTHORIZED','no runtime environment for Java applications'):
            need(marker in log2,'HF2_DIAGNOSTIC_MISSING '+marker)
        print('HF2_OUTPUT_SHA_PASS=13/13 ROUTE_A_CLOSED=YES',flush=True)
        h=runpy.run_path(str(old/'pilot_s3_p0b_hf1.py'));check(base/'pilot_s3_p0.py',P0_SHA);p0=runpy.run_path(str(base/'pilot_s3_p0.py'))
        # All three closed registries. P0's original live-log digest was superseded by its closed-log SHA.
        for reg,expected in [(base/'output_sha256.json',h['P0_REG']),(base/'P0b/output_sha256.json',h['P0B_REG']),(old/'output_sha256.json',HF1_REG)]:
            check(reg,expected);r=read(reg)
            for name,digest in r.items():check(root/name,h['P0_LOG'] if name.endswith('/P0_20261209_133438_680349.log') else digest)
            print('REUSED_REGISTRY_PASS',reg.name,len(r),flush=True)
        for p,digest in [(base/'fault_sets.npz',h['FAULT_SHA']),(base/'fault_gain.npz',h['GAIN_SHA']),(base/'val_pairs.csv',h['PAIR_SHA']),(base/'P0b/independent_data_tests.csv','c5cf66c179df28efac7e33b7645732b34aa523f4913517a40444b3b48b70576b'),(root/'reports/PILOT_S3_P0.md',h['P0_REPORT']),(root/'reports/PILOT_S3_P0b.md',h['P0B_REPORT'])]:check(p,digest)
        for n,digest in {**p0['FIX'],**p0['EXPORT_SOURCES']}.items():check(root/n,digest)
        oldresult=read(old/'result.json');need(oldresult['status']=='FAIL','HF1_STATUS')
        for k in ('P0_REUSE','VAL_PAIRS','INDEPENDENT_DATA_PATH','MASKED_ATTENTION','GN_SOURCE_PRECHECK','GN_EXPORT','GN_NECESSARY','PROTECTED_INTEGRITY'):
            need(any(s['stage']==k and s['status']=='PASS' for s in oldresult['stages']),'HF1_PASS_MISSING '+k)
        need(any(s['stage']=='GN_NECESSARY' and s.get('relative_max_error',1)<=TOL for s in oldresult['stages']),'HF1_NECESSARY_RECEIPT')
        protected=p0['protect'](root);prior={p:sha(p) for p in base.rglob('*') if p.is_file() and out not in p.parents};prior.update({p:sha(p) for p in [review,root/'reports/PILOT_S3_P0.md',root/'reports/PILOT_S3_P0b.md',root/'reports/PILOT_S3_P0b_HF1.md',root/'reports/PILOT_S3_P0b_HF2.md',root/'reports/DIRECTOR_REVIEW_PILOT_S3_P0b_HF1.md']})
        contract=read(old/'gn_factors_contract.json');need(contract['director_source_verified'] is False and contract['necessary_relative_max_error']<=TOL,'HF1_CONTRACT');fp=check(old/'gn_factors.npz',contract['factors_sha256']);sources=contract['additional_sources'];need(len(sources)==15,'SOURCE_COUNT')
        for v in sources.values():check(Path(v['path']),v['sha256'])
        for v in contract['sources'].values():p=Path(v['path']);check(p if p.is_absolute() else root/p,v['sha256'])
        mat=check(root/'ref/j2c2_info.mat',contract['saved_model_sha256']);prior.update({root/n:v for n,v in {**p0['FIX'],**p0['EXPORT_SOURCES']}.items()});prior[mat]=contract['saved_model_sha256'];prior[check(root/'reports/DIRECTOR_REVIEW_PILOT_S3_P0.md',h['REVIEW_P0_SHA'])]=h['REVIEW_P0_SHA'];prior[check(root/'reports/_PILOT_S2/F1_train_ids.txt',h['S2_TRAIN_SHA'])]=h['S2_TRAIN_SHA'];h['verify_solver_source'](Path(sources['inv_solve_diff_GN_one_step']['path']))
        note(stage,'PASS',hf1_registry_count=len(read(old/'output_sha256.json')),prior_files=len(prior),necessary_reused=contract['necessary_relative_max_error'],factor_sha256=sha(fp),masked_attention_reused=True)
        js(out/'started.json',dict(review_sha256=sha(review),hf1_registry_sha256=HF1_REG,hf2_registry_sha256=HF2_REG,route_A_closed=True,CPU_only=True))
        stage='PREPARE_GATE';
        with np.load(root/'ref/protocol_adj208.npz',allow_pickle=False) as q:sets,ids,bad=p0['fault_sets'](q['inj'],q['meas'])
        with np.load(base/'fault_sets.npz',allow_pickle=False) as q:need(np.array_equal(bad,q['key_padding_mask']) and np.array_equal(ids,q['electrodes_0based']),'FAULT_PARITY')
        with np.load(base/'fault_gain.npz',allow_pickle=False) as q:gains=q['R_sim']
        with np.load(root/'ref/R_gn_hpf.npz',allow_pickle=False) as q:R=q['R'].astype(np.float64);disk=q['disk_mask'].astype(bool);idx=q['linear_index_matlab_1based'].astype(np.int64).ravel()
        with np.load(fp,allow_pickle=False) as f:J=f['J'];L=f['RtR'];P=f['P'];w=f['W_diag'].ravel();dd=f['D_diag'].ravel();lam=float(f['lambda'].item());step=float(f['step_size'].item())
        need(J.shape==(208,6400) and L.shape==(6400,6400) and P.shape==(3228,6400) and w.shape==dd.shape==(208,) and lam==.03 and step==1,'FACTOR_SHAPES_OR_CONSTANTS')
        gn=object.__new__(p0['VerifiedGN']);gn.linalg=linalg;gn.bad=bad;gn.J=J;gn.L=L;gn.P=P;gn.w=w;gn.d=dd;gn.lam=lam;gn.step=step;gn.cache={0:R}
        # Reuse the exact HF1 gate inputs, including predictions, after checking ids and masks. No re-export of raster.
        train=h['get_train5'](root,base,p0);fs=[sets.index((0,)),sets.index((3,11))];active=np.stack([~bad[k] for k in fs],axis=1);ref=np.stack([r for _,r,o in train],axis=1);obj=np.stack([o for _,r,o in train],axis=1)
        x=io.loadmat(old/'gate_inputs.mat');pred=x['pred'];need(np.array_equal(active,x['active'].astype(bool)) and np.array_equal(ref,x['ref']) and np.array_equal(obj,x['obj']) and pred.shape==(3228,5,2) and np.isfinite(pred).all(),'HF1_GATE_INPUT_PARITY')
        # Verify actual formula predictions for the two reduced operators only (not R(empty)).
        for f,k in enumerate(fs):need(h['relerr'](pred[:,:,f],gn(k)@(obj-ref)[active[:,f],:])<=1e-10,'HF1_PRED_PARITY')
        # MATLAB consumes same raw factor file from HF1; check cross-format identity on small arrays and all factors.
        raw=io.loadmat(old/'gn_factors_raw.mat');need(all(np.array_equal(a,raw[k]) for k,a in [('J',J),('RtR',L),('P',P)]) and np.array_equal(w,raw['W_diag'].ravel()) and np.array_equal(dd,raw['D_diag'].ravel()),'RAW_NPZ_PARITY');del raw
        csvout(out/'gate_sample_ids.csv',[e for e,_,_ in train]);note(stage,'PASS',ids=[e['case_id'] for e,_,_ in train],n_active=active.sum(0).tolist(),route_A_closed=True)
        stage='SOURCE_SHA';extra=[root/n for n in p0['EXPORT_SOURCES']]+[out/'pilot_s3_p0b_hf3_export.m']
        before=snapshot_m(EROOT,extra);js(out/'source_sha_before.json',before)
        for v in sources.values():need(before[source_key(v['path'])]==v['sha256'],'PRE_MATLAB_SOURCE_SHA')
        print('SOURCE_M_SHA_BEFORE='+str(len(before)),flush=True)
        stage='GN_SUFFICIENT';exe=h['choose_matlab']();esc=lambda p:str(p).replace("'","''");cmd=f"cd('{esc(out)}'); pilot_s3_p0b_hf3_export('{esc(root)}')"
        try:
            with (out/'matlab_gate.log').open('x',encoding='utf-8') as log:
                proc=subprocess.Popen([str(exe),'-singleCompThread','-batch',cmd],cwd=out,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',creationflags=getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
                for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
                rc=proc.wait()
        finally:
            # Even a nonzero MATLAB exit receives a post-run SHA snapshot.
            after=snapshot_m(EROOT,extra);js(out/'source_sha_after.json',after)
            changes=sorted(k for k in before.keys()|after.keys() if before.get(k)!=after.get(k));js(out/'source_sha_comparison.json',dict(before_count=len(before),after_count=len(after),changed=changes,match=not changes))
            note('SOURCE_SHA','PASS' if not changes else 'FAIL',before=len(before),after=len(after),changed=len(changes));need(not changes,'MATLAB_SOURCE_CHANGED')
        # Check actual reported source lines and attach Python-computed SHA pairs.
        evidence_raw=out/'route_b_source_evidence_raw.json'
        if evidence_raw.is_file():js(out/'route_b_source_evidence.json',checked_evidence(read(evidence_raw),before,after))
        need(rc==0,'MATLAB_EXIT '+str(rc));need(read(out/'matlab_sources_gate.json')=={k:v['path'] for k,v in sources.items()},'SOURCE_DRIFT');need((out/'route_b_source_evidence.json').is_file(),'B_SOURCE_EVIDENCE_MISSING')
        note('SOURCE_EVIDENCE','PASS',n=len(read(out/'route_b_source_evidence.json')))
        routes=read(out/'route_results.json');route=routes['selected_route'];g=io.loadmat(out/'fault_gate_actual.mat');actual=g['actual'];errs=g['errors'];steps=g['steps'];need(actual.shape==pred.shape and errs.shape==steps.shape==(5,2),'GATE_SHAPE');rows=[]
        for f,k in enumerate(fs):
            for i,(e,_,_) in enumerate(train):
                valid=bool(np.isfinite(errs[i,f]) and np.isfinite(steps[i,f]));er=h['relerr'](actual[:,i,f],pred[:,i,f]) if valid else None
                ok=valid and er<=TOL and abs(er-float(errs[i,f]))<=1e-12 and steps[i,f]==step
                rows.append(dict(route=route if route=='B' else 'B_FAILED',fault_id=k,electrodes=';'.join(map(str,sets[k])),source_index=e['source_index'],case_id=e['case_id'],relative_max_error=er if valid else '',step_size=float(steps[i,f]) if valid else '',status='PASS' if ok else 'FAIL'))
        csvout(out/'fault_gate.csv',rows);passed=sum(r['status']=='PASS' for r in rows);note(stage,'PASS' if passed==10 and route=='B' else 'FAIL',route=route,passed=passed,total=10);need(passed==10 and route=='B','GN_SUFFICIENT_FAIL')
        # MATLAB has independently asserted J/W/RtR/D/lambda/step for both sets before comparison.
        need(route!='B' or (out/'route_b_source_evidence.json').is_file(),'B_SOURCE_EVIDENCE_MISSING');factors=routes['selected_checks'];need(len(factors)==2 and all(r['pass'] and r['J_error']<=1e-10 and r['W_equal'] and r['RtR_equal'] and r['D_error']<=1e-10 and r['lambda']==.03 and r['step']==1 for r in factors),'REDUCED_FACTOR_GATE')
        note('REDUCED_FACTOR_PARITY','PASS',checks=factors)
        stage='GN_CACHE';cache=out/'R_S';cache.mkdir();rows=[]
        for k,S in enumerate(sets):
            a=~bad[k];r=gn(k);p=cache/f'R_S_{k:03d}.npz';p0['npzout'](p,R=r,active_indices=np.flatnonzero(a),fault_id=np.int16(k),electrodes_0based=ids[k]);rows.append(dict(fault_id=k,n_active=int(a.sum()),rows=3228,sha256=sha(p),path=p.relative_to(root).as_posix()));gn.cache.pop(k,None)
            if k%8==0 or k==136:print(f'GN_CACHE={k+1}/137',flush=True)
        csvout(out/'R_S_manifest.csv',rows);note(stage,'PASS',n=137,intact_operator='locked R, HF1 necessary reused')
        stage='GN_DATA_PATH';sys.path.insert(0,str(root));from msf import data as d
        sc=d.load_scaler(root,'C50');val=load_csv(base/'val_membership.csv');vals={dom:[e for e in val if e['domain']==dom] for dom in ('F1','F2')};prior20=load_csv(base/'P0b/independent_data_tests.csv');samples=h['sample_rows'](root,[e for dom in ('F1','F2') for e in vals[dom][:10]],'val',p0);helper=runpy.run_path(str(root/p0['OLD']/'train_msft.py'));rows=[]
        for i,(e,ref,obj) in enumerate(samples):
            k=(0,1,17)[(i%10)%3];p=int(e['source_index']);tag=1 if e['domain']=='F1' else 2;o=prior20[i];need(o['domain']==e['domain'] and int(o['source_index'])==p and o['case_id']==e['case_id'] and int(o['fault_id'])==k,'P0B_SAMPLE_PARITY')
            dv,nr,des=helper['replay_noise'](ref,obj,train=False,seed=42,epoch=0,source_tag=tag,p=p);r,des2,_=d.sample_noise(ref,obj,train=False,seed=42,epoch=0,source_tag=tag,p=p);need(np.array_equal(dv,r) and np.array_equal(des,des2),'NOISE_PARITY')
            with np.load(cache/f'R_S_{k:03d}.npz',allow_pickle=False) as a:r=a['R'];need(np.array_equal(a['active_indices'],np.flatnonzero(~bad[k])),'CACHE_CHANNEL_ORDER')
            q=p0['data_input'](dv,nr,k,bad,gains,R,lambda kk:r if kk==k else None,sc,d.v1,disk,idx);b0=h['dense'](r@dv[~bad[k]],disk,idx);need(np.array_equal(b0,q['B2_FA']) and b0.shape==(64,64),'B0_B2FA_PARITY');rows.append(dict(domain=e['domain'],source_index=p,fault_id=k,n_active=int((~bad[k]).sum()),shape='64x64',B0_B2FA_maxerr=0,status='PASS'))
        csvout(out/'GN_data_tests.csv',rows);note(stage,'PASS',n=len(rows));need(len(rows)==20,'DATA_COUNT')
        contract=dict(contract);contract.update(director_source_verified=True,sufficient_passed=10,sufficient_total=10,hf3_route=route,hf3_source_sha256=sha(out/'pilot_s3_p0b_hf3_export.m'),hf3_source_sha_comparison=sha(out/'source_sha_comparison.json'),factors_path=fp.relative_to(root).as_posix());js(out/'gn_factors_contract.json',contract)
    except Exception as e:
        note(stage,'FAIL',error=repr(e));traceback.print_exc()
    finally:
        try:
            need(bool(prior) and p0 is not None and protected==p0['protect'](root),'PROTECTED_PRECHECK_OR_CHANGE');need(all(sha(p)==v for p,v in prior.items()),'PRIOR_CHANGED');
            for v in sources.values():check(Path(v['path']),v['sha256'])
            # Verify additional dynamically resolved source evidence when Route B is used.
            evidence=out/'route_b_source_evidence.json'
            if evidence.is_file():
                for r in read(evidence):need(Path(r['path']).is_file(),'B_SOURCE_MISSING');need(sha(r['path'])==r['sha256'],'B_SOURCE_CHANGED')
            note('PROTECTED_INTEGRITY','PASS',prior_files=len(prior),locked_source_files=len(protected))
        except Exception as e:note('PROTECTED_INTEGRITY','FAIL',error=repr(e))
        required={'PREFLIGHT','PREPARE_GATE','SOURCE_SHA','SOURCE_EVIDENCE','GN_SUFFICIENT','REDUCED_FACTOR_PARITY','GN_CACHE','GN_DATA_PATH','PROTECTED_INTEGRITY'};status='PASS' if required<={s['stage'] for s in stages if s['status']=='PASS'} and all(s['status']=='PASS' for s in stages) else 'FAIL'
        for s in sorted(required-{x['stage'] for x in stages}):stages.append(dict(stage=s,status='NOT_RUN'))
        js(out/'result.json',dict(status=status,route=route,stages=stages,elapsed_seconds=time.perf_counter()-start,GPU=False,training=False,smoke=False))
        files={p.relative_to(root).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
        lines=['# PILOT S3-P0b-HF3','',f'Status: {status}. CPU/MATLAB only. No smoke/training.',f'Selected route: {route}.', 'HF1 masked attention and necessary gate reused, not rerun. HF2 Route A closed: full J 208x6400, W 208x208, RM 6400x208, dv 156x1 (112x1 for second set); Route B only. Python hashlib source SHA before/after MATLAB; no Java.', '', '## Stages','```json',json.dumps(stages,indent=2),'```']
        log=out/'matlab_gate.log'
        if log.is_file():lines+=['## Diagnostic dimensions and route evidence','```text']+[l for l in log.read_text(encoding='utf-8',errors='replace').splitlines() if l.startswith(('DIAG_','ROUTE_','FACTOR_','SOURCE_B','FAULT_GATE'))]+['```']
        for name in ('source_sha_comparison.json','route_results.json','route_b_source_evidence.json','fault_gate.csv','GN_data_tests.csv'):
            p=out/name
            if p.is_file():lines+=['## '+name,'```',p.read_text(encoding='utf-8'),'```']
        if (out/'fault_gate.csv').is_file():
            lines+=['## Ten-sample comparison','| Route | Fault | Case | Relative max error | Status |','|---|---|---|---:|---|']+[f"| {r['route']} | {r['electrodes']} | {r['case_id']} | {r['relative_max_error'] or 'N/A'} | {r['status']} |" for r in load_csv(out/'fault_gate.csv')]
        if (out/'source_sha_before.json').is_file() and (out/'source_sha_after.json').is_file():
            sb=read(out/'source_sha_before.json');sa=read(out/'source_sha_after.json');lines+=['## Source SHA256 before and after MATLAB','Full manifests: source_sha_before.json and source_sha_after.json.','| Source | Before | After |','|---|---|---|']+[f'| `{v["path"]}` | `{sb.get(os.path.normcase(str(Path(v["path"]).resolve())),"N/A")}` | `{sa.get(os.path.normcase(str(Path(v["path"]).resolve())),"N/A")}` |' for v in sources.values()]
        lines+=['## Output SHA256']+[f'- `{p}`: `{v}`' for p,v in files.items()]+['',f'PILOT_S3_P0b_HF3={status}','STOP_FOR_DIRECTOR']
        with report.open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
        files[report.relative_to(root).as_posix()]=sha(report);js(out/'output_sha256.json',files)
        need(all(sha(root/p)==v for p,v in read(out/'output_sha256.json').items()),'NEW_OUTPUT_SHA_FAIL')
        print(f'REPORT_SHA256={sha(report)}\nOUTPUT_REGISTRY_SHA256={sha(out/"output_sha256.json")}\nPILOT_S3_P0b_HF3={status}\nSTOP_FOR_DIRECTOR',flush=True)
    return 0 if status=='PASS' else 2
if __name__=='__main__':raise SystemExit(main(Path(sys.argv[1])))

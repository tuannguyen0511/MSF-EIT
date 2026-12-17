"""EV-P0 approved additive helpers; original V2 algorithms remain unchanged."""
from __future__ import annotations
import csv, gc, hashlib, itertools, json, math, os, platform, shutil, subprocess, time, uuid
from collections import defaultdict
from pathlib import Path
import numpy as np
import ep0_components as c
import final_contract as q
import final_runtime as rt

MODELS=('B0','B2','MSF','B2-FA','MSF-FA')
M5_METRICS={'deng':('D_half',),'lymph':('cnr','decoy_abs_cnr','pe_mm','local_dice')}
CHUNK_CASES=320   # multiple of V2 batch size 32: no change of inference batches
MATLAB=Path(r'F:\Matlab\math\bin\matlab.EXE')

def jbytes(obj):
    return (json.dumps(obj,indent=2,sort_keys=True,allow_nan=False,ensure_ascii=False)+'\n').encode('utf-8')

def digest(obj):return hashlib.sha256(jbytes(obj)).hexdigest()

def atomic_bytes(p,b):
    p=Path(p);c.need(not p.exists(),'OUTPUT_EXISTS '+str(p));p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.partial_'+uuid.uuid4().hex)
    with tmp.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
    c.need(not p.exists(),'OUTPUT_RACE');os.rename(tmp,p)

def atomic_json(p,obj):atomic_bytes(p,jbytes(obj))

def atomic_csv(p,rows):
    p=Path(p);c.need(bool(rows) and not p.exists(),'CSV_EMPTY_OR_EXISTS '+str(p));p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.partial_'+uuid.uuid4().hex)
    with tmp.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
    c.need(not p.exists(),'OUTPUT_RACE');os.rename(tmp,p)

def read_csv(p):return c.rows(p)

def record(event,**kw):print(event+'='+json.dumps(kw,allow_nan=False,ensure_ascii=False,default=str),flush=True)

def verify_map(root,files):
    for rel,h in files.items():c.checked(root,rel,{rel:h})

def make_cache(dest,identity,producer):
    """Commit data + receipt together. A partial directory is retained, never trusted.
    producer(tmp) returns only metadata, not values. Resume uses committed outputs.
    """
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        c.need(dest.is_dir() and not dest.is_symlink(),'CACHE_PATH');r=c.read(dest/'receipt.json')
        c.need(r['identity']==identity and isinstance(r['files'],dict) and r['files'],'CACHE_IDENTITY '+str(dest))
        c.need({p.name for p in dest.iterdir()}==set(r['files'])|{'receipt.json'},'CACHE_MEMBERSHIP '+str(dest))
        verify_map(dest,r['files']);record('EVAL_CACHE_REUSE',path=str(dest),rows=r['metadata'].get('rows'),elapsed_seconds=r['elapsed_seconds']);return r,True
    partials=list(dest.parent.glob(dest.name+'.partial_*'))
    if partials:record('EVAL_UNCOMMITTED_CACHE_PRESERVED',paths=[str(p) for p in partials])
    tmp=dest.with_name(dest.name+'.partial_'+uuid.uuid4().hex);tmp.mkdir();t=time.perf_counter();meta=producer(tmp)
    files={p.name:c.sha(p) for p in sorted(tmp.iterdir()) if p.is_file() and not p.is_symlink()}
    c.need(files and len(files)==len(list(tmp.iterdir())),'CACHE_OUTPUTS');r=dict(identity=identity,files=files,metadata=meta,elapsed_seconds=time.perf_counter()-t)
    atomic_json(tmp/'receipt.json',r);c.need(not dest.exists(),'CACHE_RACE');os.rename(tmp,dest);return r,False

def session_cache(base,identity,producer):
    """Original values may be decoded only once. On crash before input-cache commit,
    fail closed. A committed cache is the local snapshot from that SAME session.
    No data values are exported by this helper.
    """
    base=Path(base);base.mkdir(parents=True,exist_ok=True);marker=base/'source_access_started.json';dest=base/'session_inputs'
    if marker.exists():
        c.need(c.read(marker)==identity,'SOURCE_ACCESS_IDENTITY');c.need(dest.exists(),'SOURCE_ACCESS_INTERRUPTED_BEFORE_CACHE_COMMIT_STOP_FOR_DIRECTOR')
    else:
        c.need(not dest.exists(),'INPUT_CACHE_WITHOUT_SOURCE_MARKER');atomic_json(marker,identity)
        record('EVAL_SOURCE_ACCESS_STARTED',phase=identity['phase'],preregistration_sha256=identity['preregistration_sha256'])
    return make_cache(dest,identity,producer)

def typed_seed(v):return None if v in ('',None) else int(v)
def numeric(v):return None if v in ('',None) else float(v)
def equality(a,b):return (a is None and b is None) or (a is not None and b is not None and math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-12))

def fault_ids(cs,k,pairs):
    return [0] if cs==[0] else list(range(17)) if cs==[0,1] else list(range(17))+list(pairs[k])

def read_e1_chunk(path,job,entries,pairs,bad):
    """Read ONLY committed per-case CSV. Same sequential sum order as V2 run_job."""
    keys=[q.key(e) for e in entries];cs=job['fault_counts'];sums={fc:np.zeros((len(keys),3),np.float64) for fc in cs};counts={fc:np.zeros(len(keys),np.int16) for fc in cs};elect={d:np.zeros(16,np.float64) for d in c.DOM};nelect={d:np.zeros(16,np.int64) for d in c.DOM};n=0
    with Path(path).open(encoding='utf-8',newline='') as f:
        rr=csv.DictReader(f)
        for i,k in enumerate(keys):
            for fid in fault_ids(cs,k,pairs):
                z=next(rr,None);c.need(z is not None,'E1_CACHE_MISSING_ROW');fc=len(c.SETS[fid]);m=np.asarray([float(z[x]) for x in c.MET],np.float64)
                c.need((z['domain'],int(z['source_index']),z['case_id'])==k and int(z['fault_id'])==fid and int(z['fault_count'])==fc and int(z['n_active'])==int((~bad[fid]).sum()),'E1_CACHE_ROW_ID')
                c.need(z['analysis']==job['analysis'] and z['model']==job['model'] and typed_seed(z['seed'])==job['seed'] and z['arm']==q.arm_at(job['model'],fc) and z['view']==job['view'] and numeric(z['snr_db'])==job['snr_db'],'E1_CACHE_JOB')
                c.need(np.isfinite(m).all() and np.all((m>=0)&(m<=1)) and math.isfinite(float(z['gain'])) and float(z['gain'])>0,'E1_CACHE_METRICS')
                sums[fc][i]+=m;counts[fc][i]+=1;n+=1
                if fc==1:elect[k[0]][fid-1]+=m[0];nelect[k[0]][fid-1]+=1
        c.need(next(rr,None) is None,'E1_CACHE_EXTRA_ROW')
    c.need(all(np.all(counts[fc]==(1,16,8)[fc]) for fc in cs),'E1_CACHE_FAULT_COUNTS')
    means={fc:{k:v for k,v in zip(keys,sums[fc]/counts[fc][:,None])} for fc in cs}
    return means,elect,nelect,n

def summaries_ci(means,job):
    """E1 case-level arm CI95 using frozen V2 bootstrap (10000, seed 42)."""
    rr=[]
    for fc,vals in means.items():
        for d in c.DOM:
            a=np.stack([vals[k] for k in sorted(vals) if k[0]==d]);r=dict(analysis=job['analysis'],seed=job['seed'],model=job['model'],arm=q.arm_at(job['model'],fc),view=job['view'],snr_db=job['snr_db'],domain=d,fault_count=fc,n=len(a))
            for i,m in enumerate(c.MET):
                r[m]=float(a[:,i].mean());ci=c.bootstrap(a[:,i],.95) if job['analysis']=='E1' else None
                r[m+'_ci95_low']=ci['ci_low'] if ci else None;r[m+'_ci95_high']=ci['ci_high'] if ci else None
            rr.append(r)
    return rr

def contrast_seed_summary(rr):
    by=defaultdict(dict);out=[]
    keys=('claim','view','domain','metric','fault_count','arm','comparator')
    for z in rr:
        k=tuple(z[x] for x in keys);s=int(z['seed']);c.need(s not in by[k],'CONTRAST_SEED_DUP');by[k][s]=float(z['mean_delta'])
    for k,v in by.items():out.append(dict(zip(keys,k),**c.seed_summary(v)))
    return out

def alias_actual(ctx,seed,raw,ref,model,provider=None):
    """Check actual B2 alias input and MSF unmasked vs all-false mask output.
    Caller supplies arrays from authorized test session, or synthetic fixtures.
    Same checkpoint on both paths. No duplicate metric rows are generated.
    """
    provider=provider or rt.model_for;torch=ctx['torch'];fi=ctx['fi'];device=ctx['device'];n=len(raw)
    c.need(raw.shape==ref.shape==(n,208) and n>0 and model in ('B2','MSF'),'ALIAS_SCHEMA')
    with torch.inference_mode():
        if model=='B2':
            net=provider(ctx,'B2',seed);maxerr=0.
            for i in range(0,n,32):
                a,b=raw[i:i+32],ref[i:i+32];ks=np.zeros(len(a),np.int64)
                x0,_,g0=fi.batch(a,b,ks,'B2-zero',device=device);x1,_,g1=fi.batch(a,b,ks,'B2-FA',device=device)
                c.need(np.array_equal(x0,x1) and np.array_equal(g0,g1),'ACTUAL_B2_ALIAS_INPUT');o0=net(torch.from_numpy(x0).to(device));o1=net(torch.from_numpy(x1).to(device))
                c.need(len(o0)==len(o1)==2 and all(torch.isfinite(x).all().item() for x in (*o0,*o1)) and all(torch.equal(x.contiguous().view(torch.int32),y.contiguous().view(torch.int32)) for x,y in zip(o0,o1)),'ACTUAL_B2_ALIAS_OUTPUT')
            del net
        else:
            a0=provider(ctx,'MSF',seed,masked=False);a1=provider(ctx,'MSF',seed,masked=True);maxerr=0.
            for i in range(0,n,32):
                a,b=raw[i:i+32],ref[i:i+32];ks=np.zeros(len(a),np.int64);x,mask,_=fi.batch(a,b,ks,'MSF-intact',device=device);c.need(not mask.any(),'ACTUAL_MSF_MASK');z=torch.from_numpy(x).to(device);o0=a0(z);o1=a1(z,key_padding_mask=torch.from_numpy(mask).to(device));c.need(len(o0)==len(o1)==2 and all(torch.isfinite(x).all().item() for x in (*o0,*o1)) and all(torch.equal(x.contiguous().view(torch.int32),y.contiguous().view(torch.int32)) for x,y in zip(o0,o1)),'ACTUAL_MSF_ALIAS_OUTPUT')
            del a0,a1
    gc.collect();return dict(seed=seed,model=model,alias='B2-zero=B2' if model=='B2' else 'MSF-intact=MSF',n=n,bit_identical=True,maxerr=maxerr)

def typed_real_rows(path):
    out=[]
    fields=('D_half','D_mask','hit','decoy_hit','cnr','decoy_abs_cnr','pe_mm','local_dice')
    for z in c.rows(path):
        z=dict(z);z['seed']=typed_seed(z['seed']);z['cavity']=None if z['cavity']=='' else int(z['cavity'])
        for k in ('fault_id','fault_count','n_active'):z[k]=int(z[k])
        z['gain']=float(z['gain'])
        for k in fields:z[k]=numeric(z[k])
        out.append(z)
    return out

def validate_real_rows(rr,seed,model,primary,pairs,bad,source_pins):
    it=iter(rr);n=0
    for e in primary:
        k=e['domain'],e['case_id'];fs=list(range(17))+pairs[k]
        for fid in fs:
            fc=len(c.SETS[fid]);cavs=range(1,5) if k[0]=='lymph' else [None]
            for cav in cavs:
                z=next(it,None);c.need(z is not None,'E2_CACHE_MISSING');c.need((z['domain'],z['case_id'])==k and z['source_sha256']==source_pins[e['path']] and z['seed']==seed and z['model']==model and z['arm']==q.arm_at(model,fc) and z['fault_id']==fid and z['fault_count']==fc and z['cavity']==cav and z['n_active']==int((~bad[fid]).sum()),'E2_CACHE_ID');c.need(math.isfinite(z['gain']) and z['gain']>0,'E2_GAIN')
                if cav is None:
                    c.need(z['D_half'] is not None and 0<=z['D_half']<=1 and (z['D_mask'] is None if model=='B0' else z['D_mask'] is not None and 0<=z['D_mask']<=1),'E2_DICE')
                    c.need(all(z[x] is None for x in ('hit','decoy_hit','cnr','decoy_abs_cnr','pe_mm','local_dice')),'E2_ENDPOINT_SCOPE')
                else:
                    c.need(z['D_half'] is None and z['D_mask'] is None and z['hit'] in (0,1) and z['decoy_hit'] in (0,1),'E2_LYMPH_SCOPE')
                    for m in ('cnr','decoy_abs_cnr','pe_mm','local_dice'):
                        v=z[m];c.need(v is None or (math.isfinite(v) and (m=='cnr' or v>=0) and (m!='local_dice' or v<=1)),'E2_ENDPOINT_NONFINITE')
                n+=1
    c.need(next(it,None) is None and n==(101+92)*25,'E2_CACHE_COUNT');return n

def _repeatability(rows):
    """Identical V2/E5 endpoints and aggregation: per frame mean of valid cavities,
    sample SD across frames, grouped by lymph concentration. No imputation."""
    group=defaultdict(list)
    for x in rows:
        if x['fault_count'] in (0,1) and x['domain'] in M5_METRICS:group[x['seed'],x['model'],x['domain'],int(x['fault_id'])].append(x)
    result=[]
    for (seed,model,d,fid),a in sorted(group.items(),key=lambda kv:str(kv[0])):
        fc=0 if fid==0 else 1;arm=q.arm_at(model,fc);base=dict(seed=seed,model=model,arm=arm,domain=d,fault_count=fc,electrode_1based=None if fc==0 else fid)
        if d=='deng':
            c.need(len(a)==79 and len({x['case_id'] for x in a})==79,'M5_DENG_79');v=[float(z['D_half']) for z in a];result.append(dict(base,condition='79_frames_shared_reference',metric='D_half',n_frames=79,n_total_frames=79,unit='frame; not independent repeat measurements',mean=float(np.mean(v)),sd=float(np.std(v,ddof=1))))
        else:
            import re
            byframe=defaultdict(list);pcts=defaultdict(list)
            c.need(len(a)==92,'M5_LYMPH_92')
            for z in a:byframe[z['case_id']].append(z)
            for cid,zz in byframe.items():
                c.need(len(zz)==4 and {int(z['cavity']) for z in zz}=={1,2,3,4},'M5_FOUR_CAVITIES');pcts[int(re.search(r'lymph_(\d+)pct',cid)[1])].append(zz)
            c.need({p:len(ff) for p,ff in pcts.items()}=={3:6,5:5,7:6,9:6},'M5_FREQUENCY_COUNTS')
            for p,ff in sorted(pcts.items()):
                for m in M5_METRICS[d]:
                    v=[float(np.mean([z[m] for z in zz if z[m] is not None])) for zz in ff if any(z[m] is not None for z in zz)]
                    c.need(all(math.isfinite(x) for x in v),'M5_FINITE')
                    result.append(dict(base,condition=f'{p}pct_a_fd',metric=m,n_frames=len(v),n_total_frames=len(ff),unit='frequency-pair variation; not biological replication',mean=float(np.mean(v)) if v else None,sd=float(np.std(v,ddof=1)) if len(v)>1 else None))
    return result

def m5_option_a(rows,baseline=None):
    detail=_repeatability(rows);g=defaultdict(dict);keys=('seed','model','domain','condition','metric')
    for r in detail:
        k=tuple(r[x] for x in keys);f=r['electrode_1based'] or 0;c.need(f not in g[k],'M5_DUPLICATE');g[k][f]=r
    pooled=[]
    for k,d in g.items():
        c.need(set(d)==set(range(17)),'M5_ALL_ELECTRODES');sd0=d[0]['sd'];vals=[d[e]['sd'] for e in range(1,17)];n=sum(x is not None for x in vals);v=np.asarray(vals,float) if n==16 else None
        p=float(np.sqrt(np.mean(v**2))) if v is not None else None;med=float(np.median(v)) if v is not None else None;mx=float(np.max(v)) if v is not None else None
        ratio=p/sd0 if p is not None and sd0 is not None and sd0>0 else None
        pooled.append(dict(zip(keys,k),arm_intact=d[0]['arm'],arm_fault=d[1]['arm'],sd_intact=sd0,pooled_sd_fault=p,median_sd_e=med,max_sd_e=mx,n_sd_defined=n,n_electrodes=16,ratio_pooled_to_intact=ratio,ratio_status='defined' if ratio is not None else 'undefined_zero_or_missing_SD',aggregation='A: sqrt(mean of 16 per-electrode sample SD squared)'))
    if baseline is not None:
        idx={(x['seed'],x['arm'],x['domain'],x['condition'],x['metric']):x for x in baseline};a=[z for z in detail if z['fault_count']==0];c.need(len(a)==len(idx),'M5_V2_BASELINE_COUNT')
        for z in a:
            b=idx[z['seed'],z['arm'],z['domain'],z['condition'],z['metric']];c.need(z['n_frames']==b['n_frames'] and equality(z['sd'],b['sd']) and equality(z['mean'],b['mean']),'M5_V2_BASELINE_PARITY')
    return detail,pooled

def checkpoint_parity_plan(selected,original):
    """Only SHA equality can authorize an old-checkpoint parity comparison."""
    old={str(m):str(v[1]) for m,v in original.items()};out=[]
    for z in selected:
        matches=[m for m,h in old.items() if h==z['sha256']];c.need(len(matches)<=1,'G2B_AMBIGUOUS_CHECKPOINT')
        out.append(dict(seed=z['seed'],model=z['model'],sha256=z['sha256'],G2b_method=matches[0]+'G' if matches else None,status='MATCHED' if matches else 'NA_NEW_CHECKPOINT'))
    return out

def g2b_parity(rr,plan,old_cases,old_lymph):
    cases={(z['domain'],z['case_id'],z['method']):z for z in old_cases};ly={(z['case_id'],int(z['cavity']),z['method']):z for z in old_lymph};c.need(len(cases)==len(old_cases) and len(ly)==len(old_lymph),'G2B_DUPLICATE')
    match={(z['seed'],z['model']):z['G2b_method'] for z in plan if z['G2b_method'] is not None};out=[];status=[dict(z) for z in plan]
    for x in rr:
        if x['fault_id']!=0:continue
        k=x['seed'],x['model'];method='B0' if x['model']=='B0' else match.get(k)
        if method is None:continue
        d=x['domain'];cid=x['case_id'];cav=x['cavity'];old=ly[cid,cav,method] if d=='lymph' else cases[d,cid,method]
        c.need(old['source_sha256']==x['source_sha256'],'G2B_SOURCE_PARITY');metrics={'hit':'hit','decoy_hit':'decoy_hit','cnr':'cnr','decoy_abs_cnr':'decoy_abs_cnr','pe_mm':'pe_mm','local_dice':'dice'} if d=='lymph' else {'D_half':'dice_half'}
        for metric,old_metric in metrics.items():
            a=x[metric];b=numeric(old[old_metric]);b=b if b is None or math.isfinite(b) else None;ok=equality(a,b)
            out.append(dict(seed=x['seed'],model=x['model'],domain=d,case_id=cid,cavity=cav,metric=metric,new_value=a,G2b_value=b,G2b_method=method,parity_equal=ok,diagnostic_only=(x['model']=='B0')))
    for z in status:
        if z['status']=='MATCHED':
            v=[x for x in out if (x['seed'],x['model'])==(z['seed'],z['model'])];c.need(len(v)==101+92*6,'G2B_MATCHED_ENDPOINT_COUNT');z['status']='PASS' if all(x['parity_equal'] for x in v) else 'FAIL'
    b=[x for x in out if x['model']=='B0'];c.need(len(b)==101+92*6,'G2B_B0_DIAGNOSTIC_COUNT')
    status.append(dict(seed=None,model='B0',sha256=None,G2b_method='B0',status='DIAGNOSTIC_ONLY',equal=sum(x['parity_equal'] for x in b),compared=len(b)))
    return out,status

def operator_memory(inj,meas,bad):
    endpoints=np.concatenate((inj,meas),axis=1);c.need(endpoints.shape==(208,4) and all(len(set(x))==4 for x in endpoints) and np.all((endpoints>=0)&(endpoints<16)),'M2_PROTOCOL')
    rr=[];old=c.operator_inventory(bad)
    for k in range(5):
        n=sum(math.comb(16,j) for j in range(k+1));cols=208*sum(math.comb(12,j) for j in range(k+1));elements=3228*cols
        z=dict(max_faults=k,operator_count=n,active_column_sum=cols,FP64_bytes=8*elements,FP32_bytes=4*elements,FP64_MiB=8*elements/2**20,FP32_MiB=4*elements/2**20)
        if k<=2:c.need(z==old[k],'M2_MEMORY_V2_PARITY')
        rr.append(z)
    return rr

def m2_plan():
    ids=list(map(int,np.random.default_rng(42).choice(np.arange(1,137),size=10,replace=False)));c.need(len(set(ids))==10,'M2_RANDOM_UNIQUE')
    return [dict(fault_id=i,electrode_a_0based=c.SETS[i][0],electrode_b_0based=c.SETS[i][1] if len(c.SETS[i])==2 else -1,random_sample=int(i in ids)) for i in ([1] if 1 not in ids else [])+ids]

def cpu_name():
    if os.name=='nt':
        try:
            s=subprocess.check_output(['powershell.exe','-NoProfile','-NonInteractive','-Command',"(Get-CimInstance Win32_Processor | Select-Object -ExpandProperty Name) -join '; '"],text=True,timeout=20).strip()
            if s:return s
        except Exception:pass
    return platform.processor() or platform.machine()

def benchmark(ctx,model,net,raw,ref):
    """V2 R6 boundaries, FA added at intact |S|=0 (R_S=R; mask all false)."""
    torch,device,fi=ctx['torch'],ctx['device'],ctx['fi'];p=fi.projector.to(device).eval();mean=torch.from_numpy(np.asarray(fi.sc['mean'],np.float64)).to(device);sd=torch.from_numpy(np.asarray(fi.sc['std'],np.float64)).to(device);g=float(fi.gains[0]/np.linalg.norm(ref));cal=np.asarray(g*raw,np.float64)[None];v=torch.from_numpy(cal).to(device);mask=torch.zeros((1,208),dtype=torch.bool,device=device);sync=(lambda:torch.cuda.synchronize(device)) if device.type=='cuda' else (lambda:None)
    def run(x):
        if model=='B0':return p(x.float()),None
        if model in ('B2','B2-FA'):return net(p(x.float()))
        z=torch.clamp((x-mean)/sd,-8.,8.).float();return net(z,key_padding_mask=mask) if model=='MSF-FA' else net(z)
    def dev():return run(v)
    def end():
        gain=float(fi.gains[0]/np.linalg.norm(ref));x=torch.from_numpy(np.asarray(gain*raw,np.float64)[None]).to(device);im,logits=run(x);return im.cpu().numpy(),None if logits is None else logits.cpu().numpy()
    with torch.inference_mode():
        a,b=dev(),end();c.need(np.array_equal(a[0].cpu().numpy(),b[0]) and ((a[1] is None and b[1] is None) or (a[1] is not None and b[1] is not None and np.array_equal(a[1].cpu().numpy(),b[1]))),'M1_BOUNDARY_PARITY');out=[]
        for name,call in [('device',dev),('end_to_end',end)]:
            z=q.latency(call,sync);out.append(dict(model=model,seed=None if model=='B0' else 42,fault_count=0,device=str(device),boundary=name,threads=torch.get_num_threads(),hardware=torch.cuda.get_device_name(device) if device.type=='cuda' else ctx.get('cpu_name',platform.processor() or platform.machine()),**z))
    return out

from contextlib import contextmanager
@contextmanager
def exclusive_lock(p):
    """OS-owned nonblocking lock, automatically released on process exit."""
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a+b') as f:
        if f.seek(0,os.SEEK_END)==0:f.write(b'0');f.flush()
        f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt;msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl;fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as e:raise RuntimeError('EVAL_PROCESS_LOCK_BUSY '+str(p)) from e
        try:yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f.fileno(),fcntl.LOCK_UN)

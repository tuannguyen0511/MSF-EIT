"""Single-session E1/E2/M orchestration. No training; V2 inference/metrics reused."""
from __future__ import annotations
import gc, json, os, subprocess, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import ep0_components as c
import final_contract as q
import final_runtime as rt
import final_e1 as v1
import final_e2 as v2
import eval_extensions as x


def collect_entry_digest(entries):return x.digest([{k:e[k] for k in ('domain','case_id','source_index','source_path','row')} for e in entries])

def npz_save(p,**arrays):
    with Path(p).open('xb') as f:np.savez(f,**arrays);f.flush();os.fsync(f.fileno())

def guard(root,code,phase):
    base=root/'reports/_FINAL/EVAL';p=base/'preregistration.json';receipt=c.read(base/'preregistration_receipt.json');c.need(p.is_file() and c.sha(p)==receipt['sha256'],'PREREGISTRATION_SHA');pr=c.read(p)
    c.need(pr['schema']=='FINAL_EVAL_V3' and pr['selftests_passed'] is True and pr['authorization']=='E1_E2_M' and phase in ('E1','E2','M'),'PREREGISTRATION_SCOPE')
    x.verify_map(root,pr['analysis_and_config_sha256']);x.verify_map(root,pr.get('input_sha256',{}));c.need(code.resolve()==(root/pr['code_dir']).resolve(),'CODE_DIR')
    for path,h in pr['external_source_sha256'].items():c.need(Path(path).is_file() and c.sha(Path(path))==h,'EXTERNAL_SHA '+path)
    prep=root/'reports/_FINAL/E_P0_V2';cfg=rt.phase_gate(root,prep,phase)
    if phase in ('E2','M'):
        verify_done(base,'E1',receipt['sha256'])
    if phase=='M':verify_done(base,'E2',receipt['sha256'])
    return base,prep,cfg,pr,receipt['sha256']

def verify_done(base,phase,h):
    p=base/phase/'done.json';r=c.read(p);c.need(r['status']=='DONE' and r['phase']==phase and r['preregistration_sha256']==h,'PHASE_NOT_DONE '+phase)
    x.verify_map(base/phase,r['files']);return r

def done(base,phase,h,meta):
    out=base/phase;p=out/'done.json'
    if p.exists():return verify_done(base,phase,h)
    files={z.relative_to(out).as_posix():c.sha(z) for z in sorted(out.rglob('*')) if z.is_file() and not z.is_symlink()};r=dict(phase=phase,status='DONE',preregistration_sha256=h,files=files,**meta);x.atomic_json(p,r);x.record('FINAL_'+phase,status='DONE',**meta);return r

def e1(root,code):
    base,prep,cfg,pr,h=guard(root,code,'E1');out=base/'E1';out.mkdir(exist_ok=True);t0=time.perf_counter()
    if (out/'done.json').exists():return verify_done(base,'E1',h)
    by=c.validate_ids(c.rows(prep/'G2a_test_IDs_only.csv'));entries=by['F1']+by['F2'];pairs=c.pair_map(c.rows(c.checked(root,cfg['E1_pairs_path'],{cfg['E1_pairs_path']:cfg['E1_pairs_sha256']})));c.need(set(pairs)=={q.key(e) for e in entries},'E1_PAIRS')
    ctx=rt.context(root,cfg,device='cuda');identity=dict(phase='E1',preregistration_sha256=h,entries_sha256=collect_entry_digest(entries),n=len(entries))
    def load(tmp):
        refs,objs,ys=v1.load_test(root,entries,ctx['fi'].disk);npz_save(tmp/'arrays.npz',refs=refs,objs=objs,ys=ys);return dict(rows=len(entries),source_shards=40,scope='authorized input snapshot; original test sources never reopened on resume')
    _,reused=x.session_cache(out,identity,load)
    with np.load(out/'session_inputs/arrays.npz',allow_pickle=False) as z:refs=z['refs'];objs=z['objs'];ys=z['ys']
    c.need(refs.shape==objs.shape==(20000,208) and ys.shape==(20000,3228) and np.isfinite(refs).all() and np.isfinite(objs).all() and np.isfinite(ys).all(),'E1_CACHE_ARRAYS')
    jobs=q.plan_e1();summary=[];curves=[];claims=[];claimstatus=[];store={};n=defaultdict(int);alias_rows=[];compute=0.;reused_chunks=0;new_chunks=0
    for view,snr in [('noisy',50),('clean',None),('noisy',40),('noisy',60),('noisy',70)]:
        raw,nr=v1.noise_arrays(entries,refs,objs,c.noise_kernel(root,cfg['source_sha256'],snr or 50),view)
        if (view,snr) in [('noisy',50),('clean',None)]:
            for seed in c.SEEDS:
                for model in ('B2','MSF'):
                    aid=dict(phase='E1',preregistration_sha256=h,view=view,snr_db=snr,seed=seed,model=model,n=len(entries),type='actual_test_alias')
                    dest=out/'alias'/f'{model}_s{seed}_{view}'
                    def make_alias(tmp):
                        z=x.alias_actual(ctx,seed,raw,nr,model);z.update(view=view,snr_db=snr,scope='all actual test cases; no duplicate scored rows');x.atomic_json(tmp/'alias.json',z);return dict(rows=len(entries))
                    receipt,_=x.make_cache(dest,aid,make_alias);alias_rows.append(c.read(dest/'alias.json'));compute+=receipt['elapsed_seconds'];ctx['fi'].device_ops.clear();gc.collect();ctx['torch'].cuda.empty_cache()
        for j in [a for a in jobs if a['view']==view and a['snr_db']==snr]:
            name=f"{j['analysis']}_{j['model']}_s{j['seed']}_{view}_{snr}";x.record('E1_JOB_START',job=name);net=None;means={fc:{} for fc in j['fault_counts']};elect={d:np.zeros(16,np.float64) for d in c.DOM};nelect={d:np.zeros(16,np.int64) for d in c.DOM}
            for a in range(0,len(entries),x.CHUNK_CASES):
                b=min(a+x.CHUNK_CASES,len(entries));sub=entries[a:b];sp={q.key(e):pairs[q.key(e)] for e in sub};ident=dict(phase='E1',preregistration_sha256=h,job=j,case_start=a,case_end=b,entries_sha256=collect_entry_digest(sub));dest=out/'cases'/name/f'cases_{a:05d}_{b:05d}'
                def produce(tmp):
                    nonlocal net
                    if net is None and j['model']!='B0':net=rt.model_for(ctx,j['model'],j['seed'])
                    _,_,nn=v1.run_job(ctx,net,j,sub,sp,raw[a:b],nr[a:b],ys[a:b],tmp/'rows.csv');return dict(rows=nn)
                receipt,reuse=x.make_cache(dest,ident,produce);new_chunks+=int(not reuse);reused_chunks+=int(reuse);compute+=receipt['elapsed_seconds'];cm,ce,cn,nr0=x.read_e1_chunk(dest/'rows.csv',j,sub,sp,ctx['fi'].bad);c.need(nr0==receipt['metadata']['rows'],'E1_RECEIPT_COUNT');n[j['analysis']]+=nr0
                for fc in means:c.need(not (means[fc].keys()&cm[fc].keys()),'E1_DUP_CASE');means[fc].update(cm[fc])
                for d in c.DOM:elect[d]+=ce[d];nelect[d]+=cn[d]
                x.record('E1_CHUNK_COMPLETE',job=name,case_end=b,total_cases=len(entries),rows=nr0,reused=reuse)
            c.need(all(len(v)==len(entries) for v in means.values()),'E1_JOB_CASES');sid=dict(phase='E1',preregistration_sha256=h,job=j,type='case_level_summary')
            sd=out/'job_summary'/name
            def produce_summary(tmp):x.atomic_csv(tmp/'summary.csv',x.summaries_ci(means,j));return dict(rows=len(j['fault_counts'])*2)
            x.make_cache(sd,sid,produce_summary)
            # CSV is used only as durable cache, typed fields restored for legacy mean_sd/M3.
            for r in c.rows(sd/'summary.csv'):
                r['seed']=x.typed_seed(r['seed']);r['snr_db']=None if r['snr_db']=='' else int(r['snr_db']);r['fault_count']=int(r['fault_count']);r['n']=int(r['n'])
                for k in c.MET:
                    r[k]=float(r[k]);r[k+'_ci95_low']=x.numeric(r[k+'_ci95_low']);r[k+'_ci95_high']=x.numeric(r[k+'_ci95_high'])
                summary.append(r)
            if j['analysis']=='E1':
                for fc,v in means.items():store[j['seed'],view,q.arm_at(j['model'],fc),fc]=v
                if 1 in j['fault_counts']:
                    for d in c.DOM:
                        c.need(np.all(nelect[d]==10000),'M4_COUNTS')
                        for e in range(16):curves.append(dict(seed=j['seed'],model=j['model'],arm=q.arm_at(j['model'],1),domain=d,electrode_0based=e,electrode_1based=e+1,D_mask=float(elect[d][e]/nelect[d][e]),n=int(nelect[d][e])))
            del net,means;ctx['fi'].device_ops.clear();gc.collect();ctx['torch'].cuda.empty_cache();x.record('E1_JOB_COMPLETE',job=name)
        del raw,nr
    c.need(dict(n)=={'E1':6760000,'M3':4080000} and len(alias_rows)==12 and all(r['bit_identical'] for r in alias_rows),'E1_TOTAL_COUNTS')
    def aggregate(tmp):
        for seed in c.SEEDS:
            a={(arm,fc):v for (s,view,arm,fc),v in store.items() if s==seed and view=='noisy'};rr,st=c.claims(a,seed,'noisy');claims.extend(rr);claimstatus.append(st)
            aa=store[seed,'clean','MSF',0];bb=store[seed,'clean','B2',0]
            for d in c.DOM:
                for m in c.MET:claims.append(dict(claim='T1',seed=seed,view='clean',domain=d,metric=m,fault_count=0,arm='MSF',comparator='B2',**c.paired(aa,bb,d,m),criterion='descriptive',criterion_met=None))
        m3=[e for e in summary if e['analysis']=='M3' or (e['analysis']=='E1' and e['seed']==42 and e['view']=='noisy' and e['model'] in q.M3 and e['fault_count'] in (0,1))];c.need(len(m3)==64,'M3_SUMMARY_COUNT')
        for name,rows in [('summary.csv',summary),('seed_mean_sd.csv',v1.mean_sd(summary)),('T1_T4_paired.csv',claims),('T1_T4_seed_mean_sd.csv',x.contrast_seed_summary(claims)),('M3_snr.csv',m3),('M4_electrode_curves.csv',curves),('alias_parity.csv',alias_rows)]:x.atomic_csv(tmp/name,rows)
        x.atomic_json(tmp/'claim_status.json',claimstatus);return dict(rows=len(summary))
    x.make_cache(out/'aggregate',dict(phase='E1',preregistration_sha256=h,type='final_aggregate'),aggregate)
    return done(base,'E1',h,dict(rows=dict(n),test_sessions=1,training=False,original_sources_reopened=False,input_cache_reused=reused,case_chunks_reused=reused_chunks,case_chunks_new=new_chunks,elapsed_this_process_seconds=time.perf_counter()-t0,inference_and_cache_production_wall_seconds=compute,S2_decision='LIMITED_UNCHANGED',S3_decision='STOP_UNCHANGED'))

def e2(root,code):
    base,prep,cfg,pr,h=guard(root,code,'E2');out=base/'E2';out.mkdir(exist_ok=True);t0=time.perf_counter()
    if (out/'done.json').exists():return verify_done(base,'E2',h)
    _,primary=c.real_inventory(c.rows(prep/'real_file_inventory.csv'));pairs=q.audit_real_pairs(primary,c.rows(c.checked(root,cfg['E2_pairs_path'],{cfg['E2_pairs_path']:cfg['E2_pairs_sha256']})));ctx=rt.context(root,cfg,device='cuda');half,roi=c.real_scorers(root,cfg['source_sha256']);source_pins=pr['measurement_source_sha256'];identity=dict(phase='E2',preregistration_sha256=h,entries_sha256=x.digest(primary),n=len(primary))
    def load(tmp):
        prepared,geom=v2.load_real(ctx,primary)
        c.need(all(z['source_sha256']==source_pins[z['path']] for z in prepared),'E2_PINNED_SOURCE');npz_save(tmp/'arrays.npz',raw=np.stack([z['raw'] for z in prepared]),ref=np.stack([z['ref'] for z in prepared]),gt=np.stack([np.zeros((64,64),bool) if z['gt'] is None else z['gt'] for z in prepared]),radius=np.array([np.nan if z['radius_mm'] is None else z['radius_mm'] for z in prepared],np.float64));return dict(rows=len(primary),scope='authorized local input snapshot; no original measurement re-open')
    _,reused=x.session_cache(out,identity,load)
    with np.load(out/'session_inputs/arrays.npz',allow_pickle=False) as z:raw=z['raw'];ref=z['ref'];gt=z['gt'];radius=z['radius']
    c.need(raw.shape==ref.shape==(124,208) and np.isfinite(raw).all() and np.isfinite(ref).all() and gt.shape==(124,64,64) and radius.shape==(124,),'E2_CACHE_ARRAYS');prepared=[]
    for i,e in enumerate(primary):
        lymph=e['domain']=='lymph';c.need((np.isnan(radius[i]) if lymph else np.isfinite(radius[i]) and radius[i]>0) and (not gt[i].any() if lymph else not np.any(gt[i]&~ctx['fi'].disk)),'E2_CACHE_GT')
        prepared.append(dict(e,raw=raw[i],ref=ref[i],gt=None if lymph else gt[i],radius_mm=None if lymph else float(radius[i]),source_sha256=source_pins[e['path']]))
    geom=ctx['met'].load_geometry(root);c.need(np.array_equal(geom.disk,ctx['fi'].disk),'E2_GEOM');rr=[];compute=0.;reused_arms=0
    for seed,model in [(None,'B0')]+[(s,m) for s in c.SEEDS for m in q.M3]:
        ident=dict(phase='E2',preregistration_sha256=h,seed=seed,model=model);dest=out/'cases'/f'{model}_s{seed}'
        def produce(tmp):
            net=rt.model_for(ctx,model,seed);r=v2.run_arm(ctx,net,model,seed,prepared,pairs,geom,half,roi);x.atomic_csv(tmp/'rows.csv',r);del net;ctx['fi'].device_ops.clear();gc.collect();ctx['torch'].cuda.empty_cache();return dict(rows=len(r))
        receipt,reuse=x.make_cache(dest,ident,produce);reused_arms+=int(reuse);compute+=receipt['elapsed_seconds'];r=x.typed_real_rows(dest/'rows.csv');c.need(x.validate_real_rows(r,seed,model,primary,pairs,ctx['fi'].bad,source_pins)==receipt['metadata']['rows'],'E2_RECEIPT_COUNT');rr.extend(r);x.record('E2_ARM_COMPLETE',seed=seed,model=model,reused=reuse)
    c.need(len(rr)==(101+92)*25*13,'E2_TOTAL_ROWS')
    def aggregate(tmp):
        s,m4,m5=v2.summarize(rr);detail,pooled=x.m5_option_a(rr,m5)
        for z in m4:z['electrode_1based']=z['electrode_0based']+1
        # Prior G2b endpoint values are accessed only within the authorized E2 session.
        gp=pr['G2b_parity_input_sha256'];p1='results/P1_MSF_G/G2b/cases.csv';p2='results/P1_MSF_G/G2b/lymph_cases.csv';old1=c.rows(c.checked(root,p1,gp));old2=c.rows(c.checked(root,p2,gp));p,st=x.g2b_parity(rr,pr['G2b_checkpoint_parity_plan'],old1,old2)
        for name,rows in [('summary.csv',s),('seed_mean_sd.csv',v2.seed_summary(s)),('M4_lymph_hit_curve.csv',m4),('M5_repeatability_inventory.csv',m5),('M5_per_electrode.csv',detail),('M5_option_A_pooled.csv',pooled),('G2b_parity_rows.csv',p)]:x.atomic_csv(tmp/name,rows)
        x.atomic_json(tmp/'G2b_parity_status.json',st);return dict(rows=len(rr),matched_checkpoint_failures=sum(z['status']=='FAIL' for z in st))
    rec,_=x.make_cache(out/'aggregate',dict(phase='E2',preregistration_sha256=h,type='final_aggregate'),aggregate);c.need(rec['metadata']['matched_checkpoint_failures']==0,'G2B_MATCHED_CHECKPOINT_PARITY_FAIL_STOP_FOR_DIRECTOR')
    return done(base,'E2',h,dict(real_sessions=1,physical_frames=124,fault_case_rows=40300,endpoint_rows=len(rr),training=False,post_diagnostic=True,original_sources_reopened=False,input_cache_reused=reused,arms_reused=reused_arms,elapsed_this_process_seconds=time.perf_counter()-t0,inference_and_cache_production_wall_seconds=compute))

def m2_benchmark(root,code,pr,out):
    import scipy.io as sio
    pins=pr['external_source_sha256'];c.need(x.MATLAB.is_file(),'MATLAB_MISSING');script=code/'final_m2_eidors_v3.m';plan=code/'M2_plan.csv';args=[str(x.MATLAB),'-batch',f"addpath('{str(code).replace(chr(39),chr(39)*2)}'); final_m2_eidors_v3('{str(root).replace(chr(39),chr(39)*2)}','{str(out).replace(chr(39),chr(39)*2)}','{str(plan).replace(chr(39),chr(39)*2)}','run');"]
    with (out/'M2_matlab.log').open('x',encoding='utf-8') as f:rc=subprocess.call(args,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'))
    c.need(rc==0,'M2_MATLAB_EXIT');paths=c.read(out/'M2_sources.json');c.need({str(Path(v).resolve()).lower() for v in paths.values()}=={str(Path(p).resolve()).lower() for p in pins},'M2_RESOLVED_SOURCES');c.need(all(c.sha(Path(p))==v for p,v in pins.items()),'M2_SOURCE_CHANGED')
    rr=[];reg=pr['operator_sha256']
    for z in x.m2_plan():
        fid=z['fault_id'];d=sio.loadmat(out/f'M2_recomputed_{fid:03d}.mat');c.need(int(d['fault_id'].item())==fid,'M2_FAULT_ID');p=f'reports/_PILOT_S3/P0b_HF3/R_S/R_S_{fid:03d}.npz'
        with np.load(c.checked(root,p,reg),allow_pickle=False) as a:
            ref=a['R'];c.need(np.array_equal(np.flatnonzero(d['keep'].ravel()),a['active_indices']) and d['R'].shape==ref.shape and np.isfinite(d['R']).all(),'M2_ACTIVE_OR_SHAPE');err=float(np.max(np.abs(d['R']-ref))/np.max(np.abs(ref)))
        c.need(err<=1e-6,'M2_OPERATOR_PARITY');sec=float(d['seconds'].item());c.need(np.isfinite(sec) and sec>0,'M2_TIME');rr.append(dict(z,electrode_a_1based=z['electrode_a_0based']+1,electrode_b_1based=None if z['electrode_b_0based']<0 else z['electrode_b_0based']+1,n_active=ref.shape[1],seconds=sec,relative_max_error=err,threads=1,method='EIDORS Route B reduced Jacobian, W, RtR, D, solve and raster; cold cache',cached_operator_not_used_in_timing=True))
    v=np.array([z['seconds'] for z in rr if z['random_sample']]);c.need(len(v)==10,'M2_RANDOM_SAMPLE_COUNT');a,b=np.quantile(v,[.25,.75]);x.atomic_csv(out/'M2_resolve.csv',rr);x.atomic_json(out/'M2_summary.json',dict(n_random=10,seed=42,median_seconds=float(np.median(v)),q1_seconds=float(a),q3_seconds=float(b),iqr_seconds=float(b-a),fixed_fault1_separate=True));return dict(rows=len(rr))

def m(root,code):
    base,prep,cfg,pr,h=guard(root,code,'M');out=base/'M';out.mkdir(exist_ok=True);t0=time.perf_counter()
    if (out/'done.json').exists():return verify_done(base,'M',h)
    ctx=rt.context(root,cfg,device='cuda');torch=ctx['torch'];ctx['cpu_name']=x.cpu_name();raw=np.linspace(-.001,.001,208);ref=np.linspace(.01,.02,208);rr=[];samples=[]
    for dev in ('cuda:0','cpu'):
        ctx['device']=torch.device(dev)
        for model in x.MODELS:
            ident=dict(phase='M',preregistration_sha256=h,type='M1',device=dev,model=model);dest=out/'M1'/f'{dev.replace(":", "_")}_{model}'
            def produce(tmp):
                net=rt.model_for(ctx,model,42,masked=(model=='MSF-FA'));z=x.benchmark(ctx,model,net,raw,ref);x.atomic_json(tmp/'timing.json',z);del net;gc.collect();torch.cuda.empty_cache();return dict(rows=400)
            x.make_cache(dest,ident,produce)
            for z in c.read(dest/'timing.json'):
                rawt=z.pop('raw_seconds');rr.append(z);samples.extend(dict(model=model,seed=z['seed'],fault_count=0,device=dev,boundary=z['boundary'],iteration=i+1,seconds=v) for i,v in enumerate(rawt))
    c.need(len(rr)==20 and len(samples)==4000,'M1_COUNT');ctx['fi'].device_ops.clear();gc.collect();torch.cuda.empty_cache()
    def memory(tmp):
        with np.load(c.checked(root,'ref/protocol_adj208.npz',pr['analysis_and_config_sha256']),allow_pickle=False) as z:inv=x.operator_memory(z['inj'],z['meas'],ctx['fi'].bad)
        x.atomic_csv(tmp/'M1_latency.csv',rr);x.atomic_csv(tmp/'M1_samples.csv',samples);x.atomic_csv(tmp/'M2_operator_memory.csv',inv);x.atomic_json(tmp/'M2_mask_memory.json',dict(all_137_masks_bool_bytes=137*208,single_mask_bool_bytes=208,scope='Boolean payload only; not total model memory'));return dict(rows=len(rr))
    x.make_cache(out/'summary',dict(phase='M',preregistration_sha256=h,type='M1_M2_memory'),memory)
    x.make_cache(out/'M2',dict(phase='M',preregistration_sha256=h,type='M2_EIDORS'),lambda tmp:m2_benchmark(root,code,pr,tmp))
    return done(base,'M',h,dict(elapsed_this_process_seconds=time.perf_counter()-t0,test_reopened=False,real_reopened=False,training=False))

if __name__=='__main__':
    c.need(len(sys.argv)==3,'PHASE ROOT');phase=sys.argv[1];root=Path(sys.argv[2]).resolve();code=Path(__file__).resolve().parent
    with x.exclusive_lock(root/'reports/_FINAL/EVAL/phase.lock'):
        {'E1':e1,'E2':e2,'M':m}[phase](root,code)

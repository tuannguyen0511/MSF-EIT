"""No dataset values: local synthetic fixtures and optional PC synthetic-voltage smoke."""
from __future__ import annotations
import copy, itertools, json, math, os, runpy, sys, tempfile
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import numpy as np
import ep0_components as c
import final_contract as q
import final_runtime as rt
import final_e1 as e1
import final_e2 as e2
import eval_extensions as x
import eval_pipeline as pipe

def reject(fn,token):
    try:fn()
    except (RuntimeError,FileNotFoundError) as exc:c.need(token in str(exc),'WRONG_REJECTION '+str(exc))
    else:raise RuntimeError('MISSING_REJECTION '+token)

def fixture(root):
    import torch
    torch.set_num_threads(1);sys.path.insert(0,str(root));from msf import data as d,baselines as b,model_msf as mm
    h=runpy.run_path(str(root/c.S3));p0=runpy.run_path(str(root/c.P0));r=runpy.run_path(str(root/c.S2));inj,meas,angles=mm.toy_geometry();sets,ids,bad=p0['fault_sets'](inj,meas);rng=np.random.default_rng(42);fi=object.__new__(h['FaultInputs']);fi.d=d;fi.sc={'mean':np.zeros(208),'std':np.ones(208)};fi.sets=sets;fi.bad=bad;fi.gains=np.ones(137)*12.5650935818076;fi.disk=b.disk_geometry();fi.idx=np.flatnonzero(fi.disk.ravel(order='F'))+1;fi.R=rng.normal(0,.01,(3228,208));fi.cache={k:np.ascontiguousarray(fi.R[:,~bad[k]],np.float32) for k in list(range(17))+list(range(17,25))};fi.projector=b.GNVoltageProjector(b.validate_operator(fi.R,fi.disk,fi.idx)).eval();fi.device_ops={};ctx=dict(fi=fi,r=r,s=h,torch=torch,device=torch.device('cpu'))
    P,Q=r['classes'](b,mm);cfg=dict(d_model=32,latents=12,heads=4,self_blocks=2,ff_mult=2,query_chunk=64);b2=P(1.).eval();orig=Q(config=cfg,inj=inj,meas=meas,angles=angles).eval();msf=p0['masked_class'](Q)(config=cfg,inj=inj,meas=meas,angles=angles).eval();msf.load_state_dict(orig.state_dict(),strict=True)
    refs=rng.normal(.1,.01,(4,208));raw=rng.normal(0,.002,(4,208));y=np.zeros((4,3228),np.float32);y[:,1000:1020]=.4
    return ctx,inj,meas,b2,orig,msf,refs,raw,y

def real_fixture():
    rr=[];keys=[('deng',f'deng_{i:02d}',None,i) for i in range(1,80)]+[('lymph',f'lymph_{p}pct_a_{f}k_fd',cav,(f-50)/10+1) for p in (3,5,7,9) for f in (50,60,70,80,90,100) if (p,f)!=(5,100) for cav in range(1,5)]
    for fid in range(17):
        for d,cid,cav,v in keys:
            a=float(v*(fid+1));rr.append(dict(seed=42,model='MSF',arm=q.arm_at('MSF',int(fid>0)),domain=d,case_id=cid,cavity=cav,fault_id=fid,fault_count=int(fid>0),D_half=.3+a*.0001 if d=='deng' else None,D_mask=.5 if d=='deng' else None,hit=1. if cav else None,decoy_hit=0. if cav else None,cnr=a if cav else None,decoy_abs_cnr=a/10 if cav else None,pe_mm=a/5 if cav else None,local_dice=.2+a*.001 if cav else None))
    return rr

def parity_fixture():
    rr=[];oldc=[];oldl=[];keys=[('kit4',f'kit4_{i:02d}',None) for i in range(1,23)]+[('deng',f'deng_{i:02d}',None) for i in range(1,80)]+[('lymph',f'lymph_{p}pct_a_{f}k_fd',cav) for p in (3,5,7,9) for f in (50,60,70,80,90,100) if (p,f)!=(5,100) for cav in range(1,5)]
    for model,seed,oldmethod in [('B0',None,'B0'),('B2',42,'B2G')]:
        for dom,cid,cav in keys:
            z=dict(model=model,seed=seed,domain=dom,case_id=cid,cavity=cav,fault_id=0,source_sha256='a'*64,D_half=.5,hit=1,decoy_hit=0,cnr=-1.2,decoy_abs_cnr=.1,pe_mm=2.,local_dice=.3);rr.append(z)
            if cav is None:oldc.append(dict(domain=dom,case_id=cid,method=oldmethod,source_sha256=z['source_sha256'],dice_half='.5'))
            else:oldl.append(dict(case_id=cid,cavity=str(cav),method=oldmethod,source_sha256=z['source_sha256'],hit='1',decoy_hit='0',cnr='-1.2',decoy_abs_cnr='.1',pe_mm='2',dice='.3'))
    return rr,oldc,oldl

def tests(root):
    rr=[]
    def ok(k,**info):rr.append(dict(test=k,status='PASS',**info));x.record('EV_SELFTEST_PASS',test=k,**info)
    ctx,inj,meas,b2,orig,msf,refs,raw,y=fixture(root);torch=ctx['torch']
    def provide(ctx,model,seed,masked=True):return b2 if model=='B2' else msf if masked else orig
    for model in ('B2','MSF'):c.need(x.alias_actual(ctx,42,raw,refs,model,provider=provide)['bit_identical'],'SYNTHETIC_ALIAS')
    ok('EV01_alias_bit_identical_synthetic',models=2,cases=len(raw))
    # CI: verify exact frozen RNG quantiles and constant edge case.
    a=np.array([.1,.3,.8]);rng=np.random.default_rng(42);sim=a[rng.integers(0,3,(10000,3))].mean(1);lo,hi=np.quantile(sim,[.025,.975]);b=c.bootstrap(a);c.need(b['ci_low']==lo and b['ci_high']==hi and c.bootstrap([.5,.5])['ci_low']==.5,'CI_BOOTSTRAP_EXACT');means={0:{('F1',9,'F1_000009'):np.array([.2,.4,.6]),('F2',9,'F2_000009'):np.array([.3,.5,.7])}};job=dict(analysis='E1',seed=42,model='B2',view='noisy',snr_db=50,fault_counts=[0]);c.need(x.summaries_ci(means,job)[0]['D_mask_ci95_low']==.2,'CI_SUMMARY');ok('EV02_case_bootstrap_CI95',draws=10000,seed=42)
    with tempfile.TemporaryDirectory(prefix='eval_synthetic_') as td:
        p=Path(td);calls=[];ident=dict(phase='E1',preregistration_sha256='a'*64)
        def prod(t):calls.append(1);x.atomic_json(t/'a.json',{'fake':3});return dict(rows=1)
        _,reuse=x.session_cache(p/'session',ident,prod);c.need(not reuse,'CACHE_NEW');_,reuse=x.session_cache(p/'session',ident,prod);c.need(reuse and len(calls)==1,'CACHE_RESUME');(p/'session/session_inputs/a.json').write_text('broken');reject(lambda:x.session_cache(p/'session',ident,prod),'SHA_OR_PATH')
        (p/'incomplete').mkdir();x.atomic_json(p/'incomplete/source_access_started.json',ident);reject(lambda:x.session_cache(p/'incomplete',ident,prod),'SOURCE_ACCESS_INTERRUPTED')
        entries=[dict(domain='F1',source_index=9+i*10,case_id=f'F1_{9+i*10:06d}') for i in range(4)];pairs={q.key(z):list(range(17,25)) for z in entries};j=dict(job,model='B0',seed=None,fault_counts=[0,1,2]);v,_,n=e1.run_job(ctx,None,j,entries,pairs,raw,refs,y,p/'fake.csv');v2,_,_,n2=x.read_e1_chunk(p/'fake.csv',j,entries,pairs,ctx['fi'].bad);c.need(n==n2==100 and all(np.array_equal(v[fc][k],v2[fc][k]) for fc in v for k in v[fc]),'CSV_AGGREGATE_EXACT');(p/'fake.csv').write_text((p/'fake.csv').read_text()+'\nwrong\n');reject(lambda:x.read_e1_chunk(p/'fake.csv',j,entries,pairs,ctx['fi'].bad),'E1_CACHE_EXTRA_ROW')
    ok('EV03_atomic_cache_resume_and_no_reopen',synthetic_rows=100)
    r,oc,ol=parity_fixture();plan=x.checkpoint_parity_plan([dict(seed=42,model='B2',sha256='1'*64),dict(seed=43,model='B2',sha256='2'*64)],{'B2':['p','1'*64]});z,st=x.g2b_parity(r,plan,oc,ol);c.need(st[0]['status']=='PASS' and st[1]['status']=='NA_NEW_CHECKPOINT' and st[-1]['compared']==653 and all(v['parity_equal'] for v in z),'PARITY_PASS');oc[-1]['dice_half']='.6';_,st=x.g2b_parity(r,plan,oc,ol);c.need(st[0]['status']=='FAIL','PARITY_NEGATIVE');ok('EV04_G2b_SHA_binding_and_parity',matched_and_unmatched=True)
    r=real_fixture();_,_,old=e2.summarize(r);detail,pooled=x.m5_option_a(r,old);d=next(z for z in pooled if z['domain']=='deng');want=float(np.sqrt(np.mean(np.arange(2,18,dtype=float)**2)));c.need(math.isclose(d['ratio_pooled_to_intact'],want,rel_tol=1e-12) and len(detail)==17*(1+4*4) and len(pooled)==17,'M5_A_FORMULA');bad=copy.deepcopy(r)
    for z in bad:
        if z['domain']=='lymph' and z['fault_id']==1:z['cnr']=None
    _,p2=x.m5_option_a(bad);c.need(all(z['pooled_sd_fault'] is None and z['n_sd_defined']==15 for z in p2 if z['metric']=='cnr'),'M5_MISSING_NOT_IMPUTED');ok('EV05_M5_option_A_RMS_and_NA',pooled_ratio=d['ratio_pooled_to_intact'])
    class Small(torch.nn.Module):
        def forward(self,z,key_padding_mask=None):
            a=z if z.ndim==3 else z[:,:1,None].expand(-1,64,64);return a,a+.1
    for m in x.MODELS:
        z=x.benchmark(ctx,m,None if m=='B0' else Small().eval(),raw[0],refs[0]);c.need(len(z)==2 and all(a['n']==200 and a['warmup']==50 and len(a['raw_seconds'])==200 and a['iqr_seconds']>=0 for a in z),'M1_SYNTHETIC')
    ok('EV06_M1_all_5_arms_R6_boundaries',timed_samples=2000)
    plan=x.m2_plan();c.need(len(plan)==11 and sum(z['random_sample'] for z in plan)==10 and [z['fault_id'] for z in plan]==[1,133,100,12,85,58,57,94,13,28,114],'M2_PLAN_REPRO');c.need(all(tuple(a for a in (z['electrode_a_0based'],z['electrode_b_0based']) if a>=0)==c.SETS[z['fault_id']] for z in plan),'M2_PLAN_IDS');ok('EV07_M2_seeded_fault_plan',random_sets=10,fixed_parity_set=1,matlab_solve_test='required on PC')
    mem=x.operator_memory(inj,meas,ctx['fi'].bad);endpoints=np.concatenate((inj,meas),1)
    for k,z in enumerate(mem):
        sets=[s for j in range(k+1) for s in itertools.combinations(range(16),j)];cols=sum(int((~np.isin(endpoints,s).any(1)).sum()) for s in sets);c.need(z['operator_count']==len(sets) and z['active_column_sum']==cols,'M2_EXACT_COMBINATORICS')
    ok('EV08_M2_memory_combinatorial',max4=mem[-1]['operator_count'])
    with tempfile.TemporaryDirectory(prefix='eval_guard_') as td:
        root0=Path(td);base=root0/'reports/_FINAL/EVAL';base.mkdir(parents=True);code=root0/'code';code.mkdir();p=code/'a.py';p.write_text('fake code');pr=dict(schema='FINAL_EVAL_V3',selftests_passed=True,authorization='E1_E2_M',analysis_and_config_sha256={'code/a.py':c.sha(p)},code_dir='code',external_source_sha256={});reject(lambda:pipe.guard(root0,code,'E1'),'preregistration_receipt.json');x.atomic_json(base/'preregistration.json',pr);x.atomic_json(base/'preregistration_receipt.json',dict(sha256=c.sha(base/'preregistration.json')));oldgate=rt.phase_gate
        try:
            rt.phase_gate=lambda *a:{};c.need(pipe.guard(root0,code,'E1')[-1]==c.sha(base/'preregistration.json'),'GUARD_ACCEPT');p.write_text('changed');reject(lambda:pipe.guard(root0,code,'E1'),'SHA_OR_PATH')
        finally:rt.phase_gate=oldgate
    ok('EV09_preregistration_guard_and_code_immutability')
    c.need(not torch.cuda.is_initialized(),'SYNTHETIC_CPU_ONLY');return rr

def pc_smoke(root,out):
    cfg=c.read(root/'reports/_FINAL/E_P0_V2/E1_config.json');ctx=rt.context(root,cfg,device='cuda');rng=np.random.default_rng(42);refs=rng.normal(.1,.01,(4,208));raw=rng.normal(0,.001,(4,208));rr=[]
    for seed in c.SEEDS:
        for model in ('B2','MSF'):rr.append(x.alias_actual(ctx,seed,raw,refs,model))
        for model in q.M3:
            net=rt.model_for(ctx,model,seed);im,logits,g=rt.predict(ctx,net,model,raw,refs,np.array([0,1,17,136]));c.need(im.shape==logits.shape==(4,64,64) and np.isfinite(im).all() and np.isfinite(logits).all() and np.isfinite(g).all(),'PC_SYNTHETIC_CHECKPOINT_FORWARD');del net;ctx['fi'].device_ops.clear();ctx['torch'].cuda.empty_cache()
    x.atomic_json(out,dict(status='PASS',synthetic_only=True,alias_rows=rr,selected_checkpoint_forwards=12));print('EV_PC_SYNTHETIC_GPU_SMOKE=PASS',flush=True)

if __name__=='__main__':
    mode=sys.argv[1];root=Path(sys.argv[2]).resolve();out=Path(sys.argv[3]);
    if mode=='synthetic':x.atomic_json(out,dict(status='PASS',synthetic_only=True,checks=tests(root)))
    elif mode=='pc_gpu_smoke':pc_smoke(root,out)
    else:raise RuntimeError('SELFTEST_MODE')

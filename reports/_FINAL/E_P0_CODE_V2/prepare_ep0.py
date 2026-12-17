"""E-P0 CPU preparation. No executable training or test/real inference path."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys, zipfile, json, traceback, gc, runpy, time
from pathlib import Path
import numpy as np
import ep0_components as c
HANDOFF_SHA='824cd1c230873945d1aed5b789964dc778e711996a062a977ee1a0e95c3d28a7'
SPEC_SHA='c3dd64107b7103efc263c720bb0e20399bc49c6ab5db258f7f4ec61ebb1e832a'
RULING_SHA='cc7d4d0434f53c17136a95f5802092e0239879a5ff2467cad01232fe65a8d037'
E1_PAIRS_SHA='f46e71bfd55e002403c25a7d4ac1fcd79f3026a8084c8729031a1acc715dc61e'
E2_PROPOSED_SHA='1f156849d62f432e20ea68298474b10c20ac1dc179e6b5f15216301c29cc56d1'
BLOCKERS=[
 'E3 full orchestration not implemented: frozen loader materializes mixed-split arrays including held-out rows before train/val selection. Director ruling needed on I/O interpretation or row-restricted loader adapter.',
 'E1/E2: confirm whether B2(S2) and MSF(S2) are intact-only reference arms or specify their nonempty-fault paths (B2-zero/MSF-intact already use the S2 weights under faults).',
 'E2: real D_mask GT/ROI/cleanup not specified by old G2b (no support head). B0 lacks support head. Adjacent 16/208 per-frame mapping not established by filename inventory.',
 'E2: proposed per-domain 1-based frame ordinal for pair RNG; 23 main lymph FD conditions selected from 70 inventory files. Real pair list not released pending review.',
 'E1/E2/M full integration pending. M3 must be included in the single E1 data opening; M4/M5 reuse results. M1 warm-up/timing boundary and M2 new EIDORS solve path not implemented.'
]
def handoff(path):
    c.need(c.sha(path)==HANDOFF_SHA,'HANDOFF_SHA')
    with zipfile.ZipFile(path) as z:
        names=z.namelist();man=json.loads(z.read('bundle_sha256.json'));c.need(len(names)==len(set(names)) and set(names)==set(man)|{'bundle_sha256.json'} and z.testzip() is None,'HANDOFF_MANIFEST');c.need(all(c.sha_bytes(z.read(k))==h for k,h in man.items()),'HANDOFF_MEMBER_SHA');pins={k[7:]:h for k,h in man.items() if k.startswith('source/')};c.need(pins[c.SPEC]==SPEC_SHA and pins[c.RULING]==RULING_SHA,'DIRECTOR_SPEC_SHA')
        for r in json.loads(z.read('source_audit.json')):
            if r['status']!='FAIL':c.need(pins[r['path']]==r['sha256'],'SOURCE_AUDIT')
            else:c.need(r['path']=='PROJECT_STATE.md','UNEXPECTED_INTAKE_ERROR')
        return pins

def tests(root,pins,out):
    import torch
    torch.set_num_threads(1);sys.path.insert(0,str(root));from msf import data as d,baselines as b,model_msf as m,metrics as met
    for mod in (d,b,m,met):c.need(Path(mod.__file__).resolve().parent==root/'msf','IMPORT_PATH')
    report=[]
    def ok(name,**kw):report.append(dict(test=name,status='PASS',**kw));print('SELFTEST_PASS='+name,flush=True)
    fd={};orders={};noises={};heads={};sites={};a=np.linspace(.01,.02,208);bb=a+.001
    old=runpy.run_path(str(c.checked(root,c.OLD,pins)))
    for seed in c.SEEDS:
        s,ss=c.seed_namespace(root,pins,c.S3,seed);r,rs=c.seed_namespace(root,pins,c.S2,seed);l,ls=c.seed_namespace(root,pins,c.S2FULL,seed);sites[str(seed)]={'S2':rs,'S2_full':ls,'S3':ss}
        f=np.asarray([s['draw_fault'](i) for i in range(2560)],dtype='<i2');fd[str(seed)]=dict(counts=[int((f==0).sum()),int(((f>=1)&(f<=16)).sum()),int((f>=17).sum())],sha256=c.sha_bytes(f.tobytes()))
        o=next(s['order_stream']());p=l['orders']()[0];c.need(np.array_equal(o,p) and np.array_equal(np.sort(o),np.arange(160000)),'ORDER_PARITY');orders[str(seed)]=c.sha_bytes(o.astype('<i8').tobytes())
        q=old['replay_noise'](a,bb,train=True,seed=seed,epoch=0,source_tag=1,p=1);q2=d.sample_noise(a,bb,train=True,seed=seed,epoch=0,source_tag=1,p=1);c.need(np.array_equal(q[0],q2[0]) and np.array_equal(q[2],q2[1]),'TRAIN_NOISE_PARITY');noises[str(seed)]=c.sha_bytes(q[0].astype('<f8').tobytes())
        # Exercise transformed Cache and DataCache without file-reading constructors.
        e=dict(domain='F1',source_index=1,case_id='F1_000001');cache=object.__new__(r['Cache']);cache.old=old;cache.entries=[e];cache.split='train';cache.sc={'mean':np.zeros(208),'std':np.ones(208)};cache.R=12.5650935818076;cache.d=d;cache.view='noisy';cache.epoch=0;cache.refs=a[None];cache.objs=bb[None];cache.ys=np.zeros((1,3228),np.float32);z=cache[0];c.need(np.array_equal(z['x'],(q[0]*(cache.R/np.linalg.norm(q[1]))).astype(np.float32)),'CACHE_SEED_PATH')
        dc=object.__new__(s['DataCache']);dc.c=cache;dc.entries=[e];dc.old=old;dc.d=d;dc.split='train';v,n,snr,y=dc.frames(np.array([0]),0);c.need(np.array_equal(v[0],q[0]) and np.array_equal(n[0],q[1]) and np.array_equal(snr[0],q[2]),'S3_CACHE_SEED_PATH')
        P,Q=r['classes'](b,m);inj,meas,angles=m.toy_geometry();pm=P(1.);qm=Q(config=dict(d_model=32,latents=12,heads=4,self_blocks=2,ff_mult=2,query_chunk=128),inj=inj,meas=meas,angles=angles)
        heads[str(seed)]={name:c.sha_bytes(b''.join(v.detach().cpu().numpy().tobytes() for k,v in sorted(model.state_dict().items()) if k.startswith('support_head.'))) for name,model in [('B2',pm),('MSF',qm)]};del pm,qm
    c.need(fd['42']['counts']==[1288,761,511] and fd['42']['sha256']=='282f54580cf82a800033a4cfa249c22ec6a9e0471791d9ba20d98244339b5fdc','SEED42_FIXTURE');c.need(len({x['sha256'] for x in fd.values()})==len(set(orders.values()))==len(set(noises.values()))==3 and all(len({heads[str(seed)][m] for seed in c.SEEDS})==3 for m in ('B2','MSF')),'SEED_DIFF')
    ok('seed_adapters',fault_draws=fd,order_sha256=orders,noise_sha256=noises,support_head_toy_sha256=heads,sites=sites)
    v0=[old['replay_noise'](a,bb,train=False,seed=s,epoch=0,source_tag=1,p=9) for s in c.SEEDS];c.need(all(np.array_equal(v0[0][0],v[0]) for v in v0),'VAL_NOISE_NOT_FIXED')
    for snr in (40,50,60,70):
        q=c.noise_kernel(root,pins,snr)(a,bb,train=False,seed=42,epoch=0,source_tag=1,p=9);c.need(np.array_equal(q[2],[snr,snr]),'SNR');
        if snr==50:c.need(all(np.array_equal(x,y) for x,y in zip(q,v0[0])),'SNR50_PARITY')
    ok('fixed_validation_noise_and_M3')
    fake={dom:[dict(domain=dom,source_index=i,case_id=f'{dom}_{i:06d}') for i in (9,19,29)] for dom in c.DOM};pr=c.sim_pairs(root,pins,fake);pm=c.pair_map(pr);c.need(len(pr)==48 and len(pm)==6 and pr==c.sim_pairs(root,pins,fake),'PAIR_FIXTURE');ok('synthetic_pair_list',rows=48)
    sample=[]
    for key,pairs in pm.items():
        for f in [*range(17),*pairs]:sample.append(dict(domain=key[0],source_index=key[1],case_id=key[2],fault_id=f,fault_count=len(c.SETS[f]),**{m0:.5+key[1]*.001 for m0 in c.MET}))
    means=[c.case_scores(sample,pm,fault_count=f) for f in (0,1,2)]
    for invalid in (sample+[sample[1]],[r for r in sample if r is not sample[1]]):
        try:c.case_scores(invalid,pm,fault_count=1)
        except RuntimeError:pass
        else:raise RuntimeError('INVALID_MEMBERSHIP_NOT_REJECTED')
    aa={(arm,fc):{k:v+(.1 if arm in ('B2-FA','MSF-FA') else 0.) for k,v in means[fc].items()} for arm in c.ARMS for fc in range(3)}
    rr,status=c.claims(aa,42,'noisy');c.need(status['T2_both_comparisons_both_domains'] and all(status['T3_by_domain'].values()) and len(rr)==42,'CLAIM_FIXTURE');aa['MSF-FA',1]={k:v+(.025 if k[0]=='F2' else 0.) for k,v in aa['MSF-FA',1].items()};_,st=c.claims(aa,42,'noisy');c.need(st['T3_by_domain']=={'F1':True,'F2':False} and not c.equivalent({'ci_low':-.02,'ci_high':.01}) and not c.equivalent({'ci_low':-.01,'ci_high':.02}),'TOST_FIXTURE')
    locked=c.function(root,pins,c.S2FULL,'boot',dict(np=np,need=c.need));dlt=np.array([-.014,.007,.01,.04]);x=locked(dlt);y=c.bootstrap(dlt);c.need(all(x[k]==y[k] for k in ('n','mean_delta','ci_low','ci_high')),'BOOT95_PARITY');c.need(len(c.electrode_curve(sample,pm))==32 and c.seed_summary({42:.5,43:.6,44:.7})['n_seeds']==3,'M4_SEEDS');ok('paired_case_CI_T1_T4_TOST_and_M4',fixture_rows=42,CI95_exact=True)
    h=runpy.run_path(str(c.checked(root,c.S3,pins)));p0=runpy.run_path(str(c.checked(root,c.P0,pins)));r=runpy.run_path(str(c.checked(root,c.S2,pins)));syn=h['synthetic_parity'](r,p0,old,b,m,d);c.need(syn['passed'],'HF2_SYNTHETIC_PARITY');ok('frozen_HF2_mixed_fault_synthetic',result=syn)
    # Locked evaluate() on fake cases, using B0 and a synthetic operator.
    inj,meas,angles=m.toy_geometry();sets,ids,bad=p0['fault_sets'](inj,meas);needsets=set(f for fs in pm.values() for f in fs)|set(range(17));rng=np.random.default_rng(42);fi=object.__new__(h['FaultInputs']);fi.d=d;fi.sc={'mean':np.zeros(208),'std':np.ones(208)};fi.sets=sets;fi.bad=bad;fi.gains=np.ones(137)*12.5650935818076;fi.disk=b.disk_geometry();fi.idx=np.flatnonzero(fi.disk.ravel(order='F'))+1;fi.R=rng.normal(0,.01,(3228,208));fi.cache={k:np.ascontiguousarray(fi.R[:,~bad[k]],np.float32) for k in needsets};fi.projector=b.GNVoltageProjector(b.validate_operator(fi.R,fi.disk,fi.idx)).eval();fi.device_ops={}
    entries=fake['F1']+fake['F2'];refs=rng.normal(.1,.01,(6,208));objs=refs+rng.normal(0,.002,(6,208));y=np.zeros((6,3228),np.float32);y[:,1000:1020]=.4
    for view in ('noisy','clean'):
        dc=c.MemoryFrames(entries,refs,objs,y,c.noise_kernel(root,pins,50),view);vv=h['evaluate'](None,'B0-rows',dc,fi,r,pm,torch.device('cpu'),0,out/f'synthetic_E1_{view}.csv',b0_support_rule='abs_image_gt_0.05');c.need(len(vv)==150 and all(v['D_mask']==v['D_imgB'] for v in vv),'SYN_E1_EVAL');[c.case_scores(vv,pm,fault_count=f) for f in range(3)]
    ok('frozen_E1_B0_synthetic_interface',rows=300)
    half,roi=c.real_scorers(root,pins);met.selftest();xx=(np.arange(64)-31.5)/32;X,Y=np.meshgrid(xx,xx[::-1]);disk=X*X+Y*Y<=1;mask=np.zeros((64,64),np.uint8)
    for i,(cx,cy) in enumerate(((0,.55),(.55,0),(0,-.55),(-.55,0)),1):mask[((X-cx)**2+(Y-cy)**2<=.09**2)&disk]=i
    mask[X*X+Y*Y<=.24**2]=5;geom=met.build_geometry(mask);truth=(mask>0)&(mask<5);im=np.where(disk,3.*truth+.005*X+.009*Y,np.nan).astype(np.float32);q=half(im,truth,disk,140.,.5);c.need(q['dice']==1.,'REAL_HALFMAX_FIXTURE');res=c.lymph_score(roi,im,geom);neg=c.lymph_score(roi,-im,geom);c.need(len(res)==4 and all(a['hit']==1 and a['cnr']>0 and b0['cnr']<0 and a['dice']==b0['dice'] for a,b0 in zip(res,neg)),'LYMPH_FIXTURE');ok('locked_G2b_halfmax_E5_synthetic',target_hits=sum(r['hit'] for r in res),halfmax_Dice=q['dice'])
    inv=c.operator_inventory(bad);c.need([r['operator_count'] for r in inv]==[1,17,137],'M2');q=c.latency_kernel(lambda:None,lambda:None,warmup=2);c.need(q['n']==200,'M1');ok('M1_toy_timing_and_M2_inventory',synthetic_geometry=inv)
    c.need(not torch.cuda.is_initialized(),'CUDA_INITIALIZED');return report

def cpu_parity(root,pins):
    import torch
    from msf import baselines as b,model_msf as m,train as t
    result=[];head={};body={}
    for seed in c.SEEDS:
        r,_=c.seed_namespace(root,pins,c.S2,seed)
        for rel in ('ref/protocol_adj208.npz','ref/j2c2_info.npz'):c.checked(root,rel,r['FIX'])
        for method in ('B2','MSF'):
            path,h=r['CK'][method];c.checked(root,path,{path:h});model,opt,info=r['init_model'](root,b,m,t,method,torch.device('cpu'),make_optimizer=False);c.need(opt is None and info['body_forward_maxerr']==0,'BASE_PARITY');st=model.state_dict();bh=c.sha_bytes(b''.join(v.detach().cpu().numpy().tobytes() for k,v in sorted(st.items()) if not k.startswith('support_head.')));hh=c.sha_bytes(b''.join(v.detach().cpu().numpy().tobytes() for k,v in sorted(st.items()) if k.startswith('support_head.')))
            if method in body:c.need(body[method]==bh,'BASE_BODY_SEED_DIFF')
            body[method]=bh;head[method,seed]=hh;result.append(dict(seed=seed,method=method,base_checkpoint=path,checkpoint_sha256=h,body_sha256=bh,support_head_sha256=hh,**info,synthetic_input=True,optimizer_created=False));del st,model;gc.collect()
    c.need(all(len({head[method,s] for s in c.SEEDS})==3 for method in ('B2','MSF')) and not torch.cuda.is_initialized(),'CPU_HEAD_DIFF');return result

def main(root,archive,out,local=False):
    root=root.resolve();out=out.resolve();start=time.perf_counter();pins=handoff(archive);c.need(not out.exists(),'OUTPUT_EXISTS');out.mkdir(parents=True);errors=[];status={}
    try:
        for rel in pins:c.checked(root,rel,pins)
        print('SOURCE_SHA_PASS='+str(len(pins)),flush=True)
        with zipfile.ZipFile(archive) as z:
            for name in ('G2a_test_IDs_only.csv','real_file_inventory.csv'):
                with (out/name).open('xb') as f:f.write(z.read('metadata/'+name))
        by=c.validate_ids(c.rows(out/'G2a_test_IDs_only.csv'));pairrows=c.sim_pairs(root,pins,by);c.need(len(pairrows)==160000 and len(c.pair_map(pairrows))==20000,'TEST_PAIRS');c.cwrite(out/'E1_test_pairs.csv',pairrows);c.need(c.sha(out/'E1_test_pairs.csv')==E1_PAIRS_SHA,'E1_PAIR_FROZEN_SHA');print('E1_PAIR_SHA256='+c.sha(out/'E1_test_pairs.csv'),flush=True)
        groups,primary=c.real_inventory(c.rows(out/'real_file_inventory.csv'));c.cwrite(out/'E2_primary_frame_plan.csv',primary);rpair=c.proposed_real_pairs(primary);c.need(len(rpair)==992,'E2_PAIR_COUNT');c.cwrite(out/'E2_PROPOSED_pairs.csv',rpair);c.need(c.sha(out/'E2_PROPOSED_pairs.csv')==E2_PROPOSED_SHA,'E2_PROPOSED_PAIR_SHA')
        if not local:
            receipts={e['receipt_path']:e['receipt_sha256'] for e in by['F1']+by['F2']};c.need(len(receipts)==40 and all(p.startswith('results/P1_E1_SIM_SEED42_V1/') and p.endswith('/receipt.json') for p in receipts),'RECEIPT_SCOPE')
            for rp,h in receipts.items():c.checked(root,rp,{rp:h})
            for e in [x for v in groups.values() for x in v]:
                p=root/e['path'];c.need(p.is_file() and not p.is_symlink() and p.stat().st_size==e['bytes'],'REAL_STAT_MISMATCH '+e['path'])
            print('PC_RECEIPTS=40/40; REAL_FILENAME_STAT=171/171',flush=True)
        for stage,p in [('S2',c.S2CFG),('S3',c.S3CFG)]:
            base=c.read(root/p)
            for seed in (43,44):
                recipe=c.seed_recipe(base,seed);c.write(out/f'{stage}_seed{seed}_REFERENCE_RECIPE_ONLY.json',dict(schema='NONEXECUTABLE_SEED_RECIPE_RECEIPT',execution_authorized=False,source_config_sha256=pins[p],changed_keys=['seed'],recipe=recipe))
        for phase in ('E3','E1','E2','M'):
            c.write(out/f'{phase}_preparation_config.json',dict(schema='FINAL_E_P0_PREPARATION_ONLY',phase=phase,execution_authorized=False,implementation_complete=False,spec_sha256=SPEC_SHA,ruling_sha256=RULING_SHA,source_sha256=pins,component_sha256=c.sha(Path(c.__file__)),preparer_sha256=c.sha(Path(__file__)),test_pairs_sha256=c.sha(out/'E1_test_pairs.csv'),real_pairs_status='PROPOSED_NOT_RELEASED',real_pairs_sha256=c.sha(out/'E2_PROPOSED_pairs.csv'),seeds=[43,44] if phase=='E3' else [42,43,44],bootstrap_seed=42,bootstrap_draws=10000,blockers=BLOCKERS))
        c.write(out/'runtime_estimate.json',dict(E3_hours=67.3118568278337,E1_hours_intact_only_reference_arms=19.50580973039526,E1_hours_all_arms_all_faults=28.382747026398363,E2_model_only_proxy_hours=0.08798651578183493,E2_total='NOT_MEASURED',M3_additional_hours_if_reusing_E1_50dB=6.287830584668866,M1_M2='NOT_MEASURED',M4_M5='reuse outputs; total not measured',basis='S2/S3 seed42 wall time and fixed-arm 100000-row S3 eval proxies; excludes new real ROI scoring, I/O, loading, bootstrap; conditional on clean and noisy views both evaluated'))
        status.update(source_hashes=len(pins),test_ID_count=20000,test_pair_count=160000,real_filename_count=171,primary_real_count=124,proposed_real_pair_count=992)
        st=tests(root,pins,out);c.write(out/'synthetic_selftests.json',st);status['synthetic_tests']=len(st)
        if not local:
            cp=cpu_parity(root,pins);c.write(out/'original_checkpoint_CPU_parity.json',cp);status['original_checkpoint_CPU_parity']='PASS_6_OF_6';print('ORIGINAL_CHECKPOINT_CPU_PARITY=6/6_PASS',flush=True)
            p0=runpy.run_path(str(c.checked(root,c.P0,pins)));p=c.checked(root,'ref/protocol_adj208.npz',p0['FIX']);
            with np.load(p,allow_pickle=False) as z:sets,ids,bad=p0['fault_sets'](z['inj'],z['meas'])
            c.cwrite(out/'M2_static_operator_memory.csv',c.operator_inventory(bad))
        else:status['original_checkpoint_CPU_parity']='NOT_RUN_NO_WEIGHTS'
    except Exception as e:errors.append(repr(e));traceback.print_exc()
    for rel in pins:
        try:c.checked(root,rel,pins)
        except Exception as e:errors.append('POSTCHECK '+repr(e))
    result=dict(FINAL_E_P0='FAIL',stage='PARTIAL_PREPARATION',execution_authorized=False,training=False,test_arrays_opened=False,real_arrays_opened=False,local=local,completed=status,errors=errors,blockers=BLOCKERS,elapsed_seconds=time.perf_counter()-start);c.write(out/'result.json',result)
    report=out/'FINAL_E_P0_LOCAL_PARTIAL.md' if local else root/'reports/FINAL_E_P0.md';c.need(not report.exists(),'REPORT_EXISTS');reg={p.name:c.sha(p) for p in sorted(out.iterdir()) if p.is_file()};lines=['# FINAL E-P0: partial preparation, not a release','',f'Director spec SHA256: `{SPEC_SHA}`',f'Director ruling SHA256: `{RULING_SHA}`','', '## Result','```json',json.dumps(result,indent=2),'```','','## Output SHA256']+[f'- `{k}`: `{v}`' for k,v in reg.items()]+['','No training or test/real inference. All phase preparation configs execution_authorized=false. Reference recipes are nested in nonexecutable receipts; only seed differs within recipe.','FINAL_E_P0=FAIL','STOP_FOR_DIRECTOR']
    with report.open('x',encoding='utf-8',newline='\n') as f:f.write('\n'.join(lines)+'\n')
    reg['REPORT']=c.sha(report);c.write(out/'output_sha256.json',reg);print(json.dumps(result,indent=2));print('REPORT_PATH='+str(report));print('REPORT_SHA256='+c.sha(report));print('OUTPUT_REGISTRY_SHA256='+c.sha(out/'output_sha256.json'));print('FINAL_E_P0=FAIL\nSTOP_FOR_DIRECTOR',flush=True);return 2

if __name__=='__main__':
    try:
        c.need(len(sys.argv)==2,'USAGE: prepare_ep0.py ROOT');root=Path(sys.argv[1]).resolve();c.need(root.name.lower()=='msf_eit' and not (root/'reports/FINAL_E_P0.md').exists(),'ROOT_OR_REPORT_EXISTS');sys.exit(main(root,root/'reports/_FINAL/E_P0_SOURCE_INTAKE/FINAL_E_P0_SOURCE_HANDOFF.zip',root/'reports/_FINAL/E_P0_PREP_V1'))
    except Exception as e:print('ERROR='+repr(e));print('FINAL_E_P0=FAIL\nSTOP_FOR_DIRECTOR');sys.exit(2)

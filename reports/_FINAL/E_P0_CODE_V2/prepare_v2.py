"""FINAL E-P0 CPU-only acceptance, fail closed. Separate E3 process only after PASS.
No real/test measurement values, optimizer, or GPU initialization.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,zipfile,time,traceback,runpy,shutil,re,ast
from pathlib import Path
import numpy as np
import ep0_components as c
import final_contract as q
import final_runtime as rt
import prepare_ep0 as v1
import v2_selftests as v2

CODE=Path(__file__).resolve().parent
G2B_REPORT='reports/P1_MSF_G_real.md'
G2B_REPORT_SHA='70efdb76650ecf35b0dd586b9aa10daa73c87f6cb463f40fa05a361decdc63fd'
SMOKE_SOURCE=rt.S3DIR+'/SMOKE/pilot_s3_smoke_launcher.py'
SMOKE_SOURCE_SHA='c2c48fd42ed05d4629362600f6e3983ddc5339b539f674590f4e5c183105faa9'

def write_text(path,text):
    with path.open('x',encoding='utf-8',newline='\n') as f:f.write(text)

def metadata_ids(root,pins,out,by):
    cfg=c.read(root/c.S2CFG);rr={}
    for d in c.DOM:
        for sp in ('train','val'):
            name=f'{d}_{sp}_ids.txt';path=f'{rt.S2DIR}/{name}';p=c.checked(root,path,{path:cfg['id_sha256'][name]});ps=[int(x) for x in p.read_text(encoding='ascii').splitlines()];rr[d,sp]=[dict(domain=d,case_id=f'{d}_{i:06d}',source_index=i,split=sp) for i in ps]
    test=by['F1']+by['F2'];audit=[]
    for seed in (42,43,44):
        for stage in ('S2','S3'):audit.append(q.assert_trainval(rr['F1','train']+rr['F2','train'],rr['F1','val']+rr['F2','val'],test,seed,stage))
    c.write(out/'R1_membership_preflight.json',audit)

def main(root):
    root=root.resolve();c.need(root.name.lower()=='msf_eit' and CODE==root/'reports/_FINAL/E_P0_CODE_V2','ROOT_CODE_PATH');out=root/'reports/_FINAL/E_P0_V2';report=root/'reports/FINAL_E_P0.md';previous=None
    if report.exists():
        previous=c.sha(report);report=root/'reports/FINAL_E_P0_V2.md'
    c.need(not out.exists() and not report.exists() and not (root/'reports/_FINAL/E3').exists() and not (root/'reports/FINAL_E3_report.md').exists(),'PREVIOUS_ATTEMPT_EXISTS');out.mkdir();st=time.perf_counter();errors=[];checks={};pins={};ruling_sha=None;prior={};runtime={};pair2=None
    manifest=c.read(CODE/'manifest.json');codepins={str((CODE/n).relative_to(root).as_posix()):h for n,h in manifest.items()};codepins[(CODE/'manifest.json').relative_to(root).as_posix()]=c.sha(CODE/'manifest.json')
    try:
        for k,h in codepins.items():c.checked(root,k,{k:h})
        archive=root/'reports/_FINAL/E_P0_SOURCE_INTAKE/FINAL_E_P0_SOURCE_HANDOFF.zip';pins=v1.handoff(archive);c.need(len(pins)==35,'SOURCE_COUNT');pins.update({SMOKE_SOURCE:SMOKE_SOURCE_SHA,G2B_REPORT:G2B_REPORT_SHA});
        for k,h in pins.items():c.checked(root,k,{k:h})
        # Ruling is a new Director file, not part of the original handoff. Pin the
        # actual bytes on the PC; never synthesize the missing file or its hash.
        rp=root/q.RULING;c.need(rp.is_file() and not rp.is_symlink(),'DIRECTOR_RULING_MISSING');rb=rp.read_bytes();text=rb.decode('utf-8-sig');c.need(bool(text.strip()) and all(re.search(r'\bR'+str(i)+r'\b',text,re.I) for i in range(1,7)),'DIRECTOR_RULING_R1_R6_NOT_FOUND');c.need(all(x in text for x in ('43','44','110','200','208')),'DIRECTOR_RULING_SCOPE_NOT_FOUND');ruling_sha=c.sha_bytes(rb);pins[q.RULING]=ruling_sha;print('=== DIRECTOR_RULING_FINAL_E_P0 SHA256='+ruling_sha+' ===\n'+text,flush=True);print('SPEC_SHA256='+q.SPEC_SHA,flush=True)
        prior=rt.snapshot(root,pins);checks['source_sha256_count']=len(pins);checks['protected_prior_files']=len(prior)
        with zipfile.ZipFile(archive) as z:
            for name in ('G2a_test_IDs_only.csv','real_file_inventory.csv','config_seed_diff_dryrun.json','synthetic_selftest.json'):
                (out/name).open('xb').write(z.read('metadata/'+name))
        by=c.validate_ids(c.rows(out/'G2a_test_IDs_only.csv'));test=by['F1']+by['F2'];receipts={e['receipt_path']:e['receipt_sha256'] for e in test};c.need(len(receipts)==40,'G2A_RECEIPTS')
        for p,h in receipts.items():c.checked(root,p,{p:h})
        metadata_ids(root,pins,out,by);checks['R1_membership']=6;checks['G2a_test_IDs']=len(test)
        c.cwrite(out/'E1_test_pairs.csv',c.sim_pairs(root,pins,by));c.need(c.sha(out/'E1_test_pairs.csv')==v1.E1_PAIRS_SHA==c.sha(CODE/'E1_test_pairs.csv') and len(c.pair_map(c.rows(out/'E1_test_pairs.csv')))==20000,'E1_PAIR_SHA');checks['E1_pair_rows']=160000;print('E1_PAIRS_SHA256='+c.sha(out/'E1_test_pairs.csv'),flush=True)
        groups,primary=c.real_inventory(c.rows(out/'real_file_inventory.csv'));c.cwrite(out/'E2_primary_frame_plan.csv',primary);pair2=out/'E2_pairs.csv';rr=q.real_pairs(primary);c.need(len(rr)==992,'E2_PAIR_COUNT');c.cwrite(pair2,rr);c.need(c.sha(pair2)==c.sha(CODE/'E2_pairs.csv'),'E2_PAIR_SHA');checks['E2_pair_rows']=len(rr);print('E2_PAIRS_SHA256='+c.sha(pair2),flush=True)
        heads=q.verify_real_headers(root,groups);c.write(out/'real_header_inventory.json',heads);checks['real_header_count']=len(heads);checks['real_primary_count']=len(primary);print('REAL_HEADER_ONLY=171/171_PASS; documentary adjacent16/208, no measurement values',flush=True)
        for stage,rel in [('S2',c.S2CFG),('S3',c.S3CFG)]:
            base=c.read(root/rel)
            for seed in (43,44):
                recipe=c.seed_recipe(base,seed);c.write(out/f'{stage}_seed{seed}_recipe.json',dict(reference_config_sha256=pins[rel],changed_keys=['seed'],recipe=recipe,execution_authorized=False))
        p0=runpy.run_path(str(c.checked(root,c.P0,pins)));p=c.checked(root,'ref/protocol_adj208.npz',p0['FIX']);
        with np.load(p,allow_pickle=False) as z:_,_,bad=p0['fault_sets'](z['inj'],z['meas'])
        c.cwrite(out/'M2_static_operator_memory.csv',c.operator_inventory(bad));c.write(out/'M2_mask_memory.json',dict(single_mask_bool_bytes=208,all_137_masks_bool_bytes=137*208,scope='Boolean payload only, no claim about total model memory'));c.write(out/'M3_noise_plan.json',dict(seed_argument=42,locked_eval_SeedSequence_seed=0,common_case_draws=True,additional_SNR=[40,60,70],reuse_50dB=True,model_seed=42,fault_counts=[0,1]));
        runtime=q.runtime_plan();runtime['planning_estimate_hours']=1.10*runtime['E3_hours']+1.20*(runtime['E1_hours']+runtime['M3_additional_hours'])+2+1;runtime['planning_basis']='10% E3 overhead, 20% E1/M3 overhead, 2h E2 and 1h M from spec; not a measured upper bound';runtime['budget_hours']=110;c.need(runtime['planning_estimate_hours']<=110,'BUDGET_STOP_FOR_DIRECTOR');c.write(out/'runtime_estimate.json',runtime);checks['budget_estimate_hours']=runtime['planning_estimate_hours'];print('RUNTIME_ESTIMATE='+json.dumps(runtime),flush=True)
        t1=out/'V1_synthetic';t1.mkdir();a=v1.tests(root,pins,t1);c.need(len(a)==8 and all(x['status']=='PASS' for x in a),'V1_TESTS');c.write(t1/'result.json',a);checks['V1_CPU_selftests']=len(a)
        t2=out/'V2_synthetic';t2.mkdir();a=v2.tests(root,pins,t2);c.need(len(a)==8 and all(x['status']=='PASS' for x in a),'V2_TESTS');c.write(t2/'result.json',a);checks['V2_CPU_selftests']=len(a)
        cpu=v1.cpu_parity(root,pins);c.need(len(cpu)==6,'CPU_ORIGINAL_PARITY_COUNT');c.write(out/'original_checkpoint_CPU_parity.json',cpu);checks['original_checkpoint_CPU_parity']='6/6 PASS';print('ORIGINAL_CHECKPOINT_CPU_PARITY=6/6_PASS',flush=True)
        # Seed42 selected model alias test with synthetic inputs only. Other seeds
        # cannot be checked before E3; E1 gate repeats using the future selected weights.
        cfg=dict(source_sha256=pins);ctx=rt.context(root,cfg,device='cpu');x=np.tile(np.linspace(.01,.02,208),(2,1));a=rt.alias_parity(ctx,42,x*.01,x);c.need(len(a)==2,'ACTUAL_ALIAS_COUNT');c.write(out/'R2_seed42_selected_alias_parity.json',a);checks['selected_seed42_alias_parity']='2/2 PASS';del ctx
        import torch
        c.need(not torch.cuda.is_initialized(),'GPU_INITIALIZED_DURING_PREPARATION');rt.verify_snapshot(root,prior);checks['protected_integrity']='PASS'
        for k,h in codepins.items():c.checked(root,k,{k:h})
        if previous is not None:c.need(c.sha(root/'reports/FINAL_E_P0.md')==previous,'PREVIOUS_REPORT_CHANGED')
    except BaseException as e:errors.append(repr(e));traceback.print_exc()
    # All errors are retained. No authorization on partial success.
    if prior:
        try:rt.verify_snapshot(root,prior)
        except Exception as e:errors.append('POSTCHECK '+repr(e))
    passed=not errors and checks.get('protected_integrity')=='PASS' and checks.get('original_checkpoint_CPU_parity')=='6/6 PASS' and checks.get('selected_seed42_alias_parity')=='2/2 PASS' and checks.get('V1_CPU_selftests')==checks.get('V2_CPU_selftests')==8
    for phase in ('E3','E1','E2','M'):
        cfg=dict(schema='FINAL_EVIDENCE_V2',phase=phase,execution_authorized=bool(passed and phase=='E3'),spec_sha256=q.SPEC_SHA,ruling_sha256=ruling_sha,source_sha256=pins,code_sha256=codepins,E1_pairs_path=(out/'E1_test_pairs.csv').relative_to(root).as_posix(),E1_pairs_sha256=c.sha(out/'E1_test_pairs.csv') if (out/'E1_test_pairs.csv').is_file() else None,E2_pairs_path=(out/'E2_pairs.csv').relative_to(root).as_posix(),E2_pairs_sha256=c.sha(pair2) if pair2 and pair2.is_file() else None,seeds=[43,44] if phase=='E3' else [42,43,44],bootstrap_seed=42,bootstrap_draws=10000,training=phase=='E3',clean_fault_counts=[0],no_test_real_in_E3=True,technical_epoch1_threshold=.05,official_seed42_labels_unchanged=True);c.write(out/(phase+'_config.json'),cfg)
    result=dict(FINAL_E_P0='PASS' if passed else 'FAIL',errors=errors,checks=checks,execution_authorized=bool(passed),phase_authorizations={'E3':bool(passed),'E1':False,'E2':False,'M':False},training=False,GPU=False,test_values_opened=False,real_values_opened=False,real_headers_only=True,ruling_sha256=ruling_sha,spec_sha256=q.SPEC_SHA,elapsed_seconds=time.perf_counter()-st,previous_report_preserved_sha256=previous);c.write(out/'result.json',result)
    reg=dict(codepins);reg.update({p.relative_to(root).as_posix():c.sha(p) for p in sorted(out.rglob('*')) if p.is_file()});lines=['# FINAL E-P0 preparation','', '## Actual acceptance', '```json',json.dumps(result,indent=2),'```','','## Planning estimate', '```json',json.dumps(runtime,indent=2),'```','','R1: original loader unchanged. Mixed shard payload may be materialized internally; downstream selected arrays and training/validation use only the audited IDs. No test inference.','R2: seed42 selected aliases checked on synthetic inputs. Seeds 43/44 actual selected weights checked before E1.','R3: real D_mask raw sigmoid threshold, B0 NA, lymph no D_mask.','R4: shared per-concentration lymph pair IDs. Documentary protocol plus NPZ headers only; physical electrode order is not measured again.','M2: new MATLAB timing source prepared, not executed during preparation.','Runtime is an estimate, not a guarantee.','', '## SHA256']+[f'- `{k}`: `{v}`' for k,v in sorted(reg.items())]+['','FINAL_E_P0='+result['FINAL_E_P0'],'E3_AUTHORIZED='+str(passed).upper(),'E1/E2/M_AUTHORIZED=FALSE','STOP_FOR_DIRECTOR' if not passed else 'E3_MAY_PROCEED_UNDER_DIRECTOR_CONDITIONAL_RELEASE'];write_text(report,'\n'.join(lines)+'\n');reg[report.relative_to(root).as_posix()]=c.sha(report);c.write(out/'output_sha256.json',reg);rt.verify_snapshot(root,reg);print('=== FINAL E-P0 RECEIPT ===\n'+json.dumps(result,indent=2),flush=True);print('REPORT_PATH='+str(report)+'\nREPORT_SHA256='+c.sha(report)+'\nOUTPUT_REGISTRY_SHA256='+c.sha(out/'output_sha256.json')+'\nFINAL_E_P0='+result['FINAL_E_P0']+'\nE3_AUTHORIZED='+str(passed).upper(),flush=True)
    if not passed:print('STOP_FOR_DIRECTOR',flush=True)
    return 0 if passed else 2

if __name__=='__main__':
    try:c.need(len(sys.argv)==2,'ROOT');sys.exit(main(Path(sys.argv[1])))
    except Exception as e:print('ERROR='+repr(e)+'\nFINAL_E_P0=FAIL\nSTOP_FOR_DIRECTOR',flush=True);sys.exit(2)

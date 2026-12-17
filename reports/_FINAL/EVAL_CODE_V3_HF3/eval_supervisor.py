"""Fail-closed FINAL EVAL release, preregistration, sequential execution, and report."""
from __future__ import annotations
import csv, datetime, json, os, platform, re, runpy, shutil, subprocess, sys, time, traceback, uuid
from pathlib import Path
import ep0_components as c
import final_contract as q
import final_runtime as rt
import eval_extensions as x
import eval_pipeline as pipe
import hf2_input_audit as ha

CODE_DIR='reports/_FINAL/EVAL_CODE_V3_HF2'
EVAL_DIR='reports/_FINAL/EVAL'
RULING_NEW='reports/DIRECTOR_RULING_FINAL_EVAL_P0.md'
E3_REPORT='reports/_FINAL/E3/report.md'
E3_REPORT_SHA='91f64a528ba339cd6499bcc2efe9ddf55e0321e014a791772a68e882662c1ebe'
PHASES=('E1','E2','M')

def stamp():return datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
def event(base,name,**kw):
    z=dict(time=datetime.datetime.now().astimezone().isoformat(),event=name,**kw)
    with (base/'supervisor_events.jsonl').open('a',encoding='utf-8',newline='\n') as f:f.write(json.dumps(z,ensure_ascii=False,allow_nan=False,default=str)+'\n');f.flush();os.fsync(f.fileno())
    x.record(name,**kw)

def add_pins(dst,src):
    for k,h in src.items():
        k=str(k).replace('\\','/');c.need(re.fullmatch('[0-9a-f]{64}',str(h)) is not None,'SHA_FORMAT '+k)
        c.need(k not in dst or dst[k]==h,'PIN_CONFLICT '+k);dst[k]=h

def run_logged(args,log,env=None):
    with Path(log).open('x',encoding='utf-8',newline='\n') as f:
        # Closed, separately hashed child log. Console output is also copied to the launcher log.
        p=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=env)
        try:
            for line in p.stdout:f.write(line);f.flush();print(line,end='',flush=True)
            rc=p.wait()
        except KeyboardInterrupt:
            p.terminate();p.wait();raise
    return rc

def check_code(root,code):
    manifest=c.read(code/'PACKAGE_SHA256.json');c.need(isinstance(manifest,dict) and manifest,'PACKAGE_MANIFEST')
    x.verify_map(code,manifest);c.need(code.resolve()==(root/CODE_DIR).resolve(),'INSTALL_PATH');c.need({p.name for p in code.iterdir() if p.is_file()}==set(manifest)|{'PACKAGE_SHA256.json'},'PACKAGE_MEMBERSHIP');return {f'{CODE_DIR}/{k}':v for k,v in dict(manifest,**{'PACKAGE_SHA256.json':c.sha(code/'PACKAGE_SHA256.json')}).items()}

def releases(root,prep,pr):
    for rel,payload in pr['release_payloads'].items():
        p=root/rel;expected=x.jbytes(payload)
        if p.exists():c.need(c.sha(p)==pr['analysis_and_config_sha256'][rel],'RELEASE_EXISTS_DIFFERENT '+rel)
        else:
            c.need(c.sha_bytes(expected)==pr['analysis_and_config_sha256'][rel],'RELEASE_EXPECTED_SHA');x.atomic_bytes(p,expected)
        c.need(c.read(p)==payload,'RELEASE_CONTENT')

def matlab_selftest(root,code,out,pins):
    c.need(x.MATLAB.is_file(),'MATLAB_MISSING');qstr=lambda z:str(z).replace("'","''");call=f"addpath('{qstr(code)}'); final_m2_eidors_v3('{qstr(root)}','{qstr(out)}','{qstr(code/'M2_plan.csv')}','selftest');";rc=run_logged([str(x.MATLAB),'-batch',call],out/'M2_matlab_selftest.log',dict(os.environ,CUDA_VISIBLE_DEVICES='-1'))
    c.need(rc==0,'MATLAB_SELFTEST_EXIT');r=c.read(out/'M2_matlab_selftest.json');c.need(r['status']=='PASS' and r['synthetic_only'] is True and r['fault_sets']==len(x.m2_plan()),'MATLAB_SELFTEST_RESULT');actual=c.read(out/'M2_sources.json');c.need({str(Path(v).resolve()).lower() for v in actual.values()}=={str(Path(p).resolve()).lower() for p in pins},'MATLAB_SELFTEST_RESOLVED_PATHS');c.need(all(c.sha(Path(p))==h for p,h in pins.items()),'MATLAB_SELFTEST_SOURCE_SHA');return r

RULING_SHA='0da6518931565ac37d9980a328b308f0c6986c4b50750ebd123c4a9362a46099'
FAILED_REPORT_SHA='c3c093d1177350758f2b41a69827633fbef1da1a4d39f2732273528a18415e2e'
FAILED_RECEIPT_SHA='56528d9371c451755aad03121071e1f432a04a1c28420d6ac11a0eb8d269351b'
FAILED_REGISTRY_SHA='5bc4a2eebb56f964814e473a0f1731f1c7eee26fa34956ac0dc646a4d66b0e9b'

def verified_ruling(p):
    c.need(p.is_file() and not p.is_symlink(),'NEW_DIRECTOR_RULING_MISSING')
    raw=p.read_bytes();c.need(c.sha_bytes(raw)==RULING_SHA,'NEW_DIRECTOR_RULING_SHA_MISMATCH');return raw.decode('utf-8-sig')

def archive_preaccess(root,base,expected=FAILED_REPORT_SHA):
    # Called only under both supervisor and phase locks. No scientific data access.
    target=root/'reports/FINAL_EVAL_report.md'
    c.need(not any((base/z).exists() for z in ('preregistration.json','preregistration_receipt.json','E1','E2','M')),'HF1_NOT_PREACCESS')
    c.need(not any((root/f'reports/_FINAL/DIRECTOR_RELEASE_{z}.json').exists() for z in PHASES),'HF1_RELEASE_ALREADY_EXISTS')
    verified_ruling(root/RULING_NEW)
    receipt=base/'final_receipt.json';registry=base/'output_sha256.json';r=c.read(receipt);reg=c.read(registry)
    if expected==FAILED_REPORT_SHA:c.need(c.sha(receipt)==FAILED_RECEIPT_SHA and c.sha(registry)==FAILED_REGISTRY_SHA,'HF2_PRIOR_RECEIPT_SHA')
    c.need(r['status']=='FAIL' and r['preregistration_sha256'] is None and r['report_sha256']==expected and c.sha(target)==expected and c.sha(registry)==r['registry_sha256'],'HF1_FAILED_RECEIPT')
    txt=target.read_text(encoding='utf-8-sig');c.need(all(k in txt for k in ('SHA_OR_PATH reports/_E3_KIT4_QUANT_V1/manual_gt/case_01/manual_roi_overlay.png','Test source access started: False','Real source access started: False','Preregistration SHA256: NOT_CREATED')),'HF1_FAILURE_SCOPE')
    files=[target,base/'supervisor_events.jsonl',registry,receipt]
    allowed={p.relative_to(root).as_posix() for p in files[:2]};c.need(set(reg)==allowed,'HF1_UNEXPECTED_REGISTRY');x.verify_map(root,reg)
    c.need({p.name for p in base.iterdir()} <= {'supervisor_events.jsonl','output_sha256.json','final_receipt.json','supervisor.lock','phase.lock'},'HF1_UNEXPECTED_OUTPUT')
    archive=root/'reports/_FINAL/EVAL_ABORTED_PREACCESS_HF2';c.need(not archive.exists(),'HF1_ARCHIVE_EXISTS')
    archive.mkdir();manifest={}
    for p in files:
        rel=p.relative_to(root).as_posix();dst=archive/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst);manifest[rel]=c.sha(p);c.need(c.sha(dst)==manifest[rel],'HF1_ARCHIVE_COPY_SHA')
    x.atomic_json(archive/'archive_sha256.json',manifest);x.verify_map(archive,manifest)
    # Preserve all original bytes in verified archive before clearing canonical failed outputs.
    for p in files:p.unlink()
    event(base,'HF2_PREACCESS_FAILURE_ARCHIVED',path=str(archive),manifest_sha256=c.sha(archive/'archive_sha256.json'))

def preflight(root,code,base):
    t0=time.perf_counter();new_code=check_code(root,code);audit,ruling_hf2,audited_pins=ha.audit(root,code,base);event(base,'DIRECTOR_HF2_RULING_READ_AND_PINNED',path=ha.RULING,sha256=ruling_hf2[0],text=ruling_hf2[1]);baseline=c.read(code/'SOURCE_BASELINE_SHA256.json');x.verify_map(root,baseline);event(base,'EV_SOURCE_BASELINE_PASS',files=len(baseline));c.need(len(baseline)==52 and baseline[E3_REPORT]==E3_REPORT_SHA,'E3_INTAKE_SHA')
    prep=root/'reports/_FINAL/E_P0_V2';prep_reg=c.read(prep/'output_sha256.json');x.verify_map(root,prep_reg);p0=c.read(prep/'result.json');c.need(p0['FINAL_E_P0']=='PASS' and not p0['errors'],'EP0_NOT_PASS')
    cfgs={phase:c.read(prep/f'{phase}_config.json') for phase in PHASES};analysis={};inputs={};measurement={};operator={};source_pins={};add_pins(analysis,new_code);add_pins(analysis,baseline);add_pins(analysis,prep_reg);add_pins(analysis,{(prep/'output_sha256.json').relative_to(root).as_posix():c.sha(prep/'output_sha256.json')})
    for phase,cfg in cfgs.items():
        c.need(cfg['phase']==phase and cfg['execution_authorized'] is False and cfg['spec_sha256']==q.SPEC_SHA,'FROZEN_PHASE_CONFIG');add_pins(analysis,cfg['source_sha256']);add_pins(analysis,cfg['code_sha256']);add_pins(source_pins,cfg['source_sha256'])
    # The newly issued ruling is on PC, not in the earlier intake. Read it before any source values.
    rp=root/RULING_NEW;ruling=verified_ruling(rp);add_pins(analysis,{RULING_NEW:RULING_SHA});event(base,'DIRECTOR_RULING_READ_AND_PINNED',path=RULING_NEW,sha256=RULING_SHA,text=ruling)
    review=(root/'reports/DIRECTOR_REVIEW_FINAL_E3.md').read_text(encoding='utf-8-sig');c.need('**E3: PASS.**' in review and 'E1, E2, M' in review,'DIRECTOR_E3_RELEASE_TEXT')
    e3dir=root/'reports/_FINAL/E3';e3=c.read(e3dir/'result.json');receipt=c.read(e3dir/'final_receipt.json');c.need(e3['status']=='DONE' and not e3['test_inference'] and not e3['real_data_read'] and c.sha(root/E3_REPORT)==E3_REPORT_SHA and receipt['status']=='DONE' and c.sha(root/'reports/FINAL_E3_report.md')==receipt['report_sha256'],'E3_RELEASE_RECEIPT');ereg=rt.registry(root,'reports/_FINAL/E3/output_sha256.json',receipt['registry_sha256']);add_pins(inputs,ereg)
    # Check all 12 selections against sealed report, selection JSON, and actual checkpoint bytes.
    selected=c.read(code/'selected_checkpoints.json');c.need(len(selected)==12 and {(z['seed'],z['model']) for z in selected}=={(s,m) for s in c.SEEDS for m in q.M3},'SELECTED_SCOPE')
    for s in c.SEEDS:
        for stage in ('S2','S3'):
            b=rt.binding(root,s,stage)
            for z in [a for a in selected if a['seed']==s and a['stage']==stage]:
                v=b[z['model']];c.need(v['epoch']==z['epoch'] and v['sha256']==z['sha256'] and Path(v['path']).relative_to(root).as_posix()==z['path'],'CHECKPOINT_REPORT_BINDING');add_pins(inputs,{z['path']:z['sha256']})
    event(base,'EV_SELECTED_CHECKPOINTS_PASS',count=12)
    # Load only pinned source definitions/metadata; do not decode any measurement array.
    r=runpy.run_path(str(c.checked(root,c.S2,source_pins)));s=runpy.run_path(str(c.checked(root,c.S3,source_pins)));add_pins(analysis,r['FIX']);add_pins(analysis,s['FIX']);add_pins(analysis,s['HF1_FIXED']);
    for rel,(sha,n) in s['REGS'].items():
        z=c.read(c.checked(root,rel,{rel:sha}));c.need(len(z)==n,'PROTECTED_REG_COUNT');
        # Historical approved log receipt correction is exactly the V2 verified() exception.
        z={k:('8cc40ae4d1b650dd63f3c7603cb24ee7da7ef2fdfe191800b9a14ee086bd3eab' if k.endswith('/P0_20261209_133438_680349.log') else v) for k,v in z.items()};add_pins(inputs,z);add_pins(analysis,{rel:sha})
    for rel,h in ((rt.S2DIR+'/full/output_sha256.json',rt.S2_REG),(rt.FULL+'/output_sha256.json',rt.S3_REG)):
        add_pins(analysis,{rel:h});add_pins(inputs,rt.registry(root,rel,h))
    chain=runpy.run_path(str(c.checked(root,r['CHAIN'],r['FIX'])))['chain'];eff,parents=chain(root);c.need(len(parents)>=17 and parents['lock_amendment_17.json']==r['A17'],'REAL_LOCK_CHAIN')
    # Also pin all lock JSON files present; never modify them.
    for p in sorted((root/'lock').glob('*.json')):add_pins(analysis,{p.relative_to(root).as_posix():c.sha(p)})
    by=c.validate_ids(c.rows(prep/'G2a_test_IDs_only.csv'));entries=by['F1']+by['F2'];pairs=c.pair_map(c.rows(c.checked(root,cfgs['E1']['E1_pairs_path'],{cfgs['E1']['E1_pairs_path']:cfgs['E1']['E1_pairs_sha256']})));c.need(set(pairs)=={q.key(e) for e in entries},'E1_PAIR_MEMBERSHIP');c.need(cfgs['E1']['E1_pairs_sha256']=='f46e71bfd55e002403c25a7d4ac1fcd79f3026a8084c8729031a1acc715dc61e' and cfgs['E2']['E2_pairs_sha256']=='c159ac504062c643ad68612b3aba47f6f4c0d442a18625717f7f0206118efef9','PAIR_HASH')
    for e in entries:add_pins(measurement,{e['source_path']:e['source_sha256']})
    c.need(len(measurement)==40,'E1_SHARD_COUNT');groups,primary=c.real_inventory(c.rows(prep/'real_file_inventory.csv'));q.audit_real_pairs(primary,c.rows(c.checked(root,cfgs['E2']['E2_pairs_path'],{cfgs['E2']['E2_pairs_path']:cfgs['E2']['E2_pairs_sha256']})))
    for e in primary:add_pins(measurement,{e['path']:eff[e['path']]})
    c.need(len(measurement)==164,'MEASUREMENT_SOURCE_COUNT')
    # R/R_S: exact frozen operator, manifest, and all 137 cached operators.
    add_pins(operator,{'ref/R_gn_hpf.npz':r['FIX']['ref/R_gn_hpf.npz']});mrel=rt.S3DIR+'/P0b_HF3/R_S_manifest.csv';mrows=c.rows(c.checked(root,mrel,inputs));c.need(len(mrows)==137,'RS_COUNT')
    for i,z in enumerate(mrows):
        rel=rt.S3DIR+f'/P0b_HF3/R_S/R_S_{i:03d}.npz';c.need(int(z['fault_id'])==i and z['path']==rel and z['sha256']==inputs[rel],'RS_REGISTRY_BINDING');add_pins(operator,{rel:z['sha256']})
    c.need(len(operator)==138,'OPERATOR_COUNT');add_pins(inputs,operator)
    # G2b historical parity input hashes (do not parse endpoint values until E2).
    gp={k:eff[k] for k in ('results/P1_MSF_G/G2b/cases.csv','results/P1_MSF_G/G2b/lymph_cases.csv')};add_pins(inputs,gp)
    g2=c.read(c.checked(root,'results/P1_MSF_G/G2_freeze/contract.json',source_pins));g2b=c.read(c.checked(root,'results/P1_MSF_G/G2b/attempt.json',source_pins));c.need(g2['checkpoints']==g2b['checkpoints'],'G2B_CHECKPOINT_CONTRACT');parity=x.checkpoint_parity_plan(selected,g2['checkpoints'])
    # Geometry, KIT4 masks and M2 factors. SHA only before the evaluation session.
    add_pins(inputs,{'ref/lymph_mask_id_paper1_gt.npz':'9e287eab63236cb7c6f360f377578b3306d20a183095e1abf292b1a20d6cedcf'});krrel='reports/_E3_KIT4_QUANT_V1/inputs.json';kr=c.read(c.checked(root,krrel,{krrel:'2ea66557a3fe17f617c18223e93a350e658183817df09f9e6f49e4a021d4b958'}));add_pins(inputs,{krrel:c.sha(root/krrel)});add_pins(inputs,{'reports/_E3_KIT4_QUANT_V1/'+k:h for k,h in kr['masks'].items()})
    contract=c.read(c.checked(root,rt.S3DIR+'/P0b_HF3/gn_factors_contract.json',source_pins));c.need(contract['director_source_verified'] and contract['hf3_route']=='B','M2_CONTRACT');add_pins(inputs,{'ref/j2c2_info.mat':contract['saved_model_sha256']});rawrel=rt.S3DIR+'/P0b_HF1/gn_factors_raw.mat';c.need(rawrel in inputs,'M2_RAW_FACTOR_PIN');external={str(Path(v['path']).resolve()):v['sha256'] for v in contract['additional_sources'].values()};c.need(len(external)>0 and all(Path(p).is_file() and c.sha(Path(p))==h for p,h in external.items()),'M2_EXTERNAL_SHA')
    # All msf Python sources, including any package initializer imported indirectly.
    for p in sorted((root/'msf').rglob('*.py')):add_pins(analysis,{p.relative_to(root).as_posix():c.sha(p)})
    # No value decoding: cryptographic byte verification only (R1).
    # Exempt only the exact, audited missing overlays. The immutable KIT4 registry is unchanged.
    inputs=ha.exclude_missing(root,inputs,audit['provenance_missing'])
    c.need(not any(z['path'] in analysis or z['path'] in measurement or z['path'] in operator for z in audit['provenance_missing']),'HF2_EXEMPTION_SCOPE')
    add_pins(analysis,{ha.RULING:ruling_hf2[0]})
    for z in ('input_audit.csv','input_audit.csv.sha256','input_audit_summary.json'):
        pp=base/z;add_pins(analysis,{pp.relative_to(root).as_posix():c.sha(pp)})
    # Seal any additional audited provenance/guard dependencies; do not duplicate measurement paths.
    for rel,h in audited_pins.items():
        known=[m[rel] for m in (analysis,inputs,measurement,operator) if rel in m]
        c.need(all(v==h for v in known),'HF2_AUDIT_PIN_CONFLICT '+rel)
        if not known:add_pins(analysis,{rel:h})
    event(base,'EV_INPUT_SHA_VERIFY_START',measurement_files=len(measurement),operator_files=len(operator));x.verify_map(root,analysis);x.verify_map(root,inputs);x.verify_map(root,measurement);event(base,'EV_INPUT_SHA_VERIFY_PASS',analysis_files=len(analysis),input_files=len(inputs),measurement_files=len(measurement),provenance_missing=len(audit['provenance_missing']))
    c.need(shutil.disk_usage(base).free>=8*2**30,'EVAL_DISK_FREE_LT_8_GiB');c.need(not any((root/'reports/_FINAL'/z).exists() for z in PHASES),'LEGACY_PHASE_OUTPUT_ALREADY_EXISTS_STOP')
    # All new synthetic tests are rerun on the target PC before preregistration.
    pre=base/'preflight'/stamp();pre.mkdir(parents=True);env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8',CUDA_VISIBLE_DEVICES='-1');exe=[sys.executable,'-B','-u',str(code/'eval_selftests.py')]
    c.need(run_logged(exe+['synthetic',str(root),str(pre/'synthetic.json')],pre/'synthetic.log',env)==0,'EV_SYNTHETIC_TEST_EXIT');sr=c.read(pre/'synthetic.json');c.need(sr['status']=='PASS' and sr['synthetic_only'] and len(sr['checks'])==9 and all(z['status']=='PASS' for z in sr['checks']),'EV_SYNTHETIC_TEST_RESULT')
    c.need(run_logged([sys.executable,'-B','-u',str(code/'hf2_selftest.py'),str(pre/'hf2_guard_selftest.json')],pre/'hf2_guard_selftest.log',env)==0,'HF2_SELFTEST_EXIT')
    hr=c.read(pre/'hf2_guard_selftest.json');c.need(hr['status']=='PASS' and hr['synthetic_only'] is True and hr['checks_passed']==hr['checks_total'] and hr['checks_total']>=8,'HF2_SELFTEST_RESULT')
    mr=matlab_selftest(root,code,pre,external)
    c.need(run_logged(exe+['pc_gpu_smoke',str(root),str(pre/'gpu_smoke.json')],pre/'gpu_smoke.log',env)==0,'EV_GPU_SYNTHETIC_EXIT');gr=c.read(pre/'gpu_smoke.json');c.need(gr['status']=='PASS' and gr['synthetic_only'] and gr['selected_checkpoint_forwards']==12,'EV_GPU_SYNTHETIC_RESULT')
    test_pins={p.relative_to(root).as_posix():c.sha(p) for p in pre.iterdir() if p.is_file()};add_pins(analysis,test_pins);event(base,'EV_ALL_SELFTESTS_PASS',python_groups=9,hf2_guard_checks=hr['checks_passed'],matlab=True,gpu_synthetic=True)
    # Release JSON payloads use the existing V2 gate verbatim. Write only after prereg receipt.
    payloads={}
    for phase in PHASES:
        rel=f'reports/_FINAL/DIRECTOR_RELEASE_{phase}.json';p=dict(phase=phase,execution_authorized=True,config_sha256=c.sha(prep/f'{phase}_config.json'),preparation_registry_sha256=c.sha(prep/'output_sha256.json'),E3_result_sha256=c.sha(e3dir/'result.json'),no_tuning=True);payloads[rel]=p;h=c.sha_bytes(x.jbytes(p));
        if (root/rel).exists():
            c.need(c.read(root/rel)==p,'EXISTING_RELEASE_DIFFERENT '+rel);h=c.sha(root/rel)
        add_pins(analysis,{rel:h})
    pr=dict(schema='FINAL_EVAL_V3',created_at=datetime.datetime.now().astimezone().isoformat(),authorization='E1_E2_M',selftests_passed=True,code_dir=CODE_DIR,analysis_and_config_sha256=analysis,input_sha256=inputs,measurement_source_sha256=measurement,operator_sha256=operator,external_source_sha256=external,selected_checkpoints=selected,G2b_parity_input_sha256=gp,G2b_checkpoint_parity_plan=parity,release_payloads=payloads,selftest_sha256=test_pins,M2_plan=x.m2_plan(),E1_E2_pairs_sha256=[cfgs['E1']['E1_pairs_sha256'],cfgs['E2']['E2_pairs_sha256']],bootstrap=dict(draws=10000,seed=42,unit='case'),M5='Option A, 16 per-electrode sample SD; pooled RMS; median/max; undefined ratio NA',M1=dict(warmup=50,iterations=200,device='GPU and CPU',fault_count=0,threads=1),resume='Committed per-case CSVs and private prepared-input snapshot made in the sole authorized source access; never re-open original values. Incomplete initial snapshot requires Director.',grid=q.plan_e1(),test_values_opened=False,real_values_opened=False,training=False,preflight_elapsed_seconds=time.perf_counter()-t0,environment=dict(python=sys.version,platform=platform.platform(),matlab_version=mr.get('matlab_version'),matlab_executable=str(x.MATLAB)))
    pr['PROVENANCE_MISSING']=audit['provenance_missing'];pr['input_audit_sha256']=audit['input_audit_sha256'];pr['input_audit_summary_sha256']=c.sha(base/'input_audit_summary.json');pr['HF2_ruling_sha256']=ruling_hf2[0]
    # Verify that the exact exemption state has not changed before sealing.
    for z in pr['PROVENANCE_MISSING']:
        pp=root/z['path'];c.need(not pp.exists() and not pp.is_symlink(),'HF2_PROVENANCE_STATE_CHANGED '+z['path'])
    # Reverify frozen analysis, excluding not-yet-created release files, just before commit.
    x.verify_map(root,{k:h for k,h in analysis.items() if k not in payloads});x.atomic_json(base/'preregistration.json',pr);h=c.sha(base/'preregistration.json');x.atomic_json(base/'preregistration_receipt.json',dict(sha256=h,selftests_passed=True));event(base,'PREREGISTRATION_SEALED',sha256=h);releases(root,prep,pr);return pr,h

def table(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:
        rd=csv.reader(f);header=next(rd);escape=lambda z:str(z).replace('|','\\|').replace('\n',' ');lines=['| '+' | '.join(map(escape,header))+' |','|'+'|'.join(['---']*len(header))+'|'];lines.extend('| '+' | '.join(escape(z) if z!='' else 'NA' for z in r)+' |' for r in rd);return '\n'.join(lines)

def report(root,base,status,error=None):
    target=root/'reports/FINAL_EVAL_report.md';c.need(not target.exists(),'FINAL_REPORT_EXISTS');p=base/'preregistration.json';h=c.sha(p) if p.exists() else None;pr=c.read(p) if p.exists() else None;lines=['# FINAL EVAL evidence report','',f'FINAL_EVAL={status}',f'Preregistration SHA256: {h or "NOT_CREATED"}',f'Test source access started: {(base/"E1/source_access_started.json").exists()}',f'Real source access started: {(base/"E2/source_access_started.json").exists()}','Training: NO. No selection or threshold changes. Frozen S2/S3 decisions unchanged.','GPU elapsed measures phase wall time including scoring/I/O, not kernel-only. M1 synchronized timing is separate.','Resume: committed rows reused; incomplete source cache never reopened. Any undefined M5 SD/ratio is NA.','']
    if error:lines+=['## Failure / Director review',str(error),'No further phases were launched.']
    ap=base/'input_audit.csv';aps=base/'input_audit_summary.json'
    if ap.exists():lines+=['','## HF2 full input audit','Audit CSV: `'+ap.relative_to(root).as_posix()+'` SHA256 `'+c.sha(ap)+'`']
    if aps.exists():
        au=c.read(aps);lines+=['Audit status: '+au['status'],'Scope counts: '+json.dumps(au['counts'],sort_keys=True),'PROVENANCE_MISSING count: '+str(len(au['provenance_missing'])),'No overlay was regenerated; the locked KIT4 inputs.json and masks are unchanged.','Summary SHA256: '+c.sha(aps),'','### PROVENANCE_MISSING']
        lines += [f"- `{z['path']}` locked SHA256 `{z['sha256']}`" for z in au['provenance_missing']]
        lines+=['','### Non-exempt input blockers']+[f"- `{z['path']}` {z['status']}; expected `{z['expected_sha256']}`; actual `{z['actual_sha256'] or 'NA'}`; {z['classification']}" for z in au['blockers']]
        if au['discovery_errors']:lines+=['','### Manifest discovery blockers','```json',json.dumps(au['discovery_errors'],indent=2),'```']
    if pr:
        lines+=['## Preregistered inputs','All analysis/config, measurement source, operator, checkpoint, external MATLAB and self-test SHA256 are listed in `reports/_FINAL/EVAL/preregistration.json`.','Measurement source bytes were SHA-verified before preregistration; no values were decoded until the authorized phase.','M1: intact |S|=0, seed42 checkpoints, batch 1, 50 warm-up / 200 timed, CPU/GPU. M2: 10 random nonempty fault sets (seed42) plus original fixed fault1 diagnostic.','']
    for phase in PHASES:
        d=base/phase/'done.json'
        if d.exists():
            z=c.read(d);lines+=['## '+phase+' execution receipt','```json',json.dumps({k:v for k,v in z.items() if k!='files'},indent=2),'```']
    a=base/'E1/aggregate';b=base/'E2/aggregate';m=base/'M';
    if (a/'claim_status.json').exists():
        st=c.read(a/'claim_status.json');z=next(v for v in st if v['seed']==42);lines+=['## Primary claim decisions (seed 42, noisy 50 dB)','T1: DESCRIPTIVE. T4: DESCRIPTIVE.','T2: '+('CLAIM (both CI lower bounds >0 in both domains)' if z['T2_both_comparisons_both_domains'] else 'NO CLAIM')]+['T3 '+d+': '+('EQUIVALENCE CLAIM' if v else 'NO EQUIVALENCE CLAIM') for d,v in z['T3_by_domain'].items()]+['Seeds 43/44 are supplementary; no change to claim decision.','```json',json.dumps(st,indent=2),'```']
    files=[('E1 arm means and case-bootstrap CI95',a/'summary.csv'),('E1 mean ± sample SD of seed means',a/'seed_mean_sd.csv'),('T1–T4 paired case bootstrap',a/'T1_T4_paired.csv'),('T1–T4 seed mean ± SD',a/'T1_T4_seed_mean_sd.csv'),('Actual test alias parity',a/'alias_parity.csv'),('M3 SNR (50 dB reused)',a/'M3_snr.csv'),('M4 test electrode-position curve',a/'M4_electrode_curves.csv'),('E2 all domains and fault conditions',b/'summary.csv'),('E2 seed mean ± SD',b/'seed_mean_sd.csv'),('M4 lymph Hit rate',b/'M4_lymph_hit_curve.csv'),('M5 Option A pooled/median/max/ratio',b/'M5_option_A_pooled.csv'),('M1 latency',m/'summary/M1_latency.csv'),('M2 operator memory',m/'summary/M2_operator_memory.csv'),('M2 EIDORS cold re-solve',m/'M2/M2_resolve.csv')]
    for heading,f in files:
        if f.exists():lines+=['','## '+heading,'Source: `'+f.relative_to(root).as_posix()+'` SHA256 `'+c.sha(f)+'`',table(f)]
    for f in (b/'G2b_parity_status.json',m/'summary/M2_mask_memory.json',m/'M2/M2_summary.json'):
        if f.exists():lines+=['','## '+f.stem,'```json',f.read_text(encoding='utf-8-sig'),'```']
    for f in (b/'M5_per_electrode.csv',b/'G2b_parity_rows.csv',m/'summary/M1_samples.csv'):
        if f.exists():lines+=['All rows (no exclusion): `'+f.relative_to(root).as_posix()+'` SHA256 `'+c.sha(f)+'`']
    lines+=['','## Output provenance','Per-case CSV partitions, all per-electrode rows, raw timing samples, cache receipts, all phase logs and intermediate outputs are registered in `reports/_FINAL/EVAL/output_sha256.json`. Private authorized session input cache remains on PC; do not export.','',f'FINAL_EVAL={status}','STOP_FOR_DIRECTOR'];x.atomic_bytes(target,('\n'.join(lines)+'\n').encode('utf-8'));reg={z.relative_to(root).as_posix():c.sha(z) for z in sorted(base.rglob('*')) if z.is_file() and not z.is_symlink() and z.name not in ('output_sha256.json','final_receipt.json','supervisor.lock','phase.lock')};reg[target.relative_to(root).as_posix()]=c.sha(target);x.atomic_json(base/'output_sha256.json',reg);x.atomic_json(base/'final_receipt.json',dict(status=status,report_sha256=c.sha(target),registry_sha256=c.sha(base/'output_sha256.json'),preregistration_sha256=h));print('FINAL_EVAL='+status+'\nREPORT_SHA256='+c.sha(target)+'\nSTOP_FOR_DIRECTOR',flush=True)

def main(root,code):
    c.need(root.name.lower()=='msf_eit','ROOT_NAME');base=root/EVAL_DIR;base.mkdir(parents=True,exist_ok=True)
    with x.exclusive_lock(base/'supervisor.lock'):
        # A child may survive a killed supervisor; do not start a second phase.
        with x.exclusive_lock(base/'phase.lock'):
            if (root/'reports/FINAL_EVAL_report.md').exists() and c.sha(root/'reports/FINAL_EVAL_report.md')==FAILED_REPORT_SHA:
                check_code(root,code);archive_preaccess(root,base)
        if (root/'reports/FINAL_EVAL_report.md').exists():
            r=c.read(base/'final_receipt.json');c.need(c.sha(root/'reports/FINAL_EVAL_report.md')==r['report_sha256'],'FINAL_RECEIPT_SHA');print('FINAL_EVAL='+r['status']+'\nSTOP_FOR_DIRECTOR');return 0 if r['status']=='DONE' else 1
        try:
            p=base/'preregistration.json'
            if p.exists():
                pr=c.read(p);h=c.sha(p);c.need(c.read(base/'preregistration_receipt.json')['sha256']==h and pr['selftests_passed'] is True,'RESUME_PREREG_SHA');check_code(root,code);releases(root,root/'reports/_FINAL/E_P0_V2',pr);x.verify_map(root,pr['analysis_and_config_sha256']);x.verify_map(root,pr['input_sha256']);event(base,'EV_RESUME_SAME_PREREGISTRATION',sha256=h)
            else:
                c.need(not any((base/z/'source_access_started.json').exists() for z in ('E1','E2')),'SOURCE_MARKER_WITHOUT_PREREG');pr,h=preflight(root,code,base)
            # The previous process must have exited before the next phase launches.
            logs=base/'logs';logs.mkdir(exist_ok=True)
            for phase in PHASES:
                if (base/phase/'done.json').exists():pipe.verify_done(base,phase,h);event(base,'EV_PHASE_REUSE',phase=phase);continue
                event(base,'EV_PHASE_START',phase=phase);rc=run_logged([sys.executable,'-B','-u',str(code/'eval_pipeline.py'),phase,str(root)],logs/f'{phase}_{stamp()}.log',dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1'));c.need(rc==0,'PHASE_EXIT '+phase+' '+str(rc));pipe.verify_done(base,phase,h);event(base,'EV_PHASE_COMPLETE',phase=phase)
            x.verify_map(root,pr['analysis_and_config_sha256']);x.verify_map(root,pr['input_sha256']);event(base,'EV_ALL_PHASES_DONE');report(root,base,'DONE');return 0
        except KeyboardInterrupt:
            event(base,'EV_INTERRUPTED_RESUME_SAME_CODE_ONLY');print('FINAL_EVAL=INTERRUPTED\nSTOP_FOR_DIRECTOR');return 130
        except BaseException as exc:
            traceback.print_exc();event(base,'EV_FAIL',error=repr(exc));report(root,base,'FAIL',repr(exc));return 1
if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
    if hasattr(sys.stderr,'reconfigure'):sys.stderr.reconfigure(encoding='utf-8',errors='backslashreplace')
    sys.exit(main(Path(sys.argv[1]).resolve(),Path(__file__).resolve().parent))

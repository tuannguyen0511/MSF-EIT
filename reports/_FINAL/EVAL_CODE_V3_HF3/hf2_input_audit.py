"""HF2: read-only manifest inventory and aggregate SHA audit before evaluation.
No array, checkpoint, image or endpoint decoder is called here. Hashing uses bytes.
Only the 22 explicitly authorized missing KIT4 overlays may be omitted from the
mandatory input map. All other errors (including incomplete metadata) are fatal.
"""
from __future__ import annotations
import json, re, runpy
from pathlib import Path
from collections import defaultdict
import ep0_components as c
import eval_extensions as x
import final_runtime as rt

KIT='reports/_E3_KIT4_QUANT_V1/'
KIT_REG=KIT+'inputs.json'
KIT_SHA='2ea66557a3fe17f617c18223e93a350e658183817df09f9e6f49e4a021d4b958'
RULING='reports/DIRECTOR_RULING_FINAL_EVAL_HF1_INPUTS.md'
OVERLAYS=frozenset(KIT+f'manual_gt/case_{i:02d}/manual_roi_overlay.png' for i in range(1,23))
MASKS=frozenset(KIT+f'manual_gt/case_{i:02d}/gt_mask_64.csv' for i in range(1,23))
PREP='reports/_FINAL/E_P0_V2/'
S3='reports/_PILOT_S3/'
E3='reports/_FINAL/E3/'
OPS=frozenset(['ref/R_gn_hpf.npz']+[S3+f'P0b_HF3/R_S/R_S_{i:03d}.npz' for i in range(137)])
HEX=re.compile(r'^[0-9a-f]{64}$')

# Classification is by use in the locked numerical path, not filename extension.
# Entries from prior output registries are retained for integrity/provenance unless
# explicitly consumed by the current evaluation. Code/configuration used by the
# active evaluator is computational/control, even if not a numeric array.
DIRECT={
 'ref/R_gn_hpf.npz':'FaultInputs + load_frozen_operator: numerical projection',
 'ref/j2c2_info.npz':'model_msf geometry + msf.data.disk_mask',
 'ref/protocol_adj208.npz':'FaultInputs, model_msf geometry and M2 mask memory',
 'ref/lymph_mask_id_paper1_gt.npz':'msf.metrics.load_geometry / E2 ROI',
 'ref/j2c2_info.mat':'M2 saved EIDORS model',
 'scalers/V1_C_F1F2_50.npz':'FaultInputs / msf.data.load_scaler',
 'manifest.csv':'load_frozen_operator -> manifest_latest',
 S3+'fault_sets.npz':'FaultInputs mask parity',
 S3+'fault_gain.npz':'FaultInputs gain',
 S3+'P0b_HF3/R_S_manifest.csv':'FaultInputs operator index',
 S3+'P0b_HF1/gn_factors_raw.mat':'M2 re-solve input',
 S3+'P0b_HF3/gn_factors_contract.json':'M2 re-solve configuration',
 'results/P1_MSF_G/G2_freeze/contract.json':'FaultInputs R_sim and E2 checkpoint parity binding',
 'results/P1_MSF_G/G2b/attempt.json':'E2 parity checkpoint identity',
 'results/P1_MSF_G/G2b/cases.csv':'E2 parity endpoint comparison',
 'results/P1_MSF_G/G2b/lymph_cases.csv':'E2 parity endpoint comparison',
 'reports/_P14_G26_branchnorm/branch_norm.json':'final_runtime.context -> load_norm',
 'reports/_PILOT_S2/config.json':'final_runtime.context / verified: locked source configuration',
 'reports/_PILOT_S3/S3_1_HF2/config.json':'locked S3 runner configuration',
 KIT_REG:'final_e2.load_real: locked GT mask hashes',
 PREP+'G2a_test_IDs_only.csv':'E1 frozen test membership',
 PREP+'real_file_inventory.csv':'E2 frozen primary-frame selection',
 PREP+'E1_test_pairs.csv':'E1 fixed fault pair assignment',
 PREP+'E2_pairs.csv':'E2 fixed fault pair assignment',
 **{PREP+z+'_config.json':'final_runtime.phase_gate: active phase configuration' for z in ('E1','E2','M')},
 **{p:'locked numerical runner imported or executed by final_runtime/eval_pipeline' for p in (c.S2,c.S2FULL,c.S3,c.P0,c.OLD,c.G2B,c.E5,c.SCORER)},
 **{'msf/'+z+'.py':'final_runtime.context: imported numerical module' for z in ('data','baselines','model_msf','metrics','evaluate','train','roi_sim_adapter')},
 **{p:'final_e2.load_real / locked G2b runner line 180: binary target mask' for p in MASKS},
 **{p:'FaultInputs: fixed B0/R_S numerical operator' for p in OPS},
}

class Audit:
    def __init__(self,root):
        self.root=Path(root).resolve();self.entries={};self.roles=dict(DIRECT);self.errors=[];self.hash_cache={};self.missing=[]
    def add(self,group,rel,h,*,role=None,external=False):
        rel=str(rel).replace('\\','/') if not external else str(rel)
        h=str(h).lower()
        if not HEX.fullmatch(h):
            self.errors.append({'group':group,'path':rel,'error':'INVALID_EXPECTED_SHA'});return
        key=(rel,h,external);self.entries.setdefault(key,set()).add(group)
        if role:self.roles[rel]=role
    def add_map(self,group,m,*,prefix='',role=None,external=False):
        c.need(isinstance(m,dict),'MANIFEST_NOT_MAP '+group)
        for k,h in m.items():self.add(group,prefix+str(k),h,role=role,external=external)
    def attempt(self,group,fn):
        try:return fn()
        except Exception as exc:self.errors.append({'group':group,'error':repr(exc)});return None
    def inspect(self,rel,external=False):
        key=(rel,external)
        if key in self.hash_cache:return self.hash_cache[key]
        p=Path(rel) if external else self.root/rel
        try:
            path_ok=external and p.is_absolute() or (not external and not Path(rel).is_absolute() and p.resolve().is_relative_to(self.root))
            exists=p.exists();is_file=p.is_file();link=p.is_symlink();actual=c.sha(p) if path_ok and exists and is_file and not link else ''
            info=dict(exists=exists,is_file=is_file,symlink=link,path_ok=bool(path_ok),actual_sha256=actual,io_error='')
        except Exception as exc:
            info=dict(exists=False,is_file=False,symlink=False,path_ok=False,actual_sha256='',io_error=repr(exc))
        self.hash_cache[key]=info;return info
    def meta(self,group,rel,h,read=c.read):
        self.add(group,rel,h);info=self.inspect(rel)
        c.need(info['path_ok'] and info['is_file'] and not info['symlink'] and info['actual_sha256']==h,'UNTRUSTED_OR_MISSING_METADATA '+rel)
        return read(self.root/rel)
    def current_pin(self,group,rel,role=None):
        info=self.inspect(rel);c.need(info['actual_sha256'],'UNREADABLE_REQUIRED_FILE '+rel);self.add(group,rel,info['actual_sha256'],role=role);return info['actual_sha256']
    def finish(self,*,exceptions=OVERLAYS):
        # Exact whitelist: only a genuinely absent file at its canonical path can be exempt.
        # A directory, dangling link, changed hash, out-of-root path or IO error is not absence.
        rows=[];hashes=defaultdict(set)
        for rel,h,ext in self.entries:hashes[(rel,ext)].add(h)
        for (rel,h,ext),groups in sorted(self.entries.items()):
            info=self.inspect(rel,ext);match=info['actual_sha256']==h and not info['io_error'];conflict=len(hashes[(rel,ext)])>1
            exempt=(not ext and rel in exceptions and rel in OVERLAYS and not info['exists'] and not info['is_file'] and not info['symlink'] and info['path_ok'] and not info['io_error'] and not conflict and 'KIT4_GT_LOCK' in groups)
            if conflict:status='PIN_CONFLICT'
            elif match and info['path_ok'] and info['is_file'] and not info['symlink']:status='PASS'
            elif exempt:status='PROVENANCE_MISSING'
            elif info['io_error']:status='IO_ERROR'
            elif not info['path_ok'] or info['symlink']:status='INVALID_PATH'
            elif not info['exists']:status='MISSING'
            elif not info['is_file']:status='NOT_FILE'
            else:status='SHA_MISMATCH'
            if rel in OVERLAYS:kind='PROVENANCE/VISUALIZATION';reason='Director HF1_INPUTS ruling; G2b runner line 180 and final_e2.load_real consume gt_mask_64.csv, not overlay'
            elif rel in self.roles:kind='COMPUTATIONAL';reason=self.roles[rel]
            elif 'KIT4_HISTORICAL_IMAGE_PROVENANCE' in groups:kind='PROVENANCE/VISUALIZATION';reason='Historical G2b saved() image/proof; current final_e2.load_real and scoring use selected measurements, GT and new predictions, not old images'
            else:kind='PROVENANCE/VISUALIZATION';reason='Locked historical artifact/receipt or integrity/control evidence; no numerical read in current E1/E2/M path identified'
            row=dict(path=rel,expected_sha256=h,actual_sha256=info['actual_sha256'],classification=kind,classification_basis=reason,manifest_groups=';'.join(sorted(groups)),exists=info['exists'],is_file=info['is_file'],symlink=info['symlink'],path_ok=info['path_ok'],sha_match=bool(match),status=status,io_error=info['io_error'])
            rows.append(row)
        self.missing=[dict(path=z['path'],sha256=z['expected_sha256'],classification=z['classification'],reason=z['classification_basis']) for z in rows if z['status']=='PROVENANCE_MISSING']
        return rows

def audit(root,code,base):
    a=Audit(root);root=a.root;code=Path(code);base=Path(base)
    fixed=c.read(code/'HF2_LOCK_METADATA.json');baseline=c.read(code/'SOURCE_BASELINE_SHA256.json');pkg=c.read(code/'PACKAGE_SHA256.json');code_rel=code.relative_to(root).as_posix()+'/'
    a.add_map('HF2_PACKAGE',pkg,prefix=code_rel)
    for name in ('eval_supervisor.py','eval_pipeline.py','eval_extensions.py','eval_selftests.py','hf2_input_audit.py','hf2_selftest.py','ep0_components.py','final_contract.py','final_runtime.py','final_e1.py','final_e2.py','final_m.py','final_m2_eidors_v3.m','M2_plan.csv','selected_checkpoints.json'):
        a.roles[code_rel+name]='active HF2 runner, scientific kernels, self-test or fixed execution configuration'
    a.attempt('HF2_PACKAGE_MANIFEST',lambda:a.current_pin('HF2_PACKAGE_MANIFEST',code_rel+'PACKAGE_SHA256.json'))
    a.add_map('SOURCE_BASELINE',baseline)
    for label,folder in (('V3','EVAL_CODE_V3'),('HF1','EVAL_CODE_V3_HF1')):
        a.add_map(label+'_ORIGINAL_PACKAGE',c.read(code/(label+'_ORIGINAL_PACKAGE_SHA256.json')),prefix='reports/_FINAL/'+folder+'/')
    archive='reports/_FINAL/EVAL_ABORTED_PREACCESS_HF2/'
    def archive_pins():
        rel=archive+'archive_sha256.json';a.current_pin('HF2_ABORTED_ARCHIVE',rel);a.add_map('HF2_ABORTED_ARCHIVE',c.read(root/rel),prefix=archive)
    a.attempt('HF2_ABORTED_ARCHIVE',archive_pins)
    # New ruling is provided on PC and has no prior advertised full hash. Read and pin
    # exact bytes, never use a brittle phrase matcher; authority is Director's current order.
    def ruling():
        h=a.current_pin('DIRECTOR_HF2_RULING',RULING);text=(root/RULING).read_text(encoding='utf-8-sig');c.need(text.strip(),'EMPTY_HF2_RULING');return h,text
    ruling_info=a.attempt('DIRECTOR_HF2_RULING',ruling)
    a.add('DIRECTOR_HF1_RULING','reports/DIRECTOR_RULING_FINAL_EVAL_P0.md','0da6518931565ac37d9980a328b308f0c6986c4b50750ebd123c4a9362a46099')
    # Trusted snapshots of locked metadata obtained from the prior source intake.
    # This allows checking their children even when the on-PC manifest itself is missing.
    snap=fixed['metadata'];preg=snap[PREP+'output_sha256.json'];ereg=snap[E3+'output_sha256.json']
    for rel in snap:a.add('LOCKED_METADATA_SNAPSHOT',rel,baseline[rel])
    a.add_map('EP0_REGISTRY',preg);a.add_map('E3_REGISTRY',ereg)
    source={}
    for phase in ('E1','E2','M'):
        cfg=snap[PREP+phase+'_config.json'];a.add_map(phase+'_SOURCE',cfg['source_sha256']);a.add_map(phase+'_CODE',cfg['code_sha256']);source.update(cfg['source_sha256'])
        for prefix in ('E1','E2'):a.add('E1_E2_PAIRS',cfg[prefix+'_pairs_path'],cfg[prefix+'_pairs_sha256'])
    a.add_map('S2_FIX',fixed['FIX']);a.add_map('S3_FIX',fixed['S3_FIX']);a.add_map('HF1_FIXED',fixed['HF1_FIXED'])
    a.roles[fixed['CHAIN']]='locked effective hash-chain resolver used by E2 and preflight'
    # Full prior registries. Failure to read a metadata file is recorded, not an early exit.
    regs={rel:(h,n) for rel,(h,n) in fixed['REGS'].items()}
    regs.update({rt.S2DIR+'/full/output_sha256.json':(rt.S2_REG,None),rt.FULL+'/output_sha256.json':(rt.S3_REG,None)})
    prev_s3_hf1=S3+'S3_1_HF1/output_sha256.json'
    regs[prev_s3_hf1]=(fixed['HF1_FIXED'][prev_s3_hf1],13)
    historical={}
    for rel,(h,n) in regs.items():
        def get(rel=rel,h=h,n=n):
            z=a.meta('PRIOR_REGISTRY',rel,h);c.need(isinstance(z,dict) and (n is None or len(z)==n),'REGISTRY_COUNT '+rel)
            for k,v in z.items():
                # Preserve the exact historical receipt correction authorized in V2.
                if k.endswith('/P0_20261209_133438_680349.log') and rel in fixed['REGS']:v='8cc40ae4d1b650dd63f3c7603cb24ee7da7ef2fdfe191800b9a14ee086bd3eab'
                a.add('REGISTRY:'+rel,k,v);historical[k]=v
            return z
        a.attempt(rel,get)
    # S2 smoke registry uses paths relative to its own folder; audit these entries too.
    def smoke():
        rel=rt.S2DIR+'/output_sha256.json';z=a.meta('S2_SMOKE_REGISTRY',rel,fixed['S2_SMOKE_REG']);a.add_map('S2_SMOKE_REGISTRY',z,prefix=rt.S2DIR+'/')
        cf=rt.S2DIR+'/config.json';d=a.meta('S2_CONFIG',cf,source[cf]);a.add_map('S2_ID_REGISTRY',d['id_sha256'],prefix=rt.S2DIR+'/')
    a.attempt('S2_SMOKE_REGISTRY',smoke)
    selected=c.read(code/'selected_checkpoints.json')
    def selected_group():
        c.need(len(selected)==12 and {(z['seed'],z['model']) for z in selected}=={(s,m) for s in c.SEEDS for m in ('B2','MSF','B2-FA','MSF-FA')},'SELECTED_SCOPE')
        for z in selected:
            a.add('SELECTED_CHECKPOINT_12',z['path'],z['sha256'],role='final_runtime.model_for: selected checkpoint, frozen epoch/seed')
            a.roles[str(Path(z['path']).parent/'selection_frozen.json').replace('\\','/')]='final_runtime.binding: frozen selected checkpoint identity'
    a.attempt('SELECTED_CHECKPOINT_12',selected_group)
    simpaths=set();realpaths=set();effective=None
    def sim():
        p=PREP+'G2a_test_IDs_only.csv';by=c.validate_ids(a.meta('E1_TEST_ID_METADATA',p,preg[p],c.rows));entries=by['F1']+by['F2']
        for e in entries:
            rel=e['source_path'];simpaths.add(rel);a.add('MEASUREMENT_E1_40',rel,e['source_sha256'],role='final_e1.load_test: exact test shard, selected rows only')
        c.need(len(simpaths)==40,'E1_SHARD_COUNT')
    a.attempt('MEASUREMENT_E1_40',sim)
    def chain():
        p=fixed['CHAIN'];a.meta('REAL_LOCK_CHAIN',p,fixed['FIX'][p],lambda p:None)
        eff,parents=runpy.run_path(str(root/p))['chain'](root);c.need(len(parents)>=17 and parents['lock_amendment_17.json']==fixed['A17'],'REAL_LOCK_CHAIN');
        for rel,h in parents.items():a.add('REAL_LOCK_PARENT','lock/'+rel,h)
        return eff
    effective=a.attempt('REAL_LOCK_CHAIN',chain)
    def real():
        p=PREP+'real_file_inventory.csv';_,primary=c.real_inventory(a.meta('E2_REAL_METADATA',p,preg[p],c.rows))
        for e in primary:
            rel=e['path'];realpaths.add(rel)
            if effective is None or rel not in effective:a.errors.append(dict(group='MEASUREMENT_E2_124',path=rel,error='LOCKED_EXPECTED_SHA_UNAVAILABLE'))
            else:a.add('MEASUREMENT_E2_124',rel,effective[rel],role='final_e2.load_real: locked real voltage/GT source')
        c.need(len(realpaths)==124,'E2_PRIMARY_COUNT')
        if effective:
            for rel in ('results/P1_MSF_G/G2b/cases.csv','results/P1_MSF_G/G2b/lymph_cases.csv'):
                a.add('G2B_PARITY',rel,effective[rel])
    a.attempt('MEASUREMENT_E2_124',real)
    # Operators from the exact manifest. Add every listed entry before checking count/identity.
    a.add('OPERATOR_B0_RS_138','ref/R_gn_hpf.npz',fixed['FIX']['ref/R_gn_hpf.npz'])
    for rel in sorted(OPS-{'ref/R_gn_hpf.npz'}):
        if rel in historical:a.add('OPERATOR_B0_RS_138',rel,historical[rel])
    def operators():
        rel=S3+'P0b_HF3/R_S_manifest.csv';h=historical.get(rel)
        if h is None:raise RuntimeError('R_S_MANIFEST_PIN_UNAVAILABLE')
        rr=a.meta('OPERATOR_MANIFEST',rel,h,c.rows)
        for z in rr:a.add('OPERATOR_B0_RS_138',z['path'],z['sha256'])
        c.need(len(rr)==137 and {z['path'] for z in rr}==OPS-{'ref/R_gn_hpf.npz'},'OPERATOR_SCOPE')
        c.need(all(z['sha256']==historical.get(z['path']) for z in rr),'RS_REGISTRY_BINDING')
    a.attempt('OPERATOR_B0_RS_138',operators)
    kit_scope_verified=False
    def kit():
        nonlocal kit_scope_verified
        kr=a.meta('KIT4_GT_LOCK',KIT_REG,KIT_SHA)
        for rel,h in kr['masks'].items():a.add('KIT4_GT_LOCK',KIT+rel,h)
        keys={KIT+z for z in kr['masks']};c.need(OVERLAYS<=keys and MASKS<=keys,'KIT4_22_OVERLAY_22_MASK_SCOPE');kit_scope_verified=True
        # Historical KIT4 images/proofs are referenced by the same locked inputs.json.
        # They are audited as provenance, not decoded or used to recompute endpoints.
        for z in kr.get('rows',[]):
            a.add('KIT4_HISTORICAL_IMAGE_PROVENANCE',z['image'],z['image_sha256'])
            a.add('KIT4_HISTORICAL_IMAGE_PROVENANCE',z['image']+'.proof.json',z['proof_sha256'])
            a.add('KIT4_HISTORICAL_SOURCE',z['source'],z['source_sha256'])
        # Verify numerical read path against actual SHA-pinned source; not suffix based.
        t=a.meta('KIT4_LOCKED_READER',c.G2B,source[c.G2B],lambda p:p.read_text(encoding='utf-8-sig'))
        v=(code/'final_e2.py').read_text(encoding='utf-8-sig')
        c.need('gt_mask_64.csv' in t and 'np.loadtxt(mp' in t and 'gt_mask_64.csv' in v and 'np.loadtxt(mp' in v and 'manual_roi_overlay.png' not in t and 'manual_roi_overlay.png' not in v,'KIT4_COMPUTATIONAL_ROLE_NOT_VERIFIED')
    a.attempt('KIT4_GT_LOCK',kit)
    a.add('LYMPH_GEOMETRY','ref/lymph_mask_id_paper1_gt.npz','9e287eab63236cb7c6f360f377578b3306d20a183095e1abf292b1a20d6cedcf')
    def m2():
        rel=S3+'P0b_HF3/gn_factors_contract.json';contract=a.meta('M2_CONTRACT',rel,source[rel]);c.need(contract['director_source_verified'] and contract['hf3_route']=='B','M2_CONTRACT')
        a.add('M2_MODEL','ref/j2c2_info.mat',contract['saved_model_sha256'])
        for z in contract['additional_sources'].values():a.add('M2_EXTERNAL',str(Path(z['path']).resolve()),z['sha256'],role='M2 EIDORS numerical source from locked factors contract',external=True)
    a.attempt('M2_CONTRACT',m2)
    for p in sorted((root/'msf').rglob('*.py')):
        rel=p.relative_to(root).as_posix()
        if not any(k[0]==rel for k in a.entries):a.attempt('MSF_SOURCE',lambda rel=rel:a.current_pin('MSF_SOURCE',rel,role='msf source imported by numerical package'))
    # Keep existing HF1 lock inventory, but do not substitute current hashes for already locked parents.
    for p in sorted((root/'lock').glob('*.json')):
        rel=p.relative_to(root).as_posix()
        if not any(k[0]==rel for k in a.entries):a.attempt('LOCK_FILE',lambda rel=rel:a.current_pin('LOCK_FILE',rel))
    # No general exemption if KIT4 lock discovery failed. In a complete audit exactly
    # the listed overlays may be missing. Any other status or discovery error blocks.
    rows=a.finish(exceptions=OVERLAYS if kit_scope_verified else frozenset())
    blockers=[z for z in rows if z['status'] not in ('PASS','PROVENANCE_MISSING')]
    counts=dict(measurement_e1=len(simpaths),measurement_e2=len(realpaths),operators=len({z['path'] for z in rows if 'OPERATOR_B0_RS_138' in z['manifest_groups'].split(';')}),selected_checkpoints=len({z['path'] for z in rows if 'SELECTED_CHECKPOINT_12' in z['manifest_groups'].split(';')}))
    if counts!=dict(measurement_e1=40,measurement_e2=124,operators=138,selected_checkpoints=12):a.errors.append(dict(group='MANDATORY_SCOPE',error='COUNT_MISMATCH',counts=counts))
    out=base/'input_audit.csv';x.atomic_csv(out,rows);h=c.sha(out)
    x.atomic_bytes(base/'input_audit.csv.sha256',(h+'  input_audit.csv\n').encode('ascii'))
    summary=dict(status='PASS' if not blockers and not a.errors else 'FAIL',input_audit_sha256=h,rows=len(rows),counts=counts,provenance_missing=a.missing,blockers=blockers,discovery_errors=a.errors,ruling_sha256=None if ruling_info is None else ruling_info[0],classification_scope='Current E1/E2/M numerical path; historical artifacts and integrity-only receipts remain mandatory; no extension-based exclusions.',measurement_values_decoded=False)
    x.atomic_json(base/'input_audit_summary.json',summary)
    x.record('HF2_INPUT_AUDIT',status=summary['status'],rows=len(rows),counts=counts,provenance_missing=len(a.missing),blockers=len(blockers),discovery_errors=len(a.errors),sha256=h)
    for z in blockers:x.record('HF2_INPUT_BLOCKER',path=z['path'],status=z['status'],expected_sha256=z['expected_sha256'],actual_sha256=z['actual_sha256'],classification=z['classification'])
    for z in a.errors:x.record('HF2_DISCOVERY_BLOCKER',**z)
    c.need(summary['status']=='PASS','HF2_INPUT_AUDIT_FAIL_STOP_FOR_DIRECTOR')
    c.need(ruling_info is not None,'HF2_RULING_NOT_PINNED')
    return summary,ruling_info,{z['path']:z['expected_sha256'] for z in rows if z['status']=='PASS' and not Path(z['path']).is_absolute()}

def exclude_missing(root,inputs,missing):
    """Only remove audited exact overlay pins; keep original registry intact."""
    out=dict(inputs);seen=set()
    for z in missing:
        rel=z['path'];h=z['sha256'];p=Path(root)/rel
        c.need(rel in OVERLAYS and rel not in seen and out.get(rel)==h,'HF2_UNAUTHORIZED_EXEMPTION '+rel)
        c.need(not p.exists() and not p.is_symlink() and p.resolve().is_relative_to(Path(root).resolve()),'HF2_EXEMPTION_STATE_CHANGED '+rel)
        seen.add(rel);del out[rel]
    return out

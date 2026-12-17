"""Verified package installation and PC execution. No scientific code in wrapper."""
import ast,hashlib,json,os,sys,subprocess,zipfile,time,traceback
from pathlib import Path
from datetime import datetime

def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def check(p,h):
    need(p.is_file() and not p.is_symlink() and sha(p)==h,'SHA_FAIL '+str(p))
def main():
    need(len(sys.argv)==4,'WRAPPER_ARGS');root=Path(sys.argv[1]).resolve();archive=Path(sys.argv[2]);zip_sha=sys.argv[3]
    base=root/'reports/_PILOT_S3';out=base/'FULL';report=root/'reports/PILOT_S3_report.md';hf2=base/'S3_1_HF2';smoke=base/'SMOKE'
    print('=== PILOT S3 FULL PREFLIGHT ===',flush=True);need(root.name.lower()=='msf_eit' and root==Path.cwd().resolve(),'PROJECT_ROOT');check(archive,zip_sha);print('ZIP_SHA256='+sha(archive)+'\nZIP_VERIFY=PASS',flush=True)
    # Stop before installation when the separate authorization review is absent.
    review=root/'reports/DIRECTOR_REVIEW_PILOT_S3_SMOKE.md';need(review.is_file() and not review.is_symlink() and bool(review.read_text(encoding='utf-8-sig').strip()),'DIRECTOR_FULL_REVIEW_MISSING')
    frozen={hf2/'pilot_s3_1_hf2.py':'7b5f791feffcab670a1dc1cf3428b130c09795a0fba20528a987f0aac52a6ba1',hf2/'config.json':'f5dbdedb4f550fc1860c305c6c59b1a90fb240f6ac39ceeccf793ee98e76488e',smoke/'final_receipt.json':'db3fc737fcd3ae16520c1d03776b38463aa77efac07671d0d77c0199aa36ae1b',root/'reports/PILOT_S3_SMOKE.md':'4188c88362de61fa2d0c134dacf0c8ab040d26ec1fe35c1409aaccf55b32a711',root/'reports/PILOT_S2_report.md':'6ac6b47f7cdcd5c5d05182b5abeeb9092a5fbeaaf9e61fd498c8d66e75680270',root/'reports/_PILOT_S2/full/B2_epoch_19.pt':'eb46a9ad66c680d86d32deff8431fd475490b0babbabc12dbd3f3a9c55835c78',root/'reports/_PILOT_S2/full/MSF_epoch_20.pt':'6269bdeb4a6cfb505d4e6a738a5364b5578ead00bdb4b3198bc2fe6fb4a66348',review:sha(review)}
    for p,h in frozen.items():check(p,h);print('SHA_PASS='+p.relative_to(root).as_posix(),flush=True)
    need(not out.exists() and not report.exists(),'FULL_ATTEMPT_EXISTS_STOP_B5')
    expected={'pilot_s3_full_launcher.py','DIRECTOR_FULL_RELEASE.json','LOCAL_SELFTEST.json','README_RUN.md','install_and_run.py','manifest.json'}
    with zipfile.ZipFile(archive) as z:
        need(z.testzip() is None and len(z.namelist())==len(expected) and set(z.namelist())==expected,'ZIP_CONTENT');manifest=json.loads(z.read('manifest.json'));need(set(manifest)==expected-{'manifest.json'},'ZIP_MANIFEST')
        for n,h in manifest.items():need(hashlib.sha256(z.read(n)).hexdigest()==h,'PACKAGE_SHA '+n)
        need(json.loads(z.read('LOCAL_SELFTEST.json'))['status']=='PASS','PACKAGE_SELFTEST');ast.parse(z.read('pilot_s3_full_launcher.py').decode('utf-8'));out.mkdir()
        for n in sorted(expected):
            with (out/n).open('xb') as f:f.write(z.read(n))
    launcher=out/'pilot_s3_full_launcher.py';check(launcher,manifest[launcher.name]);print('LAUNCHER_SHA256='+sha(launcher)+'\nINSTALL=PASS\nMODE=FULL\nTRAIN_ORDER=B2-FA,MSF-FA\nEPOCHS_PER_ARM=8\nSTEPS_PER_ARM=10000\nTEST_INFERENCE=NO\nREAL_DATA=NO\nSMOKE_WEIGHTS_USED=NO',flush=True)
    # External live log, not inside output registry; hash only after close.
    log=root/'reports'/('PILOT_S3_FULL_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.log');start=time.perf_counter();rc=None
    with log.open('x',encoding='utf-8',newline='\n') as f:
        f.write('ZIP_SHA256='+zip_sha+'\nLAUNCHER_SHA256='+sha(launcher)+'\n');f.flush()
        proc=subprocess.Popen([sys.executable,'-B','-u',str(launcher),'--full',str(root)],cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        for line in proc.stdout:print(line,end='',flush=True);f.write(line);f.flush()
        rc=proc.wait();f.write('\nEXIT_CODE='+str(rc)+'\n')
    print('=== PILOT S3 FULL FINAL STATUS ===\nEXIT_CODE='+str(rc)+'\nLOG_PATH='+str(log),flush=True)
    for p,h in frozen.items():check(p,h)
    check(launcher,manifest[launcher.name]);print('FROZEN_ARTIFACTS_UNCHANGED=PASS',flush=True)
    result_path=out/'result.json';regpath=out/'output_sha256.json';need(result_path.is_file() and regpath.is_file() and report.is_file(),'FULL_REPORT_INCOMPLETE')
    result=read(result_path);reg=read(regpath);need(bool(reg),'EMPTY_OUTPUT_REGISTRY')
    for p,h in reg.items():
        q=(root/p).resolve();need(root in q.parents,'REGISTRY_PATH');check(q,h)
    print(f'FULL_OUTPUT_SHA_PASS={len(reg)}/{len(reg)}',flush=True)
    need(result['status'] in ('DONE','FAIL') and (rc==0)==(result['status']=='DONE'),'EXIT_STATUS_MISMATCH');need(not result['test_inference'] and not result['real_data'] and not result['smoke_weights_used'],'SCOPE_VIOLATION')
    if result['status']=='DONE':
        need(result['decision'] in ('GO','GRAY','STOP') and result['epochs_per_FA_arm']==8 and result['steps_per_FA_arm']==10000,'FULL_COMPLETION_SCOPE')
        for a in ('B2-FA','MSF-FA'):
            b=result['best'][a];check(out/b['checkpoint'],b['sha256']);print('SELECTED_'+a+'='+json.dumps(b),flush=True)
    for name in ('selection_frozen.json','decision.json','selected_summary.csv','robustness_drop.csv','runtime.csv','training_audit.csv'):
        p=out/name;print('=== '+name+' ===',flush=True);print(p.read_text(encoding='utf-8') if p.is_file() else 'NOT_COMPLETED',flush=True)
    for st in result['stages']:print(st['stage']+'='+st['status']+(' '+st['error'] if 'error' in st else ''),flush=True)
    receipt=dict(status=result['status'],decision=result['decision'],runner_sha256=sha(hf2/'pilot_s3_1_hf2.py'),config_sha256=sha(hf2/'config.json'),launcher_sha256=sha(launcher),zip_sha256=zip_sha,director_review_sha256=sha(review),release_sha256=sha(out/'DIRECTOR_FULL_RELEASE.json'),report_sha256=sha(report),output_registry_sha256=sha(regpath),closed_log_path=log.relative_to(root).as_posix(),closed_log_sha256=sha(log),verified_output_count=len(reg),selected_S2=result['selected_S2'],selected_S3=result['best'],test_inference=False,real_data=False,smoke_weights_used=False)
    receipt_path=out/'final_receipt.json'
    with receipt_path.open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2);f.write('\n')
    print('REPORT_PATH='+str(report)+'\nREPORT_SHA256='+sha(report)+'\nLOG_SHA256='+sha(log)+'\nOUTPUT_REGISTRY_SHA256='+sha(regpath)+'\nFINAL_RECEIPT_SHA256='+sha(receipt_path)+'\nELAPSED_SECONDS='+str(result['elapsed_seconds'])+'\nWRAPPER_ELAPSED_SECONDS='+str(time.perf_counter()-start)+'\nPILOT_S3_FULL='+result['status']+'\nPILOT_S3_DECISION='+(result['decision'] or 'NOT_ISSUED')+'\nSTOP_FOR_DIRECTOR',flush=True)
    return rc
if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as e:
        print('ERROR='+repr(e),flush=True);traceback.print_exc();print('PILOT_S3_FULL=FAIL\nPILOT_S3_DECISION=NOT_ISSUED\nSTOP_FOR_DIRECTOR',flush=True);raise SystemExit(2)

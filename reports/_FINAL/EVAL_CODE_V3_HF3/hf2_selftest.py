"""Synthetic-only HF2 exception, non-fail-fast inventory and preaccess archive tests."""
from __future__ import annotations
import sys,tempfile
from pathlib import Path
import hf2_input_audit as a
import ep0_components as c
import eval_extensions as x
import eval_supervisor as s


def reject(fn,token):
    try:fn()
    except RuntimeError as exc:c.need(token in str(exc),'WRONG_REJECTION '+str(exc))
    else:raise AssertionError('EXPECTED_REJECTION '+token)


def tests():
    checks=[]
    def ok(name):checks.append(name);print('HF2_SELFTEST_PASS='+name,flush=True)
    with tempfile.TemporaryDirectory(prefix='hf2_synthetic_') as td:
        root=Path(td);good=b'fake input bytes';h=c.sha_bytes(good)
        comp='data_tok/fixture.bin';extra=a.KIT+'manual_gt/case_23/manual_roi_overlay.png';op='ref/R_gn_hpf.npz';other='results/fake_provenance.png'
        overlays={p:h for p in a.OVERLAYS};assert len(overlays)==22 and len(a.MASKS)==22
        def put(rel,data):p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
        def remove(rel):p=root/rel;p.unlink()
        def fixture(*,include_extra=False,include_provenance=False):
            z=a.Audit(root);z.add_map('KIT4_GT_LOCK',overlays);z.add('MEASUREMENT',comp,h,role='synthetic computational input');z.add('OPERATOR',op,h)
            if include_extra:z.add('KIT4_GT_LOCK',extra,h)
            if include_provenance:z.add('OTHER_PROVENANCE',other,h)
            return z
        put(comp,good);put(op,good)
        z=fixture();rows=z.finish();c.need(len(rows)==24 and len(z.missing)==22 and all(r['status'] in ('PASS','PROVENANCE_MISSING') for r in rows),'EXACT_22_SCOPE');c.need(all(r['classification']=='PROVENANCE/VISUALIZATION' for r in rows if r['status']=='PROVENANCE_MISSING'),'CLASSIFICATION');assert a.exclude_missing(root,dict(overlays,**{comp:h,op:h}),z.missing)=={comp:h,op:h};ok('exact_22_missing_overlay_pins_only')
        remove(comp);z=fixture();rr=z.finish();c.need(any(r['path']==comp and r['status']=='MISSING' and r['classification']=='COMPUTATIONAL' for r in rr),'MISSING_COMPUTATIONAL_NOT_REJECTED');ok('missing_computational_rejected')
        put(comp,b'changed');z=fixture();rr=z.finish();c.need(any(r['path']==comp and r['status']=='SHA_MISMATCH' for r in rr),'CHANGED_COMPUTATIONAL_NOT_REJECTED');ok('sha_mismatch_computational_rejected')
        remove(op);z=fixture(include_extra=True,include_provenance=True);rr=z.finish();bad={r['path'] for r in rr if r['status'] not in ('PASS','PROVENANCE_MISSING')};c.need(bad=={comp,op,extra,other} and len(rr)==26 and len(z.missing)==22,'NONFAILFAST_SCOPE');ok('multiple_failures_including_unapproved_provenance')
        put(comp,good);put(op,good);ov=sorted(overlays)[0];put(ov,b'changed');z=fixture();rr=z.finish();c.need(any(r['path']==ov and r['status']=='SHA_MISMATCH' for r in rr) and len(z.missing)==21,'OVERLAY_MISMATCH_NOT_REJECTED');ok('present_overlay_wrong_sha_rejected')
        put(ov,good);z=fixture();rr=z.finish();c.need(any(r['path']==ov and r['status']=='PASS' for r in rr) and len(z.missing)==21,'RESTORED_EXACT_OVERLAY');out=a.exclude_missing(root,dict(overlays,**{comp:h,op:h}),z.missing);c.need(out[ov]==h,'RESTORED_EXACT_PIN_DROPPED');ok('exact_sha_restoration_keeps_pin')
        reject(lambda:a.exclude_missing(root,{extra:h},[dict(path=extra,sha256=h)]),'UNAUTHORIZED_EXEMPTION');reject(lambda:a.exclude_missing(root,overlays,[dict(path=sorted(overlays)[1],sha256='0'*64)]),'UNAUTHORIZED_EXEMPTION');reject(lambda:a.exclude_missing(root,overlays,[dict(path=ov,sha256=h)]),'EXEMPTION_STATE_CHANGED');ok('exception_rejects_extra_wrong_hash_and_changed_state')
        z=fixture();z.add('OTHER_LOCK',comp,'0'*64);rr=z.finish();c.need(sum(r['status']=='PIN_CONFLICT' for r in rr)==2,'CONFLICT_NOT_REJECTED');ok('conflicting_pins_rejected')
        z=fixture();z.attempt('missing_manifest',lambda:z.meta('missing_manifest','not_available.json',h));rr=z.finish();c.need(len(z.errors)==1 and any(r['path']=='not_available.json' and r['status']=='MISSING' for r in rr) and len(rr)==25,'MANIFEST_ERROR_LOST_OTHER_ENTRIES');ok('missing_metadata_does_not_stop_independent_inventory')
    # Replay the actual preaccess archive shape using synthetic files only.
    saved=s.RULING_SHA
    try:
        with tempfile.TemporaryDirectory(prefix='hf2_archive_synthetic_') as td:
            root=Path(td);base=root/s.EVAL_DIR;base.mkdir(parents=True);ruling=root/s.RULING_NEW;ruling.write_text('synthetic ruling',encoding='utf-8');s.RULING_SHA=c.sha(ruling)
            report=root/'reports/FINAL_EVAL_report.md';report.write_text('SHA_OR_PATH reports/_E3_KIT4_QUANT_V1/manual_gt/case_01/manual_roi_overlay.png\nTest source access started: False\nReal source access started: False\nPreregistration SHA256: NOT_CREATED\n',encoding='utf-8');rh=c.sha(report);events=base/'supervisor_events.jsonl';events.write_text('{}\n',encoding='utf-8');reg={p.relative_to(root).as_posix():c.sha(p) for p in (report,events)};x.atomic_json(base/'output_sha256.json',reg);x.atomic_json(base/'final_receipt.json',dict(status='FAIL',preregistration_sha256=None,report_sha256=rh,registry_sha256=c.sha(base/'output_sha256.json')))
            (base/'E1').mkdir();reject(lambda:s.archive_preaccess(root,base,rh),'NOT_PREACCESS');(base/'E1').rmdir();reject(lambda:s.archive_preaccess(root,base,'0'*64),'FAILED_RECEIPT');c.need(report.exists(),'FAILED_REPORT_DELETED_ON_REJECT')
            with x.exclusive_lock(base/'supervisor.lock'),x.exclusive_lock(base/'phase.lock'):s.archive_preaccess(root,base,rh)
            ar=root/'reports/_FINAL/EVAL_ABORTED_PREACCESS_HF2';x.verify_map(ar,c.read(ar/'archive_sha256.json'));c.need(c.sha(ar/'reports/FINAL_EVAL_report.md')==rh and not report.exists(),'ARCHIVE_NOT_PRESERVED');ok('preaccess_archive_preserves_bytes_and_rejects_access')
    finally:s.RULING_SHA=saved
    return dict(status='PASS',synthetic_only=True,checks_passed=len(checks),checks_total=len(checks),checks=checks)

if __name__=='__main__':
    result=tests()
    if len(sys.argv)>1:x.atomic_json(Path(sys.argv[1]),result)
    print('HF2_SELFTEST=PASS '+str(result['checks_passed'])+'/'+str(result['checks_total']),flush=True)

from pathlib import Path
import tempfile
import eval_supervisor as s
import ep0_components as c
import eval_extensions as x

def fixture(root):
    base=root/s.EVAL_DIR;base.mkdir(parents=True)
    p=root/s.RULING_NEW;p.write_text('synthetic ruling',encoding='utf-8');s.RULING_SHA=c.sha(p)
    target=root/'reports/FINAL_EVAL_report.md';target.write_text('NEW_RULING_ANCHOR_MISMATCH_STOP_BEFORE_ACCESS\nTest source access started: False\nReal source access started: False\nPreregistration SHA256: NOT_CREATED\n',encoding='utf-8');event=base/'supervisor_events.jsonl';event.write_text('{}\n');reg={p.relative_to(root).as_posix():c.sha(p) for p in (target,event)};x.atomic_json(base/'output_sha256.json',reg);x.atomic_json(base/'final_receipt.json',dict(status='FAIL',preregistration_sha256=None,report_sha256=c.sha(target),registry_sha256=c.sha(base/'output_sha256.json')));return base,c.sha(target)

def reject(fn,token):
    try:fn()
    except RuntimeError as exc:assert token in str(exc),str(exc)
    else:raise AssertionError(token)

def main():
    orig=s.RULING_SHA
    try:
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);base,h=fixture(root);assert s.verified_ruling(root/s.RULING_NEW)=='synthetic ruling';(root/s.RULING_NEW).write_text('modified');reject(lambda:s.verified_ruling(root/s.RULING_NEW),'SHA_MISMATCH');(root/s.RULING_NEW).write_text('synthetic ruling');(base/'E1').mkdir();reject(lambda:s.archive_preaccess(root,base,h),'NOT_PREACCESS');(base/'E1').rmdir();reject(lambda:s.archive_preaccess(root,base,'0'*64),'FAILED_RECEIPT');assert (root/'reports/FINAL_EVAL_report.md').exists()
            with x.exclusive_lock(base/'supervisor.lock'),x.exclusive_lock(base/'phase.lock'):s.archive_preaccess(root,base,h)
            a=root/'reports/_FINAL/EVAL_ABORTED_PREACCESS_HF1';x.verify_map(a,c.read(a/'archive_sha256.json'));assert c.sha(a/'reports/FINAL_EVAL_report.md')==h;assert not (root/'reports/FINAL_EVAL_report.md').exists();assert not (base/'final_receipt.json').exists()
        print('HF1_SELFTEST=PASS exact_hash, altered_hash_reject, access_reject, receipt_reject, archive_preserve')
    finally:s.RULING_SHA=orig
if __name__=='__main__':main()

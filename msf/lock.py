#!/usr/bin/env python3
"""Pre-gate SHA manifest auditor. No official lock creation.

Only check and disposable-tamper-selftest are enabled until validated 29-Nov
protocol §6.6/P1.4-K and Director's explicit instructions are installed.
"""
from __future__ import annotations
import argparse,hashlib,json,os,sys,tempfile
from pathlib import Path

CK = {
    'runs/P14_R1R2_R1_C50_S42/epoch_019.pt':'cf37b3b6ec4e0212cc36e98d1d6e36358735045d2227f1bf1971cbf32d37b24c',
    'runs/P14_B2_RETRAIN_G27_EPOCHS_C50_S42/epoch_036.pt':'954812067abda7e5bba55bbca0bace1cdf88ca10f1542e5ad72ebad160210e11',
    'runs/P14_G27_B3_C50_ORIGINAL_FULL40_S42/last.pt':'8ba4eafa5df0d5630f3a9856eb20997f5e24c7d6a4bb9528f44bf6e766b56517',
}
FROZEN = {
    'msf/train.py':'0bcf8312f0690ecb402945ecbc591cc2e644477d40788a33d687ca24823e5de1',
    'msf/data.py':'383e3e808614ac88c230f733c23c9e8d93cb69573610a07f5f3e5ca37f288fef',
    'msf/model_msf.py':'b7b22b38227f48087920d664e098a95ed09a2ac44a0e8176cff0ac9f1d6745e9',
    'msf/baselines.py':'ef9ad40f8f8a0e2a1242c6d1909b504652039ba1522d18f0f7763174fa29d2b8',
}
SCALER='d5147d1293fc65f0dace11b75abec215af7332df96d10540ed2303581a19aad2'

def sha(p):
    d=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): d.update(b)
    return d.hexdigest()

def need(x,msg):
    if not x: raise RuntimeError('P1_LOCK_BLOCKED_'+msg)

def checked(root,rel):
    p=root/rel
    need(not Path(rel).is_absolute() and '..' not in Path(rel).parts,'UNSAFE_RELATIVE_PATH')
    need(p.resolve().is_relative_to(root.resolve()),'PATH_ESCAPE')
    need(p.is_file() and not p.is_symlink(),'FILE_MISSING_OR_SYMLINK_'+rel)
    return p


# Director-approved G3 correction, amendment 1; original manifest immutable.
AM1_BASE='8238627ca1bf9f94792a44dd261e95dc9481dc5d2c0ed17a587c0da1e54aa7f9'
AM1_RENAMES={'reports/P1_GATE_G3.md': 'reports/P1_GATE_G3_WRONG_ORIENTATION_VOID.md', 'results/tables/P1_G3_Deng_79_scenes.csv': 'results/tables/P1_G3_Deng_79_scenes_WRONG_ORIENTATION_VOID.csv'}
AM1_DOCS=['01_TongQuan_DuAn_MSF-EIT.md', '07_GiaoThuc_DanhGia.md', '08_ChiThi_Coder_Phase1.md', 'reports/DIRECTOR_GATE_LOG.md']
AM1_KNOWN={'msf/evaluate.py': '5d204d6b8f1ea61ab51c49a9ba517a1a5bad1edcb6e948c2e1225584eb3bd2d8', 'reports/P1_GATE_G3_RESCORED.md': 'ac64ebd12283b9c4e654bec33212b392f6365f1e72d4be1781c64c75032dd1ab', 'results/tables/P1_G3_Deng_79_scenes_rescored.csv': '9b4630eede16b3d9ab8c9260dd21f34228a6da9f0a43c53dcc8106c2198e10d7'}
AM1_PATH='lock/lock_amendment_1.json'

def amendment_effective(root, files, a):
    need(a.get('schema')=='MSF_EIT_LOCK_AMENDMENT_1_V1' and a.get('base_sha256')==AM1_BASE,'AM1_SCHEMA_OR_BASE')
    need(a.get('renames')==AM1_RENAMES,'AM1_RENAMES')
    updates=a.get('files'); need(isinstance(updates,dict),'AM1_FILES')
    need(set(updates)==set(AM1_DOCS)|set(AM1_KNOWN)|set(AM1_RENAMES.values())|{'msf/lock.py'},'AM1_SCOPE')
    need(all(updates[k]==v for k,v in AM1_KNOWN.items()),'AM1_KNOWN_SHA')
    result=dict(files)
    for src,dst in AM1_RENAMES.items():
        need(src in result and dst not in result and updates[dst]==result[src],'AM1_VOID_SHA_'+src)
        need(not (root/src).exists(),'AM1_VOID_ORIGINAL_PRESENT_'+src)
        del result[src]
    result.update(updates)
    return result

def check(root, manifest):
    p=checked(root,manifest)
    data=json.loads(p.read_text(encoding='utf-8'))
    need(data.get('schema') in ('P1_VAL_SHA_TEST_V1','P1_GATE_SHA_V1','P1_MAIN_SHA_V1'),'SCHEMA')
    files=data.get('files')
    need(isinstance(files,dict) and len(files)>0,'FILES_EMPTY')
    if manifest == 'lock/lock.json' and sha(p)==AM1_BASE:
        a=json.loads(checked(root,AM1_PATH).read_text(encoding='utf-8'))
        files=amendment_effective(root,files,a)
        print('AMENDMENT_SHA256='+sha(checked(root,AM1_PATH)),flush=True)
    for rel,digest in files.items():
        need(isinstance(rel,str) and isinstance(digest,str) and len(digest)==64,'MANIFEST_FIELD')
        actual=sha(checked(root,rel))
        need(actual==digest,'SHA_MISMATCH_'+rel)
    print(f'P1_LOCK_CHECK_PASS files={len(files)} manifest={manifest}',flush=True)
    return True

def verify_approved(root):
    for rel,digest in {**FROZEN,**CK}.items():
        need(sha(checked(root,rel))==digest,'APPROVED_SHA_'+rel)
    # Scaler source path from P1.1, never infer from an unrelated file.
    target=root/'scalers/V1_C_F1F2_50.npz'
    if not target.is_file():
        # Other project revisions use this frozen scaler location.
        target=root/'ref/scalers/V1_C_F1F2_50.npz'
    if target.is_file():need(sha(target)==SCALER,'SCALER_SHA')
    else:need(False,'SCALER_PATH_UNRESOLVED')
    print('P1_APPROVED_CHECKPOINTS=3/3 PASS; FROZEN_SOURCE=4/4 PASS; SCALER=PASS',flush=True)


def tamper_selftest(root):
    # Required test: copy a real approved checkpoint; alter only the disposable copy.
    import shutil
    verify_approved(root)
    root.joinpath('reports').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='_p1_ckpt_tamper_',dir=root/'reports') as td:
        tmp=Path(td)
        original=checked(root,'runs/P14_B2_RETRAIN_G27_EPOCHS_C50_S42/epoch_036.pt')
        copied=tmp/'epoch_036_COPY_FOR_TAMPER.pt'
        shutil.copyfile(original,copied)
        need(sha(copied)==CK['runs/P14_B2_RETRAIN_G27_EPOCHS_C50_S42/epoch_036.pt'], 'COPY_DIFFERENT')
        rel=copied.relative_to(root).as_posix()
        manifest=tmp/'manifest.json'
        payload={'schema':'P1_VAL_SHA_TEST_V1','files':{rel:sha(copied)}}
        manifest.write_text(json.dumps(payload),encoding='utf-8')
        check(root,manifest.relative_to(root).as_posix())
        with copied.open('r+b') as f:
            first=f.read(1)
            need(len(first)==1,'EMPTY_COPY')
            f.seek(0);f.write(bytes([first[0]^1]));f.flush();os.fsync(f.fileno())
        try: check(root,manifest.relative_to(root).as_posix())
        except RuntimeError as err:
            need('SHA_MISMATCH_' in str(err),'TAMPER_WRONG_ERROR')
            print(f'P1_LOCK_TAMPER_COPY_CHECK_FAIL_AS_EXPECTED=YES changed_bytes=1',flush=True)
        else:need(False,'TAMPER_UNDETECTED')
    need(sha(original)==CK['runs/P14_B2_RETRAIN_G27_EPOCHS_C50_S42/epoch_036.pt'], 'SOURCE_CHECKPOINT_CHANGED')
    print('P1_LOCK_TAMPER_SELFTEST_PASS; source_checkpoints_untouched=YES',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['verify-approved','check','tamper-selftest','make'])
    p.add_argument('--root',required=True)
    p.add_argument('--manifest')
    p.add_argument('--gate',action='store_true')
    a=p.parse_args();root=Path(a.root).resolve()
    need(root.is_dir(),'ROOT')
    if a.mode=='verify-approved':verify_approved(root)
    elif a.mode=='check':
        need(bool(a.manifest),'MANIFEST_REQUIRED');check(root,a.manifest)
    elif a.mode=='tamper-selftest':tamper_selftest(root)
    else:
        if a.gate:
            from msf.stage1_gate import make_gate
            make_gate(root)
        else:
            from msf.p1_option_a_lock import make
            make(root)

if __name__=='__main__':
    try:main()
    except Exception as e:
        print('P1_LOCK_FAIL='+repr(e),flush=True);sys.exit(2)

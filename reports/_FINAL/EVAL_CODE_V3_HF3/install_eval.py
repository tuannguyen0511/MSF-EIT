from pathlib import Path
import hashlib,json,shutil,sys,tempfile

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def check(base, manifest):
    for rel,h in manifest.items():
        p=base/rel
        if not p.is_file() or p.is_symlink() or sha(p)!=h:raise RuntimeError('SHA_FAIL '+str(p))
root,src=map(lambda x:Path(x).resolve(),sys.argv[1:3]);dest=root/'reports/_FINAL/EVAL_CODE_V3_HF2'
assert root.name.lower()=='msf_eit'
m=json.loads((src/'PACKAGE_SHA256.json').read_text());check(src,m)
assert {p.name for p in src.iterdir() if p.is_file()}==set(m)|{'PACKAGE_SHA256.json'}
if dest.exists():
    check(dest,m)
    assert sha(dest/'PACKAGE_SHA256.json')==sha(src/'PACKAGE_SHA256.json')
    assert {p.name for p in dest.iterdir() if p.is_file()}==set(m)|{'PACKAGE_SHA256.json'}
else:
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='eval_install_') as tmp:
        d=Path(tmp)/'code';shutil.copytree(src,d);check(d,m);d.rename(dest)
print('EV_INSTALL=PASS\nCODE_DIR='+str(dest)+'\nPACKAGE_MANIFEST_SHA256='+sha(dest/'PACKAGE_SHA256.json'))

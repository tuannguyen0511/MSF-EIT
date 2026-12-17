"""Package installer: CPU E-P0 first; E3 only after verified PASS. No retry."""
import hashlib,json,os,sys,subprocess,zipfile,time
from pathlib import Path
from datetime import datetime

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def need(x,msg):
    if not x:raise RuntimeError(msg)
def run(args,root,log):
    p=subprocess.Popen(args,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    with log.open('x',encoding='utf-8',newline='\n') as f:
        for line in p.stdout:print(line,end='',flush=True);f.write(line);f.flush()
        rc=p.wait();f.write('\nEXIT_CODE='+str(rc)+'\n')
    print('CLOSED_LOG='+str(log)+'\nLOG_SHA256='+sha(log)+'\nEXIT_CODE='+str(rc),flush=True);return rc

def main(root,archive,zip_sha):
    need(root.name.lower()=='msf_eit' and sha(archive)==zip_sha,'ROOT_OR_PACKAGE_SHA');base=root/'reports/_FINAL';code=base/'E_P0_CODE_V2';out=base/'E_P0_V2';need(not code.exists() and not out.exists() and not (base/'E3').exists(),'PREVIOUS_ATTEMPT_EXISTS_PRESERVE');base.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        man=json.loads(z.read('manifest.json'));need(z.testzip() is None and len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(man)|{'manifest.json'},'ZIP_MANIFEST');need(all(Path(n).name==n and hashlib.sha256(z.read(n)).hexdigest()==h for n,h in man.items()),'ZIP_MEMBER_SHA');code.mkdir()
        for n in sorted(z.namelist()):(code/n).open('xb').write(z.read(n))
    print('INSTALL=PASS\nPACKAGE_SHA256='+zip_sha+'\nCPU_ONLY=YES\nPREPARATION_TRAINING=NO\nTEST_VALUES=NO\nREAL_VALUES=NO',flush=True)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f');rc=run([sys.executable,'-B','-u',str(code/'prepare_v2.py'),str(root)],root,root/'reports'/f'FINAL_E_P0_V2_{stamp}.log');need((out/'result.json').is_file(),'PREPARATION_RESULT_MISSING');res=json.loads((out/'result.json').read_text(encoding='utf-8'));reg=json.loads((out/'output_sha256.json').read_text(encoding='utf-8'));need(all((root/k).resolve().is_relative_to(root) and sha(root/k)==h for k,h in reg.items()),'PREPARATION_REGISTRY');print('EP0_OUTPUT_SHA_PASS='+str(len(reg)),flush=True)
    if rc!=0 or res['FINAL_E_P0']!='PASS':print('FINAL_E_P0=FAIL\nE3_STARTED=NO\nSTOP_FOR_DIRECTOR',flush=True);return 2
    need(res['phase_authorizations']=={'E3':True,'E1':False,'E2':False,'M':False} and not res['errors'],'PHASE_SCOPE');print('FINAL_E_P0=PASS\nE3_AUTHORIZED=YES\nE3_STARTING_SEQUENTIAL_SEEDS_43_44',flush=True)
    rc=run([sys.executable,'-B','-u',str(code/'final_e3.py'),str(root),str(out)],root,root/'reports'/f'FINAL_E3_{stamp}.log');e3=base/'E3';
    if rc!=0:print('FINAL_E3=FAIL\nSTOP_FOR_DIRECTOR',flush=True);return 2
    need(rc==0 and (e3/'result.json').is_file() and json.loads((e3/'result.json').read_text())['status']=='DONE','E3_FAILED_NO_RETRY');r=json.loads((e3/'output_sha256.json').read_text());need(all(sha(root/k)==h for k,h in r.items()),'E3_OUTPUT_SHA_FAIL');receipt=json.loads((e3/'final_receipt.json').read_text());need(sha(root/'reports/FINAL_E3_report.md')==receipt['report_sha256'] and sha(e3/'output_sha256.json')==receipt['registry_sha256'],'E3_REPORT_SHA');print('E3_OUTPUT_SHA_PASS='+str(len(r))+'\nREPORT_SHA256='+receipt['report_sha256']+'\nFINAL_E3=DONE\nE1_E2_M_EXECUTION_AUTHORIZED=FALSE\nSTOP_FOR_DIRECTOR',flush=True);return 0
if __name__=='__main__':
    try:need(len(sys.argv)==4,'ROOT ZIP SHA');sys.exit(main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3]))
    except Exception as e:print('ERROR='+repr(e)+'\nAUTOMATIC_RETRY=NO\nSTOP_FOR_DIRECTOR',flush=True);sys.exit(2)

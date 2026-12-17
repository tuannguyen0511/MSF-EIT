"""Shared locked-source and release handling for FINAL evidence.
No model/data work at import. All future phases require a sealed preparation.
"""
from __future__ import annotations
import os,sys,json,runpy,time,subprocess,gc
from pathlib import Path
import numpy as np
import ep0_components as c
import final_contract as q
GPU='GPU-f5e070d7-a2ce-f28d-0514-1fce2f53d002'
S2DIR='reports/_PILOT_S2';S3DIR='reports/_PILOT_S3';FULL=S3DIR+'/FULL'
S2_REG='0011216bb827012500d99d9014d242d96250bc46077fce2331f14fd1e03033ab'
S3_REG='92634f4977883beff8ef9b1e899e1fc09c8f951b748794fc652b0833b62cab95'

# A future phase must be separately released after E3. The config remains
# immutable and false for E1/E2/M; no CLI override or implicit authorization.
def phase_gate(root,prep,phase):
    root=Path(root).resolve();prep=Path(prep).resolve();c.need(prep.parent==root/'reports/_FINAL','PREP_PATH');result=c.read(prep/'result.json');c.need(result['FINAL_E_P0']=='PASS' and not result['errors'],'EP0_NOT_PASS');reg=c.read(prep/'output_sha256.json');
    for k,h in reg.items():
        p=root/k;c.need(p.resolve().is_relative_to(root) and p.is_file() and not p.is_symlink() and c.sha(p)==h,'PREP_SHA '+k)
    cfg=c.read(prep/(phase+'_config.json'));c.need(cfg['phase']==phase and cfg['spec_sha256']==q.SPEC_SHA and c.sha(root/q.RULING)==cfg['ruling_sha256'],'PHASE_SPEC');c.need(c.sha(root/c.SPEC)==q.SPEC_SHA,'SPEC_CHANGED')
    for k,h in cfg['source_sha256'].items():c.checked(root,k,{k:h})
    for k,h in cfg['code_sha256'].items():c.checked(root,k,{k:h})
    if phase=='E3':c.need(cfg['execution_authorized'] is True,'E3_RELEASE')
    else:
        c.need(cfg['execution_authorized'] is False,'UNEXPECTED_CONFIG_AUTHORIZATION');release=root/'reports/_FINAL'/f'DIRECTOR_RELEASE_{phase}.json';c.need(release.is_file() and not release.is_symlink(),'NO_DIRECTOR_RELEASE_'+phase);a=c.read(release);e3=root/'reports/_FINAL/E3/result.json';c.need(e3.is_file() and c.read(e3)['status']=='DONE','E3_NOT_DONE');c.need(a==dict(phase=phase,execution_authorized=True,config_sha256=c.sha(prep/(phase+'_config.json')),preparation_registry_sha256=c.sha(prep/'output_sha256.json'),E3_result_sha256=c.sha(e3),no_tuning=True),'RELEASE_MISMATCH');receipt=c.read(e3.parent/'final_receipt.json');c.need(receipt['status']=='DONE' and c.sha(root/'reports/FINAL_E3_report.md')==receipt['report_sha256'],'E3_RECEIPT');registry(root,(e3.parent/'output_sha256.json').relative_to(root).as_posix(),receipt['registry_sha256'])
    return cfg

def registry(root,path,digest):
    p=c.checked(root,path,{path:digest});rr=c.read(p);c.need(isinstance(rr,dict) and rr,'REGISTRY_EMPTY')
    for k,h in rr.items():c.checked(root,k,{k:h})
    return rr

def snapshot(root,pins):
    rr=dict(pins)
    for rel,h in ((S2DIR+'/full/output_sha256.json',S2_REG),(FULL+'/output_sha256.json',S3_REG)):
        rr.update(registry(root,rel,h));rr[rel]=h
    for folder in (root/'reports/_PILOT_S1',root/S2DIR,root/S3DIR):
        for p in folder.rglob('*'):
            if p.is_file() and not p.is_symlink():rr.setdefault(p.relative_to(root).as_posix(),c.sha(p))
    return rr

def verify_snapshot(root,pins):
    for k,h in pins.items():c.checked(root,k,{k:h})

def context(root,cfg,seed=42,device='cpu',threads=1):
    """Load exact source definitions, restore GPU visibility only after CPU-only modules loaded."""
    root=Path(root).resolve();pins=cfg['source_sha256'];sys.path.insert(0,str(root));import torch
    from msf import data as d,baselines as b,model_msf as m,train as t,metrics as met,evaluate as ev
    for mod in (d,b,m,t,met,ev):c.need(Path(mod.__file__).resolve().parent==root/'msf','IMPORT_PATH')
    # HF2 and P0 modules set CUDA_VISIBLE_DEVICES=-1 as part of their original CPU CLIs.
    # Their functions are reused, not their CLI. All runpy calls precede first CUDA use.
    s,_=c.seed_namespace(root,pins,c.S3,seed);r,_=c.seed_namespace(root,pins,c.S2,seed);l,_=c.seed_namespace(root,pins,c.S2FULL,seed)
    _,p0,_,scfg=s['verified'](root);old=runpy.run_path(str(c.checked(root,c.OLD,pins)));fi=s['FaultInputs'](root,p0,d,b);norm=old['load_norm'](root);c.need(fi.sc['sha256']==r['FIX']['scalers/V1_C_F1F2_50.npz'],'SCALER');torch.set_num_threads(threads)
    if device=='cuda':
        os.environ['CUDA_VISIBLE_DEVICES']=GPU;g=subprocess.check_output(['nvidia-smi','-i',GPU,'--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip();gg=[a.strip() for a in g.split(',')];c.need(len(gg)==5 and gg[0]==GPU and int(gg[3])<=512 and int(gg[4])<=5,'GPU_NOT_IDLE');c.need(not torch.cuda.is_initialized(),'CUDA_ALREADY_INITIALIZED');print('GPU_INVENTORY='+g,flush=True);c.need(torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(5,2) and 'M6000' in torch.cuda.get_device_name(0),'GPU_TYPE');device='cuda:0'
    else:os.environ['CUDA_VISIBLE_DEVICES']='-1'
    t.seed_everything(seed);return dict(root=root,pins=pins,torch=torch,d=d,b=b,m=m,t=t,met=met,ev=ev,s=s,r=r,l=l,p0=p0,old=old,fi=fi,norm=norm,scfg=scfg,device=torch.device(device),seed=seed)

def binding(root,seed,stage):
    if seed==42:
        folder=root/(S2DIR+'/full' if stage=='S2' else FULL)
        sel=c.read(folder/'selection_frozen.json')['best']
    else:
        folder=root/'reports/_FINAL/E3'/f'seed{seed}'/stage
        sel=c.read(folder/'selection_frozen.json')['best']
    out={}
    for k,v in sel.items():
        p=folder/v['checkpoint'];c.need(p.parent==folder and p.is_file() and not p.is_symlink() and c.sha(p)==v['sha256'],'SELECTED_SHA '+k);out[k]=dict(v,path=str(p))
    return out

def model_for(ctx,model,seed,*,masked=True):
    if model=='B0':return None
    stage='S3' if model.endswith('-FA') else 'S2';bnd=binding(ctx['root'],seed,stage);method=model.split('-')[0];rec=bnd[model];torch=ctx['torch'];r=ctx['r'];P,Q=r['classes'](ctx['b'],ctx['m']);ck=torch.load(rec['path'],map_location='cpu',weights_only=True);c.need(ck['epoch']==rec['epoch'] and ck['method']==model,'CK_ID');state=ck['model_state_dict']
    if method=='B2':net=P(float(state['gn_std'].item()))
    else:net=(ctx['p0']['masked_class'](Q) if masked else Q)(root=ctx['root'],config=ctx['m'].CFG)
    net.load_state_dict(state,strict=True);return net.float().to(ctx['device']).eval()

def predict(ctx,net,model,raw,ref,ks):
    fi,s,device=ctx['fi'],ctx['s'],ctx['device'];arm=q.hf2_arm(model,0);x,bad,g=fi.batch(raw,ref,ks,arm,device=device)
    with ctx['torch'].inference_mode():
        im,z=s['forward'](net,arm,x,bad,device)
        c.need(ctx['torch'].isfinite(im).all().item() and (z is None or ctx['torch'].isfinite(z).all().item()),'NONFINITE_FORWARD')
        return im.cpu().numpy(),None if z is None else z.cpu().numpy(),g

def alias_parity(ctx,seed,raw,ref):
    torch=ctx['torch'];fi=ctx['fi'];ks=np.zeros(len(raw),np.int64);result=[]
    with torch.inference_mode():
        b2=model_for(ctx,'B2',seed);x0,_,_=fi.batch(raw,ref,ks,'B2-zero',device=ctx['device']);x1,_,_=fi.batch(raw,ref,ks,'B2-FA',device=ctx['device']);c.need(np.array_equal(x0,x1),'B2_ALIAS_INPUT');a=b2(torch.from_numpy(x0).to(ctx['device']));b=b2(torch.from_numpy(x1).to(ctx['device']));c.need(all(torch.equal(x,y) for x,y in zip(a,b)),'B2_ALIAS_OUTPUT');result.append(dict(seed=seed,alias='B2-zero=B2',maxerr=0));del b2,a,b
        m0=model_for(ctx,'MSF',seed,masked=False);m1=model_for(ctx,'MSF',seed,masked=True);x,bad,_=fi.batch(raw,ref,ks,'MSF-intact',device=ctx['device']);z=torch.from_numpy(x).to(ctx['device']);a=m0(z);b=m1(z,key_padding_mask=torch.from_numpy(bad).to(ctx['device']));c.need(all(torch.equal(x,y) for x,y in zip(a,b)),'MSF_ALIAS_OUTPUT');result.append(dict(seed=seed,alias='MSF-intact=MSF',maxerr=0));del m0,m1,a,b
    gc.collect();return result

def seal(root,out,result,report):
    c.write(out/'result.json',result);reg={p.relative_to(root).as_posix():c.sha(p) for p in sorted(out.rglob('*')) if p.is_file()};lines=[report,'','## SHA256']+[f'- `{k}`: `{v}`' for k,v in reg.items()]+['','STOP_FOR_DIRECTOR'];p=out/'report.md';p.open('x',encoding='utf-8').write('\n'.join(lines)+'\n');reg[p.relative_to(root).as_posix()]=c.sha(p);c.write(out/'output_sha256.json',reg);verify_snapshot(root,reg);return reg

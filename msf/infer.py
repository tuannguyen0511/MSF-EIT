#!/usr/bin/env python3
"""P1.7/0 guarded F2 simulated VAL-only inference with training-forward parity.

All real/test/twin domains are disabled until a separately approved gate implementation.
No training, no scaler fitting and no lock.json generation.
"""
from __future__ import annotations
import argparse,hashlib,json,os,sys,time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

from msf.lock import CK,FROZEN,need,sha,checked,verify_approved

def setup(root,device):
    import torch
    from msf import train as t,baselines as b,data as d
    # P1 Stage0 V6: exact deterministic GPU policy from frozen train.py.
    # Apply before the first CUDA operation; checkpoint weights and metrics stay frozen.
    need(not torch.cuda.is_initialized(), 'CUDA_INITIALIZED_BEFORE_TRAIN_DETERMINISM')
    t.seed_everything(42)
    need(torch.are_deterministic_algorithms_enabled() and
         torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark,
         'TRAIN_DETERMINISM_POLICY_NOT_ACTIVE')
    verify_approved(root)
    torch.set_grad_enabled(False)
    device=torch.device(device)
    if device.type=='cuda':need(torch.cuda.is_available(),'CUDA_NOT_AVAILABLE')
    mask=b.disk_geometry()
    need(int(mask.sum())==3228,'MASK_NOT_3228')
    need(np.array_equal(mask,d.disk_mask(root)),'DISK_MISMATCH')
    scaler=d.load_scaler(root,'C50')
    need(scaler['sha256']=='d5147d1293fc65f0dace11b75abec215af7332df96d10540ed2303581a19aad2','SCALER_IDENTITY')
    f2=d.SimShards(root,pool='F2',split='val',scaler=scaler,seed=42,noise=True)
    need(len(f2)==10000,'F2_VAL_LENGTH_CHANGED')
    f2.set_epoch(0)
    wrapped=b.B2SimDataset(f2)
    op=b.load_frozen_operator(root)
    projector=b.GNVoltageProjector(op).to(device)
    specs={'MSF':('MSF','runs/P14_R1R2_R1_C50_S42/epoch_019.pt'),
           'B2':('B2','runs/P14_B2_RETRAIN_G27_EPOCHS_C50_S42/epoch_036.pt'),
           'B3':('B3','runs/P14_G27_B3_C50_ORIGINAL_FULL40_S42/last.pt')}
    models={}
    for method,(name,rel) in specs.items():
        ck=torch.load(checked(root,rel),map_location='cpu',weights_only=True)
        if method=='MSF':
            need(ck.get('schema')=='P14_R1R2_EPOCH_CKPT_V1' and ck['epoch']==19 and ck['variant']=='R1','MSF_CKPT_SCHEMA')
            model,mc=t.make_model(root,'MSF');need(ck['model_config']==mc,'MSF_CONFIG_CHANGED')
        elif method=='B2':
            need(ck.get('schema')=='P14_B2_RETRAIN_EPOCH_V1' and ck['epoch']==36,'B2_CKPT_SCHEMA')
            model=b.build_model(ck['model_config'])
            need(ck['model_config']['method']=='B2','B2_CKPT_METHOD')
        else:
            need(ck['epoch']==40 and ck['config']['method']=='B3','B3_CKPT_SCHEMA')
            model,mc=t.make_model(root,'B3');need(ck['config']==mc,'B3_CONFIG_CHANGED')
        model.load_state_dict(ck['model_state_dict'],strict=True)
        model.to(device).eval()
        models[method]=model
    return t,b,d,mask,scaler,wrapped,projector,models,op,device


def images(t,mask,models,projector,batch,device):
    import torch
    # Inference path uses frozen sample voltage, GN projector and weights.
    z=batch['z'].to(device=device,dtype=torch.float32)
    v=batch['v_raw_noisy'].to(device=device,dtype=torch.float32)
    maskt=torch.from_numpy(mask).to(device)
    with torch.inference_mode():
        gn=projector(v)
        preds={'B0':gn,'MSF':models['MSF'](z,v_ref=None),
               'B2':models['B2'](gn),'B3':models['B3'](z)}
        out={}
        for name,pred in preds.items():
            disk=t.get_disk_values(pred,maskt)
            if name=='B0':
                # Native training GN input projection.
                inp,y,ref=t.prepare_batch(models['B2'],'B2',projector,batch,device)
                reference=t.get_disk_values(inp,maskt)
            else:
                # A *second*, independent call through the training interface.
                inp,y,ref=t.prepare_batch(models[name],name,projector,batch,device)
                native=(models[name](inp,v_ref=ref) if name=='MSF' else models[name](inp))
                reference=t.get_disk_values(native,maskt)
            err=float((disk-reference).abs().max().item())
            need(err<1e-5 and bool(torch.isfinite(disk).all().item()),'NATIVE_TRAIN_FORWARD_PARITY_'+name)
            pic=np.full((len(z),64,64),np.nan,dtype=np.float32)
            pic[:,mask]=disk.cpu().numpy()
            out[name]=(pic,err)
    return out


def safe_save(path,img,proof):
    path.parent.mkdir(parents=True,exist_ok=True)
    proof_path=path.with_suffix('.proof.json')
    if path.exists() or proof_path.exists():
        # Preserve existing output and proof. Resume requires matching identity,
        # hash and numerical agreement. Never overwrite old bytes.
        need(path.is_file() and proof_path.is_file(), 'INCOMPLETE_IMAGE_PROOF_PAIR_'+str(path))
        old_proof=json.loads(proof_path.read_text(encoding='utf8'))
        need(old_proof.get('output_sha256')==sha(path),'EXISTING_OUTPUT_SHA_MISMATCH_'+str(path))
        for key,value in proof.items():
            if key!='train_forward_parity_error':
                need(old_proof.get(key)==value,'EXISTING_PROOF_IDENTITY_'+key+'_'+str(path))
        old_err=old_proof.get('train_forward_parity_error')
        need(isinstance(old_err,(int,float)) and np.isfinite(old_err) and old_err<1e-5,
             'EXISTING_PROOF_PARITY_INVALID_'+str(path))
        old=np.load(path,allow_pickle=False)
        need(old.shape==img.shape and old.dtype==np.float32 and
             np.array_equal(np.isnan(old),np.isnan(img)),
             'EXISTING_IMAGE_LAYOUT_CONFLICT_'+str(path))
        valid=np.isfinite(img)
        need(bool(np.any(valid)) and bool(np.isfinite(old[valid]).all()),
             'EXISTING_IMAGE_FINITE_CONFLICT_'+str(path))
        maximum=float(np.max(np.abs(old[valid].astype(np.float64)-img[valid].astype(np.float64))))
        need(maximum<1e-5,'EXISTING_IMAGE_NUMERIC_CONFLICT_'+str(path)+'_maxdiff='+str(maximum))
        return
    else:
        stage=path.with_suffix('.npy.partial')
        need(not stage.exists(),'STALE_STAGE_'+str(stage))
        with stage.open('xb') as fd:np.save(fd,img,allow_pickle=False)
        os.replace(stage,path)
    proof=dict(proof,output_sha256=sha(path))
    if proof_path.exists():
        need(json.loads(proof_path.read_text('utf8'))==proof,'EXISTING_PROOF_CONFLICT_'+str(proof_path))
    else:
        stage=proof_path.with_suffix('.json.partial')
        need(not stage.exists(),'STALE_PROOF_STAGE')
        stage.write_text(json.dumps(proof,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf8')
        os.replace(stage,proof_path)


def run(root,mode,count,device,batch_size):
    import torch
    t,b,d,mask,scaler,wrapped,projector,models,op,device=setup(root,device)
    need(1<=count<=10000 and (mode!='val-runcheck' or count<=100),'VAL_COUNT_INVALID')
    need(1<=batch_size<=16,'BATCH_SIZE_BOUND')
    # Never mix the prior 16-case run-check and the 10,000-case cohort.
    full=(mode=='val-infer' and count==10000)
    need((mode!='val-infer') or full,'FULL_VAL_INFER_REQUIRES_10000')
    namespace=('P1_STAGE0_F2_VAL_FULL_10000' if full else 'P1_STAGE0_F2_VAL')
    outroot=root/'results'/namespace
    previous=root/'results/P1_STAGE0_F2_VAL'
    start=time.monotonic();maxerr=0.;processed=0
    prior_checked=0;prior_maxdiff=0.0
    for start_i in range(0,count,batch_size):
        ids=list(range(start_i,min(start_i+batch_size,count)))
        samples=[wrapped[i] for i in ids]
        for i,e in zip(ids,samples):
            need(e['meta']['system_id']=='F2' and e['meta']['has_id64'],'F2_OBJECT_MASK_MISSING')
            need(e['meta']['noise_snr_ref_db']==50.0 and e['meta']['noise_snr_obj_db']==50.0,'VAL_NOISE_CHANGED')
        batch={key:torch.from_numpy(np.stack([x[key] for x in samples])) for key in ('z','y','v_raw_noisy')}
        with torch.inference_mode():outs=images(t,mask,models,projector,batch,device)
        for m,(imgs,err) in outs.items():
            maxerr=max(maxerr,err)
            for ix,i in enumerate(ids):
                e=samples[ix]
                case=e['meta']['case_id']
                rel=f'val_{i:05d}'
                cksha=(CK['runs/P14_R1R2_R1_C50_S42/epoch_019.pt'] if m=='MSF' else
                      CK['runs/P14_B2_RETRAIN_G27_EPOCHS_C50_S42/epoch_036.pt'] if m=='B2' else
                      CK['runs/P14_G27_B3_C50_ORIGINAL_FULL40_S42/last.pt'] if m=='B3' else op.sha256)
                proof={'schema':'P1_STAGE0_F2_VAL_PROOF_V1','sample_index':i,'case_id':str(case),
                      'source_index':int(e['meta']['p']),'source_domain':'F2','split':'val',
                      'method':m,'fixed_val_noise_db':50,'scaler_sha256':scaler['sha256'],
                      'checkpoint_sha256':cksha,'train_forward_parity_error':err}
                if full and i<16:
                    # All four methods' previous 16 VAL outputs must correspond
                    # to the same sample and frozen provenance before opening
                    # a new cohort namespace. Quantify FP32 repeat variation.
                    prev=previous/m/(rel+'.npy')
                    pp=prev.with_suffix('.proof.json')
                    need(prev.is_file() and pp.is_file(),'PRIOR16_FILE_OR_PROOF_MISSING_'+m+'_'+str(i))
                    prevmeta=json.loads(pp.read_text(encoding='utf8'))
                    need(prevmeta.get('output_sha256')==sha(prev),'PRIOR16_OUTPUT_SHA_'+m+'_'+str(i))
                    for key,value in proof.items():
                        if key!='train_forward_parity_error':
                            need(prevmeta.get(key)==value,'PRIOR16_IDENTITY_'+key+'_'+m+'_'+str(i))
                    prev_err=prevmeta.get('train_forward_parity_error')
                    need(isinstance(prev_err,(int,float)) and np.isfinite(prev_err) and prev_err<1e-5,
                         'PRIOR16_PARITY_INVALID_'+m+'_'+str(i))
                    prior_img=np.load(prev,allow_pickle=False)
                    need(prior_img.shape==imgs[ix].shape and prior_img.dtype==np.float32 and
                         np.array_equal(np.isnan(prior_img),np.isnan(imgs[ix])),
                         'PRIOR16_LAYOUT_CONFLICT_'+m+'_'+str(i))
                    delta=float(np.max(np.abs(prior_img[mask].astype(np.float64)-
                                              imgs[ix][mask].astype(np.float64))))
                    need(np.isfinite(delta) and delta<1e-5,
                         'PRIOR16_NUMERIC_CONFLICT_'+m+'_'+str(i)+'_maxdiff='+str(delta))
                    prior_checked+=1;prior_maxdiff=max(prior_maxdiff,delta)
                safe_save(outroot/m/(rel+'.npy'),imgs[ix],proof)
        processed+=len(ids)
        if full and processed>=16 and prior_checked==64:
            print(f'P1_PRIOR16_CROSSRUN_PASS images={prior_checked} maxdiff={prior_maxdiff:.9g} '
                  f'new_namespace={namespace}',flush=True)
            prior_checked=-1000000
        if processed%128==0 or processed==count:
            print(f'P1_STAGE0_F2_VAL_PROGRESS={processed}/{count} maxerr={maxerr:.9g}',flush=True)
    report={'schema':'P1_STAGE0_F2_VAL_V2','split':'val','domain':'F2',
            'status':'PASS','n_cases':count,'parity_maxerr':maxerr,
            'checkpoint_sha256':CK,'scaler_sha256':scaler['sha256'],
            'output_namespace':namespace}
    # Existing 16-case report is left untouched; 10,000-case report is V2.
    path=root/'reports'/f'P1_STAGE0_F2_VAL_{count}.json';path.parent.mkdir(exist_ok=True)
    if path.exists():
        prior_report=json.loads(path.read_text('utf8'))
        for key in ('schema','split','domain','status','n_cases','checkpoint_sha256',
                    'scaler_sha256','output_namespace'):
            need(prior_report.get(key)==report.get(key),'EXISTING_REPORT_IDENTITY_'+key)
        need(float(prior_report.get('parity_maxerr',float('nan')))<1e-5,
             'EXISTING_REPORT_INVALID_PARITY')
    else:
        need(full,'RUN_CHECK_REPORT_NOT_NEWLY_AUTHORIZED')
        path.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n',encoding='utf8')
    print(f'P1_STAGE0_F2_VAL_PASS count={count} parity_maxerr={maxerr:.9g} seconds={time.monotonic()-start:.1f} report={path}',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True)
    p.add_argument('--mode',required=True,choices=['val-runcheck','val-infer'])
    p.add_argument('--count',type=int,default=16)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--batch-size',type=int,default=4)
    a=p.parse_args();root=Path(a.root).resolve();sys.path.insert(0,str(root))
    run(root,a.mode,a.count,a.device,a.batch_size)

if __name__=='__main__':
    try:main()
    except Exception as e:
        import traceback
        print('P1_STAGE0_INFER_FAIL='+repr(e),flush=True);traceback.print_exc();sys.exit(2)

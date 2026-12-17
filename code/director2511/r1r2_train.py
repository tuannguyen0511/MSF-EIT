#!/usr/bin/env python3
"""Director 2026-11-25: ONLY MSF R1/R2 improvement; frozen train.py unchanged."""
import argparse, csv, hashlib, json, math, os, sys, time, traceback
from pathlib import Path

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for x in iter(lambda:f.read(1048576),b''):h.update(x)
 return h.hexdigest()

def need(cond,msg):
 if not cond:raise RuntimeError('R1R2_BLOCKED_'+msg)

def run(root,which):
 import torch
 from msf import train as t
 root=Path(root).resolve()
 frozen={'msf/train.py':'0bcf8312f0690ecb402945ecbc591cc2e644477d40788a33d687ca24823e5de1',
 'msf/data.py':'383e3e808614ac88c230f733c23c9e8d93cb69573610a07f5f3e5ca37f288fef',
 'msf/model_msf.py':'b7b22b38227f48087920d664e098a95ed09a2ac44a0e8176cff0ac9f1d6745e9',
 'msf/baselines.py':'ef9ad40f8f8a0e2a1242c6d1909b504652039ba1522d18f0f7763174fa29d2b8'}
 for rel,h in frozen.items():need(sha(root/rel)==h,'FROZEN_SOURCE_CHANGED_'+rel)
 normfile=root/'reports/_P14_G26_branchnorm/branch_norm.json'
 need(sha(normfile)=='ff746827fd481dcd38873fd5a3763d5493c932127d38bc3e782454c32ea801f4','NORM_SHA')
 norm=json.loads(normfile.read_text(encoding='utf-8'))['domains']
 c={k:float(norm[k]['c']) for k in ('F1','F2')}
 need(torch.cuda.is_available() and torch.cuda.device_count()>=1,'GPU_NOT_VISIBLE')
 need(torch.cuda.get_device_name(0).startswith('Quadro M6000'),'GPU_UNEXPECTED')
 device=torch.device('cuda:0')
 epochs=20 if which=='R1' else 40
 warm=500 if which=='R1' else 2000
 top=1e-4 if which=='R1' else 3e-4
 t.seed_everything(42)
 train,_=t.dataset_for(root,'C50','train',42)
 val,_=t.dataset_for(root,'C50','val',42)
 need(len(train)==160000 and len(val)==20000,'DATASET_LENGTH')
 g27=root/'runs/P14_G27_MSF_C50_ORIGINAL_FULL40_S42/best.pt'
 need(sha(g27)=='4c64f86e77a53ab607043bdde035588ce00f742c0d3ffc6fcc71cfbe5b7a7204','G27_BEST_SHA')
 reference=t.checkpoint_read(g27)
 model,mc=t.make_model(root,'MSF')
 need(mc==reference['config'],'G27_MODEL_CONFIG_CHANGED')
 model=model.to(device)
 if which=='R1':model.load_state_dict(reference['model_state_dict'],strict=True)
 optim=torch.optim.AdamW(model.parameters(),lr=top,betas=(0.9,0.999),weight_decay=.01)
 mask=torch.from_numpy(t.p13.disk_geometry()).to(device)
 need(int(mask.sum())==3228,'DISK_MASK')
 steps_per_epoch=math.ceil(len(train)/128)
 total=epochs*steps_per_epoch
 run_dir=root/'runs'/f'P14_R1R2_{which}_C50_S42'
 config={'schema':'P14_R1R2_DIRECTOR_20261125','model':'MSF','variant':which,
  'epochs':epochs,'seed':42,'branch':'C50','loss':'LOSS_BRANCHNORM_V1' if which=='R1' else 'WEIGHTED_F2_50_L1_PLUS_MSE',
  'learning_rate':top,'warmup_steps':warm,'lr_min':1e-6,'total_steps':total,
  'batch_size':128,'microbatch_size':32,'accumulation':4,'optimizer':'AdamW',
  'betas':[0.9,0.999],'weight_decay':0.01,'precision':'fp32',
  'source_sha256':frozen,'norm_sha256':sha(normfile),
  'source_G27_best_sha256':sha(g27),'model_config':mc,'disk_pixels':3228,
  'checkpoint_policy':'ALL_EPOCHS_SELECT_MIN_S','runcheck':'VAL_ONLY_NOT_TWIN_TEST_REAL'}
 config_path=run_dir/'config.json';log_path=run_dir/'log.csv'
 if run_dir.exists():
  need(config_path.is_file() and log_path.is_file(),'INCOMPLETE_EXISTING_RUN')
  need(json.loads(config_path.read_text('utf-8'))==config,'RUN_CONFIG_CHANGED')
  with log_path.open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
  start=len(rows)
  need(start<epochs,'RUN_ALREADY_FINISHED')
  prior=run_dir/f'epoch_{start:03d}.pt'
  need(start>0 and prior.is_file(),'RESUME_REQUIRES_LAST_COMPLETED_EPOCH')
  state=t.checkpoint_read(prior)
  need(state['epoch']==start and state['model_config']==mc,'RESUME_CHECKPOINT_METADATA')
  model.load_state_dict(state['model_state_dict'],strict=True)
  optim.load_state_dict(state['optimizer_state_dict'])
  # Restore RNG after model and optimizer initialization.
  t.set_rng(state['rng_state'])
 else:
  run_dir.mkdir(parents=True,exist_ok=False)
  t.atomic_json(config_path,config)
  with log_path.open('x',newline='',encoding='utf-8') as f:
   csv.writer(f).writerow(['epoch','optimizer_steps','train_loss','pooled_val_loss','nMSE_F1','nMSE_F2','S','lr_last','elapsed_s','checkpoint_sha256','status'])
  start=0
 print(f'R1R2_START={which} start_epoch={start} total_epochs={epochs} device={torch.cuda.get_device_name(0)}',flush=True)
 # RAM cache is needed for original P1.4 throughput; only training/validation C50 data.
 cache,_=t.g25_install_ram_cache(train,val,workers=0)
 for ep in range(start,epochs):
  ti=time.perf_counter();train.set_epoch(ep)
  dl=t.loader(train,batch_size=128,workers=0,seed=42,epoch=ep,shuffle=True)
  model.train();train_total=0.;nstep=0
  for bi,batch in enumerate(dl):
   optim.zero_grad(set_to_none=True)
   step=ep*steps_per_epoch+bi+1
   if step<=warm:lr=top*step/warm
   else:lr=1e-6+(top-1e-6)*(1+math.cos(math.pi*min(1,(step-warm)/(total-warm))))/2
   for group in optim.param_groups:group['lr']=lr
   loss_total=0.
   for s in range(0,128,32):
    part=t.slice_collated(batch,s,s+32)
    if which=='R1':
     loss=t.forward_loss(model,'MSF',None,part,device,mask,False,branch_constants=norm)
    else:
     x,y,ref=t.prepare_batch(model,'MSF',None,part,device)
     pred=model(x,v_ref=ref)
     diff=t.get_disk_values(pred.float(),mask)-y
     tags=list(part['meta']['system_id'])
     need(all(tag in ('F1','F2') for tag in tags),'UNEXPECTED_DOMAIN_TAG')
     weights=torch.tensor([50. if tag=='F2' else 1. for tag in tags],device=device)
     per=diff.abs().mean(dim=1)+diff.square().mean(dim=1)
     loss=(weights*per).mean()
    need(torch.isfinite(loss).item(),'NONFINITE_LOSS')
    (loss*.25).backward();loss_total+=float(loss.detach())*.25
   optim.step();train_total+=loss_total;nstep+=1
  need(nstep==steps_per_epoch,'INCOMPLETE_EPOCH')
  v,_,by=t.val_epoch(model,'MSF',None,val,mask,device,False,batch_size=32,workers=0,seed=42,epoch=ep,branch_constants=None)
  need(set(by)=={'F1','F2'},'VAL_DOMAINS')
  n1=float(by['F1'])/c['F1'];n2=float(by['F2'])/c['F2'];S=.5*(n1+n2)
  need(all(map(math.isfinite,(n1,n2,S,v))),'NONFINITE_VAL')
  pack={'schema':'P14_R1R2_EPOCH_CKPT_V1','variant':which,'epoch':ep+1,'global_step':(ep+1)*steps_per_epoch,
        'model_config':mc,'run_config':config,'model_state_dict':model.state_dict(),
        'optimizer_state_dict':optim.state_dict(),'rng_state':t.get_rng(),
        'val_pooled_loss':v,'nMSE_F1':n1,'nMSE_F2':n2,'S':S}
  ck=run_dir/f'epoch_{ep+1:03d}.pt';t.atomic_checkpoint(ck,pack)
  with log_path.open('a',newline='',encoding='utf-8') as f:
   csv.writer(f).writerow([ep+1,(ep+1)*steps_per_epoch,format(train_total/nstep,'.12g'),
          format(v,'.12g'),format(n1,'.12g'),format(n2,'.12g'),format(S,'.12g'),
          format(lr,'.12g'),format(time.perf_counter()-ti,'.3f'),sha(ck),'EPOCH_COMPLETE'])
  print(f'R1R2_EPOCH={which} {ep+1}/{epochs} steps={(ep+1)*steps_per_epoch} nMSE_F1={n1:.8g} nMSE_F2={n2:.8g} S={S:.8g} sha={sha(ck)}',flush=True)
  if which=='R1' and ep+1>3 and n1>.5:
   (run_dir/'STOP_GUARD.json').write_text(json.dumps({'reason':'R1_F1_ABOVE_0.5_AFTER_EPOCH_3','epoch':ep+1,'nMSE_F1':n1},indent=2)+'\n')
   print(f'R1R2_GUARD_FAIL=R1 epoch={ep+1} nMSE_F1={n1}',flush=True)
   return 4
 print(f'R1R2_TRAIN_PASS={which} epochs={epochs}',flush=True)
 return 0

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--variant',choices=['R1','R2'],required=True)
 a=p.parse_args();sys.path.insert(0,str(Path(a.root).resolve()))
 try:sys.exit(run(a.root,a.variant))
 except Exception as e:print('R1R2_BLOCKED='+repr(e),flush=True);traceback.print_exc();sys.exit(2)

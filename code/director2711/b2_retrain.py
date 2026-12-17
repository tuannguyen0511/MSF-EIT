#!/usr/bin/env python3
"""Director 2026-11-27: one B2 retrain, exact G27 hyperparameters, epoch-wise checkpoint and S."""
import argparse,csv,hashlib,json,math,sys,time,traceback
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def need(x,msg):
 if not x:raise RuntimeError('B2_RETRAIN_BLOCKED_'+msg)

FROZEN={'msf/train.py':'0bcf8312f0690ecb402945ecbc591cc2e644477d40788a33d687ca24823e5de1','msf/data.py':'383e3e808614ac88c230f733c23c9e8d93cb69573610a07f5f3e5ca37f288fef','msf/model_msf.py':'b7b22b38227f48087920d664e098a95ed09a2ac44a0e8176cff0ac9f1d6745e9','msf/baselines.py':'ef9ad40f8f8a0e2a1242c6d1909b504652039ba1522d18f0f7763174fa29d2b8'}
G27_B2_BEST='e081c3b99c7727b962fcb0929d2a15b95729f65039dc77041261a6f0a7d27801'
NORM_SHA='ff746827fd481dcd38873fd5a3763d5493c932127d38bc3e782454c32ea801f4'
FIELDS=['epoch','optimizer_steps','train_loss','pooled_val_loss','nMSE_F1','nMSE_F2','S','lr_last','elapsed_s','checkpoint_sha256','status']

def run(root):
 import torch
 from msf import train as t,baselines as b
 root=Path(root).resolve()
 for rel,digest in FROZEN.items():need((root/rel).is_file() and sha(root/rel)==digest,'SOURCE_SHA_'+rel)
 norm_path=root/'reports/_P14_G26_branchnorm/branch_norm.json'
 need(norm_path.is_file() and sha(norm_path)==NORM_SHA,'NORM_SHA')
 norm=json.loads(norm_path.read_text('utf8'))['domains'];c={x:float(norm[x]['c']) for x in ('F1','F2')}
 g27=root/'runs/P14_G27_B2_C50_ORIGINAL_FULL40_S42/best.pt'
 need(g27.is_file() and sha(g27)==G27_B2_BEST,'G27_B2_BEST_CHANGED')
 ref=t.checkpoint_read(g27)
 mc=ref['config'];need(mc['method']=='B2' and mc['gn_operator_sha256']==b.HPF_SHA,'B2_CONFIG_INVALID')
 need(ref['train_config']['seed']==42 and ref['train_config']['branch']=='C50','G27_TRAIN_CONFIG')
 need(torch.cuda.is_available() and torch.cuda.device_count()>0,'GPU0_UNAVAILABLE')
 dev=torch.device('cuda:0');need(torch.cuda.get_device_name(dev).startswith('Quadro M6000'),'GPU0_NOT_M6000')
 t.seed_everything(42)
 tr,scaler=t.dataset_for(root,'C50','train',42)
 va,_=t.dataset_for(root,'C50','val',42)
 need(len(tr)==160000 and len(va)==20000,'SPLIT_LENGTH')
 need(ref['scaler_sha256']==scaler['sha256'],'SCALER_CHANGED')
 tr=t.wrap_model_dataset(tr,'B2',False);va=t.wrap_model_dataset(va,'B2',False)
 model=b.build_model(mc).to(dev)
 operator=b.load_frozen_operator(root);projector=b.GNVoltageProjector(operator).to(dev)
 opt=torch.optim.AdamW(model.parameters(),lr=3e-4,betas=(.9,.999),weight_decay=.01)
 mask=torch.from_numpy(b.disk_geometry()).to(dev)
 need(int(mask.sum())==3228,'MASK')
 steps=math.ceil(len(tr)/128);need(steps==1250,'STEPS_PER_EPOCH')
 total=40*steps
 directory=root/'runs/P14_B2_RETRAIN_G27_EPOCHS_C50_S42';configfile=directory/'config.json';log=directory/'log.csv'
 cfg={'schema':'B2_RETRAIN_DIRECTOR_20261127_V1','model':'B2','seed':42,'branch':'C50','epochs':40,'steps_per_epoch':steps,'total_steps':total,'batch_size':128,'microbatch_size':32,'accumulation':4,'precision':'fp32','loss':'L1_PLUS_MSE_1_TO_1_DISK_3228','optimizer':'AdamW','betas':[.9,.999],'weight_decay':.01,'lr_max':3e-4,'warmup_steps':2000,'lr_min':1e-6,'scheduler':'G27_LINEAR_WARMUP_COSINE','criterion':'MIN_S','model_config':mc,'gn_std':float(mc['gn_std']),'scaler_sha256':scaler['sha256'],'norm_sha256':NORM_SHA,'frozen_source_sha256':FROZEN,'g27_reference_best_sha256':G27_B2_BEST,'save_checkpoint':'EACH_EPOCH','input':'SIM_TRAIN_VAL_ONLY'}
 if directory.exists():
  need(configfile.is_file() and log.is_file(),'EXISTING_RUN_INCOMPLETE')
  need(json.loads(configfile.read_text('utf8'))==cfg,'EXISTING_CONFIG_DIFFERENT')
  with log.open(newline='',encoding='utf8') as f:rows=list(csv.DictReader(f))
  start=len(rows);need(0<start<40,'ALREADY_COMPLETE_OR_PARTIAL_EPOCH')
  for i,r in enumerate(rows,1):
   path=directory/f'epoch_{i:03d}.pt'
   need(int(r['epoch'])==i and r['status']=='EPOCH_COMPLETE' and path.is_file() and sha(path)==r['checkpoint_sha256'],'RESUME_LOG_OR_CHECKPOINT_'+str(i))
  state=torch.load(directory/f'epoch_{start:03d}.pt',map_location='cpu',weights_only=True)
  need(state['epoch']==start and state['model_config']==mc and state['run_config']==cfg,'RESUME_STATE')
  model.load_state_dict(state['model_state_dict'],strict=True)
  opt.load_state_dict(state['optimizer_state_dict']);t.set_rng(state['rng_state'])
 else:
  directory.mkdir(parents=True,exist_ok=False);t.atomic_json(configfile,cfg)
  with log.open('x',newline='',encoding='utf8') as f:csv.writer(f).writerow(FIELDS)
  start=0
 print(f'B2_RETRAIN_START epoch={start} total=40 device={torch.cuda.get_device_name(dev)}',flush=True)
 cache,_=t.g25_install_ram_cache(tr,va,workers=0)
 for ep in range(start,40):
  tic=time.perf_counter();tr.set_epoch(ep)
  dl=t.loader(tr,batch_size=128,workers=0,seed=42,epoch=ep,shuffle=True)
  model.train();loss_sum=0.;updates=0
  for bi,batch in enumerate(dl):
   opt.zero_grad(set_to_none=True)
   step=ep*steps+bi+1;lr=t.lr_value(step,total)
   for group in opt.param_groups:group['lr']=lr
   n=int(batch['y'].shape[0]);need(n==128,'INCOMPLETE_BATCH')
   weighted_loss=0.
   for i in range(0,n,32):
    part=t.slice_collated(batch,i,i+32)
    loss=t.forward_loss(model,'B2',projector,part,dev,mask,False)
    need(bool(torch.isfinite(loss).item()),'NONFINITE_LOSS')
    (loss*.25).backward();weighted_loss+=float(loss.detach())*.25
   opt.step();loss_sum+=weighted_loss;updates+=1
  need(updates==steps,'INCOMPLETE_EPOCH')
  val,_,by=t.val_epoch(model,'B2',projector,va,mask,dev,False,batch_size=32,workers=0,seed=42,epoch=ep)
  need(set(by)=={'F1','F2'},'VAL_DOMAINS')
  n1=float(by['F1'])/c['F1'];n2=float(by['F2'])/c['F2'];S=.5*(n1+n2)
  need(all(map(math.isfinite,(val,n1,n2,S))),'NONFINITE_METRICS')
  ck=directory/f'epoch_{ep+1:03d}.pt'
  pack={'schema':'P14_B2_RETRAIN_EPOCH_V1','epoch':ep+1,'global_step':(ep+1)*steps,'model_config':mc,'run_config':cfg,'model_state_dict':model.state_dict(),'optimizer_state_dict':opt.state_dict(),'rng_state':t.get_rng(),'val_pooled_loss':val,'nMSE_F1':n1,'nMSE_F2':n2,'S':S}
  t.atomic_checkpoint(ck,pack);digest=sha(ck)
  with log.open('a',newline='',encoding='utf8') as f:
   csv.writer(f).writerow([ep+1,(ep+1)*steps,format(loss_sum/updates,'.12g'),format(val,'.12g'),format(n1,'.12g'),format(n2,'.12g'),format(S,'.12g'),format(lr,'.12g'),format(time.perf_counter()-tic,'.3f'),digest,'EPOCH_COMPLETE'])
  print(f'B2_RETRAIN_EPOCH={ep+1}/40 step={(ep+1)*steps} nMSE_F1={n1:.8g} nMSE_F2={n2:.8g} S={S:.8g} sha={digest}',flush=True)
 print('B2_RETRAIN_TRAIN_PASS epochs=40',flush=True)
 return 0

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);args=p.parse_args();sys.path.insert(0,str(Path(args.root).resolve()))
 try:sys.exit(run(args.root))
 except Exception as e:print('B2_RETRAIN_FAIL='+repr(e),flush=True);traceback.print_exc();sys.exit(2)

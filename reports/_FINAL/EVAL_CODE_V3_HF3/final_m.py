"""M1/M2 after E1/E2, reuse already-generated M3/M4/M5 outputs only."""
from __future__ import annotations
import gc,os,sys,subprocess,time,json
from pathlib import Path
import numpy as np
import ep0_components as c
import final_contract as q
import final_runtime as rt

def benchmark(ctx,model,net,raw,ref):
    torch,device,fi=ctx['torch'],ctx['device'],ctx['fi'];p=fi.projector.to(device).eval();mean=torch.from_numpy(np.asarray(fi.sc['mean'],np.float64)).to(device);sd=torch.from_numpy(np.asarray(fi.sc['std'],np.float64)).to(device);g=float(fi.gains[0]/np.linalg.norm(ref));cal=np.asarray(g*raw,np.float64)[None];v=torch.from_numpy(cal).to(device);sync=(lambda:torch.cuda.synchronize(device)) if device.type=='cuda' else (lambda:None)
    def run(x):
        if model=='B0':return p(x.float()),None
        if model=='B2':return net(p(x.float()))
        z=torch.clamp((x-mean)/sd,-8.,8.).float();return net(z)
    def dev():return run(v)
    def end():
        gain=float(fi.gains[0]/np.linalg.norm(ref));x=torch.from_numpy(np.asarray(gain*raw,np.float64)[None]).to(device);im,logits=run(x);return im.cpu().numpy(),None if logits is None else logits.cpu().numpy()
    with torch.inference_mode():
        a,b=dev(),end();c.need(np.array_equal(a[0].cpu().numpy(),b[0]) and ((a[1] is None and b[1] is None) or np.array_equal(a[1].cpu().numpy(),b[1])),'M1_BOUNDARY_PARITY');out=[]
        for name,call in [('device',dev),('end_to_end',end)]:
            z=q.latency(call,sync);out.append(dict(model=model,device=str(device),boundary=name,threads=torch.get_num_threads(),hardware=torch.cuda.get_device_name(device) if device.type=='cuda' else __import__('platform').processor() or __import__('platform').machine(),**z))
    return out

def m2(root,prep,cfg,out):
    # Contract and MATLAB sources pinned by P0b_HF3. No source mutation.
    import scipy.io as sio
    rel=rt.S3DIR+'/P0b_HF3/gn_factors_contract.json';contract=c.read(c.checked(root,rel,cfg['source_sha256']));c.need(contract['director_source_verified'] and contract['hf3_route']=='B','M2_GN_CONTRACT')
    pins={Path(v['path']):v['sha256'] for v in contract['additional_sources'].values()};
    for p,h in pins.items():c.need(p.is_file() and c.sha(p)==h,'M2_SOURCE_SHA')
    raw=root/rt.S3DIR/'P0b_HF1/gn_factors_raw.mat';reg=c.read(root/rt.S3DIR/'P0b_HF1/output_sha256.json');c.need(c.sha(raw)==reg[raw.relative_to(root).as_posix()],'M2_RAW_FACTOR_SHA');model=root/'ref/j2c2_info.mat';c.need(c.sha(model)==contract['saved_model_sha256'],'M2_MODEL_SHA')
    matlab=Path(r'F:\Matlab\math\bin\matlab.EXE');c.need(matlab.is_file(),'MATLAB_MISSING');script=Path(__file__).resolve().parent/'final_m2_eidors.m';c.need(c.sha(script)==cfg['code_sha256'][script.relative_to(root).as_posix()],'M2_SCRIPT_SHA');env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1');quote=lambda p:str(p).replace("'","''");call=f"addpath('{quote(script.parent)}'); final_m2_eidors('{quote(root)}','{quote(out)}');";log=out/'M2_matlab.log'
    with log.open('x',encoding='utf-8') as f:rc=subprocess.call([str(matlab),'-batch',call],stdout=f,stderr=subprocess.STDOUT,env=env)
    c.need(all(c.sha(p)==h for p,h in pins.items()),'M2_SOURCE_CHANGED');c.need(rc==0,'M2_MATLAB_EXIT');paths=c.read(out/'M2_sources.json');c.need({str(Path(v).resolve()).lower() for v in paths.values()}=={str(p.resolve()).lower() for p in pins},'M2_RESOLVED_SOURCES')
    data=sio.loadmat(out/'M2_recomputed.mat');p=root/rt.S3DIR/'P0b_HF3/R_S/R_S_001.npz';reg=c.read(root/rt.S3DIR/'P0b_HF3/output_sha256.json');c.need(c.sha(p)==reg[p.relative_to(root).as_posix()],'M2_CACHE_SHA');
    with np.load(p,allow_pickle=False) as a:ref=a['R'];c.need(np.array_equal(np.flatnonzero(data['keep'].ravel()),a['active_indices']),'M2_ACTIVE')
    err=float(np.max(np.abs(data['R']-ref))/np.max(np.abs(ref)));c.need(err<=1e-6,'M2_OPERATOR_PARITY');return dict(fault_id=1,electrode_0based=0,seconds=float(data['seconds'].item()),relative_max_error=err,threads=1,method='EIDORS Route B reduced Jacobian, W, RtR, D, solve and raster; cold cache',cached_operator_not_used_in_timing=True)

def main(root,prep):
    cfg=rt.phase_gate(root,prep,'M');out=root/'reports/_FINAL/M';c.need(not out.exists(),'M_ALREADY_STARTED');e1=root/'reports/_FINAL/E1';e2=root/'reports/_FINAL/E2';c.need(c.read(e1/'result.json')['status']==c.read(e2/'result.json')['status']=='DONE','EVIDENCE_NOT_DONE');prior=rt.snapshot(root,cfg['source_sha256']);out.mkdir();start=time.perf_counter()
    try:
        ctx=rt.context(root,cfg,device='cuda');torch=ctx['torch'];raw=np.linspace(-.001,.001,208);ref=np.linspace(.01,.02,208);rr=[];samples=[]
        for dev in ('cuda:0','cpu'):
            ctx['device']=torch.device(dev)
            for model in ('B0','B2','MSF'):
                net=rt.model_for(ctx,model,42,masked=False)
                for x in benchmark(ctx,model,net,raw,ref):
                    rawt=x.pop('raw_seconds');rr.append(x);samples.extend(dict(model=model,device=dev,boundary=x['boundary'],iteration=i+1,seconds=v) for i,v in enumerate(rawt))
                del net;gc.collect();torch.cuda.empty_cache()
        c.need(len(rr)==12 and len(samples)==2400,'M1_COUNT');c.cwrite(out/'M1_latency.csv',rr);c.cwrite(out/'M1_samples.csv',samples);c.cwrite(out/'M2_operator_memory.csv',c.operator_inventory(ctx['fi'].bad));c.write(out/'M2_resolve.json',m2(root,prep,cfg,out));
        for base,name in ((e1,'M3_snr.csv'),(e1,'M4_electrode_curves.csv'),(e2,'M4_lymph_hit_curve.csv'),(e2,'M5_repeatability_inventory.csv')):
            reg=c.read(base/'output_sha256.json');p=base/name;c.need(c.sha(p)==reg[p.relative_to(root).as_posix()],'M_REUSE_SHA');(out/name).write_bytes(p.read_bytes())
        rt.verify_snapshot(root,prior);rt.seal(root,out,dict(status='DONE',elapsed_seconds=time.perf_counter()-start,test_reopened=False,real_reopened=False,training=False),'# FINAL M measurement analyses\nM1 synthetic fixed inputs, device and end-to-end boundaries, 50 warm-up and 200 iterations. M2 cold EIDORS solve. M3/M4/M5 reused.');print('FINAL_M=DONE\nSTOP_FOR_DIRECTOR')
    except BaseException as e:rt.verify_snapshot(root,prior);rt.seal(root,out,dict(status='FAIL',error=repr(e),retry_authorized=False),'# FINAL M interrupted');raise
if __name__=='__main__':
    try:c.need(len(sys.argv)==3,'ROOT PREP');main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
    except Exception as e:print('FINAL_M=FAIL '+repr(e)+'\nSTOP_FOR_DIRECTOR');raise

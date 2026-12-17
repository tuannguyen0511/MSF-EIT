"""CPU synthetic-only tests; no optimizer/training or dataset values."""
import os,sys,json,runpy,dis,builtins
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from pathlib import Path
import numpy as np
import ep0_components as c
import final_contract as q
import final_runtime as rt
import final_e1 as e1
import final_e2 as e2
import final_e3 as e3
import final_m as m

def tests(root,pins,out):
    import torch
    torch.set_num_threads(1);sys.path.insert(0,str(root));from msf import data as d,baselines as b,model_msf as mm
    rr=[]
    def ok(name,**kw):rr.append(dict(test=name,status='PASS',**kw));print('V2_SELFTEST_PASS='+name,flush=True)
    def reject(f,expected):
        try:f()
        except RuntimeError as x:c.need(expected in str(x),'WRONG_REJECTION '+str(x))
        else:raise RuntimeError('MISSING_REJECTION '+expected)
    def ent(dom,p,sp):return dict(domain=dom,source_index=p,case_id=f'{dom}_{p:06d}',split=sp)
    tr=[ent(x,1,'train') for x in c.DOM];va=[ent(x,8,'val') for x in c.DOM];te=[ent(x,p,'test') for x in c.DOM for p in (9,19,29)];q.assert_trainval(tr,va,te,43,'S2',expected=False);reject(lambda:q.assert_trainval(tr+[te[0]],va,te,43,'S2',expected=False),'R1_BAD_SPLIT');ok('R1_membership_negative')
    p=q.runtime_plan();c.need(p['E1_records']==6760000 and p['M3_additional_records']==4080000 and p['E2_records']==40300 and len(q.plan_e1())==38,'R2_GRID');ok('R2_R5_R7_grid',**p)
    h=runpy.run_path(str(c.checked(root,c.S3,pins)));p0=runpy.run_path(str(c.checked(root,c.P0,pins)));r=runpy.run_path(str(c.checked(root,c.S2,pins)));fake={dom:[x for x in te if x['domain']==dom] for dom in c.DOM};pairs=c.pair_map(c.sim_pairs(root,pins,fake));inj,meas,angles=mm.toy_geometry();sets,ids,bad=p0['fault_sets'](inj,meas);fs=set(f for v in pairs.values() for f in v)|set(range(17));rng=np.random.default_rng(42);fi=object.__new__(h['FaultInputs']);fi.d=d;fi.sc={'mean':np.zeros(208),'std':np.ones(208)};fi.sets=sets;fi.bad=bad;fi.gains=np.ones(137)*12.5650935818076;fi.disk=b.disk_geometry();fi.idx=np.flatnonzero(fi.disk.ravel(order='F'))+1;fi.R=rng.normal(0,.01,(3228,208));fi.cache={k:np.ascontiguousarray(fi.R[:,~bad[k]],np.float32) for k in fs};fi.projector=b.GNVoltageProjector(b.validate_operator(fi.R,fi.disk,fi.idx)).eval();fi.device_ops={};ctx=dict(fi=fi,r=r,s=h,torch=torch,device=torch.device('cpu'))
    refs=rng.normal(.1,.01,(6,208));objs=refs+rng.normal(0,.002,(6,208));y=np.zeros((6,3228),np.float32);y[:,1000:1020]=.4
    raw,nr=e1.noise_arrays(te,refs,objs,c.noise_kernel(root,pins,50),'noisy');P,Q=r['classes'](b,mm);cfg=dict(d_model=32,latents=12,heads=4,self_blocks=2,ff_mult=2,query_chunk=128);b2=P(1.).eval();orig=Q(config=cfg,inj=inj,meas=meas,angles=angles).eval();msf=p0['masked_class'](Q)(config=cfg,inj=inj,meas=meas,angles=angles).eval();msf.load_state_dict(orig.state_dict(),strict=True);ks=np.zeros(6,np.int64)
    with torch.inference_mode():
        x,_,_=fi.batch(raw,nr,ks,'B2-zero');x1,_,_=fi.batch(raw,nr,ks,'B2-FA');c.need(np.array_equal(x,x1) and all(torch.equal(a,b) for a,b in zip(b2(torch.from_numpy(x)),b2(torch.from_numpy(x1)))),'R2_B2_ALIAS');z,bad0,_=fi.batch(raw,nr,ks,'MSF-intact');z=torch.from_numpy(z);c.need(all(torch.equal(a,b) for a,b in zip(orig(z),msf(z,key_padding_mask=torch.from_numpy(bad0)))),'R2_MSF_ALIAS')
    ok('R2_alias_bit_identical_synthetic')
    for model,net in [('B0',None),('B2',b2),('MSF',msf)]:
        job=dict(seed=42 if net is not None else None,model=model,view='noisy',snr_db=50,fault_counts=[0,1,2],analysis='E1');v,cv,n=e1.run_job(ctx,net,job,te,pairs,raw,nr,y,out/f'v2_{model}_noisy.csv');c.need(n==150 and len(cv)==32 and len(v)==3,'E1_SYN_COUNTS');dc=c.MemoryFrames(te,refs,objs,y,c.noise_kernel(root,pins,50),'noisy');locked=h['evaluate'](net,q.hf2_arm(model,0),dc,fi,r,pairs,torch.device('cpu'),0,out/f'v2_{model}_locked.csv',b0_support_rule='abs_image_gt_0.05');got=c.rows(out/f'v2_{model}_noisy.csv');c.need(len(got)==len(locked) and all(all(float(a[k])==float(bb[k]) for k in (*c.MET,'gain')) and a['case_id']==bb['case_id'] and int(a['fault_id'])==bb['fault_id'] for a,bb in zip(got,locked)),'E1_EXACT_LOCKED_PARITY '+model)
    for view,snr,cs,n in [('clean',None,[0],6),('noisy',70,[0,1],102)]:
        raw0,nr0=e1.noise_arrays(te,refs,objs,c.noise_kernel(root,pins,snr or 50),view);job=dict(seed=42,model='B2',view=view,snr_db=snr,fault_counts=cs,analysis='M3' if snr else 'E1');v,cv,nn=e1.run_job(ctx,b2,job,te,pairs,raw0,nr0,y,out/f'v2_B2_{view}_{snr}.csv');c.need(nn==n,'R7_VIEW_COUNTS')
    ok('E1_locked_forward_and_metric_parity',models=3,full_fault_rows=450,clean_rows=6,M3_rows=102)
    disk=fi.disk;gt=np.zeros((64,64),bool);gt[32,32]=True;logit=np.full((64,64),-3.,np.float32);logit[32,32]=3.;c.need(q.real_support_dice(logit,gt,disk)==1 and q.real_support_dice(None,gt,disk) is None,'R3_MASK');half,roi=c.real_scorers(root,pins);im=np.zeros((64,64),np.float32);im[32,32]=1.;z=e2.score(ctx,half,roi,im,logit,dict(domain='kit4',gt=gt,radius_mm=140.),None);c.need(z[0]['D_mask']==z[0]['D_half']==1,'E2_REAL_SCORE');c.need(e2.score(ctx,half,roi,im,None,dict(domain='deng',gt=gt,radius_mm=140.),None)[0]['D_mask'] is None,'E2_B0_NA');ok('E2_R3_scorer')
    primary=[dict(domain='lymph',case_id=f'lymph_{p}pct_a_{f}k_fd',frame_index=i+1) for i,(p,f) in enumerate((p,f) for p in (3,5,7,9) for f in (50,60,70,80,90,100) if (p,f)!=(5,100))];primary += [dict(domain='deng',case_id=f'deng_{i:02d}',frame_index=i) for i in (1,2)];rp=q.real_pairs(primary);a=q.audit_real_pairs(primary,rp);c.need(a['lymph','lymph_3pct_a_50k_fd']==a['lymph','lymph_3pct_a_60k_fd'] and a['deng','deng_01']!=a['deng','deng_02'],'R4_PAIR_GROUPS');f=out/'synthetic_header_only.npz';np.savez_compressed(f,v_raw=np.ones(208,np.float32));old=np.load
    try:
        np.load=lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('NP_LOAD_FORBIDDEN'));h0=q.npz_headers(f);c.need(h0['v_raw']['shape']==[208],'HEADER_SHAPE')
    finally:np.load=old
    ok('R4_R6_pair_header_only',pairs=len(rp))
    z=m.benchmark(ctx,'B0',None,objs[0]-refs[0],refs[0]);c.need(len(z)==2 and all(x['n']==200 and x['warmup']==50 and x['iqr_seconds']>=0 for x in z),'M1_TIMING');ok('M1_R6_device_and_end_to_end',measurements=400)
    vals={str(i):.5 for i in range(4)};q.epoch1_gate('S2','B2',dict(vals,**{'0':.55}),vals);reject(lambda:q.epoch1_gate('S2','B2',dict(vals,**{'0':.550001}),vals),'E3_EPOCH1_DEVIATION')
    for s in (43,44):
        a,_=c.seed_namespace(root,pins,c.S2FULL,s);b0,_=c.seed_namespace(root,pins,c.S3,s);fn=e3.compile_s2(root,pins,dict(a,epoch1_audit=None,epoch0_image_audit=None));gn=e3.compile_s3(root,pins,dict(b0,epoch1_audit=None))
        for fun in (fn,gn):
            names={x.argval for x in dis.get_instructions(fun) if x.opname=='LOAD_GLOBAL'};c.need(names<=set(fun.__globals__)|set(dir(builtins)),'AST_UNBOUND '+str(names-set(fun.__globals__)-set(dir(builtins))))
    ok('E3_AST_bindings_and_epoch1_gate',training=False);c.need(not torch.cuda.is_initialized(),'CUDA_USED');return rr

if __name__=='__main__':
    root=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]);out.mkdir();pins={k[7:]:v for k,v in json.loads(Path(sys.argv[3]).read_text()).items() if k.startswith('source/')};c.write(out/'result.json',tests(root,pins,out))

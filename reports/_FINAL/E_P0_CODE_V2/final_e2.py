"""E2: locked G2b real-domain inputs and endpoint functions, report only.
No real arrays loaded until separate E2 release, E1 done, pair SHA verified.
"""
from __future__ import annotations
import csv,gc,json,re,runpy,sys,time,math
from collections import defaultdict
from pathlib import Path
import numpy as np
import ep0_components as c
import final_contract as q
import final_runtime as rt

def load_real(ctx,primary):
    root=ctx['root'];r=ctx['r'];chain=runpy.run_path(str(c.checked(root,r['CHAIN'],r['FIX'])))['chain'];eff,parents=chain(root);c.need(len(parents)>=17 and parents['lock_amendment_17.json']==r['A17'],'REAL_CHAIN');disk=ctx['fi'].disk;geompath='ref/lymph_mask_id_paper1_gt.npz';c.checked(root,geompath,{geompath:'9e287eab63236cb7c6f360f377578b3306d20a183095e1abf292b1a20d6cedcf'});geom=ctx['met'].load_geometry(root);c.need(np.array_equal(geom.disk,disk),'LYMPH_DISK');code=root/'reports/_E3_KIT4_QUANT_V1';ip=code/'inputs.json';c.need(c.sha(ip)=='2ea66557a3fe17f617c18223e93a350e658183817df09f9e6f49e4a021d4b958','KIT4_GT_REG');kr=c.read(ip);prepared=[]
    for e in primary:
        dom,cid,src=e['domain'],e['case_id'],e['path'];p=c.checked(root,src,eff);gt=None;radius=None
        with np.load(p,allow_pickle=False) as z:
            raw=np.asarray(z['v_raw'],np.float64);ref=np.asarray(z['v_ref'],np.float64);c.need(raw.shape==ref.shape==(208,) and np.isfinite(raw).all() and np.isfinite(ref).all() and str(z['split'].item())=='test','G2B_REAL_SCHEMA')
            if dom=='kit4':
                c.need(str(z['case_id'].item())==cid,'KIT4_ID');rel=f'manual_gt/case_{cid[-2:]}/gt_mask_64.csv';mp=code/rel;c.need(c.sha(mp)==kr['masks'][rel],'KIT4_MASK_SHA');a=np.loadtxt(mp,delimiter=',');c.need(a.shape==(64,64) and set(np.unique(a))<={0,1},'KIT4_MASK');gt=a.astype(bool)&disk;radius=140.
            elif dom=='deng':
                c.need(json.loads(str(z['meta'].item()))['mask_transform']=='identity' and str(z['case_id'].item())==cid,'DENG_ORIENTATION');gt=ctx['ev'].stage0_schema_mask(z,'deng',0,1,disk)&disk;radius=float(z['radius_m'].item())*1000;c.need(radius>0,'DENG_RADIUS')
            else:
                c.need(dom=='lymph' and str(z['case_id'].item())==cid.rsplit('_',1)[0] and str(z['v_def'].item())=='fd' and str(z['system_id'].item())=='lymph' and np.array_equal(z['mask_id'],geom.mask),'LYMPH_SOURCE')
        prepared.append(dict(e,raw=raw,ref=ref,gt=gt,radius_mm=radius,source_sha256=eff[src]))
    c.need(len(prepared)==124,'REAL_PRIMARY_COUNT');return prepared,geom

def number(x):return float(x) if x is not None and math.isfinite(float(x)) else None

def score(ctx,half,roi,im,logits,entry,geom):
    disk=ctx['fi'].disk;im=np.asarray(im,np.float32).copy();im[~disk]=np.nan
    if entry['domain']!='lymph':
        a=half(im,entry['gt'],disk,entry['radius_mm'],.5);dm=q.real_support_dice(logits,entry['gt'],disk);return [dict(cavity=None,D_half=float(a['dice']),D_mask=dm,hit=None,decoy_hit=None,cnr=None,decoy_abs_cnr=None,pe_mm=None,local_dice=None)]
    rows=c.lymph_score(roi,im,geom);return [dict(cavity=z['cavity'],D_half=None,D_mask=None,hit=int(z['hit']),decoy_hit=int(z['decoy_hit']),cnr=number(z['cnr']),decoy_abs_cnr=number(z['decoy_abs_cnr']),pe_mm=number(z['pe_mm']),local_dice=number(z['dice'])) for z in rows]

def run_arm(ctx,net,model,seed,prepared,pairs,geom,half,roi):
    raw=np.stack([e['raw'] for e in prepared]);ref=np.stack([e['ref'] for e in prepared]);flat=[];rr=[]
    for i,e in enumerate(prepared):flat.extend((i,f) for f in list(range(17))+pairs[e['domain'],e['case_id']])
    for j in range(0,len(flat),32):
        a=np.array(flat[j:j+32]);ii=a[:,0];ks=a[:,1];im,z,g=rt.predict(ctx,net,model,raw[ii],ref[ii],ks)
        for h,i in enumerate(ii):
            e=prepared[i];f=int(ks[h]);fc=len(c.SETS[f]);
            for s in score(ctx,half,roi,im[h],None if z is None else z[h],e,geom):rr.append(dict(seed=seed,model=model,arm=q.arm_at(model,fc),domain=e['domain'],case_id=e['case_id'],source_sha256=e['source_sha256'],fault_id=f,fault_count=fc,n_active=int((~ctx['fi'].bad[f]).sum()),gain=float(g[h]),**s))
    c.need(len(flat)==len(prepared)*25 and len(rr)==(101+23*4)*25,'E2_ROWS');return rr

def summarize(rows):
    # Equal weight per physical frame/cavity first, then domain means.
    metrics=('D_half','D_mask','hit','decoy_hit','cnr','decoy_abs_cnr','pe_mm','local_dice');by=defaultdict(list);out=[];curves=[];rep=[]
    for x in rows:by[x['seed'],x['arm'],x['domain'],x['fault_count'],x['case_id'],x['cavity']].append(x)
    group=defaultdict(list)
    for (seed,arm,d,fc,cid,cav),a in by.items():
        c.need(len(a)==(1,16,8)[fc] and len({x['fault_id'] for x in a})==len(a),'E2_AGG_FAULTS');r={}
        for k in metrics:
            v=[float(x[k]) for x in a if x[k] is not None];r[k]=float(np.mean(v)) if v else None
        group[seed,arm,d,fc].append(dict(case_id=cid,cavity=cav,**r))
    for (seed,arm,d,fc),a in group.items():
        c.need(len(a)=={'kit4':22,'deng':79,'lymph':92}[d],'E2_AGG_CASE_COUNT');r=dict(seed=seed,arm=arm,domain=d,fault_count=fc,n=len(a))
        for k in metrics:
            v=[x[k] for x in a if x[k] is not None];r[k]=float(np.mean(v)) if v else None;r[k+'_n']=len(v)
        out.append(r)
    ec=defaultdict(list)
    for x in rows:
        if x['domain']=='lymph' and x['fault_count']==1:ec[x['seed'],x['arm'],x['fault_id']].append(x['hit'])
    for (seed,arm,f),v in ec.items():c.need(len(v)==92,'LYMPH_CURVE_COUNT');curves.append(dict(seed=seed,arm=arm,electrode_0based=f-1,hit_rate=float(np.mean(v)),n=92))
    # M5 inventory/descriptive existing E5 aggregation only; frequency means across four cavities.
    for (seed,arm,d,fc),a in group.items():
        if fc!=0 or d not in ('lymph','deng'):continue
        if d=='deng':rep.append(dict(seed=seed,arm=arm,domain=d,condition='79_frames_shared_reference',n_frames=79,unit='frame; not independent repeat measurements',metric='D_half',mean=float(np.mean([x['D_half'] for x in a])),sd=float(np.std([x['D_half'] for x in a],ddof=1))))
        else:
            freq=defaultdict(list)
            for z in a:freq[z['case_id']].append(z)
            pct=defaultdict(list)
            for cid,zz in freq.items():c.need(len(zz)==4,'E5_FOUR_CAVITIES');pct[int(re.search(r'lymph_(\d+)pct',cid)[1])].append(zz)
            for p,ff in pct.items():
                for k in ('cnr','decoy_abs_cnr','pe_mm','local_dice'):
                    vs=[float(np.mean([z[k] for z in zz if z[k] is not None])) for zz in ff if any(z[k] is not None for z in zz)];rep.append(dict(seed=seed,arm=arm,domain=d,condition=f'{p}pct_a_fd',n_frames=len(vs),unit='frequency-pair variation; not biological replication',metric=k,mean=float(np.mean(vs)) if vs else None,sd=float(np.std(vs,ddof=1)) if len(vs)>1 else None))
    return out,curves,rep

def seed_summary(summary):
    by=defaultdict(dict);out=[]
    for z in summary:
        if z['seed'] is None:continue
        by[z['arm'],z['domain'],z['fault_count']][z['seed']]=z
    for (arm,d,fc),a in by.items():
        c.need(set(a)==set(c.SEEDS),'E2_SEEDS');r=dict(arm=arm,domain=d,fault_count=fc)
        for k in ('D_half','D_mask','hit','decoy_hit','cnr','decoy_abs_cnr','pe_mm','local_dice'):
            v=[z[k] for z in a.values()];r[k+'_mean']=float(np.mean(v)) if all(x is not None for x in v) else None;r[k+'_sd']=float(np.std(v,ddof=1)) if all(x is not None for x in v) else None
        out.append(r)
    return out

def main(root,prep):
    cfg=rt.phase_gate(root,prep,'E2');e1=root/'reports/_FINAL/E1/result.json';c.need(e1.is_file() and c.read(e1)['status']=='DONE','E1_NOT_DONE');out=root/'reports/_FINAL/E2';c.need(not out.exists(),'E2_ALREADY_ATTEMPTED');prior=rt.snapshot(root,cfg['source_sha256']);groups,primary=c.real_inventory(c.rows(prep/'real_file_inventory.csv'));pf=c.checked(root,cfg['E2_pairs_path'],{cfg['E2_pairs_path']:cfg['E2_pairs_sha256']});pairs=q.audit_real_pairs(primary,c.rows(pf));out.mkdir();c.write(out/'started.json',dict(single_real_session=True,config_sha256=c.sha(prep/'E2_config.json'),pairs_sha256=c.sha(pf)));start=time.perf_counter()
    try:
        ctx=rt.context(root,cfg,device='cuda');half,roi=c.real_scorers(root,cfg['source_sha256']);# E1 checked aliases for all three seed checkpoints; do not duplicate inference.
        prepared,geom=load_real(ctx,primary);rr=[]
        for seed,model in [(None,'B0')]+[(s,m) for s in c.SEEDS for m in q.M3]:
            net=rt.model_for(ctx,model,seed);rr.extend(run_arm(ctx,net,model,seed,prepared,pairs,geom,half,roi));del net;ctx['fi'].device_ops.clear();gc.collect();ctx['torch'].cuda.empty_cache();print('E2_ARM_COMPLETE='+str((seed,model)),flush=True)
        c.need(len(rr)==(101+92)*25*13,'E2_TOTAL_ROWS');c.cwrite(out/'real_endpoint_rows.csv',rr);s,m4,m5=summarize(rr);c.cwrite(out/'summary.csv',s);c.cwrite(out/'seed_mean_sd.csv',seed_summary(s));c.cwrite(out/'M4_lymph_hit_curve.csv',m4);c.cwrite(out/'M5_repeatability_inventory.csv',m5);rt.verify_snapshot(root,prior);rt.seal(root,out,dict(status='DONE',real_sessions=1,physical_frames=124,fault_case_rows=40300,endpoint_rows=len(rr),post_diagnostic=True,training=False,elapsed_seconds=time.perf_counter()-start),'# FINAL E2 report-only\nG2b half-max and E5 metrics. D_mask real: no erosion/cleanup; B0 NA. No threshold or checkpoint selection.');print('FINAL_E2=DONE\nSTOP_FOR_DIRECTOR')
    except BaseException as e:rt.verify_snapshot(root,prior);rt.seal(root,out,dict(status='FAIL',error=repr(e),retry_authorized=False),'# FINAL E2 interrupted; no automatic retry');raise
if __name__=='__main__':
    try:c.need(len(sys.argv)==3,'ROOT PREP');main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
    except Exception as e:print('FINAL_E2=FAIL '+repr(e)+'\nSTOP_FOR_DIRECTOR');raise

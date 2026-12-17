"""E1 + M3/M4. Locked simulation test opened in a single separately released session."""
from __future__ import annotations
import csv, gc, json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import ep0_components as c
import final_contract as q
import final_runtime as rt

def load_test(root,entries,disk):
    # Called ONLY after phase_gate and pair-list verification; each shard once.
    refs=np.empty((len(entries),208),np.float64);objs=np.empty_like(refs);ys=np.empty((len(entries),3228),np.float32);groups=defaultdict(list)
    for i,e in enumerate(entries):groups[e['source_path']].append((i,e))
    c.need(len(groups)==40,'E1_SHARD_COUNT')
    for path,group in sorted(groups.items()):
        dig={e['source_sha256'] for _,e in group};c.need(len(dig)==1 and len(group)==500,'E1_SHARD_MEMBERSHIP');p=c.checked(root,path,{path:next(iter(dig))})
        with np.load(p,allow_pickle=False) as z:
            ix=z['source_index'];sp=z['split'].astype(str);ids=z['case_id'].astype(str);j=np.array([int(e['row']) for _,e in group]);ii=np.array([i for i,_ in group]);c.need(str(z['system_id'].item())==group[0][1]['domain'] and np.array_equal(ix[j],[e['source_index'] for _,e in group]) and np.all(sp[j]=='test') and np.array_equal(ids[j],[e['case_id'] for _,e in group]),'E1_PROVENANCE')
            a=np.asarray(z['v_ref'][j],np.float64);b=np.asarray(z['v_obj'][j],np.float64);raw=np.asarray(z['v_raw'][j],np.float64);y=np.asarray(z['L64'][j],np.float32);bound=4*np.finfo(np.float32).eps*(np.abs(a)+np.abs(b)+np.abs(raw))+1e-14
            c.need(a.shape==b.shape==raw.shape==(500,208) and np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(raw).all() and np.all(np.abs((b-a)-raw)<=bound) and y.shape==(500,64,64) and np.all(np.isfinite(y)==disk[None]),'E1_FRAME_SCHEMA');refs[ii]=a;objs[ii]=b;ys[ii]=y[:,disk]
        print('E1_SHARD_LOADED='+path,flush=True)
    return refs,objs,ys

def noise_arrays(entries,refs,objs,kernel,view):
    if view=='clean':return objs-refs,refs
    raw=[];nr=[]
    for e,a,b in zip(entries,refs,objs):
        v,n,_=kernel(a,b,train=False,seed=42,epoch=0,source_tag=1 if e['domain']=='F1' else 2,p=int(e['source_index']));raw.append(v);nr.append(n)
    return np.stack(raw),np.stack(nr)

def run_job(ctx,net,job,entries,pairs,raw,nr,ys,path):
    """One model/view: stream fault rows, aggregate cases exactly once."""
    fi,r=ctx['fi'],ctx['r'];disk=fi.disk;roi=r['eroded'](disk);cs=job['fault_counts'];c.need(cs in ([0],[0,1],[0,1,2]),'E1_JOB_FAULTS');keys=[q.key(e) for e in entries];c.need(set(keys)==set(pairs),'E1_PAIR_MEMBERSHIP');sums={fc:np.zeros((len(entries),3),np.float64) for fc in cs};counts={fc:np.zeros(len(entries),np.int16) for fc in cs};elect={d:np.zeros(16) for d in c.DOM};nelect={d:np.zeros(16,np.int32) for d in c.DOM};flat=[];nrows=0
    for i,k in enumerate(keys):
        ff=[0] if cs==[0] else list(range(17)) if cs==[0,1] else list(range(17))+pairs[k];c.need(len(ff)==len(set(ff)) and len(ff)==sum((1,16,8)[f] for f in cs),'E1_FAULT_LIST');flat.extend((i,int(f)) for f in ff)
    fields=['analysis','seed','model','arm','view','snr_db','domain','source_index','case_id','fault_id','fault_count','n_active','gain',*c.MET]
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader()
        for j in range(0,len(flat),32):
            a=np.array(flat[j:j+32],np.int64);ii=a[:,0];ks=a[:,1];im,logits,g=rt.predict(ctx,net,job['model'],raw[ii],nr[ii],ks);support=np.abs(im)>.05 if logits is None else (ctx['torch'].from_numpy(logits).to(ctx['device']).sigmoid()>.5).cpu().numpy()
            for h,i in enumerate(ii):
                e=entries[i];k=int(ks[h]);fc=len(fi.sets[k]);gt=np.zeros((64,64),np.float32);gt[disk]=ys[i];v=r['metrics'](im[h],support[h],gt,disk,roi);m=np.array([v[x] for x in c.MET]);c.need(np.isfinite(m).all() and np.all((m>=0)&(m<=1)) and np.isfinite(g[h]) and g[h]>0,'E1_NONFINITE');sums[fc][i]+=m;counts[fc][i]+=1
                if fc==1:elect[e['domain']][k-1]+=v['D_mask'];nelect[e['domain']][k-1]+=1
                w.writerow(dict(analysis=job['analysis'],seed=job['seed'],model=job['model'],arm=q.arm_at(job['model'],fc),view=job['view'],snr_db=job['snr_db'],domain=e['domain'],source_index=e['source_index'],case_id=e['case_id'],fault_id=k,fault_count=fc,n_active=int((~fi.bad[k]).sum()),gain=float(g[h]),**v));nrows+=1
            if j%32000==0:print('E1_ROWS='+str(j)+'/'+str(len(flat))+' '+str(job),flush=True)
    c.need(nrows==len(flat) and all(np.all(counts[fc]==(1,16,8)[fc]) for fc in cs),'E1_ROW_COUNTS');means={fc:{k:v for k,v in zip(keys,sums[fc]/counts[fc][:,None])} for fc in cs};curves=[]
    if 1 in cs:
        for d in c.DOM:
            nd=sum(k[0]==d for k in keys)
            c.need(np.all(nelect[d]==nd),'M4_COUNTS')
            if nd:curves.extend(dict(domain=d,electrode_0based=i,D_mask=float(elect[d][i]/nelect[d][i]),n=int(nelect[d][i])) for i in range(16))
    return means,curves,nrows

def summaries(means,job):
    rr=[]
    for fc,vals in means.items():
        for d in c.DOM:
            a=np.stack([v for k,v in vals.items() if k[0]==d]);rr.append(dict(analysis=job['analysis'],seed=job['seed'],model=job['model'],arm=q.arm_at(job['model'],fc),view=job['view'],snr_db=job['snr_db'],domain=d,fault_count=fc,n=len(a),**dict(zip(c.MET,map(float,a.mean(axis=0))))))
    return rr

def mean_sd(rr):
    grouped=defaultdict(dict);out=[]
    for e in rr:
        if e['seed'] is None:continue
        key=tuple(e[k] for k in ('analysis','model','arm','view','snr_db','domain','fault_count','n'));grouped[key][int(e['seed'])]=e
    for k,ss in grouped.items():
        if k[0]!='E1':continue
        c.need(set(ss)==set(c.SEEDS),'E1_SEED_SUMMARY');z=dict(zip(('analysis','model','arm','view','snr_db','domain','fault_count','n'),k))
        for m in c.MET:
            u=c.seed_summary({s:float(a[m]) for s,a in ss.items()});z[m+'_mean']=u['mean'];z[m+'_sd']=u['sd']
        out.append(z)
    return out

def main(root,prep):
    cfg=rt.phase_gate(root,prep,'E1');cfgm=rt.phase_gate(root,prep,'M');out=root/'reports/_FINAL/E1';c.need(not out.exists(),'E1_ALREADY_ATTEMPTED');prior=rt.snapshot(root,cfg['source_sha256']);pairsfile=c.checked(root,cfg['E1_pairs_path'],{cfg['E1_pairs_path']:cfg['E1_pairs_sha256']});by=c.validate_ids(c.rows(prep/'G2a_test_IDs_only.csv'));entries=by['F1']+by['F2'];pairs=c.pair_map(c.rows(pairsfile));c.need(set(pairs)=={q.key(e) for e in entries},'E1_PAIRS');out.mkdir();c.write(out/'started.json',dict(config_sha256=c.sha(prep/'E1_config.json'),M_config_sha256=c.sha(prep/'M_config.json'),test_pairs_sha256=c.sha(pairsfile),execution_authorized=True,single_test_session=True));start=time.perf_counter()
    try:
        ctx=rt.context(root,cfg,device='cuda');# synthetic alias check before any test array access
        a=np.tile(np.linspace(.01,.02,208),(2,1));b=a*.01;alias=c.read(prep/'R2_seed42_selected_alias_parity.json');c.need(len(alias)==2 and all(x['seed']==42 and x['maxerr']==0 for x in alias),'R2_SEED42_RECEIPT')
        for s in (43,44):alias.extend(rt.alias_parity(ctx,s,b,a))
        c.cwrite(out/'alias_parity.csv',alias);refs,objs,ys=load_test(root,entries,ctx['fi'].disk);jobs=q.plan_e1();summary=[];curves=[];claimrows=[];claimstatus=[];store={};n=defaultdict(int)
        # Process by view/SNR to share one exact noise realization, then by model/seed.
        for view,snr in [('noisy',50),('clean',None),('noisy',40),('noisy',60),('noisy',70)]:
            raw,nr=noise_arrays(entries,refs,objs,c.noise_kernel(root,cfg['source_sha256'],snr or 50),view)
            for j in [j for j in jobs if j['view']==view and j['snr_db']==snr]:
                net=rt.model_for(ctx,j['model'],j['seed']);p=out/f"{j['analysis']}_{j['model']}_s{j['seed']}_{view}_{snr}.csv";means,cv,nr0=run_job(ctx,net,j,entries,pairs,raw,nr,ys,p);n[j['analysis']]+=nr0;summary.extend(summaries(means,j));
                if j['analysis']=='E1':
                    for fc,v in means.items():store[j['seed'],view,q.arm_at(j['model'],fc),fc]=v
                    curves.extend(dict(seed=j['seed'],model=j['model'],arm=q.arm_at(j['model'],1),**x) for x in cv)
                del net,means;ctx['fi'].device_ops.clear();gc.collect();ctx['torch'].cuda.empty_cache()
            del raw,nr
        c.need(dict(n)=={'E1':6760000,'M3':4080000},'E1_TOTAL_COUNTS')
        for seed in c.SEEDS:
            a={(arm,fc):v for (s,view,arm,fc),v in store.items() if s==seed and view=='noisy'};rr,st=c.claims(a,seed,'noisy');claimrows.extend(rr);claimstatus.append(st)
            # Clean view is intact only. T1 descriptive; no missing-fault claims.
            aa=store[seed,'clean','MSF',0];bb=store[seed,'clean','B2',0]
            for d in c.DOM:
                for m in c.MET:claimrows.append(dict(claim='T1',seed=seed,view='clean',domain=d,metric=m,fault_count=0,arm='MSF',comparator='B2',**c.paired(aa,bb,d,m),criterion='descriptive',criterion_met=None))
        c.cwrite(out/'summary.csv',summary);c.cwrite(out/'seed_mean_sd.csv',mean_sd(summary));c.cwrite(out/'T1_T4_paired.csv',claimrows);c.write(out/'claim_status.json',claimstatus);c.cwrite(out/'M4_electrode_curves.csv',curves)
        # M3 50 dB reused from E1 (not re-run), by model identity; fault alias reported explicitly.
        m3=[e for e in summary if e['analysis']=='M3' or (e['analysis']=='E1' and e['seed']==42 and e['view']=='noisy' and e['model'] in q.M3 and e['fault_count'] in (0,1))];c.need(len(m3)==64,'M3_SUMMARY_COUNT');c.cwrite(out/'M3_snr.csv',m3);rt.verify_snapshot(root,prior);rt.seal(root,out,dict(status='DONE',rows=dict(n),test_sessions=1,training=False,elapsed_seconds=time.perf_counter()-start,S2_decision='LIMITED_UNCHANGED',S3_decision='STOP_UNCHANGED'),'# FINAL E1 and M3/M4\nPrimary claims: seed42 noisy. All three seeds reported. No post-test tuning.');print('FINAL_E1=DONE\nSTOP_FOR_DIRECTOR')
    except BaseException as ex:
        rt.verify_snapshot(root,prior);rt.seal(root,out,dict(status='FAIL',error=repr(ex),retry_authorized=False),'# FINAL E1 interrupted; no automatic retry');raise
if __name__=='__main__':
    try:c.need(len(sys.argv)==3,'ROOT PREP');main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
    except Exception as e:print('FINAL_E1=FAIL '+repr(e)+'\nSTOP_FOR_DIRECTOR');raise

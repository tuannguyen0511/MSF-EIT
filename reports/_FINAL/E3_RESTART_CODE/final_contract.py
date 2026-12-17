"""Director R1--R7 preparation, exact frozen scientific primitives.
This module does not open simulation/test/real value arrays or start training.
"""
from __future__ import annotations
import csv, hashlib, math, re, time, zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import ep0_components as c
RULING='reports/DIRECTOR_RULING_FINAL_E_P0.md'
SPEC_SHA='c3dd64107b7103efc263c720bb0e20399bc49c6ab5db258f7f4ec61ebb1e832a'
# R2: no duplicate S=0 aliases. B0 is deterministic, computed once, no seed.
INTACT=('B0','B2','MSF','B2-FA','MSF-FA')
FAULT=('B0-rows','B2-zero','B2-FA','MSF-intact','MSF-FA')
M3=('B2','MSF','B2-FA','MSF-FA')

def key(e):return str(e['domain']),int(e['source_index']),str(e['case_id'])
def assert_trainval(train,val,test,seed,stage,*,expected=True):
    sets=[]
    for rr,split in ((train,'train'),(val,'val'),(test,'test')):
        k=[key(e) for e in rr];c.need(len(k)==len(set(k)) and all(e[0] in c.DOM and e[2]==f'{e[0]}_{e[1]:06d}' and 1<=e[1]<=100000 for e in k),'R1_BAD_ID')
        c.need(all((i%10<8 if split=='train' else i%10==8 if split=='val' else i%10==9) for _,i,_ in k),'R1_BAD_SPLIT')
        if split!='test':c.need(all(e['split']==split for e in rr),'R1_SPLIT_LABEL')
        sets.append(set(k))
    c.need(not any(sets[i]&sets[j] for i,j in ((0,1),(0,2),(1,2))),'R1_OVERLAP')
    if expected:c.need([len(x) for x in sets]==[160000,4000,20000],'R1_COUNTS')
    result=dict(seed=seed,stage=stage,train=len(sets[0]),val=len(sets[1]),test_metadata=len(sets[2]),train_intersect_test=0,val_intersect_test=0,train_intersect_val=0,loader_unchanged=True,selected_test_rows_cached_or_scored=False,sha256=[c.sha_bytes(('\n'.join(f'{d}|{p}|{i}' for d,p,i in sorted(x))+'\n').encode()) for x in sets]);print('R1_MEMBERSHIP='+__import__('json').dumps(result),flush=True);return result

def plan_e1():
    # Each job names model identity, input path under faults, and fault ids.
    # One job per distinct trained model and per view; B0 once.
    jobs=[]
    for seed in c.SEEDS:
        for model in ('B2','MSF','B2-FA','MSF-FA'):
            for view in ('noisy','clean'):
                jobs.append(dict(seed=seed,model=model,view=view,snr_db=50 if view=='noisy' else None,fault_counts=[0,1,2] if view=='noisy' else [0],analysis='E1'))
    for view in ('noisy','clean'):jobs.append(dict(seed=None,model='B0',view=view,snr_db=50 if view=='noisy' else None,fault_counts=[0,1,2] if view=='noisy' else [0],analysis='E1'))
    for snr in (40,60,70):
        for model in M3:jobs.append(dict(seed=42,model=model,view='noisy',snr_db=snr,fault_counts=[0,1],analysis='M3'))
    return jobs

def arm_at(model,fault_count):
    c.need(fault_count in (0,1,2),'FAULT_COUNT');c.need(model in ('B0',*M3),'MODEL')
    return {'B0':'B0-rows','B2':'B2-zero','MSF':'MSF-intact'}.get(model,model) if fault_count else model

def hf2_arm(model,fault_count):
    # Preserve locked HF2 forward/batch API. B2 and MSF intact aliases use the
    # no-fault path of the same frozen model, not a second learned model.
    return {'B0':'B0-rows','B2':'B2-zero','MSF':'MSF-intact'}.get(model,model)

def real_pairs(primary):
    pct=sorted({int(re.search(r'lymph_(\d+)pct_',e['case_id'])[1]) for e in primary if e['domain']=='lymph'})
    c.need(pct==[3,5,7,9],'LYMPH_CONCENTRATIONS');rr=[]
    for e in primary:
        if e['domain']=='lymph':
            p=int(re.search(r'lymph_(\d+)pct_',e['case_id'])[1]);ordinal=pct.index(p)+1;condition=f'{p}pct_a'
        else:ordinal=int(e['frame_index']);condition=e['case_id']
        seed=42+ordinal;fs=np.random.default_rng(seed).choice(np.arange(17,137),size=8,replace=False)
        for j,f in enumerate(fs):
            a,b=c.SETS[int(f)];rr.append(dict(domain=e['domain'],case_id=e['case_id'],condition=condition,ordinal=ordinal,seed=seed,draw=j,fault_id=int(f),electrode_a_0based=a,electrode_b_0based=b))
    audit_real_pairs(primary,rr);return rr

def audit_real_pairs(primary,rr):
    expect={(e['domain'],e['case_id']):e for e in primary};by=defaultdict(list);groups={}
    for r in rr:
        d,case=r['domain'],r['case_id'];k=(d,case);c.need(k in expect,'REAL_PAIR_CASE');e=expect[k];o=int(r['ordinal']);f=int(r['fault_id']);draw=int(r['draw']);cond=r['condition'];
        want=([3,5,7,9].index(int(re.search(r'lymph_(\d+)pct_',case)[1]))+1) if d=='lymph' else int(e['frame_index']);want_cond=f'{[3,5,7,9][want-1]}pct_a' if d=='lymph' else case
        c.need(o==want and cond==want_cond and int(r['seed'])==42+o and draw==len(by[k]) and 17<=f<137 and c.SETS[f]==(int(r['electrode_a_0based']),int(r['electrode_b_0based'])),'REAL_PAIR_ROW');by[k].append(f)
        if len(by[k])==8:
            x=tuple(by[k]);c.need(len(set(x))==8 and x==tuple(np.random.default_rng(42+o).choice(np.arange(17,137),size=8,replace=False)),'REAL_PAIR_RNG');g=(d,cond);c.need(g not in groups or groups[g]==x,'LYMPH_SHARED_PAIRS');groups[g]=x
    c.need(set(by)==set(expect) and all(len(v)==8 for v in by.values()),'REAL_PAIR_COMPLETE');return dict(by)

def real_support_dice(logits,gt,disk):
    """R3. Raw sigmoid > .5 on locked disk and GT. B0 -> None (NA)."""
    gt=np.asarray(gt,bool);disk=np.asarray(disk,bool);c.need(gt.shape==disk.shape==(64,64),'REAL_MASK_SHAPE');c.need(not np.any(gt&~disk),'GT_OUTSIDE_DISK')
    if logits is None:return None
    z=np.asarray(logits);c.need(z.shape==disk.shape and np.isfinite(z[disk]).all(),'REAL_SUPPORT_NONFINITE');
    # Exact FP32 torch sigmoid matches S2 support threshold convention (near 0 matters).
    import torch
    support=(torch.from_numpy(np.ascontiguousarray(z,dtype=np.float32)).sigmoid()>.5).numpy()&disk
    n=int(support.sum())+int(gt.sum());return 1. if n==0 else 2*int((support&gt).sum())/n

def npz_headers(path):
    """Read ZIP directory and NPY headers only. No array payload materialized."""
    result={}
    with zipfile.ZipFile(path) as z:
        names=z.namelist();c.need(len(names)==len(set(names)) and all(Path(n).name==n and n.endswith('.npy') for n in names),'HEADER_MEMBERS')
        for n in names:
            with z.open(n) as f:
                v=np.lib.format.read_magic(f)
                c.need(v in ((1,0),(2,0),(3,0)),'NPY_VERSION')
                if v==(1,0):shape,order,dtype=np.lib.format.read_array_header_1_0(f)
                elif v==(2,0):shape,order,dtype=np.lib.format.read_array_header_2_0(f)
                else:shape,order,dtype=np.lib.format._read_array_header(f,v)
                c.need(not dtype.hasobject,'HEADER_OBJECT');result[n[:-4]]=dict(shape=list(shape),dtype=str(dtype),fortran_order=bool(order))
    return result

def verify_real_headers(root,groups,documentary=True):
    rr=[]
    for domain,entries in groups.items():
        for e in entries:
            p=root/e['path'];c.need(p.is_file() and not p.is_symlink() and p.stat().st_size==e['bytes'],'REAL_STAT '+e['path']);h=npz_headers(p)
            for k in ('v_raw','v_ref','v_obj'):
                c.need(k in h and h[k]['shape']==[208] and np.dtype(h[k]['dtype']).kind=='f','REAL_208_HEADER '+e['path']+' '+k)
            required={'case_id','split','system_id'}|({'mask','meta','radius_m'} if domain=='deng' else {'mask_id','v_def'} if domain=='lymph' else set())
            c.need(required<=h.keys(),'REAL_REQUIRED_HEADER '+e['path']);
            if domain=='deng':c.need('gt_mask_64' not in h and h['mask']['shape'] in ([64,64],[3228],[1,64,64],[1,3228]),'DENG_MASK_HEADER')
            if domain=='lymph':c.need(h['mask_id']['shape']==[64,64],'LYMPH_MASK_HEADER')
            rr.append(dict(domain=domain,case_id=e['case_id'],path=e['path'],bytes=e['bytes'],primary=e['primary'],voltage_channels=208,electrode_count_documentary=16,protocol_documentary='adjacent16/208 as declared in 02_DacTa_DuLieu.md and G2b; channel ordering not re-measured',values_read=False,headers=h))
    c.need(len(rr)==171,'REAL_HEADER_COUNT');return rr

def latency(call,sync):
    q=c.latency_kernel(call,sync,warmup=50,iterations=200);x=np.asarray(q['raw_seconds']);a,b=np.quantile(x,[.25,.75]);q.update(q1_seconds=float(a),q3_seconds=float(b),iqr_seconds=float(b-a));return q

def epoch1_gate(stage,arm,metrics,ref,losses=()):
    """Director 2026-12-12: image parity band; mask is diagnostic only."""
    from decimal import Decimal
    expected={f'{d}_{v}' for d in c.DOM for v in (('clean','noisy') if stage=='S2' else ('0','1','2'))}
    c.need(stage in ('S2','S3') and set(metrics)==set(ref)==expected,'EPOCH1_SCOPE')
    rr=[]
    for k in sorted(metrics):
        a,b=metrics[k],ref[k]
        c.need(set(a)==set(b)==set(c.MET),'EPOCH1_METRIC_SCOPE')
        finite=all(math.isfinite(float(v)) for x in (a,b) for v in x.values())
        compare=stage=='S2' or not k.endswith('_2')
        gap=abs(Decimal(str(float(a['D_imgB'])))-Decimal(str(float(b['D_imgB'])))) if finite else None
        rr.append(dict(cell=k,D_imgB=float(a['D_imgB']),D_imgB_seed42=float(b['D_imgB']),D_mask=float(a['D_mask']),D_mask_seed42=float(b['D_mask']),abs_delta=float(gap) if gap is not None else None,compared=compare,passed=finite and (not compare or gap<=Decimal('.05'))))
    finite_losses=all(math.isfinite(float(v)) for v in losses)
    print('E3_EPOCH1_GATE='+__import__('json').dumps(dict(stage=stage,arm=arm,rows=rr,finite_losses=finite_losses)),flush=True)
    c.need(finite_losses and all(x['passed'] for x in rr),'E3_EPOCH1_DEVIATION_STOP_FOR_DIRECTOR');return rr

def epoch1_csv_finite(folder,arm,stage):
    stem=f'{arm}_epoch_01'
    for suffix,fields in (('_steps.csv',('total','image','bce','one_minus_softdice') if stage=='S2' else ('loss','image','bce','one_minus_softdice')),('_val.csv',c.MET)):
        with (folder/(stem+suffix)).open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f);c.need(set(fields)<=set(reader.fieldnames or []),'EPOCH1_CSV_FIELDS')
            count=0
            for row in reader:
                count+=1
                c.need(all(math.isfinite(float(row[k])) for k in fields),'EPOCH1_NONFINITE '+suffix+' row '+str(count))
            c.need(count==((1250 if stage=='S2' else 160000) if suffix=='_steps.csv' else (8000 if stage=='S2' else 100000)),'EPOCH1_CSV_COUNT')

def runtime_plan():
    # Observed S3 full times per 100000 rows, no new benchmark claims.
    seconds={'B0':231.2344714999199,'B2':204.29927970003337,'MSF':905.3178823003545,
             'B2-FA':6.641628499142826*40,'MSF-FA':21.797315200790763*40}
    jobs=plan_e1();costs=defaultdict(float);counts=defaultdict(int)
    for j in jobs:
        n=20000*sum((1,16,8)[i] for i in j['fault_counts']);counts[j['analysis']]+=n;costs[j['analysis']]+=n/100000*seconds[j['model']]/3600
    # Real E2 has no clean/noisy duplicate: actual recordings.
    n=124*25;realtime=n/100000*(seconds['B0']+3*sum(seconds[k] for k in M3))/3600
    e3=2*(79354.00248930044+41807.3398008002)/3600
    return dict(E3_hours=e3,E1_hours=costs['E1'],E1_records=counts['E1'],M3_additional_hours=costs['M3'],M3_additional_records=counts['M3'],E2_model_proxy_hours=realtime,E2_records=124*25*13,known_proxy_total_hours=e3+costs['E1']+costs['M3']+realtime,additional_E2_ROI_M1_M2_bootstrap_IO='NOT_MEASURED',basis='seed42 S2/S3 elapsed; S3 fixed eval and FA smoke throughput scaled by exact new grid; GPU-only proxy; does not bound total runtime')

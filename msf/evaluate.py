#!/usr/bin/env python3
"""P1 L2 simulated F2 VAL localization with the project's P1.6 roi_metrics.

No test/twin/Deng/KIT4/lymph inputs. No train/seed/ablation, no official lock.
Each object is identified by id64; IDs 1–5 are objects; ID9 is excluded. Decoys are +180
rotations, discarded when overlap with any GT or bone exceeds 4 percent.
"""
from __future__ import annotations
import argparse,csv,hashlib,inspect,json,math,sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from msf.lock import CK,need,sha,verify_approved
from msf.roi_sim_adapter import roi_geometry_sim,make_decoys_sim,OBJECT_IDS

METHODS=('B0','B2','B3','MSF')


def vals(rows,method,group,level):
    return [r for r in rows if r['method']==method and r['stratum_'+group]==level]

def group_radius(r):return '<2px' if r<2 else ('2-4px' if r<=4 else '>4px')
def group_rho(r):return '<0.5R' if r<0.5 else ('0.5-0.8R' if r<=0.8 else '>0.8R')

def summarize(rows):
    levels={'radius':['<2px','2-4px','>4px'],
            'rho':['<0.5R','0.5-0.8R','>0.8R'],
            'contrast':['T1','T2','T3']}
    out=[]
    for group,labs in levels.items():
        for level in labs:
            for name in METHODS:
                a=vals(rows,name,group,level)
                h=[float(v['hit']) for v in a]
                pe=[float(v['pe_mm']) for v in a if math.isfinite(float(v['pe_mm']))]
                cnr=[abs(float(v['cnr_signed'])) for v in a if math.isfinite(float(v['cnr_signed']))]
                dec=[float(v['decoy_hit']) for v in a if math.isfinite(float(v['decoy_hit']))]
                out.append(dict(group=group,level=level,method=name,n=len(a),
                                hit_pct=100*float(np.mean(h)) if h else float('nan'),
                                pe_mm=float(np.mean(pe)) if pe else float('nan'),
                                abs_cnr=float(np.mean(cnr)) if cnr else float('nan'),
                                decoy_n=len(dec),decoy_hit_pct=100*float(np.mean(dec)) if dec else float('nan')))
    return out


def read_img(root,method,index,case_id,mask,output_namespace):
    name=root/'results'/output_namespace/method/f'val_{index:05d}.npy'
    proof=name.with_suffix('.proof.json')
    need(name.is_file() and proof.is_file(),'IMAGE_PROOF_MISSING_'+method+'_'+str(index))
    j=json.loads(proof.read_text(encoding='utf-8'))
    need(j.get('source_domain')=='F2' and j.get('split')=='val' and
         j.get('method')==method and j.get('sample_index')==index and
         str(j.get('case_id'))==case_id and j.get('output_sha256')==sha(name),
         'PROOF_INVALID_'+method+'_'+str(index))
    a=np.load(name,allow_pickle=False)
    need(a.shape==(64,64) and a.dtype==np.float32,'IMAGE_SHAPE_DTYPE')
    need(np.isfinite(a[mask]).all() and np.isnan(a[~mask]).all(),'NAN_DISK_INVALID')
    return a


def run(root,limit,probe):
    from msf import metrics as m,data as d
    verify_approved(root)
    need(1<=limit<=10000,'INVALID_COUNT')
    need(probe or limit==10000,'FULL_L2_REQUIRES_10000')
    output_namespace=('P1_STAGE0_F2_VAL' if probe else 'P1_STAGE0_F2_VAL_FULL_10000')
    need(callable(m.roi_metrics),'P16_ROI_METRICS_ABSENT')
    need(hasattr(m,'make_decoys_sim') and callable(m.make_decoys_sim),'P16_DECOY_EXPORT_MISSING')
    need(inspect.signature(m.roi_metrics).parameters['cavity'].name=='cavity',
         'P16_ROI_INTERFACE_CHANGED')
    scaler=d.load_scaler(root,'C50')
    f2=d.SimShards(root,pool='F2',split='val',scaler=scaler,seed=42,noise=True)
    need(len(f2)==10000,'F2_VAL_LENGTH_CHANGED')
    f2.set_epoch(0)
    mask=d.disk_mask(root)
    raw=[];objects=[];fallbacks=0;decoy_excluded=0;missing_ids=0;zero_contrast=0
    for i in range(limit):
        s=f2[i]
        need(s['meta']['system_id']=='F2' and s['meta']['has_id64'],'F2_ID64_UNAVAILABLE_'+str(i))
        ids=np.zeros((64,64),np.uint8);ids[mask]=s['id64']
        truth=np.full((64,64),np.nan,np.float32);truth[mask]=s['y']
        geometry,decoys,diag=roi_geometry_sim(ids,mask)
        # Verify stable exported make_decoys_sim returns the same object masks.
        exported=m.make_decoys_sim(ids,mask)
        need(set(exported)==set(decoys) and all((decoys[k] is None and exported[k] is None)
             or (decoys[k] is not None and exported[k] is not None and np.array_equal(decoys[k],exported[k]))
             for k in decoys),'DECOY_EXPORT_MISMATCH')
        fallbacks+=diag['fallbacks']
        if not decoys:missing_ids+=1;continue
        images={name:read_img(root,name,i,str(s['meta']['case_id']),mask,output_namespace) for name in METHODS}
        for k in sorted(decoys):
            g=ids==k;area=int(np.count_nonzero(g));need(area>0,'EMPTY_GT')
            y,x=np.where(g)
            radius=math.sqrt(area/math.pi)
            rho=math.hypot(float(x.mean())-31.5,float(y.mean())-31.5)/32.0
            amplitude=float(np.mean(np.abs(truth[g])))
            sign=float(np.sign(np.mean(truth[g])))
            need(sign in (-1.,0.,1.) and math.isfinite(amplitude),'INVALID_OBJECT_CONTRAST')
            # Apply file 07 §3 literally. sign(0) = 0; such id64-labelled
            # objects remain in the denominator, with undefined CNR/PE and Hit=0.
            # Never delete or re-label zero-contrast objects.
            if sign==0.:zero_contrast+=1
            objects.append((i,k,amplitude))
            if decoys[k] is None:decoy_excluded+=1
            for method,img in images.items():
                adjusted=img*sign  # File 07 §3: score each signed inclusion as positive
                metric=m.roi_metrics(adjusted,geometry,k,decoy=False)
                if decoys[k] is not None:
                    dmetric=m.roi_metrics(adjusted,geometry,k,decoy=True)
                    hit_d=float(bool(dmetric['hit']))
                else:hit_d=float('nan')
                raw.append(dict(sample_index=i,case_id=str(s['meta']['case_id']),id64=k,
                                method=method,radius_px=radius,rho_over_R=rho,
                                contrast_abs_L=amplitude,stratum_radius=group_radius(radius),
                                stratum_rho=group_rho(rho),stratum_contrast='',
                                hit=int(bool(metric['hit'])),pe_mm=float(metric['pe_mm']),
                                cnr_signed=float(metric['cnr']),decoy_hit=hit_d))
        if (i+1)%250==0 or i+1==limit:
            print(f'P1_L2_PROGRESS={i+1}/{limit} objects={len(objects)} zero_contrast={zero_contrast}',flush=True)
    need(bool(objects),'NO_OBJECTS_FOR_LOCALIZATION')
    unique_objs={(i,k):v for i,k,v in objects}
    need(len(unique_objs)==len(objects),'DUPLICATE_OBJECT_ID')
    q1,q2=np.quantile(np.fromiter(unique_objs.values(),float),[1/3,2/3],method='linear')
    for row in raw:
        v=row['contrast_abs_L']
        row['stratum_contrast']='T1' if v<=q1 else ('T2' if v<=q2 else 'T3')
    stats=summarize(raw)
    guard=[]
    for group,level in (('radius','<2px'),('rho','>0.8R')):
        dct={a['method']:a for a in stats if a['group']==group and a['level']==level}
        for baseline in ('B0','B2'):
            a,b=dct['MSF'],dct[baseline]
            if not a['n'] or not b['n']:
                guard.append(dict(group=group,level=level,baseline=baseline,
                                  delta_pp=float('nan'),decision='UNDETERMINED_EMPTY_STRATUM'))
                continue
            need(a['n']==b['n'],'PAIRED_OBJECT_GROUP_MISMATCH')
            delta=float(a['hit_pct']-b['hit_pct'])
            guard.append(dict(group=group,level=level,baseline=baseline,delta_pp=delta,
                              decision='DIRECTOR_STOP' if delta < -5 else 'NO_STOP_TRIGGER'))
    if probe:
        print(f'P1_L2_VAL_PROBE_PASS samples={limit} objects={len(objects)} zero_contrast={zero_contrast} '
              f'fallback_bg={fallbacks} decoy_excluded={decoy_excluded} no_ids_cases={missing_ids}',flush=True)
        return
    report=root/'reports/P1_L2_val_localization.md'
    csvfile=root/'reports/P1_L2_val_localization_objects.csv'
    need(not report.exists() and not csvfile.exists(),'EXISTING_REPORT_NO_OVERWRITE')
    report.parent.mkdir(exist_ok=True)
    with csvfile.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(raw[0]))
        w.writeheader();w.writerows(raw)
    def fmt(v):return 'N/A' if not math.isfinite(float(v)) else f'{float(v):.6f}'
    lines=['# P1_L2_val_localization | F2 simulated VAL only','',
           'Execution provenance: derived from fixed 50 dB F2 validation noise; no real/test/twin data accessed.','',
           f'- Output namespace: `results/{output_namespace}` (separate from the 16-case run-check).',
           f'- Cases examined: {limit}. Objects scored: {len(objects)}. Empty-id64 cases: {missing_ids}.',
           f'- Zero-contrast id64 objects (mean L = 0, retained in all denominators): {zero_contrast}. sign(0)=0 per file 07 §3, so Hit=0 and PE/CNR may be undefined.',
           f'- Local/background fallback uses file 07 §4.1: {fallbacks}; decoys rejected (>4% overlap): {decoy_excluded}.',
           '- Label schema observed in F2 VAL: object IDs 1–5; central exclusion ID 9. Any unexpected ID causes fail-closed.',
           '- ROI scoring: `msf.metrics.roi_metrics` (unchanged P1.6 metric core), with `roi_geometry_sim` adapter.',
           f'- `msf/metrics.py` SHA256: `{sha(Path(inspect.getfile(m)))}`.',
           f'- `msf/roi_sim_adapter.py` SHA256: `{sha(Path(inspect.getfile(roi_geometry_sim)))}`.',
           f'- Object-level CSV SHA256: `{sha(csvfile)}`.',
           f'- Contrast tertile q1 = {q1:.9g}, q2 = {q2:.9g} (object units).','',
           '## Grouped localization','',
           '| Group | Stratum | Method | n objects | Hit (%) | PE (mm) | mean |CNR| | decoy n | decoy Hit (%) |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for s in stats:
        lines.append('| '+' | '.join(str(s[k]) if k in ('group','level','method','n','decoy_n') else fmt(s[k])
                   for k in ('group','level','method','n','hit_pct','pe_mm','abs_cnr','decoy_n','decoy_hit_pct'))+' |')
    lines+=['','## Predeclared G1 safety check: 5 percentage points','',
            '| Stratum | Comparator | MSF minus comparator (pp) | Outcome |',
            '|---|---|---:|---|']
    for r in guard:
        lines.append(f"| {r['group']}:{r['level']} | {r['baseline']} | {fmt(r['delta_pp'])} | {r['decision']} |")
    danger=any(r['decision']!='NO_STOP_TRIGGER' for r in guard)
    lines+=['','**G1 status:** '+('DIRECTOR_REVIEW_REQUIRED' if danger else 'NO_STOP_TRIGGER')+'.',
            'No training performed. This report does not authorize P1.8 or GO.','']
    report.write_text('\n'.join(lines),encoding='utf-8')
    print('P1_L2_REPORT_WRITTEN='+str(report)+' SHA256='+sha(report),flush=True)
    if danger:
        print('DIRECTOR_STOP=L2_G1_FAILED_OR_UNDETERMINED',flush=True)
        raise RuntimeError('P1_L2_DIRECTOR_STOP_PREDECLARED_G1')
    print('P1_L2_G1_NO_STOP_TRIGGER=PASS; STAGE1_REQUIRES_SEPARATE_GATE',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True)
    p.add_argument('--domain',choices=('F2-val',),required=True)
    p.add_argument('--count',type=int,default=10000)
    p.add_argument('--probe',action='store_true')
    a=p.parse_args();root=Path(a.root).resolve();sys.path.insert(0,str(root))
    run(root,a.count,a.probe)

if __name__=='__main__':
    try:main()
    except Exception as e:
        import traceback
        print('P1_STAGE0_EVALUATE_FAIL='+repr(e),flush=True)
        traceback.print_exc();sys.exit(2)

# [P1_STAGE0_DIRECTOR_2911_SCHEMA_ONLY]
# Technical mask-interface smoke for 20 E4 twin-fd cases and five E2 Deng scenes. Real Deng key `mask` verified in 79 individual NPZ, 5 sampled.
# No metric calculation, no G2/G3 evaluation, no result image or gate writes.
# Existing F2-val run, CLI, ROI metric definitions are unchanged.
def stage0_schema_mask(z, domain, row_index, rows_total, disk_mask):
    import numpy as _np
    if domain not in ('twin','deng'):
        raise RuntimeError('STAGE0_MASK_UNAUTHORIZED_DOMAIN')
    key = 'mask_id' if domain == 'twin' else 'mask'
    # The real Deng NPZ schema verified on PC has `mask`, uint8 [64,64].
    # Never silently choose between two possible ground-truth labels.
    if domain == 'deng' and 'gt_mask_64' in z.files:
        raise RuntimeError('STAGE0_DENG_MULTIPLE_GT_KEYS_REQUIRE_REVIEW')
    if key not in z.files:
        raise RuntimeError('STAGE0_MASK_KEY_MISSING_' + key)
    a = _np.asarray(z[key])
    n = int(rows_total)
    i = int(row_index)
    if not (1 <= n and 0 <= i < n):
        raise RuntimeError('STAGE0_MASK_ROW_RANGE')
    if a.shape == (n,64,64):
        m = a[i]
    elif n == 1 and a.shape == (64,64):
        m = a
    elif a.shape == (n,3228):
        m = _np.zeros((64,64), dtype=a.dtype)
        m[_np.asarray(disk_mask,dtype=bool)] = a[i]
    elif n == 1 and a.shape == (3228,):
        m = _np.zeros((64,64), dtype=a.dtype)
        m[_np.asarray(disk_mask,dtype=bool)] = a
    else:
        raise RuntimeError('STAGE0_MASK_UNSUPPORTED_SHAPE_' + key + '_' + str(a.shape))
    if not _np.issubdtype(m.dtype,_np.number) and m.dtype != _np.dtype(bool):
        raise RuntimeError('STAGE0_MASK_NONNUMERIC')
    if not _np.isfinite(m).all():
        raise RuntimeError('STAGE0_MASK_NONFINITE')
    if domain == 'twin':
        if not _np.issubdtype(m.dtype,_np.integer) or _np.any(m < 0):
            raise RuntimeError('STAGE0_TWIN_MASK_ID_INVALID')
        out = _np.array(m,copy=True)
    else:
        if m.dtype != _np.dtype('uint8'):
            raise RuntimeError('STAGE0_DENG_MASK_NOT_UINT8')
        if not set(_np.unique(m).tolist()).issubset({0,1,255}):
            raise RuntimeError('STAGE0_DENG_GT_MASK_NOT_BINARY')
        # Deng mask orientation: identity, per protocol 02.
        out = m.astype(bool,copy=True)
    if out.shape != (64,64) or not bool(_np.any(out)):
        raise RuntimeError('STAGE0_MASK_EMPTY_OR_BAD_SHAPE')
    return out

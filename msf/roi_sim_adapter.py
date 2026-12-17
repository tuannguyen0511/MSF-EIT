#!/usr/bin/env python3
"""F2 id64 ROI geometry adapter for the existing P1.6 metric equations.

The frozen implementation in msf.metrics.roi_metrics is not replaced. For F2,
this module constructs that function's Geometry argument from id64 masks.
Validated F2 VAL label convention: ID 9 is central exclusion; IDs 1–5 are inclusions.
The generator-label provenance is not proven by id64 alone; fail on any other labels.
Unrecognized labels fail closed. Decoys rotate +180 degrees about the 64^2
image centre; >4% overlap with any true target or bone rejects the decoy.
"""
from __future__ import annotations
import math
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np

OBJECT_IDS=(1,2,3,4,5)
BONE_ID=9
SIDE=64
STEP=2.0/SIDE
R_MM=45.0


def need(ok, message):
    if not ok:raise RuntimeError('P1_SIM_ROI_BLOCKED_'+message)


def axes():
    t=(np.arange(SIDE,dtype=np.float64)-(SIDE-1)/2)*STEP
    return np.meshgrid(t,t[::-1])


def make_decoys_sim(id64, disk=None):
    """Dict[object ID -> rotated mask or None]. Does not invent GT masks."""
    a=np.asarray(id64)
    need(a.shape==(SIDE,SIDE) and np.issubdtype(a.dtype,np.integer),'ID64_SHAPE_DTYPE')
    need(set(np.unique(a).tolist()).issubset({0,1,2,3,4,5,9}),'UNKNOWN_OBJECT_LABEL')
    if disk is None:
        x,y=axes();disk=x*x+y*y<=1.
    disk=np.asarray(disk,dtype=bool)
    need(disk.shape==(SIDE,SIDE) and int(disk.sum())==3228,'DISK_INVALID')
    need(not np.any(a[~disk]!=0),'OBJECT_OUTSIDE_DISK')
    excluded=(a!=0)
    out={}
    for k in OBJECT_IDS:
        truth=a==k
        if not np.any(truth):continue
        flipped=np.flip(truth,axis=(0,1))
        total=int(np.count_nonzero(flipped))
        need(total>0,'EMPTY_DECOY')
        overlap=int(np.count_nonzero(flipped & excluded))
        out[k]=None if overlap/total>0.04 else flipped
    return out


def roi_geometry_sim(id64, disk=None):
    """Return (msf.metrics.Geometry, decoys, diagnostics) for each F2 ID."""
    from msf import metrics as original
    a=np.asarray(id64)
    x,y=axes()
    d=(x*x+y*y)<=1. if disk is None else np.asarray(disk,dtype=bool)
    need(d.shape==(SIDE,SIDE) and int(d.sum())==3228,'DISK_INVALID')
    decoys=make_decoys_sim(a,d)
    exclusions=(a!=0)
    bone=(a==BONE_ID)
    bg_global=d & (~exclusions)
    need(np.count_nonzero(bg_global)>=2,'GLOBAL_BACKGROUND_EMPTY')
    targets={};fallbacks=0
    for k, dec_mask in decoys.items():
        gt=(a==k)
        cx=float(np.mean(x[gt]));cy=float(np.mean(y[gt]))
        req=math.sqrt(int(gt.sum())*STEP*STEP/math.pi)
        roi=d & ((x-cx)**2+(y-cy)**2 <= (1.5*req)**2)
        valid=roi & ~bone
        bg=roi & ~exclusions
        if np.count_nonzero(bg)<2:
            bg=bg_global.copy();fallbacks+=1
        need(np.any(valid),'EMPTY_PEAK_ELIGIBLE_'+str(k))
        part=dict(center=(cx,cy),r_eq=req,roi_radius=1.5*req,gt=gt,
                  roi=roi,bg=bg,valid=valid)
        if dec_mask is not None:
            dcx=-cx;dcy=-cy
            roi_d=d & ((x-dcx)**2+(y-dcy)**2 <= (1.5*req)**2)
            valid_d=roi_d & ~exclusions
            target_d=valid_d & dec_mask
            bg_d=valid_d & ~dec_mask
            if np.count_nonzero(bg_d)<2:
                bg_d=bg_global.copy();fallbacks+=1
            if not np.any(target_d) or not np.any(valid_d):
                dec_mask=None
            else:
                part.update(decoy_center=(dcx,dcy),decoy_roi=roi_d,
                            decoy_gt=dec_mask,decoy_valid=valid_d,
                            decoy_bg=bg_d,decoy_target=target_d)
        targets[k]=part
        decoys[k]=dec_mask
    return original.Geometry(mask=a.astype(np.uint8),disk=d,x=x,y=y,target=targets),decoys,{'fallbacks':fallbacks,'objects':len(targets)}


def selftest():
    from msf import metrics as m
    x,y=axes();disk=(x*x+y*y<=1.)
    ids=np.zeros((SIDE,SIDE),np.uint8)
    for k,(xc,yc) in enumerate(((.5,.5),(.55,-.15),(-.2,.5),(-.55,.3),(.15,-.6)),1):
        ids[((x-xc)**2+(y-yc)**2<=.11**2)&disk]=k
    ids[(x*x+y*y<=.15**2)&disk]=9
    g,ds,info=roi_geometry_sim(ids,disk)
    need(set(ds)=={1,2,3,4,5} and 9 not in ds,'F2_LABEL_5_OR_9_MISCLASSIFIED')
    need(np.all(~g.target[5]['gt'] | (ids==5)),'ID5_GT_INVALID')
    try:
        wrong=ids.copy();wrong[np.flatnonzero(disk)[0]//SIDE, np.flatnonzero(disk)[0]%SIDE]=8
        make_decoys_sim(wrong,disk)
    except RuntimeError as ex:
        need('UNKNOWN_OBJECT_LABEL' in str(ex),'UNRECOGNIZED_LABEL_FAIL_CLOSED')
    else:need(False,'UNRECOGNIZED_LABEL_ACCEPTED')
    img=np.where(disk,(x*.01+y*.015),np.nan).astype('float64')
    img[ids==1]+=1.0
    a=m.roi_metrics(img,g,1)
    b=m.roi_metrics(-img,g,1)
    need(a['hit'] and a['cnr']>0 and b['cnr']<0,'ROI_SIGN_OR_HIT')
    need(abs(a['abs_cnr']-b['abs_cnr'])<1e-10,'SIGN_ABS_CNR')
    need(ds[1] is not None and np.array_equal(ds[1],np.flip(ids==1,(0,1))),'DECOY_NOT_180')
    # Verify algebra against source P1.6 function on an identical explicit Geometry.
    orig=m.evaluate_roi(img,g,1)
    need(a==orig,'ROI_METRICS_DIFFER_FROM_EXISTING_CORE')
    print('P1_SIM_ROI_SELFTEST_PASS source_roi_metrics=YES 180_DEG_DECOY=YES signed_CNR=YES label_5_target=YES label_9_exclusion=YES unknown_label_failclosed=YES')

if __name__=='__main__':selftest()

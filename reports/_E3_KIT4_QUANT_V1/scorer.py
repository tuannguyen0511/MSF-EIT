import numpy as np
import math, hashlib, json, csv, io
from pathlib import Path
METHODS=("B0","B1","B2","B3","MSF")
IMG_DIR="results/P1_STAGE1_G3_V1"
def need(check, code):
    if not check:
        raise RuntimeError('P1_G3_STOP_'+str(code))

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def canon(root, rel):
    need(isinstance(rel,str) and rel and not Path(rel).is_absolute() and '..' not in Path(rel).parts, 'BAD_RELPATH')
    p=root/rel
    need(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root),'MISSING_OR_SYMLINK_'+rel)
    return p

def scalar(a):
    a=np.asarray(a)
    need(a.size==1,'SCALAR_EXPECTED')
    x=a.item()
    return x.decode('utf-8') if isinstance(x,bytes) else str(x)

def read_image(root,method,cid,disk):
    need(method in METHODS,'METHOD_DENIED')
    p=canon(root,f'{IMG_DIR}/{method}/{cid}.npy')
    proof=canon(root,f'{IMG_DIR}/{method}/{cid}.npy.proof.json')
    info=json.loads(proof.read_text(encoding='utf-8'))
    need(info.get('output_sha256')==sha(p) and info.get('method')==method and info.get('case_id')==cid,
         'OUTPUT_PROOF_'+method+'_'+cid)
    pic=np.load(p,allow_pickle=False)
    need(pic.shape==(64,64) and pic.dtype==np.float32,'IMAGE_SHAPE_'+method+'_'+cid)
    need(bool(np.isfinite(pic[disk]).all()) and bool(np.isnan(pic[~disk]).all()),
         'IMAGE_NAN_MASK_'+method+'_'+cid)
    return pic

def halfmax(image,disk):
    vals=np.abs(image[disk].astype(np.float64))
    need(len(vals)==3228 and np.isfinite(vals).all(),'IMAGE_VALUES_NONFINITE')
    peak=float(np.max(vals))
    out=np.zeros((64,64),dtype=bool)
    out[disk]=vals>0.5*peak
    # If the entire reconstruction is zero, the locked strict > 0 threshold
    # produces an empty mask. Never substitute a different threshold.
    return out,peak

def pearson_ssim(image,mask,disk):
    """Wang SSIM (11x11 Gaussian sigma 1.5, C1=.01^2, C2=.03^2)."""
    from scipy.ndimage import convolve
    x=np.zeros((64,64),dtype=np.float64)
    ab=np.abs(np.asarray(image,dtype=np.float64)[disk]);peak=float(np.max(ab))
    if peak==0:return None
    need(math.isfinite(peak),'SSIM_IMAGE_PEAK')
    x[disk]=ab/peak
    y=np.zeros((64,64),dtype=np.float64)
    y[disk]=mask[disk].astype(np.float64)
    a=np.arange(-5,6,dtype=np.float64);w=np.exp(-(a*a)/(2*1.5**2));w/=w.sum()
    kernel=np.outer(w,w)
    ux=convolve(x,kernel,mode='reflect');uy=convolve(y,kernel,mode='reflect')
    vxx=convolve(x*x,kernel,mode='reflect')-ux*ux
    vyy=convolve(y*y,kernel,mode='reflect')-uy*uy
    vxy=convolve(x*y,kernel,mode='reflect')-ux*uy
    c1=0.01**2;c2=0.03**2
    den=(ux*ux+uy*uy+c1)*(vxx+vyy+c2)
    need(np.isfinite(den).all() and np.all(den>0),'SSIM_DEN')
    s=((2*ux*uy+c1)*(2*vxy+c2))/den
    val=float(np.mean(s[5:-5,5:-5]))
    need(math.isfinite(val),'SSIM_NONFINITE')
    return val

def surface_hd95(pred,gt,radius_mm):
    from scipy.ndimage import binary_erosion, distance_transform_edt
    if not pred.any() or not gt.any():return None
    s=np.ones((3,3),dtype=bool)
    a=pred & ~binary_erosion(pred,structure=s,border_value=0)
    b=gt & ~binary_erosion(gt,structure=s,border_value=0)
    if not (a.any() and b.any()):return None
    da=distance_transform_edt(~b)[a]
    db=distance_transform_edt(~a)[b]
    return float(np.percentile(np.r_[da,db],95))*(2*radius_mm/64.0)

def position_error(pred,gt,radius_mm):
    """One-to-one nearest component assignment; report unmatched GT as misses."""
    from scipy.ndimage import label
    from scipy.optimize import linear_sum_assignment
    structure=np.ones((3,3),dtype=np.uint8)
    pg,npred=label(pred,structure=structure)
    gg,ngt=label(gt,structure=structure)
    need(ngt>=1,'GT_NO_COMPONENTS')
    if npred==0:return None,ngt,npred,0
    gtcenter=[];predcenter=[]
    for k in range(1,ngt+1):gtcenter.append(np.argwhere(gg==k).mean(axis=0))
    for k in range(1,npred+1):predcenter.append(np.argwhere(pg==k).mean(axis=0))
    dist=np.linalg.norm(np.asarray(gtcenter)[:,None,:]-np.asarray(predcenter)[None,:,:],axis=-1)
    gind,pind=linear_sum_assignment(dist)
    avg=float(np.mean(dist[gind,pind]))*(2*radius_mm/64.0)
    return avg,ngt,npred,ngt-len(gind)

def evaluate_scene(image,gt,disk,radius_mm):
    pred,peak=halfmax(image,disk)
    inter=int(np.logical_and(pred,gt).sum());a=int(pred.sum());b=int(gt.sum())
    need(b>0,'EMPTY_GT')
    pe,ngt,npred,miss=position_error(pred,gt,radius_mm)
    return {'dice':2*inter/(a+b),'iou':inter/(a+b-inter),'ar':a/b,
            'pe_mm':pe,'pe_pct_R':None if pe is None else pe/radius_mm*100,
            'hd95_mm':surface_hd95(pred,gt,radius_mm),'ssim_image_mask':pearson_ssim(image,gt,disk),
            'gt_objects':ngt,'pred_components':npred,'missed_objects':miss,
            'pred_pixels':a,'gt_pixels':b,'peak_abs':peak}

def paired_bootstrap(df,metric):
    """Use same 10,000 resamples of 79 paired scenes for each baseline."""
    methods={m:{x['case_id']:float(x[metric]) for x in df if x['method']==m} for m in METHODS}
    ids=[f'deng_{i:02d}' for i in range(1,80)]
    need(all(set(methods[m])==set(ids) for m in METHODS),'BOOTSTRAP_CASE_PAIRING')
    rng=np.random.default_rng(42)
    idx=rng.integers(0,79,size=(10000,79))
    out={}
    for b in METHODS:
        if b=='MSF':continue
        dif=np.asarray([methods['MSF'][i]-methods[b][i] for i in ids],dtype=np.float64)
        vals=dif[idx].mean(axis=1)
        lo,hi=np.quantile(vals,[.025,.975])
        out[b]={'delta':float(dif.mean()),'lower95':float(lo),'upper95':float(hi),
                'n':79,'bootstrap_reps':10000,'seed':42}
    return out

def mean_valid(rows,key):
    vals=[x[key] for x in rows if x[key] is not None and math.isfinite(float(x[key]))]
    return (None,0) if not vals else (float(np.mean(vals)),len(vals))

def csv_text(rows):
    keys=['case_id','source','source_sha256','material_group','method','dice','iou','ar','pe_mm','pe_pct_R',
          'hd95_mm','ssim_image_mask','gt_objects','pred_components','missed_objects','pred_pixels',
          'gt_pixels','excluded_gt_outside_disk_pixels','peak_abs','radius_mm','image_sha256']
    output=io.StringIO(newline='')
    writer=csv.DictWriter(output,fieldnames=keys,lineterminator='\n')
    writer.writeheader()
    for r in rows:
        writer.writerow({k:('' if r.get(k) is None else r[k]) for k in keys})
    return output.getvalue()

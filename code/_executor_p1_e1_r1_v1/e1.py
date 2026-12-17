"""E1 seed42 simulated test only. Frozen training-forward and ROI functions reused."""
from __future__ import annotations
import csv, json, math, os, platform, re, shutil, sys, tempfile, time, subprocess
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, label
from scipy.optimize import linear_sum_assignment
from common import *

SCENE_FIELDS=['domain','case_id','source_index','source_path','source_sha256','method','image_source','image_sha256','image_sha_type','B0_existing_max_abs_diff','alpha_ls','rie','icc','ssim','psnr_db','mse','dice','iou','ar','pe_pct_R','pe_mm_nominal_R45','gt_components','pred_components','missed_objects','matched_components','pred_pixels','gt_pixels']
OBJECT_FIELDS=['domain','case_id','source_index','source_sha256','object_id','method','inc_k','contrast_abs_k_minus_1','inc_L_value','mean_L_in_GT','sign_applied','radius_px','rho_over_R','bone_present','stratum_size','stratum_rho','stratum_bone','hit','pe_pct_R','pe_mm_nominal_R45','cnr_signed','abs_cnr','decoy_valid','decoy_hit','decoy_cnr_signed','decoy_abs_cnr','decoy_pe_pct_R','background_pixels']
COMP_FIELDS=['domain','case_id','method','gt_component','pred_component','pe_pct_R','pe_mm_nominal_R45','missed']


def image_check(img,disk):
    need(img.shape==(64,64) and np.issubdtype(img.dtype,np.floating),'IMAGE_SCHEMA')
    need(np.isfinite(img[disk]).all() and np.isnan(img[~disk]).all(),'IMAGE_DISK_SUPPORT')


def ssim_wang(x,y,disk,span):
    if span<=0:return math.nan
    # Gaussian population moments, exactly 11x11 support (radius=5, sigma=1.5).
    # As §4.3 specifies, both images are zero outside the disk and only disk
    # centers with a complete 11x11 image window contribute to the scalar.
    def smooth(a):return gaussian_filter(a,1.5,mode='reflect',truncate=3.5)
    ux,uy=smooth(x),smooth(y)
    vx=smooth(x*x)-ux*ux;vy=smooth(y*y)-uy*uy;vxy=smooth(x*y)-ux*uy
    c1=(.01*span)**2;c2=(.03*span)**2
    den=(ux*ux+uy*uy+c1)*(vx+vy+c2)
    centers=disk.copy();centers[:5]=False;centers[-5:]=False;centers[:,:5]=False;centers[:,-5:]=False
    need(np.isfinite(den[centers]).all() and (den[centers]>0).all(),'SSIM_DENOMINATOR')
    return float(np.mean(((2*ux*uy+c1)*(2*vxy+c2))[centers]/den[centers]))


def continuous(pic,truth,disk,method):
    x=pic[disk].astype(np.float64);y=truth[disk].astype(np.float64)
    den=float(np.dot(x,x));alpha=(float(np.dot(x,y))/den if den>0 else math.nan) if method in ('B0','B1') else 1.
    icc=float(np.corrcoef(x,y)[0,1]) if np.std(x)>0 and np.std(y)>0 else math.nan
    # If GN has zero energy, scaling is undefined. Do not invent alpha;
    # zero reconstruction remains zero (all finite alpha give same image).
    xx=x*alpha if np.isfinite(alpha) else x.copy()
    mse=float(np.mean((xx-y)**2));yn=float(np.linalg.norm(y));span=float(np.max(y)-np.min(y))
    a=np.zeros((64,64),np.float64);b=a.copy();a[disk]=xx;b[disk]=y
    return dict(alpha_ls=alpha,rie=float(np.linalg.norm(xx-y)/yn) if yn>0 else math.nan,
                icc=icc,ssim=ssim_wang(a,b,disk,span),psnr_db=(math.inf if mse==0 else 10*math.log10(span**2/mse)) if span>0 else math.nan,mse=mse)


def segmentation(pic,truth,disk):
    # Strict half-max; no fitting, polarity or threshold adjustment.
    pred=np.zeros((64,64),bool);v=np.abs(pic[disk].astype(np.float64));pred[disk]=v>.5*float(v.max())
    gt=np.zeros_like(pred);gt[disk]=np.abs(truth[disk])>.05
    a,b=int(pred.sum()),int(gt.sum());i=int(np.count_nonzero(pred & gt))
    # Same 8-neighbour / minimum total distance one-to-one component assignment
    # as the verified historical G3 scorer. Preserve misses and component audit.
    pg,npred=label(pred,structure=np.ones((3,3),np.uint8));gg,ngt=label(gt,structure=np.ones((3,3),np.uint8))
    records=[];distances=[];matched={}
    if npred and ngt:
        gc=np.asarray([np.argwhere(gg==k).mean(0) for k in range(1,ngt+1)])
        pc=np.asarray([np.argwhere(pg==k).mean(0) for k in range(1,npred+1)])
        dist=np.linalg.norm(gc[:,None,:]-pc[None,:,:],axis=-1)*100/32
        gi,pi=linear_sum_assignment(dist)
        matched={int(g)+1:(int(p)+1,float(dist[g,p])) for g,p in zip(gi,pi)}
    for k in range(1,ngt+1):
        p,d=matched.get(k,(None,math.nan));records.append(dict(gt_component=k,pred_component=p,pe_pct_R=d,pe_mm_nominal_R45=d*.45,missed=int(p is None)))
        if p is not None:distances.append(d)
    pe=float(np.mean(distances)) if distances else math.nan
    return dict(dice=2*i/(a+b) if a+b else math.nan,iou=i/(a+b-i) if a+b-i else math.nan,ar=a/b if b else math.nan,
                pe_pct_R=pe,pe_mm_nominal_R45=pe*.45,gt_components=ngt,pred_components=npred,missed_objects=ngt-len(matched),matched_components=len(matched),pred_pixels=a,gt_pixels=b),records


def size_group(r):return 'S1' if r<2 else 'S2' if r<3.2 else 'S3' if r<5 else 'S4'
def contrast_group(k,cuts):
    if k==1:return 'k=1'
    x=abs(k-1);return 'C1' if x<cuts[0] else 'C2' if x<cuts[1] else 'C3'


def shard_index(root,domain,expected,d):
    """Source inventory only: strict test split; no real-domain reads."""
    paths=sorted((root/'data_tok'/domain).glob('*.npz'));latest=d.manifest_latest(root)
    need(bool(paths),'SIM_SOURCE_MISSING '+domain)
    groups=[];seen=set();seen_p=set()
    for path in paths:
        d.frozen_file(path,latest);digest=sha(path)
        with np.load(path,allow_pickle=False) as z:
            need(str(z['system_id'].item())==domain,'SHARD_DOMAIN '+path.name)
            sp=np.asarray(z['split']).astype(str);idx=np.asarray(z['source_index'],dtype=np.int64);ids=np.asarray(z['case_id']).astype(str)
            # Fine may store a single sample or a dedicated 2,000-test shard.
            if sp.ndim==0:sp=sp.reshape(1);idx=idx.reshape(1);ids=ids.reshape(1)
            need(sp.ndim==idx.ndim==ids.ndim==1 and len(sp)==len(idx)==len(ids),'SHARD_INDEX_SCHEMA '+path.name)
            n=len(sp)
            if domain!='F1fine':
                need(n==5000 and Counter(sp)==Counter(train=4000,val=500,test=500),'SHARD_SPLIT_COUNTS')
                need(np.array_equal(sp,np.where(idx%10==8,'val',np.where(idx%10==9,'test','train'))),'SPLIT_LEAKAGE')
            else:need(set(sp)=={'test'},'F1FINE_NOT_EXCLUSIVE_TEST')
            keep=np.flatnonzero(sp=='test')
            rows=[]
            for j in keep:
                cid=str(ids[j]);p=int(idx[j]);need(re.fullmatch(r'[A-Za-z0-9_-]+',cid) is not None,'CASE_ID')
                need(cid not in seen and p not in seen_p,'DUPLICATE_TEST_ID '+cid);seen.add(cid);seen_p.add(p);rows.append((int(j),p,cid))
            groups.append({'path':path.relative_to(root).as_posix(),'sha256':digest,'rows':rows,'n':n})
    need(len(seen)==expected,'TEST_COUNT '+domain+' '+str(len(seen)))
    print(f'E1_SOURCE_INVENTORY {domain}={expected} shards={len(groups)}',flush=True)
    return groups


def raw_arrays(root,g,domain):
    path=root/g['path'];need(sha(path)==g['sha256'],'SOURCE_CHANGED '+g['path']);n=g['n']
    keys=['v_ref','v_obj','v_raw','L64']+(['id64','inc_k','inc_L_value','inc_n','bone_present'] if domain=='F2' else [])
    with np.load(path,allow_pickle=False) as z:
        need(set(keys).issubset(z.files),'SOURCE_SCHEMA '+g['path']);arr={k:np.asarray(z[k]) for k in keys}
        if domain=='F1fine' and n==1:
            for k in ('v_ref','v_obj','v_raw','L64'):
                if arr[k].shape in ((208,),(64,64)):arr[k]=arr[k][None]
        need(all(arr[k].shape==(n,208) for k in ('v_ref','v_obj','v_raw')) and arr['L64'].shape==(n,64,64),'SHARD_ARRAY_SHAPE '+g['path'])
        if domain=='F2':need(arr['id64'].shape==(n,64,64) and arr['inc_k'].shape==arr['inc_L_value'].shape==(n,5) and arr['inc_n'].shape==arr['bone_present'].shape==(n,),'F2_META_SCHEMA')
    return arr


def b1_path(root,domain,cid):
    p=root/f'results/B1/{domain}/{cid}.npy'
    if domain=='F1fine' and not p.exists() and not Path(str(p)+'.proof.json').exists():p=root/f'results/P1_E1_SIM_SEED42_V1/B1_F1fine/{cid}.npy'
    return p

def b1_read(root,domain,cid,g,disk,effective,*,load=True):
    p=b1_path(root,domain,cid);rel=p.relative_to(root).as_posix();q=Path(str(p)+'.proof.json')
    need(p.is_file() and q.is_file(),'B1_MISSING_OR_INCOMPLETE '+domain+' '+cid)
    a=jread(q);h=sha(p);hq=sha(q)
    need(a.get('method')=='B1' and a.get('domain')==domain and a.get('case_id')==cid and a.get('source_sha256')==g['sha256'] and a.get('selected_sha256')==TV and a.get('selected_lambda')==.0003 and a.get('selected_iterations')==5 and a.get('output_sha256')==h,'B1_PROOF_IDENTITY '+cid)
    need(Path(a['source_path']).resolve()==(root/g['path']).resolve(),'B1_PROOF_SOURCE_PATH '+cid)
    need(a.get('sim_test_50db_two_frame_noise') is True,'B1_50DB_PROOF_ABSENT '+cid)
    need(a.get('filter')=='ones_3x3_div_9' and a.get('difference_input')=='v_ref_plus_v_raw_effective_object_frame','B1_PROTOCOL '+cid)
    if domain in ('F1','F2'):
        need(effective.get(rel)==h and effective.get(rel+'.proof.json')==hq,'B1_BASE_LOCK_SHA '+cid)
    else:
        # Optional F1fine was not part of the locked 24,491-image registry.
        # Reuse only if frozen original TV proof and matching source exist.
        need(a.get('inference_script_sha256') in ('09735f5f67537177b359f2484dd541151b65870f68b1677323d6e31e9bba3d3e',sha(Path(__file__).with_name('e1_fine_tv.m'))),'F1FINE_B1_SCORER_PROOF '+cid)
    if not load:return h,hq
    pic=np.load(p,allow_pickle=False);image_check(pic,disk);return pic,h,hq


def prepare_fine_b1(root,groups,disk,effective,d):
    from scipy.io import savemat
    verify_locked(root,'ref/j2c2_info.mat',effective)
    verify_locked(root,'reports/P1_5_B1_TV_selected.json',effective)
    for g in groups:
        missing=[]
        for j,p,cid in g['rows']:
            f=b1_path(root,'F1fine',cid);q=Path(str(f)+'.proof.json')
            if f.exists() or q.exists():b1_read(root,'F1fine',cid,g,disk,effective,load=False)
            else:missing.append((j,p,cid))
        if not missing:continue
        matlab=shutil.which('matlab');need(matlab is not None,'F1FINE_B1_MATLAB_MISSING')
        a=raw_arrays(root,g,'F1fine');refs=[];raws=[];ids=[]
        for j,p,cid in missing:
            ref=a['v_ref'][j].astype(np.float64);ob=a['v_obj'][j].astype(np.float64)
            rng=np.random.default_rng(np.random.SeedSequence([0,0,1,p]));nr=np.sqrt(np.mean(ref**2))*10**(-50/20);no=np.sqrt(np.mean(ob**2))*10**(-50/20)
            nref=rng.normal(0,nr,208);nobj=rng.normal(0,no,208);vr=(ob+nobj)-(ref+nref)
            expected,_,_=d.sample_noise(ref,ob,train=False,seed=42,epoch=0,source_tag=1,p=p)
            need(np.max(np.abs(vr-expected))<1e-12,'FINE_NOISE_PARITY')
            refs.append(ref+nref);raws.append(vr);ids.append(cid)
        with tempfile.TemporaryDirectory(prefix='msf_fine_') as tmp:
            mat=Path(tmp)/'input.mat';savemat(mat,dict(domain='F1fine',source_path=str(root/g['path']),source_sha=g['sha256'],selected_sha=TV,reference_sha=sha(root/'code/b1_batch.m'),ref=np.stack(refs).T,raw=np.stack(raws).T,case_ids=np.asarray(ids,dtype=object)))
            quote=lambda p:str(p).replace("'","''")
            command=f"addpath('{quote(Path(__file__).parent)}'); e1_fine_tv('{quote(root)}','{quote(mat)}')"
            env=dict(os.environ)
            if not env.get('EIDORS_STARTUP'):
                default=Path('E:/Tuan/eidors-v3.12-ng/eidors-v3.12-ng/eidors/startup.m')
                if default.is_file():env['EIDORS_STARTUP']=str(default)
            subprocess.run([matlab,'-batch',command],check=True,env=env)
        for _,_,cid in missing:b1_read(root,'F1fine',cid,g,disk,effective,load=False)


def f2_meta(arr,j,disk):
    ids=arr['id64'][j];n=int(arr['inc_n'][j]);bone=bool(arr['bone_present'][j]);need(ids.dtype==np.uint8 and 1<=n<=5,'F2_ID_SCHEMA')
    obs=set(np.unique(ids).tolist())- {0,9};need(obs==set(range(1,n+1)),'F2_RASTER_OBJECT_MISSING_OR_EXTRA source_row='+str(j))
    need(not np.any(ids[~disk]) and (not np.any(ids==9) or bone),'F2_BONE_OR_DISK_SCHEMA')
    ks=np.asarray(arr['inc_k'][j,:n],dtype=np.float64);ls=np.asarray(arr['inc_L_value'][j,:n],dtype=np.float64)
    need(np.isfinite(ks).all() and np.isfinite(ls).all(),'F2_CONTRAST_METADATA')
    need(np.array_equal(ks==1,ls==0),'F2_ZERO_CONTRAST_METADATA')
    return ids,ks,ls,bone


def infer_models(root,device):
    import torch
    from msf import train as t, baselines as b, data as d
    t.seed_everything(42);need(torch.are_deterministic_algorithms_enabled() and not torch.backends.cudnn.benchmark,'DETERMINISM')
    need(torch.cuda.is_available(),'GPU_UNAVAILABLE');device=torch.device(device);torch.set_grad_enabled(False)
    disk=b.disk_geometry();need(np.array_equal(disk,d.disk_mask(root)),'DISK_GEOMETRY')
    sc=d.load_scaler(root,'C50');need(sc['sha256']==SCALER,'SCALER')
    op=b.load_frozen_operator(root);proj=b.GNVoltageProjector(op).to(device);models={}
    for m,(rel,h) in CK.items():
        need(sha(root/rel)==h,'CKPT_SHA '+m);ck=torch.load(root/rel,map_location='cpu',weights_only=True)
        if m=='MSF':
            need(ck.get('schema')=='P14_R1R2_EPOCH_CKPT_V1' and ck['epoch']==19 and ck['variant']=='R1','MSF_CKPT_SCHEMA')
            model,mc=t.make_model(root,'MSF');need(ck['model_config']==mc,'MSF_CONFIG_CHANGED')
        elif m=='B2':
            need(ck.get('schema')=='P14_B2_RETRAIN_EPOCH_V1' and ck['epoch']==36 and ck['model_config']['method']=='B2','B2_CKPT_SCHEMA');model=b.build_model(ck['model_config'])
        else:
            need(ck['epoch']==40 and ck['config']['method']=='B3','B3_CKPT_SCHEMA');model,mc=t.make_model(root,'B3');need(ck['config']==mc,'B3_CONFIG_CHANGED')
        model.load_state_dict(ck['model_state_dict'],strict=True);models[m]=model.to(device).eval()
    print('E1_MODELS=3/3 GPU='+torch.cuda.get_device_name(device)+' PRECISION=FP32',flush=True)
    return t,b,d,disk,sc,op,proj,models,device


def b0_reuse(root,domain,cid,computed,disk,effective):
    rel=f'results/B0/{domain}/{cid}.npy';p=root/rel
    if not p.exists():return computed,'B0_NEW_FROZEN_NOISY_GN',math.nan
    need(p.is_file(),'B0_EXISTING_NOT_FILE '+cid)
    if rel not in effective:return computed,'B0_NEW_UNREGISTERED_HISTORICAL_NOT_USED',math.nan
    need(sha(p)==effective[rel],'B0_LOCKED_SHA '+cid);old=np.load(p,allow_pickle=False);image_check(old,disk)
    err=float(np.max(np.abs(old[disk].astype(np.float64)-computed[disk].astype(np.float64))))
    if err<1e-5:return old.astype(np.float32),'B0_REUSED_LOCKED_PARITY',err
    return computed,'B0_NEW_HISTORICAL_NO_PARITY',err


def shard_work(root,domain,g,context,effective,baseid,outdir):
    import torch
    from msf import infer,metrics as metric
    from msf.roi_sim_adapter import roi_geometry_sim
    t,b,d,disk,sc,op,proj,models,device=context
    identity=dict(baseid,domain=domain,source=g['path'],source_sha256=g['sha256'],source_rows=g['rows'])
    # JSON turns tuples into lists; use canonical form for resume equality.
    identity=json.loads(jbytes(identity))
    dest=outdir/domain/Path(g['path']).stem;dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        rec=verify_receipt(dest,identity)
        # Revalidate each external B1 dependency, including optional fine.
        for _,_,cid in g['rows']:
            h,hq=b1_read(root,domain,cid,g,disk,effective,load=False);need(rec['b1'][cid]==[h,hq],'RESUME_B1_SHA '+cid)
        print(f'E1_SHARD_REUSED={domain}/{dest.name} n={len(g["rows"])}',flush=True);return dest
    a=raw_arrays(root,g,domain);rows=[];objs=[];comps=[];b1deps={};images=[];tag=2 if domain=='F2' else 1
    for start in range(0,len(g['rows']),16):
        subset=g['rows'][start:start+16];batch={'z':[],'y':[],'v_raw_noisy':[]}
        for j,p,cid in subset:
            ref=a['v_ref'][j].astype(np.float64);ob=a['v_obj'][j].astype(np.float64);raw=a['v_raw'][j].astype(np.float64)
            bound=4*np.finfo(np.float32).eps*(np.abs(ref)+np.abs(ob)+np.abs(raw))+1e-14
            need(np.isfinite(raw).all() and np.all(np.abs((ob-ref)-raw)<=bound),'CLEAN_VRAW_IDENTITY '+cid)
            v,des,_=d.sample_noise(ref,ob,train=False,seed=42,epoch=0,source_tag=tag,p=p);need(np.array_equal(des,[50.,50.]),'NOISE_SPEC')
            truth=a['L64'][j];image_check(truth,disk)
            batch['z'].append(d.v1(v,sc));batch['v_raw_noisy'].append(np.asarray(v,dtype=np.float32));batch['y'].append(truth[disk].astype(np.float32))
        batch={k:torch.from_numpy(np.stack(v)) for k,v in batch.items()}
        # Frozen inference function includes training-forward numerical parity.
        outputs=infer.images(t,disk,models,proj,batch,device)
        for q,(j,p,cid) in enumerate(subset):
            truth=a['L64'][j];pics={m:outputs[m][0][q].copy() for m in ('B0','B2','B3','MSF')}
            pics['B0'],b0src,b0err=b0_reuse(root,domain,cid,pics['B0'],disk,effective)
            pics['B1'],b1h,b1q=b1_read(root,domain,cid,g,disk,effective);b1deps[cid]=[b1h,b1q]
            images.append(np.stack([pics[m] for m in ('B0','B2','B3','MSF')]).astype(np.float32))
            idrows=[]
            if domain=='F2':
                ids,ks,ls,bone=f2_meta(a,j,disk);geom,decoys,diag=roi_geometry_sim(ids,disk)
                exported=metric.make_decoys_sim(ids,disk)
                need(set(decoys)==set(exported),'DECOY_ID_SET')
                # Adapter may additionally reject empty decoy target; retain its result exactly.
                for k,dec in decoys.items():
                    need((dec is None and exported[k] is None) or (dec is not None and exported[k] is not None and np.array_equal(dec,exported[k])),'DECOY_MASK_MISMATCH')
                    gmask=ids==k;ys,xs=np.where(gmask);r=math.sqrt(int(gmask.sum())/math.pi);rho=math.hypot(float(xs.mean())-31.5,float(ys.mean())-31.5)/32
                    meanL=float(np.mean(truth[gmask]));kv=float(ks[k-1]);lv=float(ls[k-1]);sign=float(np.sign(meanL))
                    # Exact frozen L2 sign rule; retain generator metadata separately.
                    idrows.append((k,kv,lv,sign,r,rho,meanL))
            for m in METHODS:
                pic=pics[m];image_check(pic,disk);cc=continuous(pic,truth,disk,m);ss,detail=segmentation(pic,truth,disk)
                if m=='B1':imgsrc=b1_path(root,domain,cid).relative_to(root).as_posix();imgh=b1h
                else:
                    imgsrc=('B0:'+b0src if m=='B0' else m+':FROZEN_CHECKPOINT')+'; shard images.npz'
                    imgh=hashlib.sha256(np.ascontiguousarray(pic,dtype=np.float32).tobytes()).hexdigest()
                rows.append(dict(domain=domain,case_id=cid,source_index=p,source_path=g['path'],source_sha256=g['sha256'],method=m,image_source=imgsrc,image_sha256=imgh,image_sha_type='NPY_FILE' if m=='B1' else 'RAW_FLOAT32_C_BYTES',B0_existing_max_abs_diff=b0err if m=='B0' else math.nan,**cc,**ss))
                for rec in detail:comps.append(dict(domain=domain,case_id=cid,method=m,**rec))
                for k,kv,lv,sign,r,rho,meanL in idrows:
                    adj=pic*sign;rr=metric.roi_metrics(adj,geom,k,decoy=False);valid=decoys[k] is not None
                    dd=metric.roi_metrics(adj,geom,k,decoy=True) if valid else {}
                    if sign==0:need(not rr['hit'] and not np.isfinite(rr['cnr']) and not np.isfinite(rr['pe_percent_R']),'ZERO_CONTRAST_ROI_RULE')
                    objs.append(dict(domain=domain,case_id=cid,source_index=p,source_sha256=g['sha256'],object_id=k,method=m,inc_k=kv,contrast_abs_k_minus_1=abs(kv-1),inc_L_value=lv,mean_L_in_GT=meanL,sign_applied=sign,radius_px=r,rho_over_R=rho,bone_present=int(bone),stratum_size=size_group(r),stratum_rho='rim' if rho>.8 else 'inner',stratum_bone='bone' if bone else 'no_bone',hit=int(rr['hit']),pe_pct_R=rr['pe_percent_R'],pe_mm_nominal_R45=rr['pe_percent_R']*.45,cnr_signed=rr['cnr'],abs_cnr=abs(rr['cnr']),decoy_valid=int(valid),decoy_hit=int(dd['hit']) if valid else math.nan,decoy_cnr_signed=dd.get('cnr',math.nan),decoy_abs_cnr=abs(dd.get('cnr',math.nan)),decoy_pe_pct_R=dd.get('pe_percent_R',math.nan),background_pixels=rr['n_bg']))
        if (start//16+1)%8==0:print(f'E1_PROGRESS={domain}/{dest.name} {min(start+16,len(g["rows"]))}/{len(g["rows"])}',flush=True)
    need(len(rows)==5*len(g['rows']),'SCENE_COUNT');need(len(objs)%5==0,'OBJECT_PAIR_COUNT')
    with tempfile.TemporaryDirectory(prefix='.e1_shard_',dir=dest.parent) as td:
        stage=Path(td)/'payload';stage.mkdir()
        np.savez_compressed(stage/'images.npz',images=np.stack(images),methods=np.array(['B0','B2','B3','MSF']),case_ids=np.array([x[2] for x in g['rows']]))
        (stage/'scenes.csv').write_bytes(csvbytes(rows,SCENE_FIELDS));(stage/'objects.csv').write_bytes(csvbytes(objs,OBJECT_FIELDS));(stage/'seg_components.csv').write_bytes(csvbytes(comps,COMP_FIELDS))
        rec={'identity':identity,'files':{p.name:sha(p) for p in stage.iterdir()},'b1':b1deps,'scenes':len(rows),'objects':len(objs),'components':len(comps)}
        (stage/'receipt.json').write_bytes(jbytes(rec));release_dir(stage,dest)
    print(f'E1_SHARD_COMPLETE={domain}/{dest.name} n={len(g["rows"])} rows={len(rows)} objects={len(objs)} RECEIPT_SHA={sha(dest/"receipt.json")}',flush=True)
    return dest


def read_rows(p):
    with p.open(newline='',encoding='utf8') as f:return list(csv.DictReader(f))

def finite_stats(rows,key):
    x=np.array([float(r[key]) for r in rows],np.float64);v=x[np.isfinite(x)]
    return len(v),int(np.isnan(x).sum()),int(np.isposinf(x).sum()),float(np.mean(v)) if len(v) else math.nan,float(np.std(v,ddof=1)) if len(v)>1 else math.nan

def quant(rows,key):
    x=np.array([float(r[key]) for r in rows],np.float64);x=x[np.isfinite(x)]
    return (len(x),*map(float,np.quantile(x,[.25,.5,.75]))) if len(x) else (0,math.nan,math.nan,math.nan)

def bootdiff(a,b):
    z=np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64);z=z[np.isfinite(z)];n=len(z)
    if not n:return (n,math.nan,math.nan,math.nan)
    rng=np.random.default_rng(42);vals=[]
    for start in range(0,10000,128):vals.append(z[rng.integers(0,n,size=(min(128,10000-start),n))].mean(1))
    lo,hi=np.quantile(np.concatenate(vals),[.025,.975]);return (n,float(z.mean()),float(lo),float(hi))


def summarize(root,groups,dirs,baseid,fine_status):
    scenes=[];objects=[];components=[];receiptshas={}
    for folder in dirs:
        scenes.extend(read_rows(folder/'scenes.csv'));objects.extend(read_rows(folder/'objects.csv'));components.extend(read_rows(folder/'seg_components.csv'))
        receiptshas[folder.relative_to(root).as_posix()+'/receipt.json']=sha(folder/'receipt.json')
    expected={d:sum(len(g['rows']) for g in gs) for d,gs in groups.items()};need(len(scenes)==5*sum(expected.values()),'FINAL_SCENE_COUNT')
    seen={(r['domain'],r['case_id'],r['method']) for r in scenes};need(len(seen)==len(scenes),'FINAL_DUPLICATE_SCENE')
    object_base=[r for r in objects if r['method']=='B0'];nobj=len(object_base);need(nobj and len(objects)==nobj*5,'FINAL_OBJECT_COUNT')
    key=lambda r:(r['case_id'],r['object_id']);objkeys=set(map(key,object_base));need(len(objkeys)==nobj and all(set(map(key,[r for r in objects if r['method']==m]))==objkeys for m in METHODS),'OBJECT_PAIRING')
    contrasts=[float(r['contrast_abs_k_minus_1']) for r in object_base if float(r['inc_k'])!=1];need(bool(contrasts),'NO_NONZERO_CONTRAST_OBJECTS')
    cuts=tuple(map(float,np.quantile(contrasts,[1/3,2/3])));print(f'F2_K_TERTILE_CUTS={cuts[0]:.12g},{cuts[1]:.12g} n_nonzero={len(contrasts)}',flush=True)
    for r in objects:r['stratum_contrast']=contrast_group(float(r['inc_k']),cuts)
    tab=root/'results/tables';paths={'scenes':tab/'P1_E1_sim_scenes.csv','objects':tab/'P1_E1_sim_objects.csv','seg_components':tab/'P1_E1_sim_seg_components.csv','scene_summary':tab/'P1_E1_sim_scene_summary.csv','roi_summary':tab/'P1_E1_sim_ROI_summary.csv','paired_bootstrap':tab/'P1_E1_sim_paired_bootstrap.csv'}
    def named_csv(rows,fields):
        payload=csvbytes(rows,fields);header,rest=payload.split(b'\n',1);return header.replace(b'pe_mm_nominal_R45',b'"PE (mm, nominal R = 45 mm)"')+b'\n'+rest
    immutable(paths['scenes'],named_csv(scenes,SCENE_FIELDS));immutable(paths['objects'],named_csv(objects,OBJECT_FIELDS+['stratum_contrast']));immutable(paths['seg_components'],named_csv(components,COMP_FIELDS))
    sm=[];boots=[]
    for dom,n in expected.items():
        by={m:[r for r in scenes if r['domain']==dom and r['method']==m] for m in METHODS}
        for m in METHODS:
            rows=by[m];need(len(rows)==n,'SUMMARY_SCENE_COUNT')
            for k in ('rie','icc','ssim','psnr_db','mse','dice','iou','ar','pe_pct_R','pe_mm_nominal_R45'):
                nv,na,ni,mu,sd=finite_stats(rows,k);sm.append(dict(domain=dom,method=m,metric=k,n_total=n,n_finite=nv,n_nan=na,n_posinf=ni,mean_finite=mu,sd_finite=sd))
            sm.append(dict(domain=dom,method=m,metric='missed_objects_total',n_total=n,n_finite=n,n_nan=0,n_posinf=0,mean_finite=sum(int(r['missed_objects']) for r in rows),sd_finite=math.nan))
        ids=sorted(r['case_id'] for r in by['MSF']);need(len(set(ids))==n,'BOOTSTRAP_CASE_COUNT')
        for k in ('dice','iou'):
            look={m:{r['case_id']:float(r[k]) for r in by[m]} for m in METHODS}
            for m in METHODS[:-1]:
                nb,delta,lo,hi=bootdiff([look['MSF'][i] for i in ids],[look[m][i] for i in ids]);boots.append(dict(domain=dom,metric=k,comparator=m,n_pairs=nb,delta=delta,ci95_low=lo,ci95_high=hi,reps=10000,seed=42))
    roi=[]
    strata=[('all',['all']),('stratum_size',['S1','S2','S3','S4']),('stratum_rho',['inner','rim']),('stratum_bone',['no_bone','bone']),('stratum_contrast',['k=1','C1','C2','C3'])]
    for m in METHODS:
        mr=[r for r in objects if r['method']==m];need(len(mr)==nobj,'ROI_N')
        for field,names in strata:
            for name in names:
                rr=mr if field=='all' else [r for r in mr if r[field]==name];n=len(rr);valid=[r for r in rr if int(r['decoy_valid'])==1];nd=len(valid);h=sum(int(r['hit']) for r in rr);hd=sum(int(float(r['decoy_hit'])) for r in valid)
                pe=quant(rr,'pe_pct_R');cnr=quant(rr,'abs_cnr');dc=quant(valid,'decoy_abs_cnr')
                roi.append(dict(method=m,stratification=field,group=name,n_objects=n,hit_count=h,hit_pct=100*h/n if n else math.nan,n_pe=pe[0],pe_pct_R_q1=pe[1],pe_pct_R_median=pe[2],pe_pct_R_q3=pe[3],pe_mm_nominal_R45_q1=pe[1]*.45,pe_mm_nominal_R45_median=pe[2]*.45,pe_mm_nominal_R45_q3=pe[3]*.45,n_cnr=cnr[0],abs_cnr_q1=cnr[1],abs_cnr_median=cnr[2],abs_cnr_q3=cnr[3],n_valid_decoy=nd,decoy_hit_count=hd,decoy_hit_pct=100*hd/nd if nd else math.nan,n_decoy_cnr=dc[0],decoy_abs_cnr_q1=dc[1],decoy_abs_cnr_median=dc[2],decoy_abs_cnr_q3=dc[3]))
    for k,rr in [('scene_summary',sm),('roi_summary',roi),('paired_bootstrap',boots)]:immutable(paths[k],csvbytes(rr,list(rr[0])))
    b0=Counter(r['image_source'].split(';')[0] for r in scenes if r['method']=='B0')
    zero=sum(float(r['inc_k'])==1 for r in object_base);sign_mismatch=sum(float(np.sign(float(r['inc_L_value'])))!=float(r['sign_applied']) for r in object_base)
    result={'identity':baseid,'expected_scenes':expected,'scene_rows':len(scenes),'object_rows':len(objects),'F2_objects':nobj,'F2_zero_contrast_objects':zero,'F2_sign_metadata_vs_raster_mean_disagreement':sign_mismatch,'contrast_tertiles':list(cuts),'F1fine_status':fine_status,'B0_provenance':dict(b0),'files':{p.relative_to(root).as_posix():sha(p) for p in paths.values()},'receipts':receiptshas,'training_executed':False,'real_inference_executed':False}
    registry=root/'reports/P1_E1_sim_manifest.json';immutable(registry,jbytes(result))
    fmt=lambda x:'NA' if not math.isfinite(float(x)) else f'{float(x):.8g}'
    lines=['# P1 E1 simulated test evaluation (seed 42)','',f'Status: {"COMPLETE" if fine_status in ("NOT_AVAILABLE","COMPLETE") else "PARTIAL"}. No scientific GO/NO-GO decision.',f'Domains: {expected}; F1fine: {fine_status}.',f'Scene rows={len(scenes)}; F2 objects={nobj}; object-method rows={len(objects)}; zero-contrast objects={zero}.',f'F2 metadata sign differs from smoothed raster mean in {sign_mismatch} objects. Sign uses mean raster L within the object exactly as frozen L2; generator inc_L_value retained independently.',f'Contrast cut points (tertiles of |k−1|, k≠1, one row per object): {cuts[0]:.12g}, {cuts[1]:.12g}. Cut boundary belongs to higher interval; k=1 separate.',f'B0 provenance: {dict(b0)}. Historical non-parity or unregistered B0 files preserved; correct frozen noisy GN computed in E1 namespace.', '', 'Continuous metrics: only disk pixels; least-squares alpha for B0/B1 only (ICC, segmentation and ROI unscaled). Zero-energy GN uses zero image with alpha undefined. Gaussian SSIM 11×11 σ=1.5, population covariance, per-scene label range, outside-disk zero, mean over disk centers with full window. Zero range / zero label norm / zero variance explicitly undefined; PSNR positive infinity counted separately.','Segmentation: strict |image| > 0.5 max|image|, GT |L| > 0.05; 8-connected components, historical G3 Hungarian nearest one-to-one centroid assignment. Unmatched GT counted as misses; PE averaged only over matched components, no invented penalty. PE primary %R; PE (mm, nominal R = 45 mm) = %R × 0.45.','F2 local ROI and decoy use frozen metrics.py and roi_sim_adapter.py. All objects in Hit denominator; only valid decoys in decoy denominator; finite PE/CNR counts shown. No CNR clipping or outlier exclusion. L2 validation strata unchanged.','Paired scene bootstrap: 10,000 draws, seed 42; finite pairs only, separately per domain and comparator.','', '## Scene means (finite n); complete SD, NA and +Inf counts in CSV','| Domain | Method | RIE | ICC | SSIM | PSNR dB | MSE | Dice | IoU | AR | PE %R | PE (mm, nominal R = 45 mm) |','|---|---|'+'---:|'*10]
    smidx={(r['domain'],r['method'],r['metric']):r for r in sm}
    for dom in expected:
        for m in METHODS:
            vals=[smidx[dom,m,k] for k in ('rie','icc','ssim','psnr_db','mse','dice','iou','ar','pe_pct_R','pe_mm_nominal_R45')]
            lines.append('| '+dom+' | '+m+' | '+' | '.join(fmt(v['mean_finite'])+f" ({v['n_finite']})" for v in vals)+' |')
    lines+=['','## F2 object-level strata','| Method | Stratum | Group | Objects | Hit % | PE %R median [Q1,Q3] (n) | PE (mm, nominal R = 45 mm) median [Q1,Q3] | abs CNR median [Q1,Q3] (n) | Decoy Hit % | Valid decoys |','|---|---|---|---:|---:|---|---|---|---:|---:|']
    for r in roi:
        f=lambda key:fmt(r[key]);lines.append(f"| {r['method']} | {r['stratification']} | {r['group']} | {r['n_objects']} | {f('hit_pct')} | {f('pe_pct_R_median')} [{f('pe_pct_R_q1')}, {f('pe_pct_R_q3')}] ({r['n_pe']}) | {f('pe_mm_nominal_R45_median')} [{f('pe_mm_nominal_R45_q1')}, {f('pe_mm_nominal_R45_q3')}] | {f('abs_cnr_median')} [{f('abs_cnr_q1')}, {f('abs_cnr_q3')}] ({r['n_cnr']}) | {f('decoy_hit_pct')} | {r['n_valid_decoy']} |")
    lines+=['','## Paired bootstrap','| Domain | Metric | Comparator | N | Delta | CI95 low | CI95 high |','|---|---|---|---:|---:|---:|---:|']
    for r in boots:lines.append(f"| {r['domain']} | {r['metric']} | {r['comparator']} | {r['n_pairs']} | {fmt(r['delta'])} | {fmt(r['ci95_low'])} | {fmt(r['ci95_high'])} |")
    lines+=['','## Provenance',f'Base lock SHA: {BASE}',f'Amendment 1 SHA: {AM1}',f'Clarification SHA: {baseid["clarification_sha"]}',f'Scaler SHA: {SCALER}',f'Manifest SHA: {sha(registry)}']
    for p,h in result['files'].items():lines.append(f'- {p}: {h}')
    for m,(p,h) in CK.items():lines.append(f'- {m}: {p}, SHA256 {h}')
    lines+=['', 'No training, no real-domain inference, no scaler fitting and no source or lock modification in E1.']
    report=root/'reports/P1_E1_sim.md';immutable(report,('\n'.join(lines)+'\n').encode('utf8'))
    done={'report':report.relative_to(root).as_posix(),'report_sha256':sha(report),'manifest':registry.relative_to(root).as_posix(),'manifest_sha256':sha(registry),'complete':fine_status in ('COMPLETE','NOT_AVAILABLE'),'scene_rows':len(scenes),'object_rows':len(objects)}
    immutable(root/'reports/P1_E1_sim_completion.json',jbytes(done))
    print(f'E1_REPORT={report} SHA256={sha(report)}',flush=True);print(f'E1_MANIFEST={registry} SHA256={sha(registry)}',flush=True)
    for p,h in result['files'].items():print(f'E1_OUTPUT={p} SHA256={h}',flush=True)
    need(done['complete'],'E1_PARTIAL_F1FINE_BLOCKED')
    print(f'P1_E1_SIM_PASS scenes={len(scenes)} objects={len(objects)} F1fine={fine_status} TRAINING_EXECUTED=NO REAL_INFERENCE_EXECUTED=NO',flush=True)


def main(root):
    root,effective,ch=check_context(root,full=False)
    import torch, scipy
    from msf import data as d,baselines as b
    print('PROJECT_ID=MSF-EIT TASK_ID=P1_E1_SIM_SEED42',flush=True)
    disk=b.disk_geometry();need(np.array_equal(disk,d.disk_mask(root)),'DISK_MISMATCH')
    groups={dom:shard_index(root,dom,10000,d) for dom in ('F1','F2')};fine=list((root/'data_tok/F1fine').glob('*.npz'))
    fine_status='NOT_AVAILABLE'
    if fine:
        groups['F1fine']=shard_index(root,'F1fine',2000,d);fine_status='COMPLETE'
    if fine:prepare_fine_b1(root,groups['F1fine'],disk,effective,d)
    # Audit source + baseline identities before loading any model.
    for dom,gs in groups.items():
        for g in gs:
            for _,_,cid in g['rows']:b1_read(root,dom,cid,g,disk,effective,load=False)
        print(f'E1_B1_PROOF_PASS={dom} n={sum(len(g["rows"]) for g in gs)}',flush=True)
    context=infer_models(root,'cuda:0');op=context[5]
    identity={'schema':'MSF_EIT_E1_SEED42_V1','base_lock_sha':BASE,'amendment1_sha':AM1,'clarification_sha':ch,'scaler_sha':SCALER,'operator_sha':op.sha256,'TV_selected_sha':TV,'checkpoints':CK,'package_files':package_hashes(),'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'torch':torch.__version__,'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(0),'precision':'FP32','batch_size':16,'noise':'frozen P1.1 test 50 dB two frames; F1fine tag=1 (historical b1_tv)','code_sha256':sha(Path(__file__))}
    identity=json.loads(jbytes(identity));out=root/'results/P1_E1_SIM_SEED42_V1';out.mkdir(parents=True,exist_ok=True);immutable(out/'identity.json',jbytes(identity))
    dirs=[]
    for dom,gs in groups.items():
        for g in gs:dirs.append(shard_work(root,dom,g,context,effective,identity,out))
    # Input locks unchanged before publishing result tables and report.
    need(sha(root/'lock/lock.json')==BASE and sha(root/'lock/lock_amendment_1.json')==AM1 and sha(root/'lock/opened.json')==OPENED,'LOCK_CHANGED_DURING_E1')
    summarize(root,groups,dirs,identity,fine_status)

if __name__=='__main__':main(Path(sys.argv[1]))

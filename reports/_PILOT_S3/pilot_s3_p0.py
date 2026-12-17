"""PILOT S3-P0 CPU preparation only. Never train, never use CUDA.

GN is fail-closed: source-verified factors are required, not inferred from R.
If the exact EIDORS factorization is unavailable, write the P0 failure report
and stop before the locked-model / data / pair integration tests.
"""
from __future__ import annotations
import os, sys
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
import csv, hashlib, itertools, json, math, re, runpy, time, traceback, zipfile
from pathlib import Path
from collections import Counter
import numpy as np

ROOT_NAME='msf_eit'
OUT='reports/_PILOT_S3'
SPEC='reports/DIRECTOR_SPEC_PILOT_S3.md'
REPORT='reports/PILOT_S3_P0.md'
G1='results/P1_MSF_G/G1'
CHAIN='results/P1_THRESH_SWEEP/runner.py'
OLD='reports/_MSF_T_T1b_impl'
R_TARGET=12.5650935818076
TOL_GAIN=1e-12
TOL_R=1e-6
FIX={
 'ref/protocol_adj208.npz':'65af7f333889dcbdaa408c736360a72bcdaef48e452b5483fb51474f5faea43d',
 'ref/j2c2_info.npz':'07d8d0b068ae7db1483ca5f5bd47a73ea5944653cd6cc1c1a76f5250daa5dd06',
 'ref/R_gn_hpf.npz':'98f06f8c90a76b477743682dccdcd1a566786937bb57d4ddb5e61128a6e09cb9',
 G1+'/identity.json':'12b342f24d0a003cc524283003bf7bc5e74c5f7212248c7c922c7d05c623afde',
 G1+'/runner.py':'5046b238fdb1055436df5096ecc0bdfaf33802955039d2f1be79990a6aafc8d7',
 CHAIN:'2ac84d5a45a2f4c67a1c0d01e07a482c76caf401289b88ee9fdfa63cc04c2a43',
 'lock/lock_amendment_17.json':'e3a4c341c4449e8d3effcb8ab0e2b813ba255b37437303bfe4135ccf970e3a63',
 'manifest.csv':'ddc557f10396324f67178f465a1f8e2f83fb3c4b6c5b8dfa83bc77f8f7fb77d9',
 'msf/data.py':'383e3e808614ac88c230f733c23c9e8d93cb69573610a07f5f3e5ca37f288fef',
 'msf/model_msf.py':'b7b22b38227f48087920d664e098a95ed09a2ac44a0e8176cff0ac9f1d6745e9',
 'msf/baselines.py':'ef9ad40f8f8a0e2a1242c6d1909b504652039ba1522d18f0f7763174fa29d2b8',
 'msf/train.py':'0bcf8312f0690ecb402945ecbc591cc2e644477d40788a33d687ca24823e5de1',
 'scalers/V1_C_F1F2_50.npz':'d5147d1293fc65f0dace11b75abec215af7332df96d10540ed2303581a19aad2',
 OLD+'/train_msft.py':'eb4dbf5c6259703584ea4c274aa3846178b1cba1f24f2c6255ac6978f91c6918',
 OLD+'/F1_val_indices.txt':'3e9373873507d3ab94f8d4781e7657e0e0b607e6fc5b0bc15935676b30beda08',
 OLD+'/F2_val_indices.txt':'385beefed409c54b2298383c63ef84059aae2541280160be6d632ff02f49c2a3',
 'reports/_PILOT_S2/pilot_runner.py':'1c8949dc33679e272788b704def51e6458e3cd35d77ae7206fc3e94a29888579',
 'runs/P14_R1R2_R1_C50_S42/epoch_019.pt':'cf37b3b6ec4e0212cc36e98d1d6e36358735045d2227f1bf1971cbf32d37b24c',
}
CK='runs/P14_R1R2_R1_C50_S42/epoch_019.pt'
EXPORT_SOURCES={
 'code/p01_j2c2_info.m':'1ae9ffc5c5e2a87ff407ca3b61f521925d57dce4bde9d513503469ca02609483',
 'code/p02b_export_R.m':'3eed72756df86b0fefde94bbb825f6f9c314b00eeac9f8130a94a81cf9c9bbec',
}


def need(ok,msg):
    if not bool(ok): raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def check(p,h):
    p=Path(p);need(p.is_file() and not p.is_symlink() and sha(p)==h,'SHA_FAIL '+str(p));return p

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def put(p,s):
    with Path(p).open('x',encoding='utf-8',newline='\n') as f:f.write(s)

def js(p,obj):put(p,json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')

def csvout(p,rows):
    need(bool(rows),'CSV_EMPTY')
    with Path(p).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

def npzout(p,**kw):
    with Path(p).open('xb') as f:np.savez_compressed(f,**kw)

def record(label,**v):print(label+'='+json.dumps(v,sort_keys=True,allow_nan=False),flush=True)

def protect(root):
    # Hash only protected source/metadata, not concurrently changing S2 outputs.
    paths=list((root/'msf').rglob('*.py'))+list((root/'lock').glob('*.json'))
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(paths)}

def fault_sets(inj,meas):
    inj=np.asarray(inj);meas=np.asarray(meas)
    need(inj.shape==meas.shape==(208,2),'PROTOCOL_SHAPE')
    need(np.issubdtype(inj.dtype,np.integer) and np.issubdtype(meas.dtype,np.integer),'PROTOCOL_TYPE')
    endpoints=np.concatenate((inj,meas),axis=1)
    need(np.all((endpoints>=0)&(endpoints<16)),'PROTOCOL_0BASED')
    need(all(len(set(r))==4 for r in endpoints),'PROTOCOL_DISJOINT')
    sets=[()]+list(itertools.combinations(range(16),1))+list(itertools.combinations(range(16),2))
    ids=np.full((137,2),-1,np.int16);bad=np.zeros((137,208),bool)
    for i,S in enumerate(sets):
        ids[i,:len(S)]=S
        if S:bad[i]=np.isin(endpoints,S).any(axis=1)
    need(len(sets)==137 and not bad[0].any(),'FAULT_COUNT')
    need(np.all(bad[1:17].sum(axis=1)==52),'SINGLE_ELECTRODE_52')
    need(all(np.array_equal(bad[k],bad[a+1]|bad[b+1]) for k,(a,b) in enumerate(sets[17:],17)),'PAIR_UNION')
    need(np.all((~bad).sum(1)>0),'EMPTY_ACTIVE')
    return sets,ids,bad

def gain_inventory(root,d,bad):
    # Exactly the clean TRAIN reference statistic from G1. Same float64 norm.
    identity=read(root/G1/'identity.json');need(identity['schema']=='MSF_G_G1_V1' and identity['n_train']==160000,'G1_SCHEMA')
    need(identity['runner_sha256']==FIX[G1+'/runner.py'],'G1_RUNNER_IDENTITY')
    need(abs(float(identity['R_sim'])-R_TARGET)<=TOL_GAIN,'G1_IDENTITY_VALUE')
    latest=d.manifest_latest(root);norms=np.empty((137,160000),np.float64);pos=0
    active=[np.flatnonzero(~v) for v in bad];used=[];vals={};samples={}
    for dom in ('F1','F2'):
        vid=[int(x) for x in (root/OLD/f'{dom}_val_indices.txt').read_text(encoding='ascii').splitlines()]
        need(len(vid)==len(set(vid))==2000 and all(i%10==8 for i in vid),'VAL_ID_SET')
        wanted=set(vid);found={};train_seen=set();seen=set();counts=Counter();examples={}
        paths=sorted((root/'data_tok'/dom).glob('*.npz'));need(len(paths)==20,'SHARD_COUNT '+dom)
        for p in paths:
            d.frozen_file(p,latest);h=latest[d.keypath(p)]
            with np.load(p,allow_pickle=False) as a:
                need(str(a['system_id'].item())==dom,'DOMAIN')
                ix=a['source_index'];sp=a['split'].astype(str);cid=a['case_id'].astype(str)
                need(ix.shape==sp.shape==cid.shape==(5000,) and len(set(map(int,ix)))==5000,'SHARD_SCHEMA')
                need(Counter(sp)==Counter(train=4000,val=500,test=500) and np.array_equal(sp,np.where(ix%10==8,'val',np.where(ix%10==9,'test','train'))),'SPLIT')
                need(not seen.intersection(map(int,ix)),'DUPLICATE_INDEX');seen.update(map(int,ix));counts.update(sp)
                train=sp=='train';train_seen.update(map(int,ix[train]))
                # Whole NPZ members are decompressed by NumPy, but only TRAIN rows
                # contribute to the statistic; TEST rows are never scored or retained.
                ref=a['v_ref'];need(ref.shape==(5000,208),'REF_SHAPE')
                rr=ref[train].astype(np.float64);need(np.isfinite(rr).all(),'REF_FINITE')
                norms[0,pos:pos+4000]=np.linalg.norm(rr,axis=1)
                for k in range(1,137):
                    norms[k,pos:pos+4000]=np.linalg.norm(np.take(rr,active[k],axis=1),axis=1)
                for j in np.flatnonzero(sp=='val'):
                    q=int(ix[j])
                    if q in wanted:
                        found[q]=dict(domain=dom,source_index=q,case_id=str(cid[j]),source_path=p.relative_to(root).as_posix(),source_sha256=h,row=int(j))
                chosen=[int(j) for j in np.flatnonzero(sp=='val') if int(ix[j]) in vid[:10]]
                if chosen:
                    obj=a['v_obj'];need(obj.shape==ref.shape,'OBJ_SHAPE')
                    for j in chosen:examples[int(ix[j])]=(ref[j].astype(np.float64),obj[j].astype(np.float64))
                pos+=4000
            used.append(dict(domain=dom,path=p.relative_to(root).as_posix(),sha256=h,train_n=4000))
            print(f'GAIN_SHARD={p.name} TOTAL_TRAIN={pos}/160000',flush=True)
        need(counts==Counter(train=80000,val=10000,test=10000) and len(seen)==100000,'DOMAIN_COUNTS')
        need(len(train_seen)==80000 and set(found)==wanted and set(examples)==set(vid[:10]),'MEMBERSHIP')
        vals[dom]=[found[i] for i in vid];samples[dom]=[(found[i],*examples[i]) for i in vid[:10]]
    need(pos==160000 and np.isfinite(norms).all() and np.all(norms>0),'GAIN_NORM')
    # 1-D np.median matches the exact G1 operation; no squared-norm subtraction.
    gains=np.array([float(np.median(r,overwrite_input=True)) for r in norms],np.float64)
    err=abs(float(gains[0])-R_TARGET);need(err<=TOL_GAIN and abs(float(gains[0])-float(identity['R_sim']))<=TOL_GAIN,'R_SIM_EMPTY_MISMATCH '+repr(float(gains[0])))
    record('GAIN_EMPTY',R_sim=float(gains[0]),target=R_TARGET,identity=float(identity['R_sim']),abs_error=err,n=pos)
    return gains,used,vals,samples

def gn_inventory(root,out):
    # Scope: reference factors and reconstruction-source files, not real data.
    from scipy.io import whosmat
    rows=[]
    rx=re.compile(r'(jacob|j2c2|hpf|prior|rtr|gn[_-]?factor|gn[_-]?operator|r[_-]?gn|inv[_-]?tpl|recon[_-]?matrix|p02b[_-]?r[_-]?candidate|^(?:J|L|R|P|W|D|RM)\.)',re.I)
    paths=set()
    skip=re.compile(r'kit4|deng|lymph|real|test|_pilot_s1|_pilot_s2|__pycache__',re.I)
    # Reference tree and code tree; reports only specifically named candidates.
    # Never traverse data_tok, runs, results, or the active S2 directory.
    for base in (root/'ref',root/'code',root/'reports'):
        for folder,dirs,names in os.walk(base):
            dirs[:]=[v for v in dirs if not skip.search(v) and (base!=root/'reports' or rx.search(v) or v=='_PILOT_S3')]
            for name in names:
                p=Path(folder)/name
                if rx.search(name) and not skip.search(name) and p.suffix.lower() in ('.mat','.npz','.npy','.m'):
                    paths.add(p)
    # Inspect only directory entries / headers; no NPZ data or MATLAB execution.
    for p in sorted(paths):
        info='';status='HEADER_ONLY'
        try:
            if p.suffix.lower()=='.npz':
                with zipfile.ZipFile(p) as z: info=';'.join(z.namelist())
            elif p.suffix.lower()=='.mat':
                try:info=json.dumps(whosmat(p))
                except (NotImplementedError,ValueError):
                    import h5py
                    with h5py.File(p,'r') as z:info=';'.join(k for k in z.keys() if not k.startswith('#'))
            elif p.suffix.lower()=='.npy':
                with p.open('rb') as f:
                    ver=np.lib.format.read_magic(f)
                    if ver==(1,0):h=np.lib.format.read_array_header_1_0(f)
                    elif ver==(2,0):h=np.lib.format.read_array_header_2_0(f)
                    else:raise RuntimeError('NPY_HEADER_VERSION')
                    info=repr(h)
            else:status='SOURCE_PATH_ONLY'
        except Exception as e:status='HEADER_UNREADABLE';info=repr(e)
        rows.append(dict(path=p.relative_to(root).as_posix(),bytes=p.stat().st_size,status=status,keys=info))
    if not rows:rows=[dict(path='',bytes=0,status='NO_CANDIDATES_IN_SCOPED_INVENTORY',keys='')]
    csvout(out/'gn_source_inventory.csv',rows)
    for k,h in EXPORT_SOURCES.items():
        p=root/k;record('GN_EXPORT_SOURCE',path=k,exists=p.is_file(),sha256=sha(p) if p.is_file() else '',archived_sha=h)
    # Find exact installed EIDORS source paths without running MATLAB or EIDORS.
    eidors=Path(r'E:\Tuan\eidors-v3.12-ng\eidors-v3.12-ng')
    target={'inv_solve_diff_GN_one_step.m','prior_gaussian_HPF.m','calc_jacobian.m','calc_jacobian_bkgnd.m','calc_RtR_prior.m','calc_meas_icov.m','calc_difference_data.m','calc_hyperparameter.m','calc_slices.m'}
    erows=[]
    if eidors.is_dir():
        for folder,dirs,names in os.walk(eidors):
            dirs[:]=[v for v in dirs if v not in ('.git','__pycache__')]
            for name in sorted(target.intersection(names)):
                p=Path(folder)/name;erows.append(dict(function=name,path=str(p),sha256=sha(p)))
    if not erows:erows=[dict(function='',path=str(eidors),sha256='')]
    csvout(out/'eidors_source_paths.csv',erows)
    record('EIDORS_SOURCE_INVENTORY',n=sum(bool(x['function']) for x in erows),root=str(eidors))
    return rows

class VerifiedGN:
    """Conditional, exact linear solve for an independently source-confirmed
    EIDORS factorization: R = step * P @ solve(J.T W J + lambda^2 RtR, J.T W D).

    Diagonal W and D only. L must be the actual RtR prior (not a guessed
    square root). Other solver forms must STOP for Director, not approximate.
    No claim that a matching R alone proves reduced-channel correctness.
    """
    def __init__(self,root,out,locked,lam,bad):
        from scipy import linalg
        self.linalg=linalg;self.bad=bad
        fp=out/'gn_factors.npz';cp=out/'gn_factors_contract.json'
        need(fp.is_file() and cp.is_file(),'GN_FACTORS_OR_SOURCE_CONTRACT_MISSING: STOP_FOR_DIRECTOR')
        c=read(cp)
        need(c.get('director_source_verified') is True and c.get('formula')=='P_STEP_SOLVE_JTWJ_PLUS_LAMBDA2_RTR_JTWD_DIAGONAL_W_D','GN_FORMULA_UNVERIFIED')
        need(c.get('prior')=='ACTUAL_EIDORS_RtR' and c.get('subset_rule')=='ROWS_J_DIAGONALS_W_D_FIXED_PRIOR_LAMBDA_STEP_RASTER','GN_SUBSET_RULE_UNVERIFIED')
        need(sha(fp)==c.get('factors_sha256'),'GN_FACTOR_SHA')
        need(c.get('locked_R_sha256')==FIX['ref/R_gn_hpf.npz'] and c.get('protocol_sha256')==FIX['ref/protocol_adj208.npz'],'GN_PROVENANCE')
        # Require source evidence for inverse solver and all transform factors.
        roles={'solver','prior','jacobian','difference_data','measurement_weight','raster','exporter'}
        src=c.get('sources',{})
        need(set(src)==roles,'GN_SOURCE_EVIDENCE_ROLES')
        for role,s in src.items():
            p=Path(s['path']);p=p if p.is_absolute() else root/p
            need(p.suffix.lower()=='.m','GN_SOURCE_EXTENSION');check(p,s['sha256'])
        with np.load(fp,allow_pickle=False) as z:
            need({'J','RtR','P','W_diag','D_diag','lambda','step_size'}.issubset(z.files),'GN_FACTOR_SCHEMA')
            self.J=np.asarray(z['J'],np.float64);self.L=np.asarray(z['RtR'],np.float64);self.P=np.asarray(z['P'],np.float64)
            self.w=np.asarray(z['W_diag'],np.float64);self.d=np.asarray(z['D_diag'],np.float64);self.lam=float(z['lambda'].item());self.step=float(z['step_size'].item())
        need(self.J.ndim==2 and self.J.shape[0]==208,'J_SHAPE');n=self.J.shape[1]
        need(self.L.shape==(n,n) and self.P.shape==(3228,n) and self.w.shape==self.d.shape==(208,),'GN_FACTOR_SHAPE')
        need(all(np.isfinite(v).all() for v in (self.J,self.L,self.P,self.w,self.d)) and np.all(self.w>0) and np.all(self.d!=0) and math.isfinite(self.step) and self.step!=0,'GN_FACTOR_FINITE')
        need(math.isfinite(lam) and lam>0 and abs(self.lam-lam)<=1e-15*max(1.,abs(lam)),'GN_LAMBDA_MISMATCH')
        rebuilt=self.compute(0);err=float(np.max(np.abs(rebuilt-locked))/np.max(np.abs(locked)))
        record('GN_REBUILD',relative_max_error=err,limit=TOL_R,lambda_value=lam,J_shape=list(self.J.shape),RtR_shape=list(self.L.shape),factor_sha256=sha(fp),contract_sha256=sha(cp))
        need(err<=TOL_R,'GN_REBUILD_FAIL '+repr(err));self.error=err;self.cache={0:rebuilt}
    def compute(self,k):
        A=~self.bad[k];J=self.J[A,:];w=self.w[A];d=self.d[A]
        JT_W=J.T*w[None,:];H=JT_W@J+self.lam**2*self.L
        X=self.linalg.solve(H,JT_W*d[None,:],assume_a='gen',check_finite=True)
        R=self.step*(self.P@X);need(R.shape==(3228,int(A.sum())) and np.isfinite(R).all(),'R_S_SHAPE_FINITE')
        return R
    def __call__(self,k):
        need(0<=k<137,'FAULT_ID')
        if k not in self.cache:self.cache[k]=self.compute(k)
        return self.cache[k]

def masked_class(base):
    import torch
    class MaskedMSF(base):
        def encode(self,z,*,channel_ids=None,v_ref=None,key_padding_mask=None):
            if key_padding_mask is None:
                return super().encode(z,channel_ids=channel_ids,v_ref=v_ref)
            need(z.ndim==2 and z.shape[1]==208,'MASKED_Z_SHAPE')
            mask=key_padding_mask.to(device=z.device);need(mask.dtype==torch.bool,'MASK_DTYPE')
            if mask.ndim==1:mask=mask.unsqueeze(0).expand(len(z),-1)
            need(mask.shape==z.shape and not bool(mask.all(1).any()),'MASK_SHAPE_OR_ALL_BAD')
            if not bool(mask.any()):return super().encode(z,channel_ids=channel_ids,v_ref=v_ref)
            need(not self.ref_token and v_ref is None,'MASKED_REF_TOKEN_UNAUTHORIZED')
            z=z.masked_fill(mask,0.);need(bool(torch.isfinite(z).all()),'MASKED_Z_NONFINITE')
            ids=self._ids(channel_ids,len(z),z.device);tok=self._embed_token(z,ids,0)
            latent=self.latents.unsqueeze(0).expand(len(z),-1,-1);block=self.encoder_cross
            # Exact original residual path, changing only the attention mask.
            q=block.norm_query(latent);kv=block.norm_context(tok)
            latent=latent+block.attn(q,kv,kv,key_padding_mask=mask,need_weights=False)[0]
            latent=latent+block.ff(block.norm_ff(latent))
            for sb in self.encoder_self:latent=sb(latent)
            return latent
        def forward(self,z,xy=None,*,channel_ids=None,v_ref=None,query_chunk=None,key_padding_mask=None):
            if key_padding_mask is None:return super().forward(z,xy,channel_ids=channel_ids,v_ref=v_ref,query_chunk=query_chunk)
            latent=self.encode(z,channel_ids=channel_ids,v_ref=v_ref,key_padding_mask=key_padding_mask)
            dense=xy is None;xy=self.coords64 if dense else xy
            is_support=hasattr(self,'decode_pair')
            outputs=self.decode_pair(latent,xy,query_chunk) if is_support else (self.decode(latent,xy,query_chunk),)
            if dense:
                mapped=[]
                for a in outputs:
                    im=a.new_zeros((len(z),64,64));im[:,self.mask64]=a;mapped.append(im)
                outputs=tuple(mapped)
            return outputs if is_support else outputs[0]
    return MaskedMSF

def maxerr(a,b):
    import torch
    aa=a if isinstance(a,tuple) else (a,);bb=b if isinstance(b,tuple) else (b,)
    need(len(aa)==len(bb),'OUTPUT_ARITY')
    need(all(x.shape==y.shape and bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all()) for x,y in zip(aa,bb)),'OUTPUT_FINITE')
    return max(float((x-y).abs().max()) for x,y in zip(aa,bb))

def attention_test(base,masked,bad,*,dense=True):
    import torch
    base.eval();masked.eval();need(all(v.device.type=='cpu' for v in masked.parameters()),'CPU_ONLY')
    rng=torch.Generator(device='cpu').manual_seed(42)
    z=torch.randn((2,208),generator=rng,dtype=torch.float32);none=torch.zeros_like(z,dtype=torch.bool)
    masks=torch.from_numpy(np.stack([bad[1],bad[17]]));altered=torch.where(masks,torch.randn(z.shape,generator=rng)*100,z)
    xy=None if dense else masked.coords64[:31];perm=torch.randperm(208,generator=rng)
    with torch.inference_mode():
        a=maxerr(base(z,xy),masked(z,xy,key_padding_mask=none))
        b=maxerr(masked(z,xy,key_padding_mask=masks),masked(altered,xy,key_padding_mask=masks))
        c=maxerr(masked(z,xy,key_padding_mask=masks),masked(z[:,perm],xy,channel_ids=perm,key_padding_mask=masks[:,perm]))
    record('ATTENTION_SELFTEST',no_fault=a,masked_random=b,permutation=c,permutation_limit=1e-5,dense=dense)
    need(a<=1e-6 and b<=1e-6 and c<1e-5,'ATTENTION_PARITY_FAIL')
    return dict(no_fault_maxerr=a,masked_random_maxerr=b,permutation_maxerr=c,permutation_limit=1e-5)

def data_input(delta_v,noisy_ref,k,bad,gains,R,rs,scaler,v1,disk,indices):
    """B2 formulas consume delta_v supplied by caller, with no implicit gain.
    MSF gain uses retained reference channels, V1 then zero masked z.
    No noise or gain fitting on real data. No approximation of R_S.
    """
    A=~bad[k];dv=np.asarray(delta_v,np.float64);ref=np.asarray(noisy_ref,np.float64)
    need(dv.shape==ref.shape==(208,) and np.isfinite(dv[A]).all() and np.isfinite(ref[A]).all(),'FAULT_INPUT')
    zero=np.zeros(208,np.float64);zero[A]=dv[A]
    norm=float(np.linalg.norm(ref[A]));need(norm>0 and math.isfinite(norm),'FAULT_REF_NORM')
    g=float(gains[k]/norm);need(g>0 and math.isfinite(g),'FAULT_GAIN')
    z=v1(g*zero,scaler);z[~A]=0.
    gnfa=rs(k)@dv[A];gnzero=R@zero
    need(gnfa.shape==gnzero.shape==(3228,) and np.isfinite(gnfa).all() and np.isfinite(gnzero).all() and np.isfinite(z).all() and np.all(z[~A]==0),'FAULT_FEATURES')
    def dense(v):
        f=np.zeros(4096,np.float32);f[indices-1]=v.astype(np.float32);return f.reshape(64,64,order='F')
    fa=dense(gnfa);zz=dense(gnzero)
    need(np.isfinite(fa).all() and np.isfinite(zz).all() and np.all(fa[~disk]==0) and np.all(zz[~disk]==0),'GN_DENSE')
    return dict(B2_FA=fa,B2_zero=zz,z=z,key_padding_mask=bad[k].copy(),gain=g,active_indices=np.flatnonzero(A))

def pairs(vals,sets):
    rows=[]
    for dom in ('F1','F2'):
        for e in vals[dom]:
            # Explicit interpretation: case index = source_index, domain not offset.
            seed=42+int(e['source_index']);ids=np.random.default_rng(seed).choice(np.arange(17,137),size=8,replace=False)
            need(len(set(map(int,ids)))==8,'VAL_PAIR_UNIQUENESS')
            for j,k in enumerate(ids):
                a,b=sets[int(k)];rows.append(dict(domain=dom,source_index=e['source_index'],case_id=e['case_id'],seed=seed,draw=j,fault_id=int(k),electrode_a_0based=a,electrode_b_0based=b,electrode_a_1based=a+1,electrode_b_1based=b+1))
    return rows

def selftest(model_path):
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(42)
    m=runpy.run_path(str(model_path));inj,meas,ang=m['toy_geometry']();sets,ids,bad=fault_sets(inj,meas)
    cfg=dict(d_model=32,latents=12,heads=4,self_blocks=2,ff_mult=2,query_chunk=77)
    base=m['MSFEIT'](config=cfg,inj=inj,meas=meas,angles=ang);masked=masked_class(m['MSFEIT'])(config=cfg,inj=inj,meas=meas,angles=ang)
    masked.load_state_dict(base.state_dict(),strict=True);att=attention_test(base,masked,bad,dense=False)
    # Exact synthetic normal equations. This tests algebra and shapes only;
    # it is NOT a reconstruction of the physical locked operator.
    from scipy import linalg
    rng=np.random.default_rng(42);disk=m['dense_query_geometry']()[1];idx=np.flatnonzero(disk.ravel(order='F'))+1
    test=object.__new__(VerifiedGN);test.linalg=linalg;test.bad=bad
    test.J=rng.normal(size=(208,7));test.L=np.eye(7);test.P=rng.normal(size=(3228,7))
    test.w=rng.uniform(.5,1.5,208);test.d=rng.uniform(.5,1.5,208);test.lam=.2;test.step=1.;test.cache={}
    R=test(0)
    dv=rng.normal(size=208);ref=rng.normal(size=208);sc=dict(mean=np.zeros(208),std=np.ones(208))
    def v1(x,s):return np.clip((x-s['mean'])/s['std'],-8,8).astype(np.float32)
    for k in (0,1,17):
        q=data_input(dv,ref,k,bad,np.ones(137),R,test,sc,v1,disk,idx)
        need(q['B2_FA'].shape==q['B2_zero'].shape==(64,64) and q['z'].shape==(208,),'TOY_DATA_SHAPE')
        A=~bad[k];J=test.J[A];W=np.diag(test.w[A]);D=np.diag(test.d[A])
        expected=test.P@np.linalg.solve(J.T@W@J+test.lam**2*test.L,J.T@W@D)
        need(np.max(np.abs(test(k)-expected))<1e-12,'TOY_EXACT_GN_ALGEBRA')
        if k==0:need(np.array_equal(q['B2_FA'],q['B2_zero']),'TOY_NO_FAULT_PARITY')
    vals={d:[dict(source_index=8,case_id=d+'_000008')] for d in ('F1','F2')}
    need(len(pairs(vals,sets))==16 and pairs(vals,sets)==pairs(vals,sets),'PAIR_SEED_TEST')
    record('LOCAL_SYNTHETIC_SELFTEST',status='PASS',fault_sets=137,single_removed=52,pair_removed_min=int(bad[17:].sum(1).min()),pair_removed_max=int(bad[17:].sum(1).max()),attention=att,GN='SYNTHETIC_EXACT_ALGEBRA_ONLY_NOT_PHYSICAL_REBUILD',train=False)

def main(root,spec_sha):
    root=root.resolve();out=root/OUT;report=root/REPORT
    need(root.name.lower()==ROOT_NAME and Path(__file__).resolve().parent==out,'INSTALL_ROOT')
    need(not report.exists() and not (out/'P0_started.json').exists(),'P0_ALREADY_ATTEMPTED_STOP')
    # Spec must be read and its exact hash explicitly supplied after local review.
    text=check(root/SPEC,spec_sha).read_text(encoding='utf-8-sig');need(text.strip(),'EMPTY_SPEC')
    print('=== DIRECTOR SPEC SOURCE ===\n'+text+'\n=== END DIRECTOR SPEC SOURCE ===',flush=True)
    js(out/'P0_started.json',dict(scope='P0_CPU_ONLY',spec_sha256=spec_sha,runner_sha256=sha(__file__),train=False,gpu=False))
    before=protect(root);status='FAIL';error='';details=[];stage='PREFLIGHT';start=time.perf_counter()
    try:
        for k,h in FIX.items():
            check(root/k,h);print(f'INPUT_SHA_PASS={k} SHA256={h}',flush=True)
        eff,parents=runpy.run_path(str(root/CHAIN))['chain'](root)
        need(len(parents)==17 and parents['lock_amendment_17.json']==FIX['lock/lock_amendment_17.json'],'CHAIN17')
        need(eff.get(CK)==FIX[CK] and eff.get(G1+'/runner.py')==FIX[G1+'/runner.py'] and eff.get(G1+'/identity.json')==FIX[G1+'/identity.json'],'LOCKED_INPUTS')
        sys.path.insert(0,str(root));import torch
        print('DEVICE=CPU CUDA_VISIBLE_DEVICES=-1 THREADS=1',flush=True)
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        need(os.environ.get('CUDA_VISIBLE_DEVICES')=='-1','GPU_NOT_HIDDEN')
        from msf import data as d,model_msf as m
        need(Path(d.__file__).resolve()==root/'msf/data.py' and Path(m.__file__).resolve()==root/'msf/model_msf.py','IMPORT_PATH')
        stage='FAULT_SETS';proto=root/'ref/protocol_adj208.npz'
        with np.load(proto,allow_pickle=False) as f:inj=f['inj'];meas=f['meas']
        sets,ids,bad=fault_sets(inj,meas)
        npzout(out/'fault_sets.npz',fault_id=np.arange(137,dtype=np.int16),electrodes_0based=ids,cardinality=np.array(list(map(len,sets)),np.int8),key_padding_mask=bad,active_mask=~bad,n_active=(~bad).sum(1),protocol_sha256=np.array(FIX['ref/protocol_adj208.npz']))
        info=dict(sets=137,single_removed=52,pair_removed_min=int(bad[17:].sum(1).min()),pair_removed_max=int(bad[17:].sum(1).max()),fault_sets_sha256=sha(out/'fault_sets.npz'))
        details.append(('1 Fault sets','PASS',info));record('FAULT_SETS_PASS',**info)
        stage='GAIN';gains,used,vals,samples=gain_inventory(root,d,bad)
        npzout(out/'fault_gain.npz',fault_id=np.arange(137),R_sim=gains,n_train=np.int64(160000),fault_sets_sha256=np.array(sha(out/'fault_sets.npz')))
        csvout(out/'fault_gain.csv',[dict(fault_id=k,electrodes_0based=';'.join(map(str,S)),n_active=int((~bad[k]).sum()),R_sim=repr(float(gains[k]))) for k,S in enumerate(sets)])
        csvout(out/'gain_train_sources.csv',used);csvout(out/'val_membership.csv',vals['F1']+vals['F2'])
        details.append(('2 Fault gain','PASS',dict(n_train=160000,R_sim_empty=float(gains[0]),abs_error=abs(float(gains[0])-R_TARGET),definition='Median clean reference L2 on retained channels; pooled F1/F2 train; float64',G1_runner_sha256=FIX[G1+'/runner.py'],G1_identity_sha256=FIX[G1+'/identity.json'])))
        stage='GN';inventory=gn_inventory(root,out)
        with np.load(root/'ref/j2c2_info.npz',allow_pickle=False) as a:
            disk=a['disk_mask'].astype(bool)
            lam=float(a['gn_hyperparameter_value'].item()) if 'gn_hyperparameter_value' in a.files else None
        lam_source='ref/j2c2_info.npz:gn_hyperparameter_value'
        if lam is None:
            key='ref/j2c2_info.mat';need(key in eff,'LAMBDA_MAT_NOT_LOCKED');check(root/key,eff[key])
            import h5py
            with h5py.File(root/key,'r') as a:
                v=a['j2c2_info']['gn_hyperparameter_value'];need(v.size==1,'LAMBDA_MAT_SCHEMA');lam=float(np.asarray(v).item())
            lam_source=key+':j2c2_info.gn_hyperparameter_value'
        with np.load(root/'ref/R_gn_hpf.npz',allow_pickle=False) as a:
            R=a['R'].astype(np.float64);idx=a['linear_index_matlab_1based'].astype(np.int64).reshape(-1);need(np.array_equal(a['disk_mask'].astype(bool),disk),'R_DISK')
        need(R.shape==(3228,208) and np.isfinite(R).all() and disk.shape==(64,64) and disk.sum()==3228 and np.array_equal(idx,np.flatnonzero(disk.ravel(order='F'))+1) and math.isfinite(lam) and lam>0,'R_GEOMETRY_LAMBDA')
        record('GN_EVIDENCE',lambda_value=lam,lambda_source=lam_source,inventory_count=len(inventory),expected_export_source='code/p02b_export_R.m',saved_model='ref/j2c2_info.mat')
        details.append(('3 GN source inventory','OBSERVED',dict(lambda_value=lam,lambda_source=lam_source,inventory='gn_source_inventory.csv',export_source='code/p02b_export_R.m',model_source='code/p01_j2c2_info.m',saved_model='ref/j2c2_info.mat')))
        rs=VerifiedGN(root,out,R,lam,bad)
        details.append(('3 GN rebuild','PASS',dict(relative_max_error=rs.error,limit=TOL_R,lambda_value=lam)))
        stage='MASKED_ATTENTION';ck=torch.load(root/CK,map_location='cpu',weights_only=True)
        need(ck['epoch']==19 and ck['variant']=='R1' and ck['schema']=='P14_R1R2_EPOCH_CKPT_V1','CK_SCHEMA')
        cfg=dict(ck['model_config']);cfg.pop('root',None);ps=cfg.pop('protocol_sha256',None);gs=cfg.pop('j2c2_sha256',None)
        need(ps==FIX['ref/protocol_adj208.npz'] and gs==FIX['ref/j2c2_info.npz'] and cfg.get('ref_token') is False,'CK_CONFIG')
        original=m.MSFEIT(root=root,config=cfg).eval();original.load_state_dict(ck['model_state_dict'],strict=True)
        masked=masked_class(m.MSFEIT)(root=root,config=cfg).eval();masked.load_state_dict(ck['model_state_dict'],strict=True)
        att=attention_test(original,masked,bad);details.append(('4 Masked MSFEIT','PASS',att))
        # Also verify support architecture parity using the exact S2 class.
        s2=runpy.run_path(str(root/'reports/_PILOT_S2/pilot_runner.py'));from msf import baselines as b
        _,P=s2['classes'](b,m);p=P(root=root,config=cfg).eval();missing,n=s2['load_body'](p,ck['model_state_dict'])
        pm=masked_class(P)(root=root,config=cfg).eval();pm.load_state_dict(p.state_dict(),strict=True)
        att2=attention_test(p,pm,bad);details.append(('4 Masked P-MSFS','PASS',dict(**att2,body_keys=n,missing_keys=missing)))
        stage='DATA_PATH';old=runpy.run_path(str(root/OLD/'train_msft.py'));sc=d.load_scaler(root,'C50');rows=[]
        for dom in ('F1','F2'):
            for i,(e,ref,obj) in enumerate(samples[dom]):
                # Explicit test only: representative 0,1,2 failed electrode sets.
                k=(0,1,17)[i%3];p0=e['source_index'];tag=1 if dom=='F1' else 2
                raw,nr,des=old['replay_noise'](ref,obj,train=False,seed=42,epoch=0,source_tag=tag,p=p0)
                raw2,des2,_=d.sample_noise(ref,obj,train=False,seed=42,epoch=0,source_tag=tag,p=p0);need(np.array_equal(raw,raw2) and np.array_equal(des,des2),'NOISE_PARITY')
                q=data_input(raw,nr,k,bad,gains,R,rs,sc,d.v1,disk,idx)
                need(len(q['active_indices'])==int((~bad[k]).sum()) and q['B2_FA'].shape==q['B2_zero'].shape==(64,64) and q['z'].shape==(208,),'DATA_PATH_SHAPES')
                if k==0:
                    g=gains[0]/np.linalg.norm(nr);need(np.array_equal(q['z'],d.v1(g*raw,sc)),'NO_FAULT_MSF_INPUT_PARITY')
                rows.append(dict(domain=dom,source_index=p0,case_id=e['case_id'],fault_id=k,n_active=len(q['active_indices']),gain=q['gain'],status='PASS',no_fault_GN_maxerr=float(np.max(np.abs(q['B2_FA']-q['B2_zero']))) if k==0 else ''))
        need(len(rows)==20,'INPUT_TEST_COUNT');csvout(out/'data_path_tests.csv',rows);details.append(('5 Data path','PASS',dict(n=20,F1=10,F2=10,fault_ids=[0,1,17],B2='raw noisy delta_v as specified',MSF='gain on retained ref then V1; zero failed tokens')))
        stage='VAL_PAIRS';rows=pairs(vals,sets);need(len(rows)==32000,'PAIR_COUNT');csvout(out/'val_pairs.csv',rows)
        details.append(('6 Validation pairs','PASS',dict(n_cases=4000,pairs_per_case=8,rows=len(rows),seed='42 + source_index',sha256=sha(out/'val_pairs.csv'))))
        status='PASS'
    except BaseException as exc:
        error=repr(exc);details.append((stage,'FAIL',dict(error=error)));print('P0_STOP_STAGE='+stage+' ERROR='+error,flush=True);traceback.print_exc()
    finally:
        try:need(before==protect(root),'PROTECTED_CHANGED');need(sha(root/SPEC)==spec_sha,'SPEC_CHANGED');print('MSF_LOCK_UNCHANGED=PASS',flush=True)
        except BaseException as exc:status='FAIL';error=repr(exc);details.append(('Protected integrity','FAIL',dict(error=error)))
        inventory={p.relative_to(root).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='output_sha256.json'}
        lines=['# PILOT S3-P0 — electrode-fault preparation','',f'Status: {status}. CPU only. No training, optimizer or S3 smoke.','',f'Director spec SHA-256: `{spec_sha}`',f'Runner SHA-256: `{sha(__file__)}`',f'Elapsed seconds: {time.perf_counter()-start:.3f}', '', '## Assertions and provenance']
        for name,s,v in details:lines.extend([f'### {name}: {s}','', '```json',json.dumps(v,indent=2,allow_nan=False),'```',''])
        lines+=['## Frozen input SHA-256']+[f'- `{k}`: `{h}`' for k,h in FIX.items()]+['']
        if status=='FAIL':lines+=['## Blocker',error,'Unexecuted later stages are NOT RUN. No R_S approximation.','If GN factors are absent/unverified: inspect the saved `ref/j2c2_info.mat` (`model`, `inv_tpl`) and `code/p02b_export_R.m` sections 3–5, local `reconstruct_gn` function, and installed EIDORS `inv_solve_diff_GN_one_step.m`, `prior_gaussian_HPF.m`, `calc_jacobian.m`, `calc_RtR_prior.m`, `calc_meas_icov.m`, `calc_difference_data.m`, `calc_slices.m`. The original exporter reads real data and has a commit path. DO NOT execute it. Export only verified simulation-independent factors under _PILOT_S3 after Director review.','']
        lines+=['## Output SHA-256 (report and registry excluded from self-hashing)']+[f'- `{k}`: `{h}`' for k,h in inventory.items()]+['',f'PILOT_S3_P0={status}','STOP_FOR_DIRECTOR']
        put(report,'\n'.join(lines)+'\n');inventory[REPORT]=sha(report);js(out/'output_sha256.json',inventory)
        print('REPORT_SHA256='+sha(report),flush=True);print('REGISTRY_SHA256='+sha(out/'output_sha256.json'),flush=True);print(f'PILOT_S3_P0={status}\nSTOP_FOR_DIRECTOR',flush=True)
    return 0 if status=='PASS' else 2

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--selftest':selftest(Path(sys.argv[2]))
    elif len(sys.argv)==4 and sys.argv[1]=='--p0':raise SystemExit(main(Path(sys.argv[2]),sys.argv[3]))
    else:raise SystemExit('usage: pilot_s3_p0.py --selftest model_msf.py | --p0 ROOT REVIEWED_SPEC_SHA256')

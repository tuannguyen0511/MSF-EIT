"""S3-1 HF2 preparation ONLY. Train/eval functions are dormant until a separate Director release.
No GPU, no optimizer construction, no backward, no full evaluation in the CLI.
"""
from __future__ import annotations
import os,sys,csv,json,hashlib,math,runpy,time,traceback,re,copy
from pathlib import Path
from collections import defaultdict
from decimal import Decimal as D
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
import numpy as np
import torch

BASE='reports/_PILOT_S3'; S2='reports/_PILOT_S2'; S3=BASE+'/S3_1_HF2'; SPEC='reports/DIRECTOR_SPEC_PILOT_S3.md'; REVIEW='reports/DIRECTOR_REVIEW_PILOT_S3_P0_COMPLETE.md'
CONVENTIONS='reports/DIRECTOR_REVIEW_PILOT_S3_1_CONVENTIONS.md'
HF2_REVIEW='reports/DIRECTOR_REVIEW_PILOT_S3_1_HF1.md'
HF1=BASE+'/S3_1_HF1'
GAIN_CONTRACT='results/P1_MSF_G/G2_freeze/contract.json'
HF1_FIXED={
 HF1+'/pilot_s3_1_hf1.py':'ee1d3582a2d6915f253695cbe4920c0e92cd07889348b1f268b1632f3180ca58',
 HF1+'/config.json':'73d1eef9e538b3777217023e8c3865874ee7d56efa59daf67fe0dcaabc96120e',
 HF1+'/output_sha256.json':'f8cfe762a4885c643e05057f7e6884c88b9c07f957bdd2489b0b3566f468e27d',
 HF1+'/final_receipt.json':'0250d099c1b6e5ccb1013aec606bc4367cdca934fc7570d427d1d692d23fd99e',
 HF1+'/S3_1_HF1_execution.log':'f6ae793289249642c43142e7a245948f8acf695c88d8adaf2f92859a3be027fc',
 'reports/PILOT_S3_1_HF1.md':'67a4050231dd36dc1d858f9acac4ae284d88822d2b507cad038723ff8cfe5313',
 REVIEW:'72a8c8629e28f8969f5037022f8e5731442ee6b670c955fbcbc192d9dd570300',
 CONVENTIONS:'f5c9afbbba0389e567ead10d0ecd928a1788de049f1b7cf3b099c771e3435628'}

PREVIOUS_RUNNER_SHA='153d641c344dd902d8867e3b1995f23b48bd101bc61629c75c3bb637492a5027'
SPEC_SHA='2a54584f6082bee9ae0c1005658a4a178b8f935d3e6795a0a66e9f936bf0ce88'
S2_RUNNER_SHA='1c8949dc33679e272788b704def51e6458e3cd35d77ae7206fc3e94a29888579'
S2_LAUNCH_SHA='e1d5559252476be5c3907f5738d041bae7237f9d35c129b38a649755ff92b170'
S2_SMOKE_REG='65653bbdcc5c399aa1ad17a3d1b884c8c3ff9b3461e7bee475d3479eec85b169'
S2_SMOKE_CFG='f1efd53f1d58125f96b803c9a595805ad92fc35551ceaa272d1c1400ac34405d'
S2_SMOKE_RESULT='a10f9024f865a2ac7fa366709a8e563b45fcf318b457b97972b02ce98509d458'
REGS={BASE+'/output_sha256.json':('11443354c52465ca7cc108045682f67ae7ae8ce26b5458c8c5279a9be4e42cc2',15),BASE+'/P0b/output_sha256.json':('5967b20c756e5bb72602656032a40344df0cb4a2202fc28d0243442a1187fed9',8),BASE+'/P0b_HF1/output_sha256.json':('8c9a81d1098998c1850e5464b710c41054444dcfa8496f8663d1d2b2df5c51af',25),BASE+'/P0b_HF2/output_sha256.json':('909576f53b71744bd9e7378f9f19984eed0e2c73dcf2e48c2d6247d0a3fe2a2f',13),BASE+'/P0b_HF3/output_sha256.json':('e6435c980773b95c3abf17b2af6612926efe246f62684cd77eec9184f20265e4',161)}
FIX={BASE+'/pilot_s3_p0.py':'d24943a0ee91f42b39a9a0f5b85b6c4b73c0ea18fae491c7138531a901d12a90',BASE+'/fault_sets.npz':'3c5f5ec4133bc6ab5c7d558d1c3ea32702790a7f6407ff9b270defbd4e6fee65',BASE+'/fault_gain.npz':'d6971570fd92e0952252254b8a1a0b0b69eec09e778d25142003a57bcf26b9a7',BASE+'/val_pairs.csv':'8c5fca83d80663ec5c8ce7b21f6d986aa64a2c2510edce05e804957b50f3f618',BASE+'/P0b/independent_data_tests.csv':'c5cf66c179df28efac7e33b7645732b34aa523f4913517a40444b3b48b70576b',BASE+'/P0b_HF1/gn_factors.npz':'2c6e23f12e85fd30785e2035bf73bc69560547edfce96c6e0554c4238e03c0a3',BASE+'/P0b_HF3/final_receipt.json':'4a4ac622b2b9f06bb1114bc88698586cb5182f4413ac3d30cf151cfebf25c058',BASE+'/P0b_HF3/HF3_execution.log':'ab9c9039b6f9fadaf4790459e80f19fad907c9ddaa2f34625166d820958fa870','reports/PILOT_S3_P0b_HF3.md':'4f4939eaa9381e513a3755afe43b96ea4403deb1b903759c949ee646310b4a8e',S2+'/pilot_runner.py':S2_RUNNER_SHA,S2+'/pilot_S2_full_launcher.py':S2_LAUNCH_SHA,S2+'/config.json':S2_SMOKE_CFG,S2+'/output_sha256.json':S2_SMOKE_REG,S2+'/smoke_result.json':S2_SMOKE_RESULT,SPEC:SPEC_SHA}
DOM=('F1','F2'); MET=('D_mask','D_imgB','D_half'); ARMS=('B0-rows','B2-zero','B2-FA','MSF-intact','MSF-FA'); BASELINES=ARMS[:3]; SEED=42; EPOCHS=8; N=160000; BATCH=128; MICRO=32; STEPS=1250; TOTAL=10000; WARMUP=300
PREVIOUS_BLOCKERS=[
 'B2: S2 projects gain-calibrated x=g_empty*raw (FP32); approved S3-P0 projects uncalibrated raw Delta v (FP64 operator). Architecture parity on identical input does not establish end-to-end parity. Director must settle voltage convention and numerical projection path for all B2 arms.',
 'B0-rows has no support logits. Spec includes it in D_mask Bbest1 but does not define a binary support prediction. Proposed (not approved): abs(GN)>0.05 with S2 ROI/cleanup, yielding D_mask=D_imgB.',
 'Decision spec overlaps GRAY/STOP and leaves residual cases unspecified. Candidate STOP precedence, explicit GRAY conditions, otherwise UNDEFINED_STOP_FOR_DIRECTOR (not a scientific STOP label). Confirm before execution.',
 'F2 sign clause: candidate compare the same baseline chosen by F1 single-fault D_mask (ties fixed arm order); confirm this comparator convention.'
]

def need(x,msg):
    if not bool(x): raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def check(p,h):
    p=Path(p);need(p.is_file() and not p.is_symlink() and sha(p)==h,'SHA_FAIL '+str(p));return p
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,s):
    with Path(p).open('x',encoding='utf-8',newline='\n') as f:f.write(s)
def js(p,o):put(p,json.dumps(o,indent=2,sort_keys=True,allow_nan=False)+'\n')
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csvout(p,r):
    need(bool(r),'EMPTY_CSV')
    with Path(p).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]),lineterminator='\n');w.writeheader();w.writerows(r)
def draw_fault(index):
    # index is exposure position, zero-based; shared across both FA arms.
    need(0<=int(index),'FAULT_INDEX');rng=np.random.default_rng(SEED+int(index));u=rng.random()
    return 0 if u<.5 else int(rng.integers(1,17)) if u<.8 else int(rng.integers(17,137))
def order_stream():
    rng=np.random.default_rng(42)
    for _ in range(EPOCHS):yield rng.permutation(N)
def rates(step):
    need(1<=step<=TOTAL,'LR_STEP')
    def one(top):return top*step/WARMUP if step<=WARMUP else 1e-6+(top-1e-6)*(1+math.cos(math.pi*(step-WARMUP)/(TOTAL-WARMUP)))/2
    return one(1e-4),one(1e-3)
def decision(m1,m0,best1,lo,s2m0,f2_delta):
    # Director-approved exhaustive and mutually exclusive STOP > GO > GRAY.
    need(all(math.isfinite(float(x)) for x in (m1,m0,best1,lo,s2m0,f2_delta)),'DECISION_NONFINITE')
    need(all(0<=float(x)<=1 for x in (m1,m0,best1,s2m0)),'DECISION_RANGE')
    m1,m0,best1,lo,s2m0,f2_delta=map(lambda x:D(str(x)),(m1,m0,best1,lo,s2m0,f2_delta));gap=m1-best1;miss_a=m0-D('.03')-m1;miss_c=s2m0-D('.01')-m0
    if gap<D('.01') or lo<=0:return 'STOP'
    if gap>=D('.03') and miss_a<=0 and miss_c<=0 and f2_delta>0:return 'GO'
    return 'GRAY'
def numerical_tests():
    f=np.array([draw_fault(i) for i in range(100000)],np.int16);counts=np.bincount(f,minlength=137);freq=np.array([counts[0],counts[1:17].sum(),counts[17:].sum()])/len(f);err=np.abs(freq-[.5,.3,.2]);need((err<=.005).all(),'FAULT_MIX')
    need(np.all(counts>0) and np.array_equal(f[:1000],[draw_fault(i) for i in range(1000)]),'FAULT_REPRO')
    # GO exact thresholds; GRAY lower/upper regions; STOP strict edge and CI edge.
    cases=[('GO_edge',(.89,.92,.86,.001,.93,.001),'GO'),('GRAY_lower',(.89,.92,.88,.001,.93,.001),'GRAY'),('GRAY_miss_a_edge',(.87,.92,.83,.001,.93,.001),'GRAY'),('STOP_gap',(.889,.92,.88,.001,.93,.001),'STOP'),('STOP_CI',(.89,.92,.85,0,.93,.001),'STOP'),('STOP_overlap',(.87,.92,.87,.001,.93,.001),'STOP'),('GRAY_F2_zero',(.89,.92,.85,.001,.93,0),'GRAY'),('GRAY_F2_negative',(.89,.92,.85,.001,.93,-.001),'GRAY'),('GRAY_large_miss_a',(.84,.92,.80,.001,.93,.001),'GRAY'),('GRAY_large_miss_c',(.89,.90,.85,.001,.95,.001),'GRAY')]
    ans=[dict(case=name,inputs=list(x),expected=y,actual=decision(*x)) for name,x,y in cases];need(all(x['actual']==x['expected'] for x in ans),'DECISION_FIXTURE')
    need(np.allclose(rates(300),(1e-4,1e-3)) and np.allclose(rates(10000),(1e-6,1e-6)),'LR')
    return dict(fault_counts=counts.tolist(),cardinality_counts=[int(counts[0]),int(counts[1:17].sum()),int(counts[17:].sum())],frequency=freq.tolist(),absolute_deviation=err.tolist(),fault_draw_sha256=hashlib.sha256(f.tobytes()).hexdigest(),decision_cases=ans)

def verified(root):
    """Read only closed registries; avoid all live S2/full files during prep."""
    for p,h in FIX.items():check(root/p,h)
    for reg,(h,n) in REGS.items():
        rr=read(check(root/reg,h));need(len(rr)==n,'REGISTRY_COUNT '+reg)
        for p,v in rr.items():
            if p.endswith('/P0_20261209_133438_680349.log'):v='8cc40ae4d1b650dd63f3c7603cb24ee7da7ef2fdfe191800b9a14ee086bd3eab'
            check(root/p,v)
        print('REGISTRY_PASS='+reg+' '+str(n),flush=True)
    result=read(root/BASE/'P0b_HF3/result.json');need(result['status']=='PASS' and result['route']=='B','HF3_GATE')
    hs={s['stage']:s['status'] for s in result['stages']};need(all(hs.get(k)=='PASS' for k in ('GN_SUFFICIENT','REDUCED_FACTOR_PARITY','GN_CACHE','GN_DATA_PATH','PROTECTED_INTEGRITY','SOURCE_SHA')),'HF3_STAGE')
    rec=read(root/BASE/'P0b_HF3/final_receipt.json');need(rec['status']=='PASS' and rec['verified_output_count']==161 and not rec['GPU'] and not rec['training'] and not rec['smoke'],'HF3_RECEIPT')
    contract=read(root/BASE/'P0b_HF3/gn_factors_contract.json');need(contract['director_source_verified'] and contract['sufficient_passed']==contract['sufficient_total']==10 and contract['necessary_relative_max_error']<=1e-6 and contract['hf3_route']=='B','GN_CONTRACT')
    r=runpy.run_path(str(root/S2/'pilot_runner.py'));p0=runpy.run_path(str(root/BASE/'pilot_s3_p0.py'));full=runpy.run_path(str(root/S2/'pilot_S2_full_launcher.py'))
    for k,h in r['FIX'].items():check(root/k,h)
    scfg=read(root/S2/'config.json');need(scfg['train_counts']=={'F1':80000,'F2':80000} and scfg['val_counts']=={'F1':2000,'F2':2000} and scfg['seed']==42 and not scfg['augmentation'],'S2_CONFIG')
    for k,h in scfg['id_sha256'].items():check(root/S2/k,h)
    for k,h in read(root/S2/'output_sha256.json').items():check(root/S2/k,h)
    need(read(root/S2/'smoke_result.json')['status']=='PASS','S2_SMOKE')
    hf1=read(root/BASE/'P0b_HF1/result.json');need(any(a['stage']=='MASKED_ATTENTION' and a['status']=='PASS' for a in hf1['stages']),'MASKED_ATTENTION_RECEIPT')
    return r,p0,full,scfg

def effective_gain_values(stored, contract_value):
    stored=np.asarray(stored,dtype=np.float64)
    need(stored.shape==(137,) and np.isfinite(stored).all() and np.all(stored>0),'GAIN_ARTIFACT_CONTENT')
    cv=float(contract_value);need(cv==12.5650935818076,'LOCKED_GAIN_VALUE')
    absolute=abs(float(stored[0])-cv);relative=absolute/abs(cv)
    diagnostics=dict(contract_R_sim=cv,recomputed_R_sim=float(stored[0]),absolute_error=absolute,relative_error=relative,limit=1e-12)
    print('GAIN_CONSISTENCY_DIAGNOSTIC='+json.dumps(diagnostics),flush=True)
    need(relative<=1e-12,'GAIN_CONSISTENCY')
    effective=stored.copy();effective[0]=cv
    return effective,diagnostics

class FaultInputs:
    def __init__(self,root,p0,d,b):
        self.root=root;self.d=d;self.b=b;self.sc=d.load_scaler(root,'C50')
        with np.load(root/'ref/protocol_adj208.npz',allow_pickle=False) as q:self.sets,ids,self.bad=p0['fault_sets'](q['inj'],q['meas'])
        with np.load(root/BASE/'fault_sets.npz',allow_pickle=False) as q:need(np.array_equal(self.bad,q['key_padding_mask']) and np.array_equal(ids,q['electrodes_0based']),'FAULT_MASK_PARITY')
        with np.load(root/BASE/'fault_gain.npz',allow_pickle=False) as q:stored=q['R_sim'].copy()
        self.gains,self.gain_consistency=effective_gain_values(stored,read(root/GAIN_CONTRACT)['R_sim'])
        with np.load(root/'ref/R_gn_hpf.npz',allow_pickle=False) as q:self.R=q['R'].astype(np.float64);self.disk=q['disk_mask'].astype(bool);self.idx=q['linear_index_matlab_1based'].astype(np.int64).ravel()
        need(self.disk.sum()==3228 and self.R.shape==(3228,208) and np.array_equal(self.idx,np.flatnonzero(self.disk.ravel(order='F'))+1),'GN_GEOMETRY')
        self.cache={};reg=rows(root/BASE/'P0b_HF3/R_S_manifest.csv');need(len(reg)==137,'CACHE_COUNT')
        for j,e in enumerate(reg):
            need(int(e['fault_id'])==j and int(e['n_active'])==int((~self.bad[j]).sum()) and int(e['rows'])==3228,'CACHE_ROW')
            path=check(root/e['path'],e['sha256']);need(path==root/BASE/f'P0b_HF3/R_S/R_S_{j:03d}.npz','CACHE_PATH')
            with np.load(path,allow_pickle=False) as z:
                a=np.flatnonzero(~self.bad[j]);R=z['R'];need(np.array_equal(z['active_indices'],a) and int(z['fault_id'])==j and np.array_equal(z['electrodes_0based'],ids[j]) and R.shape==(3228,len(a)) and R.dtype==np.float64 and np.isfinite(R).all(),'CACHE_CONTENT')
                if j==0:need(np.array_equal(R,self.R),'CACHE_ZERO_PARITY_FP64')
                self.cache[j]=np.ascontiguousarray(R,dtype=np.float32)
        need(np.array_equal(self.cache[0],self.R.astype(np.float32)),'CACHE_ZERO_PARITY_FP32')
        self.projector=b.GNVoltageProjector(b.load_frozen_operator(root)).eval()
        need(self.projector.R.dtype==torch.float32 and np.array_equal(self.projector.R.numpy(),self.R.astype(np.float32)),'LOCKED_PROJECTOR')
        self.device_ops={}
    def project_gn(self,calibrated,ks,arm,device):
        # Exact S2 FP32 order: calibrated voltage cast first, F.linear then C-order scatter.
        # For intact or zero-filled use the actual S2 projector (locked R).
        device=torch.device(device);x=torch.from_numpy(np.ascontiguousarray(calibrated,dtype=np.float32)).to(device)
        proj=self.projector.to(device);need(x.dtype==proj.R.dtype==torch.float32,'PROJECTOR_DTYPE')
        with torch.inference_mode(),torch.autocast(device_type=device.type,enabled=False):
            if arm=='B2-zero' or np.all(ks==0):return proj(x).cpu().numpy()
            dense=x.new_zeros((len(ks),64,64))
            for k in np.unique(ks):
                take=np.flatnonzero(ks==k);ix=torch.from_numpy(take).to(device);xx=x.index_select(0,ix)
                if k==0:im=proj(xx)
                else:
                    active=np.flatnonzero(~self.bad[k]);key=(str(device),int(k))
                    if key not in self.device_ops:self.device_ops[key]=torch.from_numpy(self.cache[int(k)]).to(device)
                    rr=self.device_ops[key];need(rr.dtype==torch.float32,'REDUCED_DTYPE')
                    inside=torch.nn.functional.linear(xx.index_select(1,torch.from_numpy(active).to(device)),rr)
                    pixels=inside.new_zeros((len(inside),4096));pixels=pixels.scatter(1,proj.idx_c.expand(len(inside),-1),inside);im=pixels.reshape(-1,64,64)
                dense.index_copy_(0,ix,im)
        return dense.cpu().numpy()
    def batch(self,raw,nr,ks,arm,device='cpu'):
        need(arm in ARMS,'ARM');raw=np.asarray(raw,np.float64);nr=np.asarray(nr,np.float64);ks=np.asarray(ks,np.int64);need(np.all((ks>=0)&(ks<137)),'FAULT_ID');bad=self.bad[ks];need(raw.shape==nr.shape==bad.shape==(len(ks),208),'FEATURE_SHAPE');need(np.isfinite(raw[~bad]).all() and np.isfinite(nr[~bad]).all(),'INPUT_FINITE')
        gains=np.empty(len(ks),np.float64)
        for i,k in enumerate(ks):
            # S2 intact norm and division, unchanged float64 order.
            norm=float(np.linalg.norm(nr[i] if k==0 else nr[i,~bad[i]]));need(np.isfinite(norm) and norm>0,'GAIN_NORM');gains[i]=float(self.gains[k]/norm)
        need(np.isfinite(gains).all() and np.all(gains>0),'GAIN_FINITE')
        calibrated=np.stack([gains[i]*(raw[i] if ks[i]==0 else np.where(bad[i],0.,raw[i])) for i in range(len(ks))])
        if arm.startswith('MSF'):
            z=np.stack([self.d.v1(x,self.sc) for x in calibrated]);z[bad]=0.;need(np.isfinite(z).all(),'MSF_FEATURE_FINITE');return z.astype(np.float32),bad,gains
        dense=self.project_gn(calibrated,ks,arm,device);need(dense.dtype==np.float32 and np.isfinite(dense).all() and np.all(dense[:,~self.disk]==0),'GN_FEATURE_FINITE');return dense,bad,gains

def load_pairs(root,vals):
    p=rows(root/BASE/'val_pairs.csv');m=defaultdict(list);key=lambda e:(e['domain'],int(e['source_index']),e['case_id'])
    for e in p:
        k=key(e);need(int(e['seed'])==42+k[1] and int(e['draw'])==len(m[k]) and 17<=int(e['fault_id'])<=136,'PAIR_ROW');m[k].append(int(e['fault_id']))
    need(len(p)==32000 and len(vals)==len(m)==4000 and {key(e) for e in vals}==set(m) and all(len(set(v))==len(v)==8 for v in m.values()),'PAIR_MEMBERSHIP')
    return m

def selected_s2(root):
    """Future invocation only. Match report table, sealed selection and registry."""
    full=root/S2/'full';report=root/'reports/PILOT_S2_report.md';reg=read(full/'output_sha256.json');res=read(full/'result.json');need(res['status']=='DONE' and res['epochs_per_model']==20 and res['steps_per_model']==25000 and res['input_digest_parity'],'S2_NOT_COMPLETE');need(not res['test_inference'] and not res['real_data_read'],'S2_SCOPE');check(report,reg[report.relative_to(root).as_posix()]);sel=read(check(full/'selection_frozen.json',res['selection_sha256']));need(sel['best']==res['best'] and not sel['sweep_used_for_selection'],'SELECTION_MISMATCH');text=report.read_text(encoding='utf-8');out={}
    for k in ('B2','MSF'):
        a=sel['best'][k];ep=int(a['epoch']);p=full/a['checkpoint'];need(1<=ep<=20 and p.name==f'{k}_epoch_{ep:02d}.pt','SELECTED_CHECKPOINT_PATH');need(re.search(r'^\|\s*'+k+r'\s*\|\s*'+str(ep)+r'\s*\|[^|]*\|\s*'+a['sha256']+r'\s*\|',text,re.M) is not None,'SELECTED_SHA_NOT_IN_REPORT');check(p,a['sha256']);need(reg[p.relative_to(root).as_posix()]==a['sha256'],'SELECTED_REGISTRY');out[k]=dict(path=str(p),sha256=a['sha256'],epoch=ep,F1_noisy_D_mask=next(x['D_mask'] for x in a['metrics'] if x['domain']=='F1' and x['view']=='noisy'))
    return out

def create_model(root,r,p0,b,m,method,selected,masked):
    P,Q=r['classes'](b,m);ck=torch.load(selected[method]['path'],map_location='cpu',weights_only=True);need(ck['method']==method and ck['epoch']==selected[method]['epoch'],'S2_CHECKPOINT_ID');state=ck['model_state_dict']
    if method=='B2':model=P(float(state['gn_std'].item()))
    else:model=(p0['masked_class'](Q) if masked else Q)(root=root,config=m.CFG)
    model.load_state_dict(state,strict=True);return model.float()

def cpu_parity(root,r,p0,old,fi,b,m,vals,scfg):
    # CPU models with synthetic weights; four actual frozen validation frame pairs.
    # Both image and support outputs compared; no checkpoint S2 full read while S2 runs.
    torch.manual_seed(42);P,Q=r['classes'](b,m);Pmodel=P(1.).eval();cfg=dict(d_model=32,latents=12,heads=4,self_blocks=2,ff_mult=2,query_chunk=128);orig=Q(root=root,config=cfg).eval();masked=p0['masked_class'](Q)(root=root,config=cfg).eval();masked.load_state_dict(orig.state_dict(),strict=True)
    # Exact four entries, two per domain; metadata/frames only, no test/real.
    helper=runpy.run_path(str(root/BASE/'P0b_HF1/pilot_s3_p0b_hf1.py'));rr=helper['sample_rows'](root,[e for dom in DOM for e in [v for v in vals if v['domain']==dom][:2]],'val',p0)
    raw=[];nr=[];xs=[];zs=[];gs=[]
    for e,a,c in rr:
        p=int(e['source_index']);dom=e['domain'];dv,n,des=old['replay_noise'](a,c,train=False,seed=42,epoch=0,source_tag=1 if dom=='F1' else 2,p=p);dv2,des2,_=fi.d.sample_noise(a,c,train=False,seed=42,epoch=0,source_tag=1 if dom=='F1' else 2,p=p);need(np.array_equal(dv,dv2) and np.array_equal(des,des2),'NOISE_PARITY');q=old['calibrated_input'](dv,n,fi.sc,train=False,seed=42,epoch=0,domain=dom,p=p,enable_aug=False,R=float(scfg['R_sim']));raw.append(dv);nr.append(n);xs.append(q['x'].astype(np.float32));zs.append(q['z']);gs.append(q['gain'])
    raw=np.stack(raw);nr=np.stack(nr);ks=np.zeros(4,np.int64);z,mask,g=fi.batch(raw,nr,ks,'MSF-FA');gn,_,gfa=fi.batch(raw,nr,ks,'B2-FA');zero,_,gzero=fi.batch(raw,nr,ks,'B2-zero');b0,_,gb0=fi.batch(raw,nr,ks,'B0-rows');zint,_,gint=fi.batch(raw,nr,ks,'MSF-intact');proj=b.GNVoltageProjector(b.load_frozen_operator(root)).eval();x=torch.from_numpy(np.stack(xs));z2=torch.from_numpy(np.stack(zs));gn=torch.from_numpy(gn);zero=torch.from_numpy(zero)
    same=copy.deepcopy(Pmodel).eval()
    with torch.inference_mode():
        s2gn=proj(x);base=Pmodel(s2gn);same_input=p0['maxerr'](base,same(s2gn));b2_end=p0['maxerr'](base,same(gn));b2zero_end=p0['maxerr'](base,same(zero));msf_end=p0['maxerr'](orig(z2),masked(torch.from_numpy(z),key_padding_mask=torch.from_numpy(mask)));msf_same=p0['maxerr'](orig(z2),masked(z2,key_padding_mask=torch.from_numpy(mask)))
    gnerr=float((s2gn-gn).abs().max());zerr=float(np.max(np.abs(z-np.stack(zs))));gn_zero=float((gn-zero).abs().max());gain_errors={name:float(np.max(np.abs(value-np.asarray(gs)))) for name,value in zip(ARMS,(gb0,gzero,gfa,gint,g))};gerr=max(gain_errors.values());b0e=float(np.max(np.abs(b0-gn.numpy())));mse=float(np.max(np.abs(zint-z)))
    return dict(gerr=gerr,b0e=b0e,mse=mse,gain_errors_by_arm=gain_errors,gain_consistency=fi.gain_consistency,gain_maxerr=gerr,B0_FA_input_maxerr=b0e,MSF_intact_FA_input_maxerr=mse,projection_order='S2 float64 gain/multiply, float32 cast, F.linear, C-order scatter; same CPU device and batch',samples=[e['case_id'] for e,a,c in rr],synthetic_weights=True,B2_same_GN_forward_maxerr=same_input,MSF_same_z_forward_maxerr=msf_same,B2_S2_vs_S3_input_maxerr=gnerr,B2_FA_vs_zero_input_maxerr=gn_zero,B2_end_to_end_maxerr=b2_end,B2_zero_end_to_end_maxerr=b2zero_end,MSF_input_maxerr=zerr,MSF_end_to_end_maxerr=msf_end,S2_gain=gs,S3_gain=g.tolist(),forward_pass=same_input<=1e-6 and msf_same<=1e-6,end_to_end_pass=max(b2_end,b2zero_end,msf_end)<=1e-6 and gnerr<=1e-6 and zerr<=1e-6,exact_intermediate_pass=gerr==b0e==mse==0,bit_identical_inputs=gnerr==zerr==gn_zero==0)

def synthetic_parity(r,p0,old,b,m,d):
    torch.manual_seed(42);rng=np.random.default_rng(42);P,Q=r['classes'](b,m);inj,meas,angles=m.toy_geometry();sets,ids,bad=p0['fault_sets'](inj,meas)
    cfg=dict(d_model=32,latents=12,heads=4,self_blocks=2,ff_mult=2,query_chunk=128);orig=Q(config=cfg,inj=inj,meas=meas,angles=angles).eval();masked=p0['masked_class'](Q)(config=cfg,inj=inj,meas=meas,angles=angles).eval();masked.load_state_dict(orig.state_dict(),strict=True);model=P(1.).eval()
    fi=object.__new__(FaultInputs);fi.d=d;fi.sc={'mean':np.zeros(208),'std':np.ones(208)};fi.sets=sets;fi.bad=bad;fi.gains=np.ones(137)*12.565093581807567;fi.disk=b.disk_geometry();fi.idx=np.flatnonzero(fi.disk.ravel(order='F'))+1;fi.R=rng.normal(0,.1,(3228,208));fi.cache={k:np.ascontiguousarray(fi.R[:,~bad[k]],np.float32) for k in (0,1,17,66)};fi.projector=b.GNVoltageProjector(b.validate_operator(fi.R,fi.disk,fi.idx)).eval();fi.device_ops={}
    nr=rng.normal(.05,.01,(4,208));raw=rng.normal(0,.02,(4,208));ks=np.zeros(4,np.int64);oldx=[];oldz=[];oldg=[]
    for i in range(4):
        q=old['calibrated_input'](raw[i],nr[i],fi.sc,train=False,seed=42,epoch=0,domain='F1',p=i,enable_aug=False,R=fi.gains[0]);oldx.append(q['x'].astype(np.float32));oldz.append(q['z']);oldg.append(q['gain'])
    z,mask,g=fi.batch(raw,nr,ks,'MSF-FA');gn,_,_=fi.batch(raw,nr,ks,'B2-FA');zero,_,_=fi.batch(raw,nr,ks,'B2-zero');b0,_,_=fi.batch(raw,nr,ks,'B0-rows');ref=b.GNVoltageProjector(b.validate_operator(fi.R,fi.disk,fi.idx)).eval()(torch.from_numpy(np.stack(oldx)))
    with torch.inference_mode():
        base=model(ref);be=p0['maxerr'](base,model(torch.from_numpy(gn)));ze=p0['maxerr'](base,model(torch.from_numpy(zero)));me=p0['maxerr'](orig(torch.from_numpy(np.stack(oldz))),masked(torch.from_numpy(z),key_padding_mask=torch.from_numpy(mask)))
    ge=float((ref-torch.from_numpy(gn)).abs().max());zerr=float(np.max(np.abs(z-np.stack(oldz))));gerr=float(np.max(np.abs(g-np.array(oldg))));b0e=float(np.max(np.abs(b0-gn)))
    # Mixed-fault projector shape/order and gain check using the SAME feature code.
    kf=np.array([0,1,17,66]);a,badf,gf=fi.batch(raw,nr,kf,'B2-FA');az,_,_=fi.batch(raw,nr,kf,'B2-zero');mz,_,_=fi.batch(raw,nr,kf,'MSF-FA');b0f,_,_=fi.batch(raw,nr,kf,'B0-rows');need(np.array_equal(a,b0f) and np.all(mz[badf]==0) and np.isfinite(az).all(),'MIXED_FAULT_FEATURES')
    for i,k in enumerate(kf):
        keep=~badf[i];need(gf[i]==float(fi.gains[k]/float(np.linalg.norm(nr[i,keep]))),'MIXED_GAIN');xx=torch.from_numpy((gf[i]*raw[i,keep]).astype(np.float32))[None,:];inside=torch.nn.functional.linear(xx,torch.from_numpy(fi.cache[int(k)]));expect=inside.new_zeros((1,4096)).scatter(1,fi.projector.idx_c[None,:],inside).reshape(64,64).numpy();need(np.array_equal(a[i],expect),'MIXED_RASTER')
    y=np.zeros((64,64),np.float32);y[20:23,20:23]=.4;y[38:41,38:41]=-.4;im=y.copy();im[28,28]=.4;roi=r['eroded'](fi.disk);mm=r['metrics'](im,np.abs(im)>.05,y,fi.disk,roi);need(mm['D_mask']==mm['D_imgB']==1.,'B0_METRIC_FIXTURE')
    return dict(synthetic=True,samples=4,B2_input_maxerr=ge,B2_end_to_end_maxerr=be,B2_zero_end_to_end_maxerr=ze,MSF_input_maxerr=zerr,MSF_end_to_end_maxerr=me,B0_FA_input_maxerr=b0e,gain_maxerr=gerr,B0_metric=mm,mixed_fault_sets=kf.tolist(),mixed_fault_features_pass=True,passed=max(be,ze,me,ge,zerr,gerr,b0e)<=1e-6)

# ---- Dormant full-study functions (not executed by S3-1 CLI) ----
class DataCache:
    def __init__(self,root,old,r,d,sc,R,entries,split):
        need(split in ('train','val') and all(e['domain'] in DOM and e['split']==split for e in entries),'SCOPE');self.c=r['Cache'](old,root,entries,split,sc,R,d);self.entries=entries;self.old=old;self.d=d;self.split=split
    def frames(self,inds,epoch):
        raw=[];nr=[];snr=[]
        for i in inds:
            e=self.entries[i];a=self.c.refs[i];b=self.c.objs[i];p=e['source_index'];tag=1 if e['domain']=='F1' else 2;v,n,s=self.old['replay_noise'](a,b,train=self.split=='train',seed=42,epoch=epoch,source_tag=tag,p=p);v2,s2,_=self.d.sample_noise(a,b,train=self.split=='train',seed=42,epoch=epoch,source_tag=tag,p=p);need(np.array_equal(v,v2) and np.array_equal(s,s2),'NOISE_PARITY');raw.append(v);nr.append(n);snr.append(s)
        return np.stack(raw),np.stack(nr),np.stack(snr),self.c.ys[inds]

def forward(model,arm,x,bad,device):
    x=torch.from_numpy(x).to(device);mask=torch.from_numpy(bad).to(device)
    if arm=='B0-rows':return x,None
    return model(x,key_padding_mask=mask) if arm.startswith('MSF') else model(x)

def evaluate(model,arm,dc,fi,r,pairs,device,epoch,path,*,b0_support_rule):
    # One case x 25 faults, shared noisy frame per case. No pseudoreplication.
    # Director-approved B0 D_mask = D_imgB, identical ROI and cleanup.
    need(arm!='B0-rows' or b0_support_rule=='abs_image_gt_0.05','B0_SUPPORT_POLICY_MISMATCH')
    if model is not None:model.eval()
    roi=r['eroded'](fi.disk);result=[];ids=[];ks=[];cache={}
    for i,e in enumerate(dc.entries):
        key=(e['domain'],e['source_index'],e['case_id']);fs=list(range(17))+pairs[key];need(len(set(fs))==25,'EVAL_FAULT_COUNT');ids.extend([i]*25);ks.extend(fs)
    with torch.inference_mode():
        for j in range(0,len(ids),32):
            ii=np.asarray(ids[j:j+32]);kk=np.asarray(ks[j:j+32]);raw,nr,snr,y=dc.frames(ii,0);x,bad,g=fi.batch(raw,nr,kk,arm,device=device);im,s=forward(model,arm,x,bad,device);need(torch.isfinite(im).all().item() and (s is None or torch.isfinite(s).all().item()),'EVAL_NONFINITE');im=im.cpu().numpy();support=(np.abs(im)>.05) if s is None else (s.sigmoid()>.5).cpu().numpy()
            for h,i in enumerate(ii):
                e=dc.entries[i];gt=np.zeros((64,64),np.float32);gt[fi.disk]=y[h];k=int(kk[h]);result.append(dict(arm=arm,epoch=epoch,domain=e['domain'],case_id=e['case_id'],source_index=e['source_index'],fault_id=k,fault_count=len(fi.sets[k]),n_active=int((~bad[h]).sum()),gain=g[h],frame_snr_ref_db=snr[h,0],frame_snr_obj_db=snr[h,1],**r['metrics'](im[h],support[h],gt,fi.disk,roi)))
    need(len(result)==len(dc.entries)*25,'VAL_COUNT');csvout(path,result);return result

def aggregate(rr):
    # Per-case within cardinality first, then per-domain mean. Validate all counts.
    groups=defaultdict(list)
    for e in rr:groups[(e['domain'],int(e['source_index']),e['case_id'],int(e['fault_count']))].append(e)
    case={}
    for k,a in groups.items():
        need(len(a)==[1,16,8][k[3]] and len({int(e['fault_id']) for e in a})==len(a),'FAULT_REPLICATES');case[k]=np.mean([[float(e[m]) for m in MET] for e in a],axis=0)
    means={}
    for d in DOM:
        for k in range(3):
            aa=[v for (dom,_,_,n),v in case.items() if dom==d and n==k];need(len(aa)==2000,'DOMAIN_COUNT');means[(d,k)]=np.mean(aa,axis=0)
    score=float(np.mean([sum(w*means[(d,k)][0] for k,w in enumerate((.5,.3,.2))) for d in DOM]));return case,means,score

def train_arm(model,arm,dc,val,fi,r,t,norm,pairs,device,out,config_sha,*,b0_support_rule):
    # Only reachable from a separately authorized future release, never from main().
    body=[p for k,p in model.named_parameters() if not k.startswith('support_head.')];head=list(model.support_head.parameters());need(len({id(x) for x in body+head})==len(list(model.parameters())),'PARAMETER_GROUPS');opt=torch.optim.AdamW([dict(params=body,lr=1e-4),dict(params=head,lr=1e-3)],betas=(.9,.999),weight_decay=.01);mask=torch.from_numpy(fi.disk).to(device);step=0;best=None;digests=[]
    for ep,order in enumerate(order_stream(),1):
        model.train();digest=hashlib.sha256();stem=f'{arm}_epoch_{ep:02d}';stepfile=out/(stem+'_steps.csv');start=time.perf_counter()
        with stepfile.open('x',encoding='utf-8',newline='') as f:
            fields=['epoch','step','global_sample_index','domain','source_index','case_id','fault_id','snr_ref_db','snr_obj_db','body_lr','head_lr','loss','image','bce','one_minus_softdice'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for j in range(0,N,BATCH):
                inds=order[j:j+BATCH];glob=np.arange((ep-1)*N+j,(ep-1)*N+j+BATCH);ks=np.array([draw_fault(i) for i in glob]);raw,nr,snr,y=dc.frames(inds,ep-1);tags=[dc.entries[i]['domain'] for i in inds];step+=1;lr=rates(step);opt.param_groups[0]['lr'],opt.param_groups[1]['lr']=lr;opt.zero_grad(set_to_none=True);losses=defaultdict(float)
                for a in range(0,BATCH,MICRO):
                    sl=slice(a,a+MICRO);x,bad,_=fi.batch(raw[sl],nr[sl],ks[sl],arm,device=device);im,logits=forward(model,arm,x,bad,device);parts=r['loss_parts'](im,logits,torch.from_numpy(y[sl]).to(device),mask,tags[sl],norm,t.branch_loss);r['finite'](parts.values(),'LOSS');(parts['total']*.25).backward()
                    for k,v in parts.items():losses[k]+=float(v.detach().item())*.25
                r['finite']((p.grad for p in model.parameters()),'GRAD');opt.step();r['finite'](model.parameters(),'PARAM');r['finite']((v for s in opt.state.values() for v in s.values() if torch.is_tensor(v)),'OPT');r['finite']((v for v in model.buffers() if torch.is_floating_point(v)),'BUFFER')
                for h,i in enumerate(inds):
                    e=dc.entries[i];writer.writerow(dict(epoch=ep,step=step,global_sample_index=int(glob[h]),domain=e['domain'],source_index=e['source_index'],case_id=e['case_id'],fault_id=int(ks[h]),snr_ref_db=snr[h,0],snr_obj_db=snr[h,1],body_lr=lr[0],head_lr=lr[1],loss=losses['total'],image=losses['image'],bce=losses['bce'],one_minus_softdice=losses['one_minus_softdice']))
                    digest.update(f"{e['domain']}|{e['source_index']}|{int(ks[h])}\n".encode())
                digest.update(raw.tobytes());digest.update(nr.tobytes());digest.update(y.tobytes());f.flush()
                if step%100==0:print(f'{arm} ep={ep} step={step} loss={losses["total"]:.8g}',flush=True)
        need(step==ep*STEPS,'STEPS');digests.append(digest.hexdigest());vf=out/(stem+'_val.csv');rr=evaluate(model,arm,val,fi,r,pairs,device,ep,vf,b0_support_rule=b0_support_rule);_,means,score=aggregate(rr);cp=out/(stem+'.pt');need(not cp.exists(),'CK_EXISTS');torch.save(dict(method=arm,epoch=ep,global_step=step,model_state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer_state_dict=opt.state_dict(),config_sha256=config_sha),cp);rec=dict(epoch=ep,step=step,score=score,input_digest=digests[-1],seconds=time.perf_counter()-start,files={p.name:sha(p) for p in (cp,stepfile,vf)},means={f'{d}_{k}':v.tolist() for (d,k),v in means.items()});js(out/(stem+'_receipt.json'),rec)
        if best is None or score>best['score']:best=dict(epoch=ep,score=score,checkpoint=cp.name,sha256=sha(cp),val_csv=vf.name)
    need(step==TOTAL,'TRAIN_TOTAL');return best,digests

def summarize(selected_rows,full,s2_baseline):
    # Paired per-case bootstrap; F1 best baseline chosen once; same arm used for F2.
    acc={a:aggregate(selected_rows[a]) for a in ARMS};best=max(BASELINES,key=lambda a:acc[a][1][('F1',1)][0]);ci=[];summary=[];curves=[];drops=[]
    for a in ARMS:
        for d in DOM:
            for n in range(3):
                vals=acc[a][1][(d,n)];summary.append(dict(arm=a,domain=d,fault_count=n,n=2000,**dict(zip(MET,map(float,vals)))))
            for mi,m in enumerate(MET):drops.append(dict(arm=a,domain=d,metric=m,drop=float(acc[a][1][(d,0)][mi]-acc[a][1][(d,1)][mi])))
            for k in range(1,17):
                z=[r for r in selected_rows[a] if r['domain']==d and int(r['fault_id'])==k];need(len(z)==2000,'CURVE_N');curves.append(dict(arm=a,domain=d,electrode_0based=k-1,n=2000,**{m:float(np.mean([float(r[m]) for r in z])) for m in MET}))
    for a in ARMS:
        if a=='MSF-FA':continue
        for d in DOM:
            for n in range(3):
                keys=sorted(k for k in acc[a][0] if k[0]==d and k[3]==n);need(set(keys)=={k for k in acc['MSF-FA'][0] if k[0]==d and k[3]==n},'PAIR_KEYS');need(len(keys)==2000,'PAIR_N')
                for i,m in enumerate(MET):ci.append(dict(comparator=a,domain=d,fault_count=n,metric=m,**full['boot']([acc['MSF-FA'][0][k][i]-acc[a][0][k][i] for k in keys])))
    f1=next(x for x in ci if x['comparator']==best and x['domain']=='F1' and x['fault_count']==1 and x['metric']=='D_mask');f2=next(x for x in ci if x['comparator']==best and x['domain']=='F2' and x['fault_count']==1 and x['metric']=='D_mask');m0=float(acc['MSF-FA'][1][('F1',0)][0]);m1=float(acc['MSF-FA'][1][('F1',1)][0]);b1=float(acc[best][1][('F1',1)][0]);label=decision(m1,m0,b1,f1['ci_low'],s2_baseline,f2['mean_delta']);return dict(label=label,best_F1_baseline=best,M0=m0,M1=m1,Bbest1=b1,S2_MSF_F1=s2_baseline,F1_delta_CI=f1,F2_delta_CI=f2),summary,ci,curves,drops

def run_study(root,out,config,r,p0,full,scfg,fi,old,b,m,t,device):
    """Dormant full orchestration; future Director release must separately authorize FULL scope.
    No call site exists in S3-1 CLI. This does not authorize a run.
    """
    need(config.get('full_execution_authorized') is True and config.get('authorized_scope')=='FULL' and not config['blockers'],'S3_FULL_NOT_AUTHORIZED')
    need(config['B0_support_rule']=='abs_image_gt_0.05','B0_SUPPORT_POLICY_MISMATCH')
    need(device.type=='cuda','FUTURE_GPU_REQUIRED')
    selection=selected_s2(root);out.mkdir(exist_ok=False);js(out/'S2_selected_binding.json',selection)
    ids={k:[int(x) for x in check(root/S2/k,h).read_text().splitlines()] for k,h in scfg['id_sha256'].items()};entries=[];vals=[]
    for dom in DOM:
        inv=old['inventory'](root,dom);tr=inv['train'];need([e['source_index'] for e in tr]==ids[f'{dom}_train_ids.txt'] and len(tr)==80000,'TRAIN_ID_PARITY');entries.extend(tr);vv=old['select_entries'](inv['val'],ids[f'{dom}_val_ids.txt']);need(len(vv)==2000,'VAL_ID_PARITY');vals.extend(vv)
    expected=rows(root/BASE/'val_membership.csv');need([(e['domain'],e['source_index'],e['case_id']) for e in vals]==[(e['domain'],int(e['source_index']),e['case_id']) for e in expected],'VAL_CASE_ID_PARITY')
    need(len(entries)==N and len({(e['domain'],e['source_index']) for e in entries})==N,'TRAIN_UNIQUE');pairs=load_pairs(root,vals);dc=DataCache(root,old,r,fi.d,fi.sc,scfg['R_sim'],entries,'train');vc=DataCache(root,old,r,fi.d,fi.sc,scfg['R_sim'],vals,'val');norm=old['load_norm'](root);config_sha=sha(root/S3/'config.json');best={};digests={};selected_rows={}
    # Sequential train and selection. No extra evaluation of FA checkpoints.
    for arm,method in [('B2-FA','B2'),('MSF-FA','MSF')]:
        t.seed_everything(42);model=create_model(root,r,p0,b,m,method,selection,method=='MSF').to(device);best[arm],digests[arm]=train_arm(model,arm,dc,vc,fi,r,t,norm,pairs,device,out,config_sha,b0_support_rule=config['B0_support_rule']);del model
        candidates=[]
        for ep in range(1,9):
            stem=f'{arm}_epoch_{ep:02d}';receipt=read(out/(stem+'_receipt.json'))
            for name,h in receipt['files'].items():check(out/name,h)
            _,_,score=aggregate(rows(out/(stem+'_val.csv')));need(abs(score-receipt['score'])<=1e-15 and receipt['input_digest']==digests[arm][ep-1],'SELECTION_RECHECK');candidates.append((score,ep))
        score,ep=max(candidates,key=lambda x:(x[0],-x[1]));need(ep==best[arm]['epoch'] and abs(score-best[arm]['score'])<=1e-15,'EARLIEST_TIE_SELECTION');selected_rows[arm]=rows(out/best[arm]['val_csv'])
    need(digests['B2-FA']==digests['MSF-FA'],'SHARED_TRAIN_DRAW_PARITY');js(out/'selection_frozen.json',best)
    for arm,method in [('B0-rows',None),('B2-zero','B2'),('MSF-intact','MSF')]:
        model=None if method is None else create_model(root,r,p0,b,m,method,selection,method=='MSF').to(device).eval();selected_rows[arm]=evaluate(model,arm,vc,fi,r,pairs,device,0,out/(arm+'_val.csv'),b0_support_rule=config['B0_support_rule']);del model
    res,summary,ci,curves,drops=summarize(selected_rows,full,selection['MSF']['F1_noisy_D_mask']);js(out/'decision.json',res);csvout(out/'selected_summary.csv',summary);csvout(out/'paired_bootstrap.csv',ci);csvout(out/'electrode_curves.csv',curves);csvout(out/'robustness_drop.csv',drops);print('PILOT_S3_DECISION='+res['label']+'\nSTOP_FOR_DIRECTOR',flush=True)

def configs(root,r,scfg):
    previous = dict(schema='PILOT_S3_1_PREPARATION_V1',execution_authorized=False,blockers=PREVIOUS_BLOCKERS,seed=42,epochs=8,steps_per_epoch=1250,total_steps=10000,batch=128,microbatch=32,optimizer='AdamW',betas=[.9,.999],weight_decay=.01,body_lr=1e-4,head_lr=1e-3,warmup=300,min_lr=1e-6,precision='FP32',gn_operator_precision='FP64',arms=list(ARMS),training_order=['B2-FA','MSF-FA'],fixed_eval_once=['B0-rows','B2-zero','MSF-intact'],fault_probabilities=[.5,.3,.2],fault_id_ranges=[[0,0],[1,16],[17,136]],fault_rng='numpy.default_rng(42+global sample exposure index); index=(epoch-1)*160000+position in permutation; same index for both arms',epoch_order='successive default_rng(42) permutations of F1 then F2 ordered source_index',train_counts={'F1':80000,'F2':80000},val_counts={'F1':2000,'F2':2000},train_noise='S2 replay_noise, zero-based epoch, nominal uniform 40–70 dB per frame, full 208 RMS before masking, no augmentation',val_noise='S2 replay_noise, nominal 50 dB both frames, same realization across arms and faults',val_fault_counts=[1,16,8],val_pairs_sha256=FIX[BASE+'/val_pairs.csv'],gn_input='literal approved P0 raw Delta v, no gain (blocked by parity conflict)',msf_input='V1(g_S * zero-filled raw), then masked z=0; HF1 masked subclass',loss='exact S2 loss_parts: L_BRANCHNORM_V1+BCE_ROI+1-SoftDice_ROI; epsilon=1, target abs(y)>0.05, full disk',metrics='exact S2 metrics, 2-pixel erosion and 4-connected cleanup <4 px for D_mask/D_imgB; D_half unchanged',B0_support_rule='UNRESOLVED',selection='mean across F1/F2 of .5 D_mask0 + .3 D_mask1 + .2 D_mask2; earliest tie; pair results decision-free except explicit selection weight',bootstrap=dict(n=10000,seed=42,unit='case',ci='paired percentile 95%'),decision=dict(go_gap=.03,gray_gap=.01,drop_max=.03,intact_drop_max=.01,gray_miss_max=.02,ci_lower_strictly_positive=True,f2_same_sign=True,precedence='candidate STOP before GRAY, undefined gaps stop for review; not approved'),checkpoint_binding='DEFERRED: resolve from completed S2 report SHA table, full selection_frozen.json and output registry; never select during prep',spec_sha256=sha(root/SPEC),review_sha256=sha(root/REVIEW),runner_sha256=PREVIOUS_RUNNER_SHA,artifact_registry_sha256={k:h for k,(h,n) in REGS.items()},s2_id_sha256=scfg['id_sha256'],s2_config_sha256=S2_SMOKE_CFG,source_sha256={**r['FIX'],**FIX},test_split=False,real_data=False)
    oldpath=root/BASE/'S3_1/config.json'
    origin='reconstructed exact previous config template (not executed)'
    if oldpath.is_file():
        check(root/BASE/'S3_1/pilot_s3_1.py',PREVIOUS_RUNNER_SHA)
        actual=read(oldpath);need(actual==previous,'PREVIOUS_CONFIG_DRIFT');origin='actual previous config verified against source template'
    new=copy.deepcopy(previous)
    new.update(schema='PILOT_S3_1_HF1',blockers=[],gn_operator_precision='FP32 S2 GNVoltageProjector',gain_policy='all five arms use g_S=R_sim(S)/norm(noisy_ref[A(S)]), float64 norm/division/multiply before float32 projector or V1',gn_input='g_S*raw float64 then FP32 cast; intact/zero use locked S2 projector F.linear and scatter; nonempty rows use cached R_S cast FP32 then F.linear and same scatter',B0_support_rule='abs_image_gt_0.05',B0_metric_definition='D_mask(B0)=D_imgB(B0); same S2 eroded ROI, 4-connected cleanup <4 px, unchanged GT',decision=dict(go_gap=.03,stop_gap=.01,drop_max=.03,intact_drop_max=.01,ci_lower_strictly_positive=True,f2_same_sign=True,precedence='STOP first, GO second, GRAY all remaining',baseline='max F1 single-fault D_mask among B0-rows/B2-zero/B2-FA; exact ties first in arm order; F2 uses same arm'),conventions_sha256=sha(root/CONVENTIONS),runner_sha256=sha(__file__),previous_runner_sha256=PREVIOUS_RUNNER_SHA,execution_authorized=False,authorized_scope='NONE',full_execution_authorized=False,smoke_prerequisites='S2 complete, selected checkpoint SHA binding validated, Director smoke release and separate GPU launcher; never execute in this CPU preparation CLI')
    return previous,new,origin

# Preparation-only CLI. Scope SMOKE_ONLY is a receipt, not a runnable smoke entrypoint.
# Full-study function remains dormant and independently guarded.
def main(root):
    root=root.resolve();out=root/S3;report=root/'reports/PILOT_S3_1_HF2.md';need(Path(__file__).resolve().parent==out and not report.exists() and not (out/'started.json').exists(),'INSTALL_OR_ATTEMPT');need(os.environ.get('CUDA_VISIBLE_DEVICES')=='-1','CPU_ENV');torch.set_num_threads(1);torch.set_num_interop_threads(1);start=time.perf_counter();stages=[];prior={};protected={};p0=None;config=None;previous=None;origin=None
    def note(s,status,**kw):stages.append(dict(stage=s,status=status,**kw));print(s+'='+status+' '+json.dumps(kw,allow_nan=False),flush=True)
    try:
        for p in (SPEC,REVIEW,CONVENTIONS,HF2_REVIEW):
            f=root/p;need(f.is_file() and f.read_text(encoding='utf-8-sig').strip(),'DIRECTOR_FILE_MISSING '+p);print('=== '+p+' ===\n'+f.read_text(encoding='utf-8-sig')+'\nSHA256='+sha(f),flush=True)
        r,p0,full,scfg=verified(root)
        for name,h in HF1_FIXED.items():check(root/name,h)
        hreg=read(root/HF1/'output_sha256.json');need(len(hreg)==13,'HF1_REGISTRY_COUNT')
        for name,h in hreg.items():check(root/name,h)
        hr=read(root/HF1/'result.json');need(hr['status']=='FAIL' and not hr['execution_authorized'],'HF1_RECEIPT')
        need(all(any(a['stage']==k and a['status']=='PASS' for a in hr['stages']) for k in ('FAULT_DRAW','DECISION_FIXTURES','SYNTHETIC_PARITY','INTEGRITY')),'HF1_REUSE_STATUS')
        eff,parents=runpy.run_path(str(root/r['CHAIN']))['chain'](root);need(len(parents)==17 and parents['lock_amendment_17.json']==r['A17'],'CHAIN17')
        cpath=check(root/GAIN_CONTRACT,eff[GAIN_CONTRACT]);need(float(read(cpath)['R_sim'])==float(scfg['R_sim'])==12.5650935818076,'S2_GAIN_CONTRACT')
        protected=p0['protect'](root);prior={p:sha(p) for p in (root/BASE).rglob('*') if p.is_file() and out not in p.parents};prior.update({root/k:h for k,h in FIX.items()});prior[root/REVIEW]=sha(root/REVIEW);prior[root/CONVENTIONS]=sha(root/CONVENTIONS);prior[root/SPEC]=sha(root/SPEC);prior[root/HF2_REVIEW]=sha(root/HF2_REVIEW);prior[cpath]=eff[GAIN_CONTRACT];prior.update({root/k:h for k,h in HF1_FIXED.items()});prior.update({root/k:h for k,h in hreg.items()});prior.update({root/k:h for k,h in r['FIX'].items()});
        for name,digest in read(root/S2/'output_sha256.json').items():prior[root/S2/name]=digest
        prevrep=root/'reports/PILOT_S3_1.md'
        if prevrep.is_file():prior[prevrep]=sha(prevrep)
        prevreg=root/BASE/'S3_1/output_sha256.json'
        if prevreg.is_file():
            for name,digest in read(prevreg).items():check(root/name,digest)
        for reg in REGS:
            for name in read(root/reg):
                path=root/name;prior[path]=sha(path)
        note('ARTIFACT_REUSE','PASS',registries={k:n for k,(h,n) in REGS.items()},protected_files=len(protected),prior_files=len(prior))
        js(out/'started.json',dict(CPU=True,training=False,smoke=False,runner_sha256=sha(__file__)))
        sys.path.insert(0,str(root));from msf import data as d,baselines as b,model_msf as m
        for mod in (d,b,m):need(Path(mod.__file__).resolve().parent==root/'msf','IMPORT_PATH')
        old=runpy.run_path(str(root/r['OLD']/'train_msft.py'));fi=FaultInputs(root,p0,d,b);vals=rows(root/BASE/'val_membership.csv');pairs=load_pairs(root,vals)
        for dom in DOM:
            ids=[int(x) for x in (root/S2/f'{dom}_val_ids.txt').read_text().splitlines()];actual=[int(e['source_index']) for e in vals if e['domain']==dom];need(ids==actual and len(ids)==2000 and all(i%10==8 for i in ids),'VAL_IDS')
        note('CACHE_AND_PAIRS','PASS',operators=137,pairs=32000,val_cases=4000)
        previous=read(root/HF1/'config.json');config=copy.deepcopy(previous);origin='actual HF1 frozen config verified by SHA'
        config.update(schema='PILOT_S3_1_HF2',runner_sha256=sha(__file__),previous_runner_sha256=HF1_FIXED[HF1+'/pilot_s3_1_hf1.py'],hf2_review_sha256=sha(root/HF2_REVIEW),gain_policy='all arms: same g_S formula; intact R_sim from locked G2 contract; all nonempty R_sim from unchanged P0 artifact',intact_gain_contract_path=GAIN_CONTRACT,intact_gain_contract_sha256=eff[GAIN_CONTRACT],intact_R_sim=float(read(cpath)['R_sim']),gain_consistency=fi.gain_consistency,execution_authorized=False,authorized_scope='NONE',full_execution_authorized=False)
        config['source_sha256'].update({GAIN_CONTRACT:eff[GAIN_CONTRACT],HF2_REVIEW:sha(root/HF2_REVIEW)})
        note('GAIN_CONSISTENCY','PASS',**fi.gain_consistency)
        note('HF1_REUSE','PASS',verified_outputs=len(hreg))
        note('DIRECTOR_CONVENTIONS','PASS',sha256=sha(root/CONVENTIONS),previous_config_origin=origin)
        a=read(root/HF1/'numerical_tests.json');syn=read(root/HF1/'synthetic_parity.json');dec=rows(root/HF1/'decision_selftest.csv')
        need(all((root/HF1/name).relative_to(root).as_posix() in hreg for name in ('numerical_tests.json','synthetic_parity.json','decision_selftest.csv')),'REUSE_NOT_HASHED')
        need(a['cardinality_counts']==[50170,29811,20019] and max(a['absolute_deviation'])<=.005,'REUSE_FAULT_DRAW')
        need(len(dec)==10 and all(x['actual']==x['expected'] for x in dec),'REUSE_DECISION')
        need(syn['passed'] and max(syn[k] for k in ('B2_input_maxerr','B2_end_to_end_maxerr','B2_zero_end_to_end_maxerr','MSF_end_to_end_maxerr','MSF_input_maxerr'))<=1e-6,'REUSE_SYNTHETIC')
        js(out/'reused_selftests.json',dict(source_registry=HF1_FIXED[HF1+'/output_sha256.json'],numerical_tests=a,synthetic_parity=syn,decision_fixtures=dec))
        note('FAULT_DRAW','PASS',reused=True,counts=a['cardinality_counts'],frequency=a['frequency'],absolute_deviation=a['absolute_deviation']);note('DECISION_FIXTURES','PASS',reused=True,n=len(dec));note('SYNTHETIC_PARITY','PASS',reused=True,**syn)
        par=cpu_parity(root,r,p0,old,fi,b,m,vals,scfg)
        # Persist every computed error before applying parity assertions.
        print('NO_FAULT_PARITY_DIAGNOSTIC='+json.dumps(par,allow_nan=False),flush=True);js(out/'no_fault_parity.json',par)
        note('EXACT_INTERMEDIATE_PARITY','PASS' if par['exact_intermediate_pass'] and par['bit_identical_inputs'] else 'FAIL',gerr=par['gerr'],b0e=par['b0e'],mse=par['mse'],bit_identical_inputs=par['bit_identical_inputs'])
        note('MODEL_FORWARD_PARITY','PASS' if par['forward_pass'] else 'FAIL',**par)
        note('END_TO_END_PARITY','PASS' if par['end_to_end_pass'] else 'FAIL',B2_input_maxerr=par['B2_S2_vs_S3_input_maxerr'],B2_end_to_end_maxerr=par['B2_end_to_end_maxerr'],MSF_end_to_end_maxerr=par['MSF_end_to_end_maxerr'])
        # Freeze permission only after all tests + integrity. No smoke call site.
    except Exception as e:note('PREPARATION','FAIL',error=repr(e));traceback.print_exc()
    finally:
        try:need(bool(prior) and p0 is not None and protected==p0['protect'](root) and all(sha(p)==h for p,h in prior.items()),'PROTECTED_INTEGRITY');note('INTEGRITY','PASS',prior_files=len(prior),source_files=len(protected))
        except Exception as e:note('INTEGRITY','FAIL',error=repr(e))
        required={'HF1_REUSE','GAIN_CONSISTENCY','EXACT_INTERMEDIATE_PARITY','ARTIFACT_REUSE','CACHE_AND_PAIRS','DIRECTOR_CONVENTIONS','FAULT_DRAW','DECISION_FIXTURES','SYNTHETIC_PARITY','MODEL_FORWARD_PARITY','END_TO_END_PARITY','INTEGRITY'}
        ok=config is not None and required.issubset({x['stage'] for x in stages if x['status']=='PASS'}) and all(x['status']=='PASS' for x in stages)
        status='PASS' if ok else 'FAIL'
        if config is not None:
            config['execution_authorized']=ok;config['authorized_scope']='SMOKE_ONLY' if ok else 'NONE';config['full_execution_authorized']=False
            js(out/'config.json',config);diff={k:dict(before=previous.get(k),after=config.get(k)) for k in sorted(set(previous)|set(config)) if previous.get(k)!=config.get(k)};js(out/'config_diff.json',dict(previous_config_origin=origin,previous_config_sha256=HF1_FIXED[HF1+'/config.json'],changes=diff));note('CONFIG_FROZEN','PASS',sha256=sha(out/'config.json'),execution_authorized=ok,authorized_scope=config['authorized_scope'])
        estimate={'train_B2_h':3.4234*8/20,'train_MSF_h':18.3152*8/20,'FA_val_B2_h':.0922*8/21*12.5,'FA_val_MSF_h':.4021*8/21*12.5,'fixed_B2_MSF_eval_h':(.0922+.4021)/21*12.5,'known_subtotal_h':(3.4234+18.3152)*8/20+(.0922+.4021)*9/21*12.5,'note':'S2 smoke extrapolation, 100000 fault-case evaluations per epoch vs 8000 S2 views. Excludes B0 evaluation, CPU cache/projection, I/O, S3-specific masked attention overhead. Actual runtime not measured.'};
        try:
            smok=read(check(root/S2/'smoke_result.json',S2_SMOKE_RESULT));times={a['method']:a for a in smok['results']};need(set(times)=={'B2','MSF'},'TIME_METHODS')
            for a in ('B2','MSF'):
                estimate['train_'+a+'_h']=times[a]['estimated_full_train_hours']*8/20;estimate['FA_val_'+a+'_h']=times[a]['estimated_full_val_hours']*8/21*12.5
            estimate['fixed_B2_MSF_eval_h']=sum(x['estimated_full_val_hours'] for x in times.values())/21*12.5;estimate['known_subtotal_h']=sum(estimate[k] for k in ('train_B2_h','train_MSF_h','FA_val_B2_h','FA_val_MSF_h','fixed_B2_MSF_eval_h'));estimate['source']='SHA-verified S2 smoke_result.json'
        except Exception as exc:estimate['source']='rounded S2 smoke values from prior log; exact receipt unavailable';estimate['source_error']=repr(exc)
        js(out/'result.json',dict(status=status,stages=stages,estimate=estimate,elapsed_seconds=time.perf_counter()-start,training=False,smoke=False,GPU=False,execution_authorized=ok,authorized_scope='SMOKE_ONLY' if ok else 'NONE',full_execution_authorized=False))
        files={p.relative_to(root).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()};lines=['# PILOT S3-1 HF2 numerical parity','',f'Status: {status} / STOP_FOR_DIRECTOR. Preparation only. No GPU, smoke, training, real or test inference.','Execution authorization: '+('SMOKE_ONLY, conditional on completed S2 and separate smoke launcher' if ok else 'NONE'), 'Intact gain uses the frozen S2 contract; nonempty fault gains use the original P0 computed values. No gain artifact modified.','B0 D_mask = D_imgB using the same S2 ROI and cleanup.', 'Decision: STOP first, GO second, GRAY otherwise; same F1-selected baseline on F2.','## Numerical errors','| Quantity | Value |','|---|---:|',*[f'| {k} | {v} |' for k,v in (read(out/'no_fault_parity.json').items() if (out/'no_fault_parity.json').is_file() else []) if isinstance(v,(int,float,bool))],*[f'| gain consistency {k} | {v} |' for k,v in (config.get('gain_consistency',{}).items() if config else [])],'## Config diff','```json',json.dumps(read(out/'config_diff.json') if (out/'config_diff.json').is_file() else {},indent=2),'```','## Stages','```json',json.dumps(stages,indent=2),'```','## Runtime estimate','```json',json.dumps(estimate,indent=2),'```','## Frozen configuration and SHA',f'Runner SHA256: `{sha(__file__)}`',f'Config SHA256: `{sha(out/"config.json") if (out/"config.json").is_file() else "NOT_CREATED"}`','## Output SHA256']+[f'- `{p}`: `{h}`' for p,h in files.items()]+['',f'PILOT_S3_1={status}','STOP_FOR_DIRECTOR'];put(report,'\n'.join(lines)+'\n');files[report.relative_to(root).as_posix()]=sha(report);js(out/'output_sha256.json',files);need(all(sha(root/p)==h for p,h in files.items()),'OUTPUT_SHA');print('REPORT_SHA256='+sha(report)+'\nOUTPUT_REGISTRY_SHA256='+sha(out/'output_sha256.json')+'\nPILOT_S3_1='+status+'\nSTOP_FOR_DIRECTOR',flush=True)
    return 0 if ok else 2
if __name__=='__main__':
    need(len(sys.argv)==3 and sys.argv[1]=='--prepare-only','PREPARATION_ONLY_NO_TRAINING_ENTRYPOINT');raise SystemExit(main(Path(sys.argv[2])))

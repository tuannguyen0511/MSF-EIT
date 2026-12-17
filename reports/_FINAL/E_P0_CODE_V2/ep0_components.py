"""CPU preparation components, not a released E1/E2/E3/M runner.
No entrypoint opens a simulation or real measurement array or starts training.
Exact source functions are obtained only after SHA checks.
"""
from __future__ import annotations
import ast, csv, copy, hashlib, itertools, json, math, re, runpy, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

S2='reports/_PILOT_S2/pilot_runner.py'
S2FULL='reports/_PILOT_S2/pilot_S2_full_launcher.py'
S3='reports/_PILOT_S3/S3_1_HF2/pilot_s3_1_hf2.py'
P0='reports/_PILOT_S3/pilot_s3_p0.py'
OLD='reports/_MSF_T_T1b_impl/train_msft.py'
G2B='results/P1_MSF_G/G2b/runner.py'
E5='results/P1_DIAG_SCALE/step5_runner.py'
SCORER='reports/_E3_KIT4_QUANT_V1/scorer.py'
SPEC='reports/DIRECTOR_SPEC_FINAL_EVIDENCE.md'
RULING='reports/DIRECTOR_RULING_S3_STOP_AND_PAPER.md'
S2CFG='reports/_PILOT_S2/config.json'
S3CFG='reports/_PILOT_S3/S3_1_HF2/config.json'
MET=('D_mask','D_imgB','D_half')
DOM=('F1','F2')
SEEDS=(42,43,44)
ARMS=('B0-rows','B2','MSF','B2-zero','B2-FA','MSF-intact','MSF-FA')
SETS=[()]+list(itertools.combinations(range(16),1))+list(itertools.combinations(range(16),2))

def need(ok,msg):
    if not bool(ok):raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1048576),b''):h.update(x)
    return h.hexdigest()
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,obj):
    with Path(p).open('x',encoding='utf-8',newline='\n') as f:json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def cwrite(p,rr):
    need(len(rr)>0,'EMPTY_TABLE')
    with Path(p).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n');w.writeheader();w.writerows(rr)
def checked(root,rel,pins):
    need(rel in pins,'UNPINNED '+rel)
    root=Path(root).resolve();p=root/rel
    need(p.resolve().is_relative_to(root) and p.is_file() and not p.is_symlink() and sha(p)==pins[rel],'SHA_OR_PATH '+rel)
    return p

def function(root,pins,rel,name,env):
    p=checked(root,rel,pins);a=ast.parse(p.read_text(encoding='utf-8-sig'));nodes=[n for n in a.body if isinstance(n,ast.FunctionDef) and n.name==name]
    need(len(nodes)==1,'FUNCTION_ANCHOR '+name)
    ns=dict(env);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),ns);return ns[name]

# Seed-only in-memory transformation. No CLI or main() is called. Only named
# scientific functions/classes are transformed. Validation and bootstrap RNGs
# remain frozen; training callers use SEED instead of literal 42.
class SeedSites(ast.NodeTransformer):
    def __init__(self):self.count=0
    def visit_Call(self,n):
        self.generic_visit(n)
        fname=n.func.attr if isinstance(n.func,ast.Attribute) else n.func.id if isinstance(n.func,ast.Name) else ''
        if fname in ('seed_everything','default_rng') and n.args and isinstance(n.args[0],ast.Constant) and n.args[0].value==42:
            n.args[0]=ast.copy_location(ast.Name(id='SEED',ctx=ast.Load()),n.args[0]);self.count+=1
        for kw in n.keywords:
            if kw.arg=='seed' and isinstance(kw.value,ast.Constant) and kw.value.value==42:
                kw.value=ast.copy_location(ast.Name(id='SEED',ctx=ast.Load()),kw.value);self.count+=1
        return n

def seed_nodes(root,pins,rel,seed):
    need(seed in SEEDS,'SEED_SCOPE');p=checked(root,rel,pins);tree=ast.parse(p.read_text(encoding='utf-8-sig'))
    requested={S2:{'Cache':4,'init_model':1},S2FULL:{'orders':1},S3:{'order_stream':1,'DataCache':2}}[rel]
    seen={};targets=[]
    for n in tree.body:
        if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in requested:
            old=ast.dump(n,include_attributes=False);v=SeedSites();n=v.visit(n);need(v.count==requested[n.name],'SEED_ANCHOR '+rel+' '+n.name+' '+str(v.count));seen[n.name]=v.count
            targets.append(n)
    need(seen==requested,'SEED_ANCHOR_SET');return ast.fix_missing_locations(ast.Module(body=targets,type_ignores=[])),seen

def seed_namespace(root,pins,rel,seed):
    # Frozen module definitions are loaded without calling CLI. CPU-only E-P0.
    p=checked(root,rel,pins);ns=runpy.run_path(str(p));ns['SEED']=seed
    # runpy may return a copy; update the original global dictionary used by
    # existing function objects (e.g. classes()/draw_fault()) as well.
    for v in list(ns.values()):
        if getattr(v,'__module__',None)==ns.get('__name__') and hasattr(v,'__globals__'):
            v.__globals__['SEED']=seed
    tree,sites=seed_nodes(root,pins,rel,seed);exec(compile(tree,str(p),'exec'),ns)
    return ns,sites

def seed_recipe(base,seed):
    need(seed in (43,44) and base['seed']==42,'CONFIG_SEED');q=copy.deepcopy(base);q['seed']=seed
    need({k for k in q if q[k]!=base[k]}=={'seed'} and set(q)==set(base),'CONFIG_DIFF');return q

def validate_ids(rr,expected=10000):
    seen=set();by={d:[] for d in DOM}
    for e in rr:
        d=e['domain'];p=int(e['source_index']);cid=e['case_id'];need(d in DOM and p%10==9 and 1<=p<=100000 and cid==f'{d}_{p:06d}','TEST_ID')
        key=(d,p);need(key not in seen,'TEST_ID_DUP');seen.add(key);by[d].append(dict(e,source_index=p,row=int(e['row'])))
        need(int(e['row'])==(p-1)%5000 and e['source_path']==f'data_tok/{d}/{d}_{((p-1)//5000)*5000+1:06d}_{((p-1)//5000+1)*5000:06d}.npz','TEST_SHARD_ROW')
    for d in DOM:
        by[d].sort(key=lambda x:x['source_index']);need(len(by[d])==expected,'TEST_DOMAIN_COUNT')
        if expected==10000:need([e['source_index'] for e in by[d]]==list(range(9,100000,10)),'TEST_COMPLETE_IDS')
    return by

def sim_pairs(root,pins,by):
    f=function(root,pins,P0,'pairs',dict(np=np,need=need));return f(by,SETS)

def pair_map(rr):
    out=defaultdict(list)
    for e in rr:
        k=(e['domain'],int(e['source_index']),e['case_id']);fid=int(e['fault_id']);need(int(e['seed'])==42+k[1] and int(e['draw'])==len(out[k]) and 17<=fid<137,'PAIR_ROW')
        need(tuple(map(int,(e['electrode_a_0based'],e['electrode_b_0based'])))==SETS[fid],'PAIR_ELECTRODES');out[k].append(fid)
    need(all(len(v)==len(set(v))==8 for v in out.values()),'PAIR_COUNT');return dict(out)

def real_inventory(rr):
    # The 23 primary lymph FD records are explicitly named in §4/E5.
    # Other 47 lymph files remain inventoried but are not selected for E2.
    groups=defaultdict(list);seen=set()
    for e in rr:
        d=e['domain'];p=e['path'];need(p not in seen and int(e['bytes'])>0 and e['contents_read']=='False','REAL_METADATA');seen.add(p)
        if d in ('kit4','deng'):
            q=re.fullmatch(r'data_tok/'+d+r'/eit_real_(\d\d)\.npz',p);need(q is not None,'REAL_FILENAME');i=int(q[1]);groups[d].append(dict(domain=d,case_id=f'{d}_{i:02d}',path=p,bytes=int(e['bytes']),frame_index=i,primary=True))
        else:
            need(d=='lymph','REAL_DOMAIN');q=re.fullmatch(r'data_tok/lymph/(lymph_(3|5|7|9)pct_([ab])_(50|60|70|80|90|100)k_(fd|wfd))\.npz',p);need(q is not None,'LYMPH_FILENAME');groups['lymph'].append(dict(domain='lymph',case_id=q[1],path=p,bytes=int(e['bytes']),frame_index=None,primary=q[3]=='a' and q[5]=='fd'))
    need({k:len(v) for k,v in groups.items()}==dict(kit4=22,deng=79,lymph=70),'REAL_COUNTS')
    for d in ('kit4','deng'):need(sorted(e['frame_index'] for e in groups[d])==list(range(1,len(groups[d])+1)),'REAL_SEQUENCE')
    ly=[e for e in groups['lymph'] if e['primary']];need(len(ly)==23 and {e['case_id'] for e in ly}=={f'lymph_{p}pct_a_{f}k_fd' for p in (3,5,7,9) for f in (50,60,70,80,90,100) if (p,f)!=(5,100)},'LYMPH_PRIMARY_SCOPE')
    # Proposed ordering, not yet authorized: numerical concentration/frequency,
    # per-domain 1-based ordinal; not a fabricated measurement source_index.
    ly.sort(key=lambda e:tuple(map(int,re.findall(r'\d+',e['case_id']))))
    for i,e in enumerate(ly,1):e['frame_index']=i
    primary=[e for d in ('kit4','deng') for e in sorted(groups[d],key=lambda x:x['frame_index'])]+ly
    need(len(primary)==124,'REAL_PRIMARY_COUNT');return groups,primary

def proposed_real_pairs(primary):
    result=[]
    for e in primary:
        seed=42+e['frame_index'];fs=np.random.default_rng(seed).choice(np.arange(17,137),size=8,replace=False)
        for j,f in enumerate(fs):
            a,b=SETS[int(f)];result.append(dict(domain=e['domain'],case_id=e['case_id'],frame_index=e['frame_index'],seed=seed,draw=j,fault_id=int(f),electrode_a_0based=a,electrode_b_0based=b))
    return result

# E1 statistics: paired CASE means, not fault rows. Primary seed 42, exact
# matched fault IDs before averaging. No test inference or selection here.
def case_scores(rr,expected_pairs,*,fault_count):
    need(fault_count in (0,1,2),'FAULT_COUNT');seen=defaultdict(dict)
    for r in rr:
        fid=int(r['fault_id']);need(0<=fid<137,'FAULT_ID');fc=len(SETS[fid]);need(int(r['fault_count'])==fc,'FAULT_CLASS')
        if fc!=fault_count:continue
        k=(r['domain'],int(r['source_index']),r['case_id']);need(k in expected_pairs and fid not in seen[k],'CASE_OR_DUP_FAULT')
        v=np.array([float(r[m]) for m in MET]);need(np.isfinite(v).all() and np.all((v>=0)&(v<=1)),'METRIC_RANGE');seen[k][fid]=v
    need(set(seen)==set(expected_pairs),'CASE_MEMBERSHIP')
    expected=lambda k: [0] if fault_count==0 else list(range(1,17)) if fault_count==1 else expected_pairs[k]
    result={}
    for k,s in seen.items():
        f=expected(k);need(set(f)==set(s),'FAULT_MEMBERSHIP');result[k]=np.mean([s[i] for i in f],axis=0)
    return result

def bootstrap(delta,confidence=.95):
    d=np.asarray(delta,np.float64);need(d.ndim==1 and len(d)>0 and np.isfinite(d).all(),'BOOT_INPUT');need(confidence in (.90,.95),'CI_SCOPE')
    rng=np.random.default_rng(42);n=len(d);a=[]
    for start in range(0,10000,256):a.extend(d[rng.integers(0,n,size=(min(256,10000-start),n))].mean(axis=1))
    quant=(.025,.975) if confidence==.95 else (.05,.95);lo,hi=np.quantile(a,quant)
    return dict(n=n,mean_delta=float(d.mean()),ci_low=float(lo),ci_high=float(hi),confidence=confidence,bootstrap_draws=10000,bootstrap_seed=42)

def paired(a,b,domain,metric,confidence=.95):
    need(domain in DOM and metric in MET and set(a)==set(b),'PAIRED_MEMBERSHIP');keys=sorted(k for k in a if k[0]==domain);i=MET.index(metric)
    return bootstrap([a[k][i]-b[k][i] for k in keys],confidence)

def equivalent(ci):
    # Conservative strict-inside rule; boundary equality does not establish equivalence.
    return ci['ci_low']>-.02 and ci['ci_high']<.02

def claims(per_arm,seed,view):
    """per_arm[(arm,fault_count)] -> matched scene means. T4 descriptive.
    The word 'required' applies to these pipelines/conditions only.
    B2-FA vs B2-zero differs in BOTH inverse operator and training.
    """
    need(seed in SEEDS and view in ('noisy','clean'),'CLAIM_SCOPE');rr=[]
    jobs=[('T1','MSF','B2',0,.95),('T2','MSF-FA','MSF-intact',1,.95),('T2','B2-FA','B2-zero',1,.95),('T3','MSF-FA','B2-FA',1,.90),('T4','MSF-FA','MSF-intact',2,.95),('T4','B2-FA','B2-zero',2,.95),('T4','MSF-FA','B2-FA',2,.95)]
    for label,a,b,fc,conf in jobs:
        for d in DOM:
            for m in MET:
                c=paired(per_arm[a,fc],per_arm[b,fc],d,m,conf if m=='D_mask' else .95)
                rr.append(dict(claim=label,seed=seed,view=view,domain=d,metric=m,fault_count=fc,arm=a,comparator=b,**c,criterion=('positive_ci' if label=='T2' and m=='D_mask' else 'strict_CI90_inside_margin' if label=='T3' and m=='D_mask' else 'descriptive'),criterion_met=(c['ci_low']>0 if label=='T2' and m=='D_mask' else equivalent(c) if label=='T3' and m=='D_mask' else None)))
    t2=[r for r in rr if r['claim']=='T2' and r['metric']=='D_mask'];t3=[r for r in rr if r['claim']=='T3' and r['metric']=='D_mask'];need(len(t2)==4 and len(t3)==2,'CLAIM_COUNTS')
    return rr,dict(seed=seed,view=view,primary=(seed==42 and view=='noisy'),T2_both_comparisons_both_domains=all(r['criterion_met'] for r in t2),T3_by_domain={r['domain']:r['criterion_met'] for r in t3},T1='descriptive',T4='descriptive',S2_seed42_decision='LIMITED_UNCHANGED',S3_seed42_decision='STOP_UNCHANGED')

def seed_summary(per_seed):
    need(set(per_seed)==set(SEEDS),'SEED_SET');a=np.asarray([per_seed[s] for s in SEEDS],float);need(np.isfinite(a).all(),'SEED_NONFINITE');return dict(mean=float(a.mean()),sd=float(a.std(ddof=1)),n_seeds=3)

# E1/M3 noise: use exact frozen replay_noise arithmetic, replacing only
# the fixed 50 dB constant for a report-only SNR curve. Eval seed is frozen 0
# in the original function; common draw across model seeds/arms/SNRs.
def noise_kernel(root,pins,snr=50):
    need(snr in (40,50,60,70),'SNR_SCOPE');p=checked(root,OLD,pins);a=ast.parse(p.read_text(encoding='utf-8-sig'));n=next(n for n in a.body if isinstance(n,ast.FunctionDef) and n.name=='replay_noise');src=ast.get_source_segment(p.read_text(encoding='utf-8-sig'),n);need(src.count('np.array([50.,50.])')==1,'SNR_ANCHOR');ns=dict(np=np,require=need);exec(compile(src.replace('np.array([50.,50.])',f'np.array([{float(snr)},{float(snr)}])'),str(p),'exec'),ns);return ns['replay_noise']

class MemoryFrames:
    """Adapter for already-authorized, already-loaded in-memory frames only.
    E-P0 tests use synthetic arrays; this class never opens a file.
    """
    def __init__(self,entries,ref,obj,y,noise,view):
        self.entries=list(entries);self.ref=np.asarray(ref,np.float64);self.obj=np.asarray(obj,np.float64);self.y=np.asarray(y,np.float32);self.noise=noise;self.view=view
        need(view in ('clean','noisy') and self.ref.shape==self.obj.shape==(len(entries),208) and self.y.shape==(len(entries),3228) and np.isfinite(self.ref).all() and np.isfinite(self.obj).all() and np.isfinite(self.y).all(),'MEMORY_FRAMES')
    def frames(self,inds,epoch):
        need(epoch==0,'EVAL_EPOCH');raw=[];nr=[];snr=[]
        for i in inds:
            e=self.entries[int(i)];a,b=self.ref[i],self.obj[i]
            if self.view=='clean':v,n,s=b-a,a,np.array([-1.,-1.])
            else:v,n,s=self.noise(a,b,train=False,seed=42,epoch=0,source_tag=1 if e['domain']=='F1' else 2,p=int(e['source_index']))
            raw.append(v);nr.append(n);snr.append(s)
        return np.stack(raw),np.stack(nr),np.stack(snr),self.y[inds]

# E2 exact legacy endpoint kernels. No real data path access. D_mask(real)
# is deliberately not defined here: G2b had no support head and the new spec
# does not say whether to use the S2 eroded ROI/cleanup or raw real mask.
def real_scorers(root,pins):
    g2=runpy.run_path(str(checked(root,G2B,pins)));e5=runpy.run_path(str(checked(root,E5,pins)));half=g2['make_real_scorer'](checked(root,SCORER,pins));return half,e5['roi_full']
def lymph_score(roi_full,img,geom):
    result=[]
    for c in range(1,5):
        target=roi_full(img,geom,c,False);decoy=roi_full(img,geom,c,True)
        result.append(dict(cavity=c,**target,**{'decoy_'+k:v for k,v in decoy.items()}))
    return result

def operator_inventory(bad):
    bad=np.asarray(bad,bool);need(bad.shape==(137,208) and not bad[0].any() and np.all(bad[1:17].sum(axis=1)==52),'OPERATOR_MASKS')
    result=[]
    for k,limit in enumerate((1,17,137)):
        cols=int((~bad[:limit]).sum());elements=3228*cols
        result.append(dict(max_faults=k,operator_count=limit,active_column_sum=cols,FP64_bytes=8*elements,FP32_bytes=4*elements,FP64_MiB=8*elements/2**20,FP32_MiB=4*elements/2**20))
    return result

def latency_kernel(call,synchronize,*,warmup,iterations=200):
    # Not executed by E-P0 except synthetic callable. Warm-up count must be
    # supplied in the future authorized M1 config; do not choose it here.
    need(isinstance(warmup,int) and warmup>0 and iterations==200,'LATENCY_CONTRACT')
    for _ in range(warmup):call();synchronize()
    samples=[]
    for _ in range(iterations):
        synchronize();t=time.perf_counter();call();synchronize();samples.append(time.perf_counter()-t)
    return dict(n=iterations,warmup=warmup,median_seconds=float(np.median(samples)),raw_seconds=samples)

def electrode_curve(rr,expected_case_keys):
    s=defaultdict(dict)
    for r in rr:
        f=int(r['fault_id']);need(0<=f<137,'FAULT_ID')
        if not 1<=f<=16:continue
        k=(r['domain'],int(r['source_index']),r['case_id']);need(k in expected_case_keys and k not in s[f],'CURVE_MEMBERSHIP');v=float(r['D_mask']);need(math.isfinite(v) and 0<=v<=1,'CURVE_VALUE');s[f][k]=v
    need(set(s)==set(range(1,17)) and all(set(v)==set(expected_case_keys) for v in s.values()),'CURVE_COMPLETE')
    return [dict(electrode_0based=f-1,domain=d,n=sum(k[0]==d for k in expected_case_keys),D_mask=float(np.mean([v for k,v in s[f].items() if k[0]==d]))) for d in DOM for f in range(1,17)]

if __name__=='__main__':
    raise SystemExit('PREPARATION_COMPONENTS_ONLY; EXECUTION_AUTHORIZED=FALSE; STOP_FOR_DIRECTOR')

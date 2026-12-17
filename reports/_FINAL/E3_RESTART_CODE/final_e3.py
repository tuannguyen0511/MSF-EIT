"""E3 seed replication using the frozen S2 full training/selection/sweep AST
and frozen HF2 train_arm. Only in-memory seed and new audit hooks differ.
No test/real inference. Authorize only after sealed E-P0 PASS.
"""
from __future__ import annotations
import ast,copy,gc,hashlib,json,os,sys,subprocess,time,runpy,csv,math
from collections import Counter
from pathlib import Path
from collections import defaultdict
import numpy as np
import ep0_components as c
import final_contract as q
import final_runtime as rt

def compile_s2(root,pins,env):
    p=c.checked(root,c.S2FULL,pins);tree=ast.parse(p.read_text(encoding='utf-8-sig'));main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main');tr=next(n for n in main.body if isinstance(n,ast.Try));body=copy.deepcopy(tr.body[46:86]);c.need(len(body)==40 and isinstance(body[0],ast.Assign) and ast.unparse(body[0]).startswith('proj =') and ast.unparse(body[-1]).startswith('sweep_seconds ='),'S2_AST_SCOPE')
    # Retain training, validation, selection audit and report-only sweep exactly.
    ev=next(n for n in body if isinstance(n,ast.FunctionDef) and n.name=='evaluate_epoch');n0=[n for n in ev.body if isinstance(n,ast.If) and ast.unparse(n.test)=='ep == 0'];c.need(len(n0)==1 and 'EPOCH0_CASE_PARITY' in ast.unparse(n0[0]),'S2_EPOCH0_ANCHOR');n0[0].body=ast.parse('epoch0_image_audit(method, allrows)').body
    class Patch(ast.NodeTransformer):
        def __init__(self):self.smoke=0;self.hook=0
        def visit_If(self,n):
            if ast.unparse(n.test)=='ep == 1 and len(step_rows) == 20' and 'SMOKE_INPUT_DIGEST' in ast.unparse(n):self.smoke+=1;return None
            return self.generic_visit(n)
        def visit_Expr(self,n):
            if isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='jout' and 'stem + \'_receipt.json\'' in ast.unparse(n) and 'summary=esum' in ast.unparse(n):
                self.hook+=1;return [n,*ast.parse('if ep == 1: epoch1_audit(method, esum)').body]
            return n
    patch=Patch();body=[patch.visit(n) for n in body];c.need((patch.smoke,patch.hook)==(1,1),'S2_PATCH_ANCHORS')
    for n in body:
        if isinstance(n,ast.Assign) and ast.unparse(n).startswith('decision = classify('):n.value=ast.Constant('LIMITED')
    # Original label stays fixed. Seed-specific val only; selection is unchanged.
    prefix=ast.parse('def run_locked_s2(root,base,full,r,b,m,t,device,disk,mask,roi,train,vals,tr,ids,oo,norm,meta):\n    pass').body[0]
    prefix.body=body+ast.parse('return best, digs, times, sweep_seconds').body
    ns=dict(env);exec(compile(ast.fix_missing_locations(ast.Module(body=[prefix],type_ignores=[])),str(p),'exec'),ns);return ns['run_locked_s2']

def compile_s3(root,pins,env):
    p=c.checked(root,c.S3,pins);tree=ast.parse(p.read_text(encoding='utf-8-sig'));n=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train_arm'))
    class Patch(ast.NodeTransformer):
        def __init__(self):self.count=0
        def visit_Expr(self,x):
            if isinstance(x.value,ast.Call) and isinstance(x.value.func,ast.Name) and x.value.func.id=='js' and "stem + '_receipt.json'" in ast.unparse(x):self.count+=1;return [x,*ast.parse('if ep == 1: epoch1_audit(arm, means)').body]
            return x
    v=Patch();n=v.visit(n);c.need(v.count==1,'S3_GATE_ANCHOR');ns=dict(env);exec(compile(ast.fix_missing_locations(ast.Module(body=[n],type_ignores=[])),str(p),'exec'),ns);return ns['train_arm']

def metadata(ctx,prep):
    root,old,cfg=ctx['root'],ctx['old'],ctx['scfg'];base=root/rt.S2DIR;ids={k:[int(x) for x in c.checked(root,(base/k).relative_to(root).as_posix(),{(base/k).relative_to(root).as_posix():h}).read_text().splitlines()] for k,h in cfg['id_sha256'].items()};tr=[];ve={}
    for d in c.DOM:
        inv=old['inventory'](root,d);te=inv['train'];c.need([e['source_index'] for e in te]==ids[f'{d}_train_ids.txt'],'TRAIN_IDS');tr.extend(te);ve[d]=old['select_entries'](inv['val'],ids[f'{d}_val_ids.txt']);c.need([e['source_index'] for e in ve[d]]==ids[f'{d}_val_ids.txt'],'VAL_IDS')
    by=c.validate_ids(c.rows(prep/'G2a_test_IDs_only.csv'));test=by['F1']+by['F2'];return tr,ve,ids,test

def s2_stage(ctx,prep,folder,tr,ve,ids,test):
    root,r,l,old,fi,torch,seed=ctx['root'],ctx['r'],ctx['l'],ctx['old'],ctx['fi'],ctx['torch'],ctx['seed'];folder.mkdir();cfg=c.seed_recipe(ctx['scfg'],seed);c.write(folder/'config.json',cfg);audit=q.assert_trainval(tr,ve['F1']+ve['F2'],test,seed,'S2');c.write(folder/'membership.json',audit)
    train=r['Cache'](old,root,tr,'train',fi.sc,cfg['R_sim'],ctx['d']);vals={}
    for d in c.DOM:
        a=r['Cache'](old,root,ve[d],'val',fi.sc,cfg['R_sim'],ctx['d']);b=copy.copy(a);b.view='clean';vals[d+'_noisy']=a;vals[d+'_clean']=b
    # Source metadata path only used for report-only frozen S2 sweep.
    meta=l['meta_val'](root,ve);c.cwrite(folder/'val_metadata.csv',list(meta.values()));base=root/rt.S2DIR;gates=[]
    def image_audit(method,rr):
        prev=c.rows(base/'full'/f'{method}_epoch_00_val.csv');c.need(len(prev)==len(rr)==8000,'E3_EPOCH0_N');c.need(all(all(str(a[k])==str(b[k]) for k in ('domain','view','case_id','source_index')) and all(float(a[k])==float(b[k]) for k in ('D_imgB','D_half','gain')) for a,b in zip(prev,rr)),'E3_EPOCH0_IMAGE_PARITY');print('E3_S2_EPOCH0_IMAGE_PARITY='+method+' PASS (support initialization intentionally varies)',flush=True)
    def epoch1(method,esum):
        ref=c.read(base/'full'/f'{method}_epoch_01_receipt.json')['summary'];a={f"{x['domain']}_{x['view']}":{k:x[k] for k in c.MET} for x in esum};b={f"{x['domain']}_{x['view']}":{k:x[k] for k in c.MET} for x in ref};q.epoch1_csv_finite(folder,method,'S2');rows=q.epoch1_gate('S2',method,a,b,[x['train_'+k] for x in esum for k in ('total','image','bce','one_minus_softdice')]);c.write(folder/f'{method}_epoch1_gate.json',rows);gates.extend(rows)
    env=dict(l,CONFIG=c.sha(folder/'config.json'),epoch0_image_audit=image_audit,epoch1_audit=epoch1);fun=compile_s2(root,ctx['pins'],env);ctx['t'].seed_everything(seed);disk=fi.disk;best,dig,times,sweep=fun(root,base,folder,r,ctx['b'],ctx['m'],ctx['t'],ctx['device'],disk,torch.from_numpy(disk).to(ctx['device']),r['eroded'](disk),train,vals,tr,ids,l['orders'](),ctx['norm'],meta);c.need(len(gates)==8 and dig['B2']==dig['MSF'],'E3_S2_FINAL');c.write(folder/'result.json',dict(status='DONE',seed=seed,best=best,input_digests=dig,method_seconds=times,sweep_seconds=sweep,official_decision='LIMITED_UNCHANGED'));del train,vals;gc.collect();torch.cuda.empty_cache();return best

def s3_stage(ctx,prep,folder,tr,ve,test,s2):
    root,r,s,l,fi,torch,seed=ctx['root'],ctx['r'],ctx['s'],ctx['l'],ctx['fi'],ctx['torch'],ctx['seed'];folder.mkdir();cfg=c.seed_recipe(c.read(root/c.S3CFG),seed);c.write(folder/'config.json',cfg);v=ve['F1']+ve['F2'];c.write(folder/'membership.json',q.assert_trainval(tr,v,test,seed,'S3'));dc=s['DataCache'](root,ctx['old'],r,ctx['d'],fi.sc,fi.gains[0],tr,'train');vc=s['DataCache'](root,ctx['old'],r,ctx['d'],fi.sc,fi.gains[0],v,'val');pairs=s['load_pairs'](root,v);sel={}
    for method,a in s2.items():sel[method]=dict(path=str(folder.parent/'S2'/a['checkpoint']),sha256=a['sha256'],epoch=a['epoch'],F1_noisy_D_mask=next(x['D_mask'] for x in a['metrics'] if x['domain']=='F1' and x['view']=='noisy'));c.need(c.sha(sel[method]['path'])==a['sha256'],'E3_OWN_SEED_S2_SHA')
    c.write(folder/'S2_selected_binding.json',dict(seed=seed,selected=sel));smrel=rt.S3DIR+'/SMOKE/pilot_s3_smoke_launcher.py';epoch0=c.function(root,{smrel:'c2c48fd42ed05d4629362600f6e3983ddc5339b539f674590f4e5c183105faa9'},smrel,'epoch0',dict(DOM=c.DOM,MET=c.MET,need=c.need,key=q.key,cwrite=c.cwrite,time=time,json=json))
    def epoch1(arm,means):
        ref=c.read(root/rt.FULL/f'{arm}_epoch_01_receipt.json')['means'];a={f'{d}_{fc}':dict(zip(c.MET,map(float,x))) for (d,fc),x in means.items()};b={k:dict(zip(c.MET,map(float,x))) for k,x in ref.items()};q.epoch1_csv_finite(folder,arm,'S3');c.write(folder/f'{arm}_epoch1_gate.json',q.epoch1_gate('S3',arm,a,b))
    f=compile_s3(root,ctx['pins'],dict(s,epoch1_audit=epoch1));best={};dig={};sr={};parity=[];runtime={};audits=[];audit_env=dict(need=c.need,key=q.key,Path=Path,csv=csv,Counter=Counter,hashlib=hashlib,math=math,MET=c.MET);fullrel=rt.FULL+'/pilot_s3_full_launcher.py';audit_train=c.function(root,ctx['pins'],fullrel,'audit_train',audit_env);audit_eval=c.function(root,ctx['pins'],fullrel,'audit_eval',audit_env);orders=list(s['order_stream']());expected=[np.asarray([s['draw_fault'](i) for i in range(ep*160000,(ep+1)*160000)],dtype=np.int16) for ep in range(8)]
    for method in ('B2','MSF'):
        ctx['t'].seed_everything(seed);arm=method+'-FA';net=s['create_model'](root,r,ctx['p0'],ctx['b'],ctx['m'],method,sel,method=='MSF').to(ctx['device']);rr=c.rows(folder.parent/'S2'/f'{method}_epoch_{sel[method]["epoch"]:02d}_val.csv');want={d:([x for x in rr if x['domain']==d and x['view']=='noisy'],next(x for x in s2[method]['metrics'] if x['domain']==d and x['view']=='noisy')) for d in c.DOM};p,sec=epoch0(net,arm,vc,fi,r,s,ctx['device'],want,folder);c.need(len(p)==6 and all(x['delta']==x['case_maxerr']==0 for x in p),'E3_S3_EPOCH0');parity+=p;del net;gc.collect();torch.cuda.empty_cache()
    c.cwrite(folder/'epoch0_parity.csv',parity)
    # Exact locked train_arm, with a new post-receipt epoch-1 technical stop hook.
    for method in ('B2','MSF'):
        ctx['t'].seed_everything(seed);arm=method+'-FA';net=s['create_model'](root,r,ctx['p0'],ctx['b'],ctx['m'],method,sel,method=='MSF').to(ctx['device']);st=time.perf_counter();best[arm],dig[arm]=f(net,arm,dc,vc,fi,r,ctx['t'],ctx['norm'],pairs,ctx['device'],folder,c.sha(folder/'config.json'),b0_support_rule=cfg['B0_support_rule']);runtime[arm]=time.perf_counter()-st;del net;fi.device_ops.clear();gc.collect();torch.cuda.empty_cache()
        cand=[]
        for ep in range(1,9):
            stem=f'{arm}_epoch_{ep:02d}';rec=c.read(folder/(stem+'_receipt.json'));c.need(rec['epoch']==ep and rec['step']==ep*1250 and rec['input_digest']==dig[arm][ep-1],'E3_S3_RECEIPT');
            for name,h in rec['files'].items():c.need(c.sha(folder/name)==h,'E3_S3_ARTIFACT')
            a=audit_train(folder/(stem+'_steps.csv'),tr,orders[ep-1],ep,s,expected[ep-1]);audits.append(dict(arm=arm,**a));rows=c.rows(folder/(stem+'_val.csv'));c.need(audit_eval(rows,v,pairs,fi,arm,ep)==100000,'E3_S3_EVAL_AUDIT');_,means,score=s['aggregate'](rows);c.need(score==rec['score'] and {f'{d}_{k}':x.tolist() for (d,k),x in means.items()}==rec['means'],'E3_S3_AGG');cand.append((score,ep));del rows
        score,ep=max(cand,key=lambda x:(x[0],-x[1]));c.need(score==best[arm]['score'] and ep==best[arm]['epoch'],'E3_S3_SELECTION');sr[arm]=c.rows(folder/best[arm]['val_csv'])
    c.need(dig['B2-FA']==dig['MSF-FA'] and len(dig['B2-FA'])==8 and len(audits)==16 and [a['draw_audit_sha256'] for a in audits[:8]]==[a['draw_audit_sha256'] for a in audits[8:]],'E3_S3_DIGEST');c.cwrite(folder/'training_audit.csv',audits);c.write(folder/'selection_frozen.json',dict(best=best,input_digests=dig,selection='locked weighted D_mask, earliest tie',official_decision='STOP_UNCHANGED'));del dc;gc.collect()
    for arm,method in [('B0-rows',None),('B2-zero','B2'),('MSF-intact','MSF')]:
        net=None if method is None else s['create_model'](root,r,ctx['p0'],ctx['b'],ctx['m'],method,sel,method=='MSF').to(ctx['device']);st=time.perf_counter();sr[arm]=s['evaluate'](net,arm,vc,fi,r,pairs,ctx['device'],0,folder/(arm+'_val.csv'),b0_support_rule=cfg['B0_support_rule']);runtime[arm]=time.perf_counter()-st;c.need(audit_eval(sr[arm],v,pairs,fi,arm,0)==100000,'E3_FIXED_AUDIT');del net;fi.device_ops.clear();gc.collect();torch.cuda.empty_cache()
    _,summary,ci,curves,drops=s['summarize'](sr,l,sel['MSF']['F1_noisy_D_mask']);c.cwrite(folder/'selected_summary.csv',summary);c.cwrite(folder/'paired_bootstrap.csv',ci);c.cwrite(folder/'electrode_curves.csv',curves);c.cwrite(folder/'robustness_drop.csv',drops);c.write(folder/'result.json',dict(status='DONE',seed=seed,best=best,input_digests=dig,seconds=runtime,official_decision='STOP_UNCHANGED'));return best

def seed_run(root,prep,seed):
    cfg=rt.phase_gate(root,prep,'E3');c.need(seed in (43,44),'SEED_SCOPE');out=root/'reports/_FINAL/E3'/f'seed{seed}';c.need(not out.exists() and (seed==43 or c.read(out.parent/'seed43/result.json')['status']=='DONE'),'E3_ORDER');out.mkdir();start=time.perf_counter();prior=rt.snapshot(root,cfg['source_sha256']);
    try:
        ctx=rt.context(root,cfg,seed=seed,device='cuda');tr,ve,ids,test=metadata(ctx,prep);s2=s2_stage(ctx,prep,out/'S2',tr,ve,ids,test);s3=s3_stage(ctx,prep,out/'S3',tr,ve,test,s2);rt.verify_snapshot(root,prior);rt.seal(root,out,dict(status='DONE',seed=seed,S2=s2,S3=s3,elapsed_seconds=time.perf_counter()-start,test_inference=False,real_data_read=False),'# FINAL E3 seed '+str(seed));print('E3_SEED_DONE='+str(seed),flush=True)
    except BaseException as e:rt.verify_snapshot(root,prior);rt.seal(root,out,dict(status='FAIL',seed=seed,error=repr(e),retry_authorized=False),'# FINAL E3 seed failed; preserve all artifacts');raise

def main(root,prep):
    cfg=rt.phase_gate(root,prep,'E3');out=root/'reports/_FINAL/E3';c.need(not out.exists(),'E3_ALREADY_STARTED');out.mkdir();start=time.perf_counter();c.write(out/'started.json',dict(seeds=[43,44],config_sha256=c.sha(prep/'E3_config.json')))
    try:
        for seed in (43,44):
            rc=subprocess.call([sys.executable,'-B','-u',str(Path(__file__).resolve()),str(root),str(prep),'--seed',str(seed)]);c.need(rc==0 and c.read(out/f'seed{seed}'/'result.json')['status']=='DONE','E3_SEED_FAILED '+str(seed))
        vals=[];select=[]
        for seed in c.SEEDS:
            s2=rt.binding(root,seed,'S2');s3=rt.binding(root,seed,'S3');
            for stage,bb in [('S2',s2),('S3',s3)]:
                for arm,a in bb.items():select.append(dict(seed=seed,stage=stage,arm=arm,epoch=a['epoch'],score=a['score'],checkpoint=str(Path(a['path']).relative_to(root)),sha256=a['sha256']))
            for arm,a in s2.items():
                for z in a['metrics']:vals.append(dict(seed=seed,stage='S2',arm=arm,domain=z['domain'],view=z['view'],fault_count=0,**{m:z[m] for m in c.MET}))
            p=root/rt.FULL/'selected_summary.csv' if seed==42 else out/f'seed{seed}'/'S3/selected_summary.csv'
            for z in c.rows(p):vals.append(dict(seed=seed,stage='S3',arm=z['arm'],domain=z['domain'],view='noisy',fault_count=int(z['fault_count']),**{m:float(z[m]) for m in c.MET}))
        by=defaultdict(dict);agg=[]
        for z in vals:by[tuple(z[k] for k in ('stage','arm','domain','view','fault_count'))][z['seed']]=z
        for k,rr in by.items():
            z=dict(zip(('stage','arm','domain','view','fault_count'),k));c.need(set(rr)==set(c.SEEDS),'E3_SUMMARY_SEEDS')
            for m in c.MET:a=c.seed_summary({s:float(rr[s][m]) for s in c.SEEDS});z[m+'_mean']=a['mean'];z[m+'_sd']=a['sd']
            agg.append(z)
        c.cwrite(out/'selected_checkpoints.csv',select);c.cwrite(out/'val_per_seed.csv',vals);c.cwrite(out/'val_mean_sd.csv',agg);res=dict(status='DONE',seeds=[43,44],elapsed_seconds=time.perf_counter()-start,official_S2_decision='LIMITED_UNCHANGED',official_S3_decision='STOP_UNCHANGED',test_inference=False,real_data_read=False);table=lambda rows: '\n'.join(['| '+' | '.join(rows[0])+' |','|'+'|'.join(['---']*len(rows[0]))+'|']+['| '+' | '.join(str(v) for v in a.values())+' |' for a in rows]);body='# FINAL E3 complete\nSeed-42 decisions unchanged.\n\nRuntime: '+str(res['elapsed_seconds'])+' s\n\n## Selected checkpoints\n'+table(select)+'\n\n## Validation by seed\n'+table(vals)+'\n\n## Mean and sample SD across seeds 42/43/44\n'+table(agg)+'\n\nFINAL_E3=DONE';rt.seal(root,out,res,body);report=root/'reports/FINAL_E3_report.md';c.need(not report.exists(),'E3_REPORT_EXISTS');report.open('x',encoding='utf-8').write((out/'report.md').read_text(encoding='utf-8'));c.write(out/'final_receipt.json',dict(status='DONE',report_sha256=c.sha(report),registry_sha256=c.sha(out/'output_sha256.json')));print('FINAL_E3=DONE\nREPORT_SHA256='+c.sha(report)+'\nSTOP_FOR_DIRECTOR')
    except BaseException as e:
        if not (out/'result.json').exists():rt.seal(root,out,dict(status='FAIL',error=repr(e),retry_authorized=False),'# FINAL E3 failed; preserve results')
        raise
if __name__=='__main__':
    try:
        c.need(len(sys.argv) in (3,5),'ROOT PREP [--seed 43/44]');root=Path(sys.argv[1]).resolve();prep=Path(sys.argv[2]).resolve()
        if len(sys.argv)==5:c.need(sys.argv[3]=='--seed','ARG');seed_run(root,prep,int(sys.argv[4]))
        else:main(root,prep)
    except Exception as e:print('FINAL_E3=FAIL '+repr(e)+'\nSTOP_FOR_DIRECTOR');raise

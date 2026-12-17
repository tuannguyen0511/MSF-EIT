function report = b1_batch(root, batchName)
% MSF-EIT P1.5 B1 CPU parfor batch: preserve TV-PDIPM and frozen data.
% Requires Python registry preflight, local process-based parpool, verified
% source b1_tv.m, selected TV, and EIDORS startup. No neural inference.
if nargin<1 || isempty(root),root=fileparts(fileparts(mfilename('fullpath')));end
if nargin<2 || isempty(batchName),batchName='A';end
batchName=upper(char(batchName));
assert(ismember(batchName,{'A','B','C','ALL'}),'B1_BLOCKED_BATCH_NAME');
assert(isfolder(root),'B1_BLOCKED_ROOT');
addpath(fullfile(root,'code'));
registry=fullfile(root,'reports','P1_5_B1_registry_v2.json');
assert(isfile(registry),'B1_BLOCKED_REGISTRY_PREFLIGHT_REQUIRED');
R=jsondecode(fileread(registry));
assert(strcmp(R.schema,'P15_B1_REGISTRY_V2') && R.total==24491 && ...
 R.groups.A==171 && R.groups.B==4320 && R.groups.C==20000, ...
 'B1_BLOCKED_REGISTRY_SCHEMA_OR_COUNTS');
orig=fullfile(root,'code','b1_tv.m');
assert(strcmpi(b1_sha(orig),R.b1_tv_sha256),'B1_BLOCKED_ORIGINAL_SOURCE_SHA');
selected=fullfile(root,'reports','P1_5_B1_TV_selected.json');
assert(strcmpi(b1_sha(selected),R.selected_sha256),'B1_BLOCKED_SELECTED_SHA');
S=jsondecode(fileread(selected));
assert(S.lambda==0.0003 && S.iterations==5 && S.total_inverse_solves==3000, ...
 'B1_BLOCKED_SELECTED_CONFIG');
sourceSHA=b1_sha([mfilename('fullpath'),'.m']);
allowed={'lymph_fd','lymph_wfd','deng','kit4', ...
 'twin_paper1_gt_fd','twin_paper1_gt_wfd','F1','F2'};
assert(numel(fieldnames(R.counts))==8 && all(isfield(R.counts,allowed)), ...
 'B1_BLOCKED_DOMAIN_SET');
items=R.items;assert(numel(items)==24491,'B1_BLOCKED_REGISTRY_LENGTH');
assert(all(ismember({items.domain},allowed)),'B1_BLOCKED_EXTRA_DOMAIN');
if strcmp(batchName,'ALL'), batches={'A','B','C'};else,batches={batchName};end
% Forbid out-of-order entry: B requires completed A, C requires A and B.
expectedCounts=[35,35,79,22,2160,2160,10000,10000];
for i=1:numel(allowed)
 assert(nnz(strcmp({items.domain},allowed{i}))==expectedCounts(i), ...
  'B1_BLOCKED_DOMAIN_COUNT');
end
% Use a process-based pool, never a thread pool (EIDORS globals/caches).
assert(exist('parpool','file')==2,'B1_BLOCKED_PARALLEL_TOOLBOX');
workers=str2double(getenv('B1_WORKERS'));
if isnan(workers) || workers<1 || workers>32 || workers~=floor(workers)
 workers=4;
end
pool=gcp('nocreate');
if isempty(pool),pool=parpool('local',workers);end
assert(~contains(class(pool),'Thread'),'B1_BLOCKED_THREAD_POOL');
fprintf('B1_CPU_PARFOR_WORKERS=%d\n',pool.NumWorkers);
% Workers require their own independent EIDORS inverse models.
ctx=parallel.pool.Constant(@()b1_worker_setup(root,S.lambda,S.iterations));
report=struct('schema','P15_B1_BATCH_V2','reused',0,'computed',0,'failed',0);
for bi=1:numel(batches)
 batch=batches{bi};
 if strcmp(batch,'B'),b1_check_previous(root,items,{'lymph_fd','lymph_wfd','deng','kit4'},R,sourceSHA);end
 if strcmp(batch,'C'),b1_check_previous(root,items,allowed(1:7),R,sourceSHA);end
 if strcmp(batch,'A'),domains=allowed(1:4);
 elseif strcmp(batch,'B'),domains=allowed(5:6);
 else,domains=allowed(8);end
 tBatch=tic;newBatch=0;oldBatch=0;
 if strcmp(batch,'C'),deadline=posixtime(datetime('now'))+24*3600;
 else,deadline=inf;end
 fprintf('B1_BATCH_START=%s\n',batch);
 for di=1:numel(domains)
  domain=domains{di};
  inds=find(strcmp({items.domain},domain));
  entries=items(inds);
  % Hash+proof gate on all existing outputs BEFORE any new computation.
  for k=1:numel(entries)
   p=fullfile(root,strrep(entries(k).output_path,'/',filesep));
   proof=[p,'.proof.json'];
   if isfile(p) || isfile(proof)
    assert(isfile(p) && isfile(proof),'B1_BLOCKED_PARTIAL_EXISTING_OUTPUT');
    b1_verify_proof(p,proof,entries(k),R,sourceSHA);
    oldBatch=oldBatch+1;
   end
  end
  % Unique shard list; each parfor worker computes its own shard cases.
  sources=R.source_shards(strcmp({R.source_shards.domain},domain));
  assert(~isempty(sources),'B1_BLOCKED_DOMAIN_SOURCES_EMPTY');
  sourcePaths={sources.source_path};sourceShas={sources.source_sha256};
  failures=cell(numel(sourcePaths),1);stats=zeros(numel(sourcePaths),2);
  % Verify each legacy proof by numerical re-evaluation BEFORE computing new cases.
  % V2 proofs with inference SHA continue to use source/output/config SHA checks.
  b1_legacy_parity_all(root,entries,ctx.Value,R);
  parfor si=1:numel(sourcePaths)
   try
    stats(si,:)=b1_run_shard(root,domain,sourcePaths{si},sourceShas{si}, ...
      ctx.Value,S.lambda,S.iterations,R.selected_sha256,sourceSHA,deadline);
   catch ME
    failures{si}=getReport(ME,'basic','hyperlinks','off');
   end
  end
  for si=1:numel(failures)
   if ~isempty(failures{si})
    fprintf(2,'B1_SHARD_FAIL=%s %s %s\n',domain,sourcePaths{si},failures{si});
    report.failed=report.failed+1;
   end
  end
  report.computed=report.computed+sum(stats(:,1));
  newBatch=newBatch+sum(stats(:,1));
  fprintf('B1_DOMAIN_COMPLETE=%s new=%d reused=%d failed_shards=%d elapsed_s=%.3f\n', ...
     domain,sum(stats(:,1)),sum(stats(:,2)),nnz(~cellfun(@isempty,failures)),toc(tBatch));
  assert(all(cellfun(@isempty,failures)),'B1_BLOCKED_SHARD_FAILURE');
  if strcmp(batch,'C') && toc(tBatch)>24*3600
   error('B1_BLOCKED_BATCH_C_EXCEEDS_48H_DIRECTOR_DECISION_REQUIRED');
  end
 end
 report.reused=report.reused+oldBatch;
 b1_check_previous(root,items,domains,R,sourceSHA);
 fprintf('B1_BATCH_COMPLETE=%s new=%d reused_at_start=%d elapsed_s=%.3f\n', ...
 batch,newBatch,oldBatch,toc(tBatch));
end
fprintf('B1_BATCH_PASS new=%d reused_at_start=%d\n',report.computed,report.reused);
end

function ctx=b1_worker_setup(root,lam,niter)
% Match b1_tv.m's existing inverse initialization exactly.
addpath(fullfile(root,'code'));
startup_env=getenv('EIDORS_STARTUP');
if ~isempty(startup_env)
 assert(isfile(startup_env),'B1_BLOCKED_EIDORS_STARTUP_PATH');
 addpath(fileparts(startup_env));
 [~,startup_name]=fileparts(startup_env);
 startup_text=fileread(startup_env);
 lines=regexp(startup_text,'\r?\n','split');first='';
 for ii=1:numel(lines)
  v=strtrim(lines{ii});if ~isempty(v) && ~startsWith(v,'%'),first=v;break;end
 end
 if startsWith(lower(first),'function') || strcmpi(startup_name,'eidors_startup')
  feval(startup_name);
 else,run(startup_env);end
end
assert(exist('inv_solve_TV_pdipm','file')==2 && ...
 exist('prior_TV','file')==2 && exist('calc_slices','file')==2, ...
 'B1_BLOCKED_EIDORS_NOT_READY');
J=load(fullfile(root,'ref','j2c2_info.mat'),'inv_tpl','j2c2_info');
mask=logical(J.j2c2_info.disk_mask);
assert(isequal(size(mask),[64,64]) && nnz(mask)==3228,'B1_BLOCKED_MASK');
INV=J.inv_tpl;
INV.solve=@inv_solve_TV_pdipm;
INV.R_prior=@prior_TV;
INV.reconst_type='difference';
INV.hyperparameter.value=lam;
INV.parameters.max_iterations=niter;
INV.parameters.min_change=0;
INV.parameters.keep_iterations=0;
INV.inv_solve_TV_pdipm.want_dual_variable=0;
ctx=struct('INV',INV,'mask',mask);
end

function stats=b1_run_shard(root,domain,rel,expectedSha,ctx,lam,niter,selectedSha,inferSha,deadline)
source=fullfile(root,strrep(rel,'/',filesep));
assert(isfile(source) && strcmpi(b1_sha(source),expectedSha),'B1_BLOCKED_SOURCE_CHANGED');
bridge=fullfile(root,'code','b1_bridge.py');
assert(isfile(bridge),'B1_BLOCKED_BRIDGE_MISSING');
[~,stem]=fileparts(source);
cache=fullfile(root,'reports','_P1_5_B1_staging','batch_v2',domain,[stem,'.mat']);
if ~isfolder(fileparts(cache)),mkdir(fileparts(cache));end
cmd=sprintf('py -3.11 "%s" "%s" "%s" "%s" "%s" "%s"', ...
 bridge,root,source,domain,cache,expectedSha);
[rc,out]=system(cmd);
assert(rc==0,'B1_BLOCKED_PYTHON_BRIDGE: %s',out);
P=load(cache,'ref','raw','case_ids','source_sha','source_path','noisy_test','v_def');
assert(size(P.ref,1)==208 && isequal(size(P.ref),size(P.raw)), ...
 'B1_BLOCKED_BRIDGE_CHANNELS');
stats=[0 0];
for j=1:size(P.ref,2)
 cid=strtrim(char(P.case_ids{j}));
 assert(~isempty(regexp(cid,'^[A-Za-z0-9_-]+$','once')),'B1_BLOCKED_CASE_ID');
 dest=fullfile(root,'results','B1',domain,[cid,'.npy']);
 proofFile=[dest,'.proof.json'];
 if isfile(dest) || isfile(proofFile)
  assert(isfile(dest) && isfile(proofFile),'B1_BLOCKED_PARTIAL_EXISTING');
  b1_verify_local(dest,proofFile,domain,cid,source,expectedSha,selectedSha,inferSha);
  stats(2)=stats(2)+1;continue;
 end
 if posixtime(datetime('now'))>deadline
  error('B1_BATCH_C_RESUME_EXCEEDS_24H_DIRECTOR_DECISION_REQUIRED');
 end
 ref=double(P.ref(:,j));raw=double(P.raw(:,j));
 assert(all(isfinite(ref)) && all(isfinite(raw)),'B1_BLOCKED_NONFINITE_CHANNELS');
 T=tic;
 a=b1_reconstruct(ctx,ref,raw);
 sec=toc(T);
 if ~isfolder(fileparts(dest)),mkdir(fileparts(dest));end
 b1_write_npy(dest,a);
 proof=struct('method','B1','case_id',cid,'domain',domain, ...
  'source_path',char(P.source_path),'source_sha256',expectedSha, ...
  'selected_sha256',selectedSha,'selected_lambda',lam, ...
  'selected_iterations',niter, ...
  'difference_input','v_ref_plus_v_raw_effective_object_frame', ...
  'sim_test_50db_two_frame_noise',logical(P.noisy_test), ...
  'v_def',char(P.v_def),'filter','ones_3x3_div_9', ...
  'seconds',sec,'output_sha256',b1_sha(dest), ...
  'inference_script_sha256',inferSha, ...
  'orchestrator','b1_batch_v2', ...
  'reference_b1_tv_sha256','09735f5f67537177b359f2484dd541151b65870f68b1677323d6e31e9bba3d3e', ...
  'tuning_script_sha256','92fdec69e44da4bed50757dd2d2615ca321d6f19a404e206dce414ed2cf8291f');
 b1_write_proof(proofFile,jsonencode(proof));
 stats(1)=stats(1)+1;
end
end

function a=b1_reconstruct(ctx,ref,raw)
img=inv_solve(ctx.INV,ref,ref+raw);
img.calc_colours.npoints=64;
img.calc_slices.filter=ones(3)/9;
a=double(calc_slices(img));
assert(isequal(size(a),[64,64]) && ...
 isequal(isfinite(a),ctx.mask) && all(isfinite(a(ctx.mask))), ...
 'B1_BLOCKED_OUTPUT_GRID');
end

function b1_legacy_parity_all(root,entries,ctx,R)
% Legacy proof: missing inference_script_sha256. Mandatory per-image numerical
% parity against locked TV solver, using SAME source bridge and frozen inputs.
for ii=1:numel(entries)
 item=entries(ii);
 dest=fullfile(root,strrep(item.output_path,'/',filesep));
 proofPath=[dest,'.proof.json'];
 if ~isfile(dest) && ~isfile(proofPath),continue;end
 assert(isfile(dest) && isfile(proofPath),'B1_BLOCKED_PARTIAL_LEGACY_OUTPUT');
 P=jsondecode(fileread(proofPath));
 if isfield(P,'inference_script_sha256'),continue;end
 source=fullfile(root,strrep(item.source_path,'/',filesep));
 bridge=fullfile(root,'code','b1_bridge.py');
 [~,stem]=fileparts(source);
 cache=fullfile(root,'reports','_P1_5_B1_staging','batch_v2',item.domain,[stem,'.mat']);
 if ~isfolder(fileparts(cache)),mkdir(fileparts(cache));end
 cmd=sprintf('py -3.11 "%s" "%s" "%s" "%s" "%s" "%s"', ...
  bridge,root,source,item.domain,cache,item.source_sha256);
 [rc,output]=system(cmd);
 assert(rc==0,'B1_BLOCKED_LEGACY_PARITY_BRIDGE: %s',output);
 D=load(cache,'ref','raw','case_ids');
 ids=cellfun(@(x)strtrim(char(x)),D.case_ids,'UniformOutput',false);
 idx=find(strcmp(ids,item.case_id),1);
 assert(~isempty(idx),'B1_BLOCKED_LEGACY_CASE_ID_NOT_FOUND');
 img=b1_reconstruct(ctx,double(D.ref(:,idx)),double(D.raw(:,idx)));
 oldImg=b1_read_npy(dest);
 mask=isfinite(img);
 assert(isequal(mask,isfinite(oldImg)),'B1_BLOCKED_LEGACY_NAN_MASK');
 err=max(abs(single(img(mask))-oldImg(mask)));
 scale=max(1,max(abs(oldImg(mask))));
 assert(err<=1e-5*scale,'B1_BLOCKED_LEGACY_NUMERICAL_PARITY');
 fprintf('B1_LEGACY_PARITY_PASS domain=%s case=%s maxerr=%g\n', ...
  item.domain,item.case_id,err);
end
end

function b1_numeric_parity(root,entries,ctx,lam,niter,R,inferSha)
% Compare a newly computed image with a frozen run-check image, no writing.
idx=[];
for ii=1:numel(entries)
 candidate=fullfile(root,strrep(entries(ii).output_path,'/',filesep));
 if isfile(candidate) && isfile([candidate,'.proof.json'])
  idx=ii;break;
 end
end
if isempty(idx)
 fprintf('B1_PARITY=NO_EXISTING_A_REFERENCE; BLOCKED\n');
 error('B1_BLOCKED_PARITY_SAMPLE_MISSING');
end
sample=entries(idx);
source=fullfile(root,strrep(sample.source_path,'/',filesep));
bridge=fullfile(root,'code','b1_bridge.py');
[~,stem]=fileparts(source);
cache=fullfile(root,'reports','_P1_5_B1_staging','batch_v2',sample.domain,[stem,'.mat']);
if ~isfolder(fileparts(cache)),mkdir(fileparts(cache));end
cmd=sprintf('py -3.11 "%s" "%s" "%s" "%s" "%s" "%s"', ...
 bridge,root,source,sample.domain,cache,sample.source_sha256);
[rc,log]=system(cmd);assert(rc==0,'B1_BLOCKED_PARITY_BRIDGE: %s',log);
P=load(cache,'ref','raw','case_ids');
ids=cellfun(@(x)strtrim(char(x)),P.case_ids,'UniformOutput',false);
pos=find(strcmp(ids,sample.case_id),1);
assert(~isempty(pos),'B1_BLOCKED_PARITY_CASE_NOT_FOUND');
a=b1_reconstruct(ctx,double(P.ref(:,pos)),double(P.raw(:,pos)));
old=b1_read_npy(fullfile(root,strrep(sample.output_path,'/',filesep)));
mask=isfinite(a);
assert(isequal(mask,isfinite(old)),'B1_BLOCKED_PARITY_NAN_MASK');
err=max(abs(single(a(mask))-old(mask)));
scale=max(1,max(abs(old(mask))));
assert(err<=1e-5*scale,'B1_BLOCKED_NUMERICAL_PARITY');
fprintf('B1_NUMERICAL_PARITY=PASS domain=%s case=%s maxerr=%g\n', ...
 sample.domain,sample.case_id,err);
end

function a=b1_read_npy(path)
fid=fopen(path,'r','ieee-le');assert(fid>0,'B1_NPY_READ_OPEN');
clean=onCleanup(@()fclose(fid));
magic=fread(fid,8,'*uint8');
assert(numel(magic)==8 && isequal(magic(1:6)',uint8([147,double('NUMPY')])), ...
 'B1_NPY_MAGIC');
hlen=fread(fid,1,'uint16');
header=char(fread(fid,hlen,'*uint8')');
assert(contains(header,'''<f4''') && contains(header,'(64, 64)') && ...
 contains(header,'False'),'B1_NPY_HEADER');
v=fread(fid,4096,'*single');assert(numel(v)==4096,'B1_NPY_DATA');
a=reshape(v,[64,64]).';
end

function b1_write_npy(path,a)
assert(~isfile(path) && ~isfile([path,'.proof.json']),'B1_OUTPUT_EXISTS');
stage=[path,'.b1_stage'];assert(~isfile(stage),'B1_STAGE_EXISTS');
fid=fopen(stage,'w','ieee-le');assert(fid>0,'B1_STAGE_OPEN');
clean=onCleanup(@()fclose(fid));
fwrite(fid,[147,double('NUMPY'),1,0],'uint8');
header=['{',char(39),'descr',char(39),': ',char(39),'<f4',char(39),', ', ...
 char(39),'fortran_order',char(39),': False, ', ...
 char(39),'shape',char(39),': (64, 64), }'];
hlen=numel(header)+1;padding=mod(16-mod(10+hlen,16),16);
header=[header,repmat(' ',1,padding),char(10)];
fwrite(fid,numel(header),'uint16');fwrite(fid,uint8(header),'uint8');
fwrite(fid,single(reshape(a.',[],1)),'single');
clear clean;
assert(~isfile(path),'B1_OUTPUT_RACE');
[ok,msg]=movefile(stage,path);assert(ok,'B1_NPY_MOVE: %s',msg);
end

function b1_write_proof(path,content)
assert(~isfile(path),'B1_PROOF_EXISTS');
stage=[path,'.b1_stage'];assert(~isfile(stage),'B1_PROOF_STAGE');
fid=fopen(stage,'wt');assert(fid>0,'B1_PROOF_OPEN');
clean=onCleanup(@()fclose(fid));fprintf(fid,'%s\n',content);clear clean;
[ok,msg]=movefile(stage,path);assert(ok,'B1_PROOF_MOVE: %s',msg);
end

function b1_check_previous(root,items,domains,R,inferSha)
sub=items(ismember({items.domain},domains));
for i=1:numel(sub)
 p=fullfile(root,strrep(sub(i).output_path,'/',filesep));
 assert(isfile(p) && isfile([p,'.proof.json']),'B1_BLOCKED_PREVIOUS_BATCH_INCOMPLETE');
 b1_verify_proof(p,[p,'.proof.json'],sub(i),R,inferSha);
end
end

function b1_verify_proof(path,proofPath,item,R,inferSha)
b1_verify_local(path,proofPath,item.domain,item.case_id, ...
 fullfile(fileparts(fileparts(fileparts(fileparts(path)))),strrep(item.source_path,'/',filesep)), ...
 item.source_sha256,R.selected_sha256,inferSha);
end
function b1_verify_local(path,proofPath,domain,cid,source,sourceSha,selectedSha,inferSha)
P=jsondecode(fileread(proofPath));
assert(strcmp(P.method,'B1') && strcmp(P.domain,domain) && ...
 strcmp(P.case_id,cid) && strcmpi(P.output_sha256,b1_sha(path)) && ...
 strcmpi(P.source_sha256,sourceSha) && strcmp(char(P.source_path),char(source)) && ...
 strcmpi(P.selected_sha256,selectedSha) && P.selected_lambda==0.0003 && ...
 P.selected_iterations==5, ...
 'B1_BLOCKED_PROOF_SHA_OR_PROVENANCE');
if isfield(P,'inference_script_sha256')
 assert(ismember(lower(char(P.inference_script_sha256)), ...
  {lower(inferSha),'fda965e09ad67829a379fd2caff40d058b15e2b842b9888eab8151cb70b9bf87','09735f5f67537177b359f2484dd541151b65870f68b1677323d6e31e9bba3d3e'}), ...
  'B1_BLOCKED_INFERENCE_SHA_CONFLICT');
end
end
function h=b1_sha(filename)
% Windows-native SHA-256. Do not use Java: MATLAB installation may be -nojvm.
% certutil hashes raw file bytes, including binary .npy and .npz files.
assert(isfile(filename),'B1_HASH_SOURCE_MISSING');
filename=char(filename);
assert(~contains(filename,'"') && ~contains(filename,char(10)) && ...
 ~contains(filename,char(13)),'B1_HASH_INVALID_PATH');
command=sprintf('certutil -hashfile "%s" SHA256',filename);
[rc,output]=system(command);
assert(rc==0,'B1_HASH_CERTUTIL_FAILED: %s',output);
lines=regexp(output,'\r?\n','split');
found={};
for ii=1:numel(lines)
 candidate=lower(regexprep(strtrim(lines{ii}),'\s',''));
 if ~isempty(regexp(candidate,'^[0-9a-f]{64}$','once'))
  found{end+1}=candidate; %#ok<AGROW>
 end
end
assert(numel(found)==1,'B1_HASH_CERTUTIL_UNPARSABLE');
h=found{1};
end

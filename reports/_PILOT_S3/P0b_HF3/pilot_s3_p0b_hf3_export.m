function pilot_s3_p0b_hf3_export(root)
% Independent CPU exporter; never run project setup/export scripts.
out=fullfile(root,'reports','_PILOT_S3','P0b_HF3');
mode='gate'; maxNumCompThreads(1);
assert(strcmp(getenv('CUDA_VISIBLE_DEVICES'),'-1'),'GPU_VISIBLE');
eroot='E:\Tuan\eidors-v3.12-ng\eidors-v3.12-ng';
startup_file=fullfile(eroot,'eidors','startup.m');
assert(isfile(startup_file),'EIDORS_STARTUP_MISSING');
run(startup_file);
cd(out); maxNumCompThreads(1);
a=load(fullfile(root,'ref','j2c2_info.mat'),'model','inv_tpl','j2c2_info');
imdl=a.inv_tpl; info=a.j2c2_info;
assert(strcmp(func2str(imdl.solve),'inv_solve_diff_GN_one_step'),'SOLVER_CHANGED');
assert(strcmp(func2str(imdl.RtR_prior),'prior_gaussian_HPF'),'PRIOR_CHANGED');
assert(strcmp(imdl.reconst_type,'difference'),'RECONST_TYPE');
assert(isequaln(a.model.fwd_model,imdl.fwd_model),'SAVED_FWD_MODEL_MISMATCH');
% Fingerprint the actual resolved source paths. Python compares P0 SHA and records all sources.
names={'inv_solve_diff_GN_one_step','prior_gaussian_HPF','calc_jacobian','calc_jacobian_bkgnd','calc_RtR_prior','calc_meas_icov','calc_difference_data','calc_hyperparameter','calc_slices','inv_solve','data_mapper','left_divide','mdl_normalize','fwd_solve','mk_image'};
paths=resolve_sources(names,eroot,out,mode);
% Check source branches before invoking solver. Exact local source hashes independently checked by Python.
s=fileread(paths.inv_solve_diff_GN_one_step);
required={'calc_jacobian_bkgnd','calc_jacobian','calc_RtR_prior','calc_meas_icov','calc_hyperparameter','calc_difference_data','calc_step_size','step_size','left_divide','data_mapper'};
for k=1:numel(required), assert(contains(s,required{k}),'SOLVER_SOURCE_UNRECOGNIZED'); end
assert(~isempty(regexp(s,'step_size\s*=\s*1\s*;','once')),'STEP_DEFAULT_UNVERIFIED');
step_size=1;
if isfield(imdl,'inv_solve_diff_GN_one_step')
    c=imdl.inv_solve_diff_GN_one_step;
    if isfield(c,'calc_step_size'), assert(isscalar(c.calc_step_size) && ~c.calc_step_size,'STATE_DEPENDENT_STEP_SIZE'); end
    if isfield(c,'step_size'), step_size=double(c.step_size); end
end
assert(isscalar(step_size) && isfinite(step_size) && step_size~=0,'STEP_SIZE');
lambda=double(calc_hyperparameter(imdl));
assert(isscalar(lambda) && abs(lambda-double(info.gn_hyperparameter_value))<=1e-15 && abs(lambda-.03)<=1e-15,'LAMBDA');
vh=double(info.v_hom(:)); assert(numel(vh)==208 && all(isfinite(vh)),'REFERENCE_FRAME');
% Same channel order as archived p01, with sign preserved.
inj=zeros(208,2); meas=inj; q=0;
for st=imdl.fwd_model.stimulation(:)'
    ii=[find(st.stim_pattern>0),find(st.stim_pattern<0)];
    assert(numel(ii)==2,'STIM_PATTERN');
    for j=1:size(st.meas_pattern,1)
        mm=[find(st.meas_pattern(j,:)>0),find(st.meas_pattern(j,:)<0)];
        assert(numel(mm)==2,'MEAS_PATTERN'); q=q+1; inj(q,:)=ii-1; meas(q,:)=mm-1;
    end
end
assert(q==208 && isequal(inj,double(info.inj)) && isequal(meas,double(info.meas)),'CHANNEL_ORDER');
% Source paths are recorded even if a later gate fails.
writejson(fullfile(out,['matlab_sources_' mode '.json']),paths);
disk=logical(info.disk_mask); assert(isequal(size(disk),[64 64]) && nnz(disk)==3228,'DISK');
old=fullfile(root,'reports','_PILOT_S3','P0b_HF1');
x=load(fullfile(old,'gate_inputs.mat'),'active','ref','obj','pred');
factors=load(fullfile(old,'gn_factors_raw.mat'),'J','RtR','W_diag','D_diag','lambda','step_size');
assert(isequal(size(x.active),[208 2])&&isequal(size(x.ref),[208 5])&&isequal(size(x.obj),[208 5])&&isequal(size(x.pred),[3228 5 2]),'GATE_INPUT_SHAPE');
assert(lambda==factors.lambda&&step_size==factors.step_size&&lambda==.03&&step_size==1,'LOCKED_CONSTANTS');
% Route A was closed by the Director after HF2 structural diagnostics.
fprintf('ROUTE_A_CLOSED HF2 structural incompatibility; Route B only\n');
evidence=source_evidence(imdl,eroot,paths);
writejson(fullfile(out,'route_b_source_evidence_raw.json'),evidence);
[B,actual,errors,steps]=try_route(imdl,x,factors,disk,vh,'B');
result=struct('route_A','CLOSED_HF2_UNSUPPORTED','route_B',B,'selected_route','NONE','selected_checks',[]);
if B.pass
    result.selected_route='B';result.selected_checks=B.checks;
end
writejson(fullfile(out,'route_results.json'),result);
fprintf('ROUTE_SELECTED=%s\n',result.selected_route);
save(fullfile(out,'fault_gate_actual.mat'),'actual','errors','steps','-v7');
end

function m=reduce_model(imdl,keep,route)
m=imdl; keep=logical(keep(:)); assert(numel(keep)==208,'KEEP_SHAPE');
assert(strcmp(route,'B'),'ROUTE_A_CLOSED');
    % All original injections and measurement rows remain in their original order.
    % Remove empty injections (all their channels are invalid); no other fields change.
    st=imdl.fwd_model.stimulation; retained=false(size(st));q=0;
    for k=1:numel(st)
        n=size(st(k).meas_pattern,1); mask=keep(q+(1:n));q=q+n;
        st(k).meas_pattern=st(k).meas_pattern(mask,:);retained(k)=any(mask);
    end
    assert(q==208,'ORIGINAL_STIM_COUNT');st=st(retained);
    m.fwd_model.stimulation=st;m.fwd_model.meas_select=true(nnz(keep),1);
    % Confirm row count; exact order is independently checked by reduced Jacobian parity.
    assert(sum(arrayfun(@(v)size(v.meas_pattern,1),st))==nnz(keep),'REDUCED_STIM_COUNT');
end

function [res,actual,errors,steps]=try_route(imdl,x,f,disk,vh,route)
actual=zeros(3228,5,2);errors=nan(5,2);steps=nan(5,2);
res=struct('route',route,'pass',false,'unsupported',false,'numeric_fail',false,'checks',[],'messages',{{'',''}});
checks=repmat(struct('set',0,'n_active',0,'J_shape',[],'W_shape',[],'RtR_shape',[],'dv_shape',[],'J_error',NaN,'W_equal',false,'RtR_equal',false,'D_error',NaN,'lambda',NaN,'step',NaN,'pass',false),1,2);
for k=1:2
    keep=logical(x.active(:,k));n=nnz(keep);m=reduce_model(imdl,keep,route); c=checks(k);c.set=k;c.n_active=n;
    try
        eidors_cache clear;
        J=full(double(calc_jacobian(calc_jacobian_bkgnd(m))));W=full(double(calc_meas_icov(m)));Q=full(double(calc_RtR_prior(m)));
        dv=calc_difference_data(double(x.ref(keep,1)),double(x.obj(keep,1)),m.fwd_model);
        c.J_shape=size(J);c.W_shape=size(W);c.RtR_shape=size(Q);c.dv_shape=size(dv);
        fprintf('FACTOR_DIM route=%s set=%d J=%dx%d W=%dx%d RtR=%dx%d dv=%dx%d\n',route,k,size(J,1),size(J,2),size(W,1),size(W,2),size(Q,1),size(Q,2),size(dv,1),size(dv,2));
        if ~isequal(size(J),[n 6400]) || ~isequal(size(W),[n n]) || numel(dv)~=n
            res.unsupported=true;res.messages{k}='Reduced model returned incompatible dimensions';fprintf('ROUTE_%s_STRUCTURAL_FAIL set=%d\n',route,k);checks(k)=c;continue;
        end
        c.J_error=relerr(f.J(keep,:),J);c.W_equal=isequal(W,diag(f.W_diag(keep)));c.RtR_equal=isequal(Q,f.RtR);
        c.lambda=double(calc_hyperparameter(m));c.step=1;
        if isfield(m,'inv_solve_diff_GN_one_step')
            opt=m.inv_solve_diff_GN_one_step;
            assert(~isfield(opt,'calc_step_size')||~opt.calc_step_size,'STATE_DEPENDENT_STEP');
            if isfield(opt,'step_size'),c.step=double(opt.step_size);end
        end
        D=zeros(n); v=vh(keep);for j=1:n
            unit=zeros(n,1);unit(j)=1;D(:,j)=calc_difference_data(v,v+unit,m.fwd_model);
        end
        c.D_error=relerr(diag(f.D_diag(keep)),D);
        c.pass=c.J_error<=1e-10&&c.W_equal&&c.RtR_equal&&c.D_error<=1e-10&&c.lambda==f.lambda&&c.step==f.step_size;
        fprintf('FACTOR_CHECK route=%s set=%d Jerr=%.17g W_equal=%d RtR_equal=%d Derr=%.17g lambda=%.17g step=%.17g pass=%d\n',route,k,c.J_error,c.W_equal,c.RtR_equal,c.D_error,c.lambda,c.step,c.pass);
        if ~c.pass,res.numeric_fail=true;res.messages{k}='Reduced factors differ from locked subset';checks(k)=c;continue;end
        for j=1:5
            eidors_cache clear;
            img=inv_solve(m,double(x.ref(keep,j)),double(x.obj(keep,j)));
            assert(isfield(img,'info')&&isfield(img.info,'step_size'),'STEP_MISSING');
            steps(j,k)=double(img.info.step_size);assert(steps(j,k)==f.step_size,'STEP_CHANGED');
            actual(:,j,k)=raster_image(img,disk);errors(j,k)=relerr(actual(:,j,k),x.pred(:,j,k));
            fprintf('FAULT_GATE route=%s set=%d sample=%d relative_max_error=%.17g\n',route,k,j,errors(j,k));
            if errors(j,k)>1e-6,res.numeric_fail=true;end
        end
    catch ME
        msg=getReport(ME,'extended','hyperlinks','off');res.messages{k}=msg;fprintf('ROUTE_%s_ERROR set=%d %s\n',route,k,msg);
        % Only known dimensional incompatibility authorizes B. Other exceptions fail closed.
        if contains(lower(ME.message),'dimension') || contains(lower(ME.message),'matrix multiplication')
            res.unsupported=true;
        else
            res.numeric_fail=true;
        end
    end
    checks(k)=c;
end
res.checks=checks;res.pass=all([checks.pass])&&all(isfinite(errors(:)))&&all(errors(:)<=1e-6)&&all(steps(:)==f.step_size)&&~res.numeric_fail&&~res.unsupported;
fprintf('ROUTE_%s_RESULT pass=%d unsupported=%d numeric_fail=%d\n',route,res.pass,res.unsupported,res.numeric_fail);
end

function evidence=source_evidence(imdl,eroot,paths)
% Record actual EIDORS source paths and literal lines; Python hashes before/after MATLAB.
bg=calc_jacobian_bkgnd(imdl);jfun=bg.fwd_model.jacobian;if isa(jfun,'function_handle'),jfun=func2str(jfun);end
p=which(jfun);assert(~isempty(p)&&isfile(p)&&startsWith(lower(p),lower([eroot filesep])),'JACOBIAN_IMPLEMENTATION_SOURCE');
ps={paths.calc_jacobian,p,paths.calc_meas_icov,paths.calc_difference_data,paths.fwd_solve};
% Common EIDORS helper names; include only actual installed .m paths, not substitutes.
for n={'stim_meas_list','fwd_solve_1st_order','jacobian_adjoint','fwd_model_parameters'}
    q=which(n{1});if ~isempty(q)&&isfile(q)&&startsWith(lower(q),lower([eroot filesep])),ps{end+1}=q;end
end
ps=unique(ps,'stable');evidence=struct('path',{},'lines',{});found=false;
for i=1:numel(ps)
    p=ps{i};txt=splitlines(string(fileread(p)));hit=find(contains(txt,'meas_pattern')|contains(txt,'stimulation')|contains(txt,'meas_select')|contains(txt,'stim_meas_list'));
    lines=cell(numel(hit),1);for j=1:numel(hit),lines{j}=sprintf('%d: %s',hit(j),char(txt(hit(j))));fprintf('SOURCE_B %s %s\n',p,lines{j});end
    if any(contains(txt,'meas_pattern')),found=true;end
    evidence(end+1)=struct('path',p,'lines',{lines}); %#ok<AGROW>
end
assert(found,'ROUTE_B_SOURCE_EVIDENCE_MISSING');
end
function v=raster_param(imdl,sol,disk)
img=data_mapper(calc_jacobian_bkgnd(imdl));
img.elem_data=sol; img.fwd_model=imdl.fwd_model;
img=data_mapper(img,1);
v=raster_image(img,disk);
end
function v=raster_image(img,disk)
img.calc_colours.npoints=64; img.calc_slices.filter=ones(3)/9;
a=calc_slices(img); assert(isequal(size(a),[64 64])&&isequal(isfinite(a),disk),'RASTER_DISK_MISMATCH');
v=double(a(disk)); assert(isreal(v)&&all(isfinite(v)),'RASTER_FINITE');
end
function e=relerr(a,b)
assert(isequal(size(a),size(b))&&all(isfinite(a(:)))&&all(isfinite(b(:))),'RELERR_INPUT');
den=max(abs(a(:))); if den==0, assert(max(abs(b(:)))==0,'ZERO_REFERENCE'); e=0; else, e=max(abs(a(:)-b(:)))/den; end
end
function writejson(p,x)
assert(~isfile(p),'JSON_EXISTS'); fid=fopen(p,'w'); assert(fid>=0,'JSON_OPEN'); c=onCleanup(@()fclose(fid)); fprintf(fid,'%s\n',jsonencode(x));
end

function paths=resolve_sources(names,eroot,out,mode)
records=struct('name',{},'action',{},'candidates',{}); paths=struct();
logpath=fullfile(out,['which_all_' mode '.json']);
for k=1:numel(names)
    c=allpaths(names{k}); records(end+1)=entry(names{k},'INITIAL',c); %#ok<AGROW>
end
% Remove only the offending directory from this session. Never savepath.
removed={}; failures={};
for k=1:numel(names)
    nm=names{k};
    while true
        c=allpaths(nm);
        if isempty(c), records(end+1)=entry(nm,'FAIL_MISSING',c); failures{end+1}=nm; break; end
        first=c{1};
        if startsWith(lower(first),lower([eroot filesep])) && endsWith(lower(first),'.m') && isfile(first)
            records(end+1)=entry(nm,'PASS_EIDORS_FIRST',c); paths.(nm)=first; break;
        end
        if ~isfile(first)
            records(end+1)=entry(nm,'FAIL_BUILTIN_OR_UNRESOLVED',c); failures{end+1}=nm; break;
        end
        if startsWith(lower(first),lower([eroot filesep]))
            records(end+1)=entry(nm,'FAIL_FIRST_EIDORS_NOT_M_FILE',c); failures{end+1}=nm; break;
        end
        valid_candidate=cellfun(@(x) startsWith(lower(x),lower([eroot filesep])) && endsWith(lower(x),'.m') && isfile(x),c);
        if ~any(valid_candidate)
            records(end+1)=entry(nm,'FAIL_NO_EIDORS_M_CANDIDATE',c); failures{end+1}=nm; break;
        end
        folder=fileparts(first); pp=strsplit(path,pathsep);
        if strcmpi(folder,pwd) || any(strcmpi(folder,removed)) || ~any(strcmpi(folder,pp))
            records(end+1)=entry(nm,'FAIL_SHADOW_NOT_REMOVABLE_BY_RMPATH',c); failures{end+1}=nm; break;
        end
        records(end+1)=entry(nm,['RMPATH_SESSION_ONLY: ' folder],c);
        try
            rmpath(folder); removed{end+1}=folder; rehash;
        catch ME
            records(end+1)=entry(nm,['FAIL_RMPATH: ' ME.message],c); failures{end+1}=nm; break;
        end
    end
end
% A later rmpath may change an earlier result. Verify all 15 again.
for k=1:numel(names)
    nm=names{k}; c=allpaths(nm);
    if ~isempty(c) && startsWith(lower(c{1}),lower([eroot filesep])) && endsWith(lower(c{1}),'.m') && isfile(c{1})
        records(end+1)=entry(nm,'FINAL_PASS',c); paths.(nm)=c{1};
    else
        records(end+1)=entry(nm,'FINAL_FAIL',c); failures{end+1}=nm;
    end
end
writejson(logpath,records);
if ~isempty(failures), error('SOURCE_RESOLUTION: %s',strjoin(unique(failures),', ')); end
end
function c=allpaths(nm)
c=which(nm,'-all');
if isempty(c), c={}; elseif ischar(c), c=cellstr(c); elseif isstring(c), c=cellstr(c); end
c=c(:)';
end
function r=entry(nm,action,c)
r=struct('name',nm,'action',action,'candidates',{c});
fprintf('WHICH_ALL %s ACTION=%s\n',nm,action);
for j=1:numel(c), fprintf('  %d: %s\n',j,c{j}); end
end

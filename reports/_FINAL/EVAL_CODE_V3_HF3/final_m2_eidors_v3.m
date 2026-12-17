function final_m2_eidors_v3(root,out,plan_path,mode)
% Additive EV-P0 extension of final_m2_eidors.m. Exact Route B solve.
assert(strcmp(getenv('CUDA_VISIBLE_DEVICES'),'-1'),'GPU_VISIBLE');
maxNumCompThreads(1);
plan=readtable(plan_path); assert(height(plan)>=10 && sum(plan.random_sample)==10 && numel(unique(plan.fault_id))==height(plan),'M2_PLAN');
if strcmp(mode,'selftest')
    % Synthetic protocol, stimulation row order and the same algebraic kernel.
    inj=zeros(208,2); meas=zeros(208,2); ii=0;
    for i=0:15
        n=0; mp=zeros(13,16); drive=[i mod(i+1,16)];
        for j=0:15
            pair=[j mod(j+1,16)]; if ~isempty(intersect(drive,pair)), continue; end
            n=n+1; ii=ii+1; inj(ii,:)=drive; meas(ii,:)=pair; mp(n,pair(1)+1)=1; mp(n,pair(2)+1)=-1;
        end
        assert(n==13); imdl.fwd_model.stimulation(i+1).meas_pattern=mp;
    end
    assert(ii==208); rng(42,'twister');
    for i=1:height(plan)
        el=electrodes(plan,i); keep=active_mask(inj,meas,el); m=reduce_model(imdl,keep,'B');
        original=vertcat(imdl.fwd_model.stimulation.meas_pattern); reduced=vertcat(m.fwd_model.stimulation.meas_pattern);
        assert(isequal(reduced,original(keep,:)),'SYNTHETIC_ROW_ORDER');
        n=nnz(keep); J=randn(n,6); W=eye(n); Q=eye(6); D=eye(n); P=randn(4,6); lam=.03;
        R=solve_R(J,W,Q,D,P,lam,1); expected=P*((J'*J+lam^2*Q)\J'); assert(max(abs(R(:)-expected(:)))<1e-10,'SYNTHETIC_SOLVE');
    end
    fid=fopen(fullfile(out,'M2_matlab_selftest.json'),'wt'); assert(fid~=-1); fprintf(fid,'%s',jsonencode(struct('status','PASS','fault_sets',height(plan),'synthetic_only',true,'matlab_version',version))); fclose(fid);
    resolve_sources(out);
    fprintf('M2_MATLAB_SYNTHETIC_PASS\n'); return
end
assert(strcmp(mode,'run'),'M2_MODE');
resolve_sources(out);
a=load(fullfile(root,'ref','j2c2_info.mat'),'inv_tpl','j2c2_info');imdl=a.inv_tpl;info=a.j2c2_info;
f=load(fullfile(root,'reports','_PILOT_S3','P0b_HF1','gn_factors_raw.mat'),'J','RtR','W_diag','D_diag','lambda','step_size','P');
assert(strcmp(func2str(imdl.solve),'inv_solve_diff_GN_one_step')&&strcmp(func2str(imdl.RtR_prior),'prior_gaussian_HPF'),'LOCKED_SOLVER');
assert(f.lambda==.03&&f.step_size==1,'LOCKED_CONSTANTS');
assert(isequal(size(info.inj),[208 2])&&isequal(size(info.meas),[208 2]),'PROTOCOL');

for i=1:height(plan)
    fault_id=plan.fault_id(i); el=electrodes(plan,i); keep=active_mask(info.inj,info.meas,el); n=nnz(keep); assert(n>0); if numel(el)==1, assert(n==156,'SINGLE_FAULT_COUNT'); end
    eidors_cache clear;
    tic;
    m=reduce_model(imdl,keep,'B');
    J=full(double(calc_jacobian(calc_jacobian_bkgnd(m))));W=full(double(calc_meas_icov(m)));Q=full(double(calc_RtR_prior(m)));
    assert(isequal(size(J),[n 6400])&&isequal(size(W),[n n]),'FACTOR_DIM');
    D=zeros(n);v=double(info.v_hom(:));v=v(keep);for j=1:n, unit=zeros(n,1);unit(j)=1;D(:,j)=calc_difference_data(v,v+unit,m.fwd_model);end
    lambda=double(calc_hyperparameter(m));assert(lambda==f.lambda,'LAMBDA');
    R=solve_R(J,W,Q,D,f.P,lambda,f.step_size);
    seconds=toc;assert(all(isfinite(R(:)))&&isequal(size(R),[3228 n]),'M2_OPERATOR');
    jerr=max(abs(J(:)-reshape(f.J(keep,:),[],1)))/max(abs(J(:)));derr=max(abs(D(:)-reshape(diag(f.D_diag(keep)),[],1)))/max(abs(D(:)));
    assert(jerr<=1e-10&&isequal(W,diag(f.W_diag(keep)))&&isequal(Q,f.RtR)&&derr<=1e-10,'M2_FACTOR_PARITY');
    dest=fullfile(out,sprintf('M2_recomputed_%03d.mat',fault_id));assert(~isfile(dest),'M2_OUTPUT_EXISTS');
    save(dest,'R','seconds','keep','jerr','derr','lambda','fault_id','-v7');
    fprintf('M2_FAULT_ID=%d EIDORS_SECONDS=%.17g\n',fault_id,seconds);
end
end
function el=electrodes(plan,i)
el=[plan.electrode_a_0based(i) plan.electrode_b_0based(i)];el=el(el>=0);assert(numel(el)>=1&&numel(el)<=2&&all(el<16)&&numel(unique(el))==numel(el),'M2_ELECTRODES');
end
function keep=active_mask(inj,meas,el)
keep=~(any(ismember(double(inj),el),2)|any(ismember(double(meas),el),2));assert(numel(keep)==208,'KEEP_SHAPE');
end
function R=solve_R(J,W,Q,D,P,lambda,step_size)
R=step_size*(P*((J'*W*J+lambda^2*Q)\(J'*W*D)));
end
function m=reduce_model(imdl,keep,route)
m=imdl; keep=logical(keep(:)); assert(numel(keep)==208,'KEEP_SHAPE');
assert(strcmp(route,'B'),'ROUTE_A_CLOSED');
    st=imdl.fwd_model.stimulation; retained=false(size(st));q=0;
    for k=1:numel(st)
        n=size(st(k).meas_pattern,1); mask=keep(q+(1:n));q=q+n;
        st(k).meas_pattern=st(k).meas_pattern(mask,:);retained(k)=any(mask);
    end
    assert(q==208,'ORIGINAL_STIM_COUNT');st=st(retained);
    m.fwd_model.stimulation=st;m.fwd_model.meas_select=true(nnz(keep),1);
    assert(sum(arrayfun(@(v)size(v.meas_pattern,1),st))==nnz(keep),'REDUCED_STIM_COUNT');
end

function resolve_sources(out)
eroot='E:\Tuan\eidors-v3.12-ng\eidors-v3.12-ng';
run(fullfile(eroot,'eidors','startup.m')); maxNumCompThreads(1);
names={'inv_solve_diff_GN_one_step','prior_gaussian_HPF','calc_jacobian','calc_jacobian_bkgnd','calc_RtR_prior','calc_meas_icov','calc_difference_data','calc_hyperparameter','calc_slices','inv_solve','data_mapper','left_divide','mdl_normalize','fwd_solve','mk_image'};
paths=struct();for i=1:numel(names), paths.(names{i})=which(names{i});assert(startsWith(lower(paths.(names{i})),lower(eroot)),'SOURCE_SHADOW');end
assert(~isfile(fullfile(out,'M2_sources.json')),'SOURCE_REPORT_EXISTS');fid=fopen(fullfile(out,'M2_sources.json'),'wt');assert(fid~=-1);fprintf(fid,'%s',jsonencode(paths));fclose(fid);
end

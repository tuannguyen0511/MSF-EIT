function final_m2_eidors(root,out)
% New, report-only CPU timing. The exact HF3 Route B reduction and locked
% EIDORS factors are retained. No simulation or real measurement opened.
assert(strcmp(getenv('CUDA_VISIBLE_DEVICES'),'-1'),'GPU_VISIBLE');
maxNumCompThreads(1);
eroot='E:\Tuan\eidors-v3.12-ng\eidors-v3.12-ng';
run(fullfile(eroot,'eidors','startup.m')); maxNumCompThreads(1);
a=load(fullfile(root,'ref','j2c2_info.mat'),'inv_tpl','j2c2_info');imdl=a.inv_tpl;info=a.j2c2_info;
f=load(fullfile(root,'reports','_PILOT_S3','P0b_HF1','gn_factors_raw.mat'),'J','RtR','W_diag','D_diag','lambda','step_size','P');
assert(strcmp(func2str(imdl.solve),'inv_solve_diff_GN_one_step')&&strcmp(func2str(imdl.RtR_prior),'prior_gaussian_HPF'),'LOCKED_SOLVER');
assert(f.lambda==.03&&f.step_size==1,'LOCKED_CONSTANTS');
assert(isequal(size(info.inj),[208 2])&&isequal(size(info.meas),[208 2]),'PROTOCOL');
% Predeclared fault ID 1 = electrode 0 in zero-based convention. Re-solve
% without consulting the cached R_S until after the timed interval.
keep=~(any(double(info.inj)==0,2)|any(double(info.meas)==0,2));assert(nnz(keep)==156,'SINGLE_FAULT_COUNT');
% Resolved EIDORS paths are exported and verified by Python against HF3 pins.
names={'inv_solve_diff_GN_one_step','prior_gaussian_HPF','calc_jacobian','calc_jacobian_bkgnd','calc_RtR_prior','calc_meas_icov','calc_difference_data','calc_hyperparameter','calc_slices','inv_solve','data_mapper','left_divide','mdl_normalize','fwd_solve','mk_image'};
paths=struct();for i=1:numel(names), paths.(names{i})=which(names{i});assert(startsWith(lower(paths.(names{i})),lower(eroot)),'SOURCE_SHADOW');end
assert(~isfile(fullfile(out,'M2_sources.json')),'SOURCE_REPORT_EXISTS');fid=fopen(fullfile(out,'M2_sources.json'),'wt');assert(fid~=-1,'SOURCE_REPORT_EXISTS');fprintf(fid,'%s',jsonencode(paths));fclose(fid);
eidors_cache clear;
tic;
m=reduce_model(imdl,keep,'B');
J=full(double(calc_jacobian(calc_jacobian_bkgnd(m))));W=full(double(calc_meas_icov(m)));Q=full(double(calc_RtR_prior(m)));n=nnz(keep);
assert(isequal(size(J),[n 6400])&&isequal(size(W),[n n]),'FACTOR_DIM');
D=zeros(n);v=double(info.v_hom(:));v=v(keep);for j=1:n, unit=zeros(n,1);unit(j)=1;D(:,j)=calc_difference_data(v,v+unit,m.fwd_model);end
lambda=double(calc_hyperparameter(m));assert(lambda==f.lambda,'LAMBDA');
R=f.step_size*(f.P*((J'*W*J+lambda^2*Q)\(J'*W*D)));
seconds=toc;assert(all(isfinite(R(:)))&&isequal(size(R),[3228 156]),'M2_OPERATOR');
jerr=max(abs(J(:)-reshape(f.J(keep,:),[],1)))/max(abs(J(:)));derr=max(abs(D(:)-reshape(diag(f.D_diag(keep)),[],1)))/max(abs(D(:)));
assert(jerr<=1e-10&&isequal(W,diag(f.W_diag(keep)))&&isequal(Q,f.RtR)&&derr<=1e-10,'M2_FACTOR_PARITY');
save(fullfile(out,'M2_recomputed.mat'),'R','seconds','keep','jerr','derr','lambda','-v7');
fprintf('M2_EIDORS_SECONDS=%.17g\n',seconds);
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


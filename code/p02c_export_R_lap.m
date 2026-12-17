function p02c_export_R_lap()
% CHANGED: P0.2c exports Laplace (lambda=0.05) GN linear pixel operator.
% CHANGED: Same j2c2 inverse, fd argument order, 64-grid and 3x3 filter as P0.5.
% CHANGED: Preserve MATLAB column-major 1-based pixel indices and locked files.
% CHANGED: Fail before publication on linearity, orientation or manifest mismatch.
%
% Input is the locked j2c2 reference. No E4/real measurement is used to tune R.

%% Configuration: P0.5 / F1 nominal inverse model
C.root = 'E:\Tuan\EIT\Deeplearning\MSF_EIT';
C.ref = fullfile(C.root,'ref');
C.reportDir = fullfile(C.root,'reports');
C.j2 = fullfile(C.ref,'j2c2_info.mat');
C.out = fullfile(C.ref,'R_gn_lap.npz');
C.hpf = fullfile(C.ref,'R_gn_hpf.npz');
C.hpfSha = '98f06f8c90a76b477743682dccdcd1a566786937bb57d4ddb5e61128a6e09cb9';
C.stageDir = fullfile(C.reportDir,'_p02c_R_lap_stage');
C.stageMat = fullfile(C.stageDir,'R_gn_lap_stage.mat');
C.manifest = fullfile(C.root,'manifest.csv');
C.report = fullfile(C.reportDir,'P0_2c_R_lap_export.md');
C.lambda = 0.05;
C.nPixel = 3228;
C.nVoltage = 208;
C.nGrid = 64;
C.linTol = 1e-6;

fprintf('=== P0.2c FILE 1: GN LAPLACE OPERATOR ===\n');
fprintf('P02C_MATLAB_VERSION=%s\n',version);
assert(exist('inv_solve','file')==2 && ...
    exist('prior_laplace','file')==2, 'P02C_EIDORS_STARTUP_REQUIRED');
assert(isfile(C.j2) && isfile(C.hpf) && isfile(C.manifest), ...
    'P02C_LOCKED_INPUT_MISSING');
assert(~isfile(C.out),'P02C_OUTPUT_EXISTS_STOP: %s',C.out);
assert(~isfile(C.report),'P02C_REPORT_EXISTS_STOP: %s',C.report);
if ~isfolder(C.stageDir), mkdir(C.stageDir); end
assert(~isfile(C.stageMat),'P02C_UNRESOLVED_STAGE_STOP');

[rc,raw] = system(sprintf('certutil -hashfile "%s" SHA256',C.hpf));
actualSha = regexp(lower(raw),'[0-9a-f]{64}','match','once');
assert(rc==0 && strcmp(actualSha,C.hpfSha), 'P02C_HPF_LOCK_SHA_FAIL');
fprintf('P02C_HPF_SHA_LOCK=%s | PASS\n',actualSha);

% Manifest preflight BEFORE expensive computation / output publication.
fid=fopen(C.manifest,'r');assert(fid>0,'P02C_MANIFEST_READ_STOP');
header=strtrim(fgetl(fid));fclose(fid);
assert(strcmp(header,'path,sha256,p,timestamp,step'), ...
    'P02C_MANIFEST_HEADER_UNEXPECTED_STOP: %s',header);
% Use exactly the frozen P0.5 Laplace inverse template.
J = load(C.j2,'model','inv_tpl','j2c2_info');
assert(all(isfield(J,{'model','inv_tpl','j2c2_info'})), ...
    'P02C_J2_SCHEMA_STOP');
assert(isfield(J.j2c2_info,'disk_mask') && ...
    isfield(J.j2c2_info,'v_hom'), 'P02C_J2_MASK_OR_VHOM_MISSING');
disk_mask = logical(J.j2c2_info.disk_mask);
assert(isequal(size(disk_mask),[64,64]) && nnz(disk_mask)==C.nPixel, ...
    'P02C_MASK_3228_FAIL');
idx = find(disk_mask); % 1-based, MATLAB column major
assert(numel(idx)==C.nPixel && all(diff(idx)>0), 'P02C_IDX_FAIL');
v0 = double(J.j2c2_info.v_hom(:));
assert(isequal(size(v0),[208 1]) && all(isfinite(v0)), ...
    'P02C_NOMINAL_VHOM_FAIL');
INV = J.inv_tpl;
INV.RtR_prior = @prior_laplace;
INV.hyperparameter.value = C.lambda;
INV.solve = @inv_solve_diff_GN_one_step;
INV.reconst_type = 'difference';
fprintf('P02C_FD_ORDER=V(f)_minus_V(1kHz) | PASS\n');
fprintf('P02C_LAPLACE_LAMBDA=%.6g | PASS\n',INV.hyperparameter.value);

% Build operator from basis voltage differences using nominal inverse.
R = zeros(C.nPixel,C.nVoltage,'double');
I = eye(C.nVoltage);
for channel = 1:C.nVoltage
    z = reconstruct_map(INV,v0,v0+I(:,channel));
    assert(isequal(isfinite(z),disk_mask), ...
        'P02C_GN_DISK_MISMATCH_CHANNEL_%d',channel);
    R(:,channel)=z(idx);
    if mod(channel,16)==0 || channel==C.nVoltage
        fprintf('P02C_R_COLUMN=%d/208\n',channel);
    end
end
assert(isequal(size(R),[3228,208]) && all(isfinite(R(:))), ...
    'P02C_R_SHAPE_FINITE_FAIL');
fprintf('P02C_R_SHAPE=3228x208 | PASS\n');

% Independent numerical identity, zero, additivity and non-nominal v_ref.
rng(42,'twister');
a = 0.002*randn(C.nVoltage,1);
b = 0.002*randn(C.nVoltage,1);
zero = reconstruct_map(INV,v0,v0);
assert(max(abs(zero(disk_mask)))<1e-8, 'P02C_ZERO_FD_NONZERO_STOP');
za = reconstruct_map(INV,v0,v0+a);
zb = reconstruct_map(INV,v0,v0+b);
zab = reconstruct_map(INV,v0,v0+a+b);
ra = R*a; rb=R*b; rab=R*(a+b);
errA = norm(za(idx)-ra)/max(norm(za(idx)),eps);
errB = norm(zb(idx)-rb)/max(norm(zb(idx)),eps);
errAB = norm(zab(idx)-rab)/max(norm(zab(idx)),eps);
errAdd = norm(zab(idx)-za(idx)-zb(idx))/max(norm(zab(idx)),eps);
% In P0.5 v_ref varies across samples: verify response only depends on fd.
otherRef = v0 + 0.001*randn(C.nVoltage,1);
zOther = reconstruct_map(INV,otherRef,otherRef+a);
errRef = norm(zOther(idx)-ra)/max(norm(ra),eps);
errs = [errA errB errAB errAdd errRef];
fprintf('P02C_LINEAR_ERRORS=[%.4g %.4g %.4g %.4g %.4g] | tol=%.3g\n', ...
    errs,C.linTol);
assert(all(isfinite(errs)) && all(errs<C.linTol), ...
    'P02C_OPERATOR_LINEARITY_SCIENTIFIC_STOP');
fprintf('P02C_LINEARITY_ADD_REFERENCE_INDEPENDENCE=PASS\n');

% Persist to an intermediate MATLAB file, then to an NPZ with exact HPF keys.
linear_index_matlab_1based = int32(idx(:));
image_shape=int32([64,64]);
save(C.stageMat,'R','disk_mask','linear_index_matlab_1based', ...
    'image_shape','-v7');

% Python bridge is temporary; this MATLAB file is the only maintained source.
bridgePath=fullfile(C.stageDir,'_p02c_export_npz_bridge.py');
assert(~isfile(bridgePath),'P02C_PY_BRIDGE_STAGE_EXISTS_STOP');
lines={ ...
    'import os, sys, numpy as np'; ...
    'from scipy.io import loadmat'; ...
    'd=loadmat(sys.argv[1]); out=sys.argv[2]; tmp=out+".stage.npz"'; ...
    'assert not os.path.exists(out) and not os.path.exists(tmp), "EXISTING_OUTPUT_OR_STAGE"'; ...
    'R=np.asarray(d["R"],dtype=np.float64)'; ...
    'mask=np.asarray(d["disk_mask"],dtype=bool)'; ...
    'idx=np.asarray(d["linear_index_matlab_1based"],dtype=np.int64).reshape(-1)'; ...
    'shape=np.asarray(d["image_shape"],dtype=np.int64).reshape(-1)'; ...
    'assert R.shape==(3228,208) and mask.shape==(64,64) and np.array_equal(shape,[64,64])'; ...
    'assert np.array_equal(idx,np.flatnonzero(mask.reshape(-1,order="F"))+1)'; ...
    'np.savez_compressed(tmp,R=R,disk_mask=mask,linear_index_matlab_1based=idx,image_shape=shape)'; ...
    'with np.load(tmp,allow_pickle=False) as check:'; ...
    '    assert set(check.files)=={"R","disk_mask","linear_index_matlab_1based","image_shape"}'; ...
    '    assert np.array_equal(check["R"],R)'; ...
    '    assert np.array_equal(check["linear_index_matlab_1based"],idx)'; ...
    'os.replace(tmp,out)'; ...
    'print("P02C_NPZ_SCHEMA_AND_PIXEL_ORDER=PASS")' ...
};
fid=fopen(bridgePath,'w');assert(fid>0,'P02C_BRIDGE_WRITE_STOP');
for jj=1:numel(lines),fprintf(fid,'%s\n',lines{jj});end
fclose(fid);
command=sprintf('py -3.11 "%s" "%s" "%s"', ...
    bridgePath,C.stageMat,C.out);
[rc,msg]=system(command);
assert(rc==0,'P02C_PYTHON_NPZ_EXPORT_STOP: %s',msg);
fprintf('%s\n',strtrim(msg));
assert(isfile(C.out),'P02C_NPZ_MISSING_AFTER_EXPORT');
[rc,raw]=system(sprintf('certutil -hashfile "%s" SHA256',C.out));
rsha=regexp(lower(raw),'[0-9a-f]{64}','match','once');
assert(rc==0 && numel(rsha)==64,'P02C_NPZ_SHA_FAIL');

% Append immutable artifact to the existing project manifest.
prior=fileread(C.manifest);
assert(~contains(lower(prior),lower(C.out)), ...
    'P02C_MANIFEST_DUPLICATE_OUTPUT_STOP');
nowUTC=datetime('now','TimeZone','UTC', ...
    'Format','yyyy-MM-dd''T''HH:mm:ss''Z''');
fid=fopen(C.manifest,'a');assert(fid>0,'P02C_MANIFEST_APPEND_STOP');
fprintf(fid,'%s,%s,%d,%s,%s\n',C.out,rsha,1,char(nowUTC),'P0.2c:R_gn_lap');
fclose(fid);

% One-file completion report; P0_2c_lymph.md belongs to file 2.
fid=fopen(C.report,'w');assert(fid>0,'P02C_REPORT_WRITE_FAIL');
fprintf(fid,'# P0.2c file 1: Laplace reconstruction operator\n\n');
fprintf(fid,'- R file: `%s`\n',C.out);
fprintf(fid,'- SHA-256: `%s`\n',rsha);
fprintf(fid,'- R shape: 3228x208, float64.\n');
fprintf(fid,'- Disk: 64x64, 3228 finite pixels, MATLAB 1-based column-major indices.\n');
fprintf(fid,'- EIDORS Laplace lambda: %.6g; 3x3 calc_slices filter.\n',C.lambda);
fprintf(fid,'- Voltage difference: V(f)-V(1kHz), reference passed first.\n');
fprintf(fid,'- Linearity check tol: %.6g; errors: %s.\n',C.linTol,mat2str(errs,10));
fprintf(fid,'- Frozen R HPF SHA-256: `%s`.\n',C.hpfSha);
fprintf(fid,'- NOTE: 20-case E4 FD compatibility remains a P0.5c gate.\n');
fclose(fid);
delete(C.stageMat);
delete(bridgePath);
fprintf('P02C_R_LAP_SHA256=%s\n',rsha);
fprintf('P02C_R_LAP_REPORT=%s\n',C.report);
fprintf('P02C_EXPORT_R_LAP_PASS\n');
end

function z = reconstruct_map(INV,vref,vobj)
rec=inv_solve(INV,double(vref(:)),double(vobj(:)));
rec.calc_colours.npoints=64;
rec.calc_slices.filter=ones(3)/9;
z=double(calc_slices(rec));
assert(isequal(size(z),[64,64]),'P02C_CALC_SLICES_64_STOP');
end

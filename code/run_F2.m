% CHANGED: Replace datestr(now,31) with datetime for Code Analyzer.
% CHANGED: Preserve the original yyyy-MM-dd HH:mm:ss timestamps.
% CHANGED: Replace sprintf('\n') in error sanitization with regexprep.
% CHANGED: Keep all scientific CFG values and generation logic unchanged.
% CHANGED: Preserve existing data using SKIP_EXISTING=true.

%RUN_F2 Generate a reproducible range of synthetic F2 EIT samples.
%
% F2-4 batch generator.
% Approved F2-2 mesh and validated F2-3 source are read only.
% Samples are saved as top-level MAT fields using -v7.3.
%
% Default run: main, p=1:200 (F2-4 run-check).
% Pilot, after successful run-check: main, p=1:20000.
% Non-main variants require subsequent Director approval.

%% CFG -- scientific parameters fixed by Director

CFG = struct();

% Run control
CFG.RUN_NAME = 'F2_LYMPH_V1';
CFG.BASE_SEED = 20261101;
CFG.N_TOTAL = 100000;

CFG.VARIANT = 'main';

CFG.START_INDEX = 1;
CFG.END_INDEX = 20000;

CFG.SKIP_EXISTING = true;
CFG.PRINT_EVERY = 500;

CFG.TEST = [];

% Forward and inverse geometry
CFG.N_ELEC = 16;

CFG.TANK_RAD = 14;
CFG.BACKGROUND_SIGMA_MODEL = 1.0;

CFG.IMG_HW = 64;
CFG.HR_HW = 256;

CFG.L64_SUPERSAMPLE = 4;
CFG.L256_SUPERSAMPLE = 2;

% Bone
CFG.P_BONE = 0.8;

CFG.BONE_R_MIN = 0.20;
CFG.BONE_R_MAX = 0.40;

CFG.BONE_CENTRE_MAX = 0.10;

CFG.BONE_SIGMA_MIN = 0.001;
CFG.BONE_SIGMA_MAX = 0.05;

% Background drift
CFG.G_MIN = 0.8;
CFG.G_MAX = 1.2;

% Inclusion number and shapes
CFG.P_N_INC = [0.15,0.25,0.25,0.20,0.15];

CFG.P_CIRCLE = 0.70;
CFG.P_ELLIPSE = 0.15;
CFG.P_POLYGON = 0.15;

CFG.INC_R_MIN = 0.04;
CFG.INC_R_MAX = 0.25;

CFG.ELLIPSE_ASPECT_MIN = 1.0;
CFG.ELLIPSE_ASPECT_MAX = 2.0;

CFG.POLY_NV_MIN = 5;
CFG.POLY_NV_MAX = 8;

CFG.POLY_RADIAL_JITTER = 0.20;

% Inclusion positions
CFG.P_ANNULUS = 0.70;

CFG.ANNULUS_R_MIN = 0.40;
CFG.ANNULUS_R_MAX = 0.80;

CFG.AREA_R_MAX = 0.90;

CFG.DOMAIN_R_MAX = 0.95;
CFG.MIN_SHAPE_GAP = 0.02;

CFG.MAX_POSITION_TRIES = 200;
CFG.MAX_SCENE_TRIES = 20;

% Conductivity
CFG.CONTRAST_MIN = 0.5;
CFG.CONTRAST_MAX = 2.0;

CFG.P_K_ONE = 0.2;

CFG.DISPERSION_MIN = 0.5;
CFG.DISPERSION_MAX = 2.0;

% Electrode geometry
CFG.ELEC_SHIFT_MAX_DEG = 2;

CFG.ELEC_WIDTH_FRAC = 0.019;

CFG.WIDTH_FACTOR_MIN = 0.8;
CFG.WIDTH_FACTOR_MAX = 1.2;

% Contact impedance
CFG.CEM_Z_FACTOR = 0.1;

CFG.Z_REF_MULT_MIN = 0.5;
CFG.Z_REF_MULT_MAX = 2.0;

CFG.Z_OBJ_MULT_MIN = 0.7;
CFG.Z_OBJ_MULT_MAX = 1.0;

%% File paths and locked references

ROOT = 'E:\Tuan\EIT\Deeplearning\MSF_EIT';

EIDORS_STARTUP = ...
    'E:\Tuan\eidors-v3.12-ng\eidors-v3.12-ng\eidors\startup.m';

DATA_ROOT = ...
    'E:\Tuan\EIT\Deeplearning\data\Data_F2_LYMPH_V1';

MESH_FILE = fullfile(ROOT,'ref','f2_fine_mesh.mat');

J2_FILE = fullfile(ROOT,'ref','j2c2_info.mat');

GENERATOR_FILE = fullfile( ...
    ROOT,'code','gen_F2_sample.m');

EXPECTED_MESH_SHA256 = ...
    '16175af14d0362c6e913e81ab2d55c6ff9fb74b5d5137117171e47d338d6bb6c';

EXPECTED_GENERATOR_SHA256 = ...
    'a65ad83d454208fdcc2c2171cde8b54781a0b038b92a145be298bcf59445fa33';

%% Input validation

if ~isempty(CFG.TEST)

    error('MSFEIT:F2_4:TestMode', ...
        'CFG.TEST must be empty during batch generation.');

end

if ~CFG.SKIP_EXISTING

    error('MSFEIT:F2_4:Overwrite', ...
        'SKIP_EXISTING must remain true.');

end

if ~any(strcmp(CFG.VARIANT, ...
        {'main','noelec','nobone'}))

    error('MSFEIT:F2_4:Variant', ...
        'Unsupported F2 variant.');

end

if CFG.START_INDEX < 1 || ...
        CFG.END_INDEX > CFG.N_TOTAL || ...
        CFG.START_INDEX > CFG.END_INDEX || ...
        CFG.START_INDEX ~= floor(CFG.START_INDEX) || ...
        CFG.END_INDEX ~= floor(CFG.END_INDEX)

    error('MSFEIT:F2_4:Range', ...
        'Invalid START_INDEX or END_INDEX.');

end

if ~isfile(MESH_FILE) || ...
        ~isfile(J2_FILE) || ...
        ~isfile(GENERATOR_FILE)

    error('MSFEIT:F2_4:Reference', ...
        'One or more required reference files are missing.');

end

%% Verify source and mesh SHA-256 before creating any data

fprintf('\n=== F2-4 LOCKED INPUT CHECKS ===\n');

[mesh_rc,mesh_hash_text] = system( ...
    ['certutil -hashfile "',MESH_FILE,'" SHA256']);

mesh_hash = regexp( ...
    lower(mesh_hash_text),'[0-9a-f]{64}','match','once');

pass_mesh_hash = ...
    mesh_rc == 0 && ...
    strcmp(mesh_hash,EXPECTED_MESH_SHA256);

fprintf('Mesh SHA-256: %s\n',mesh_hash);
fprintf('Mesh locked: %d | expected 1\n',pass_mesh_hash);

[gen_rc,gen_hash_text] = system( ...
    ['certutil -hashfile "',GENERATOR_FILE,'" SHA256']);

gen_hash = regexp( ...
    lower(gen_hash_text),'[0-9a-f]{64}','match','once');

pass_generator_hash = ...
    gen_rc == 0 && ...
    strcmp(gen_hash,EXPECTED_GENERATOR_SHA256);

fprintf('Generator SHA-256: %s\n',gen_hash);

fprintf('Generator locked: %d | expected 1\n', ...
    pass_generator_hash);

if ~(pass_mesh_hash && pass_generator_hash)

    error('MSFEIT:F2_4:LockedInput', ...
        'Locked mesh or validated generator SHA-256 mismatch.');

end

%% Start EIDORS once

run(EIDORS_STARTUP);

addpath(fullfile(ROOT,'code'));

matlab_version = version;

eidors_version = char( ...
    string(eidors_obj('eidors_version')));

fprintf('\n=== F2-4 ENVIRONMENT ===\n');

fprintf('MATLAB: %s\n',matlab_version);
fprintf('EIDORS: %s\n',eidors_version);

fprintf('Generator: %s\n',which('gen_F2_sample'));
fprintf('Electrodes: %s\n',which('f2_set_electrodes'));

%% Load all references once

J = load(J2_FILE, ...
    'model','inv_tpl','j2c2_info');

F = load(MESH_FILE, ...
    'fmdl_base');

REF = struct();

REF.model = J.model;
REF.inv_tpl = J.inv_tpl;

REF.j2c2_info = J.j2c2_info;
REF.fmdl_base = F.fmdl_base;

if numel(REF.j2c2_info.v_hom) ~= 208 || ...
        size(REF.fmdl_base.nodes,2) < 2 || ...
        numel(REF.j2c2_info.elec_angle_rad) ~= 16

    error('MSFEIT:F2_4:ReferenceContents', ...
        'Reference contents do not match F2 requirements.');

end

%% Prepare output directory

output_dir = fullfile(DATA_ROOT,CFG.VARIANT);

if ~isfolder(output_dir)

    [mkdir_ok,mkdir_msg] = mkdir(output_dir);

    if ~mkdir_ok

        error('MSFEIT:F2_4:OutputDirectory', ...
            'Cannot create output directory: %s',mkdir_msg);

    end

end

config_file = fullfile( ...
    output_dir,'_config_summary.txt');

error_file = fullfile( ...
    output_dir,'_errors.txt');

manifest_file = fullfile( ...
    output_dir,'manifest.csv');

%% Display and record complete CFG

fprintf('\n=== F2-4 COMPLETE CFG ===\n');
disp(CFG);

cfg_json = jsonencode(orderfields(CFG));

run_timestamp = char(datetime( ...
    'now','Format','yyyy-MM-dd HH:mm:ss'));

config_fid = fopen(config_file,'a');

if config_fid < 0

    error('MSFEIT:F2_4:ConfigWrite', ...
        'Cannot open _config_summary.txt.');

end

fprintf(config_fid, ...
    '\n=== F2-4 SESSION %s ===\n',run_timestamp);

fprintf(config_fid,'MATLAB=%s\n',matlab_version);
fprintf(config_fid,'EIDORS=%s\n',eidors_version);

fprintf(config_fid, ...
    'MESH_SHA256=%s\n',mesh_hash);

fprintf(config_fid, ...
    'GENERATOR_SHA256=%s\n',gen_hash);

fprintf(config_fid,'CFG=%s\n',cfg_json);

fclose(config_fid);

%% Initialize the per-variant manifest

manifest_header = ...
    'file_path,sha256,p,variant,n_samples,created_at,step';

if isfile(manifest_file)

    manifest_fid = fopen(manifest_file,'r');

    if manifest_fid < 0

        error('MSFEIT:F2_4:ManifestRead', ...
            'Cannot read existing manifest.csv.');

    end

    existing_header = fgetl(manifest_fid);

    fclose(manifest_fid);

    if ~ischar(existing_header) || ...
            ~strcmp(strtrim(existing_header),manifest_header)

        error('MSFEIT:F2_4:ManifestSchema', ...
            'Existing manifest.csv uses another schema. Stop.');

    end

else

    manifest_fid = fopen(manifest_file,'w');

    if manifest_fid < 0

        error('MSFEIT:F2_4:ManifestCreate', ...
            'Cannot create manifest.csv.');

    end

    fprintf(manifest_fid,'%s\n',manifest_header);

    fclose(manifest_fid);

end

%% Generate the requested sample range

n_requested = CFG.END_INDEX-CFG.START_INDEX+1;

n_created = 0;
n_skipped = 0;
n_failed = 0;

sample_seconds = NaN(n_requested,1);

batch_clock = tic;

fprintf('\n=== F2-4 BATCH GENERATION ===\n');

fprintf('Variant: %s\n',CFG.VARIANT);

fprintf('Range: %d..%d\n', ...
    CFG.START_INDEX,CFG.END_INDEX);

fprintf('Requested samples: %d\n',n_requested);

fprintf('SKIP_EXISTING: %d\n',CFG.SKIP_EXISTING);

fprintf('Output: %s\n',output_dir);

for p = CFG.START_INDEX:CFG.END_INDEX

    sample_name = sprintf('f2_pos%06d.mat',p);

    final_file = fullfile(output_dir,sample_name);

    if isfile(final_file)

        n_skipped = n_skipped+1;

        continue

    end

    temp_file = '';

    sample_clock = tic;

    try

        S = gen_F2_sample(p,CFG,REF);

        pass_sample = ...
            S.p == p && ...
            strcmp(S.variant,CFG.VARIANT) && ...
            numel(S.v_ref) == 208 && ...
            numel(S.v_obj) == 208 && ...
            numel(S.v_raw) == 208 && ...
            isequal(size(S.L64),[64,64]) && ...
            isequal(size(S.L256),[256,256]) && ...
            isequal(size(S.gn_hpf),[64,64]) && ...
            all(isfinite(S.v_ref(:))) && ...
            all(isfinite(S.v_obj(:))) && ...
            all(isfinite(S.v_raw(:)));

        if ~pass_sample

            error('MSFEIT:F2_4:SampleQC', ...
                'Sample p=%d failed structural validation.',p);

        end

        temp_file = [tempname(output_dir),'.mat'];

        save(temp_file,'-struct','S','-v7.3');

        if ~isfile(temp_file)

            error('MSFEIT:F2_4:TemporarySave', ...
                'Temporary MAT file was not created.');

        end

        [hash_rc,hash_text] = system( ...
            ['certutil -hashfile "',temp_file,'" SHA256']);

        file_sha256 = regexp( ...
            lower(hash_text),'[0-9a-f]{64}', ...
            'match','once');

        if hash_rc ~= 0 || ...
                isempty(file_sha256)

            error('MSFEIT:F2_4:SampleHash', ...
                'Could not calculate SHA-256 for p=%d.',p);

        end

        if isfile(final_file)

            delete(temp_file);
            temp_file = '';

            n_skipped = n_skipped+1;

            continue

        end

        [move_ok,move_msg] = movefile( ...
            temp_file,final_file);

        if ~move_ok

            error('MSFEIT:F2_4:Promote', ...
                'Cannot finalize p=%d: %s',p,move_msg);

        end

        temp_file = '';

        manifest_fid = fopen(manifest_file,'a');

        if manifest_fid < 0

            error('MSFEIT:F2_4:ManifestAppend', ...
                'Cannot append manifest for p=%d.',p);

        end

        created_timestamp = char(datetime( ...
            'now','Format','yyyy-MM-dd HH:mm:ss'));

        fprintf(manifest_fid, ...
            '"%s",%s,%d,%s,1,%s,F2-4\n', ...
            final_file,file_sha256,p, ...
            CFG.VARIANT,created_timestamp);

        fclose(manifest_fid);

        n_created = n_created+1;

        sample_seconds(p-CFG.START_INDEX+1) = ...
            toc(sample_clock);

    catch ME

        n_failed = n_failed+1;

        if ~isempty(temp_file) && isfile(temp_file)

            delete(temp_file);

        end

        error_message = regexprep( ...
            ME.message,'\r?\n',' ');

        fprintf(2, ...
            'FAIL p=%d | %s\n',p,error_message);

        error_fid = fopen(error_file,'a');

        if error_fid >= 0

            error_timestamp = char(datetime( ...
                'now','Format','yyyy-MM-dd HH:mm:ss'));

            fprintf(error_fid, ...
                '%s | p=%d | %s | %s\n', ...
                error_timestamp,p, ...
                ME.identifier,error_message);

            fclose(error_fid);

        else

            fprintf(2, ...
                'FAIL: Cannot append _errors.txt.\n');

        end

        continue

    end

    processed = p-CFG.START_INDEX+1;

    if mod(processed,CFG.PRINT_EVERY) == 0 || ...
            processed == n_requested

        elapsed = toc(batch_clock);

        fprintf(['Progress %d/%d | created=%d | ', ...
            'skipped=%d | errors=%d | %.2f s\n'], ...
            processed,n_requested, ...
            n_created,n_skipped,n_failed,elapsed);

    end

end

%% Batch summary

batch_seconds = toc(batch_clock);

valid_times = sample_seconds(isfinite(sample_seconds));

if isempty(valid_times)

    mean_sample_seconds = NaN;
    median_sample_seconds = NaN;

    estimate_pilot_hours = NaN;
    estimate_total_hours = NaN;

else

    mean_sample_seconds = mean(valid_times);

    median_sample_seconds = median(valid_times);

    estimate_pilot_hours = ...
        mean_sample_seconds*20000/3600;

    estimate_total_hours = ...
        mean_sample_seconds*100000/3600;

end

F2_RUN_RESULT = struct( ...
    'variant',CFG.VARIANT, ...
    'start_index',CFG.START_INDEX, ...
    'end_index',CFG.END_INDEX, ...
    'n_requested',n_requested, ...
    'n_created',n_created, ...
    'n_skipped',n_skipped, ...
    'n_failed',n_failed, ...
    'batch_seconds',batch_seconds, ...
    'mean_sample_seconds',mean_sample_seconds, ...
    'median_sample_seconds',median_sample_seconds, ...
    'estimate_pilot_hours',estimate_pilot_hours, ...
    'estimate_total_hours',estimate_total_hours, ...
    'output_dir',output_dir);

fprintf('\n=== F2-4 BATCH SUMMARY ===\n');

fprintf('Requested: %d\n',n_requested);

fprintf('Created:   %d\n',n_created);
fprintf('Skipped:   %d\n',n_skipped);
fprintf('Errors:    %d | expected 0\n',n_failed);

fprintf('Elapsed: %.3f s\n',batch_seconds);

fprintf('Mean new-sample time: %.6f s\n', ...
    mean_sample_seconds);

fprintf('Median new-sample time: %.6f s\n', ...
    median_sample_seconds);

fprintf('Estimated 20000 samples: %.3f h\n', ...
    estimate_pilot_hours);

fprintf('Estimated 100000 samples: %.3f h\n', ...
    estimate_total_hours);

fprintf(['Estimates are single-session extrapolations; ', ...
    'parallel execution may differ.\n']);

fprintf('Output directory: %s\n',output_dir);

fprintf('Manifest: %s\n',manifest_file);

fprintf('Error log: %s\n',error_file);

fprintf('Config summary: %s\n',config_file);

if n_failed > 0

    error('MSFEIT:F2_4:BatchFailures', ...
        '%d samples failed. All remaining samples were attempted.', ...
        n_failed);

end

fprintf('\nMSF-EIT F2-4: BATCH COMPLETED\n');
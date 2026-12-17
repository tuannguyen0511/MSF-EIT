
function p02b_export_R()
% MSF-EIT Phase 0, P0.2b
% CHANGED: Accept append-only historical manifest; latest SHA is active.
% CHANGED: Read Director-approved identity Deng masks after 13/11 correction.
% CHANGED: Preserve previous D4 STOP report; create a new audit report.
% CHANGED: Require identity to win all five D4 columns before any commit.
% CHANGED: Stage and back up 101 NPZ, R and manifest before replacement.
%
% Authoritative F1 inverse model is unchanged.
% F2 remains read-only and is never accessed by this program.

clc;
tstart = tic;

ROOT = 'E:\Tuan\EIT\Deeplearning\MSF_EIT';
F1_DIR = fullfile( ...
    'E:\Tuan\EIT\Deeplearning', ...
    'data', 'Data_260911_REALDATA01_');

REF_DIR = fullfile(ROOT, 'ref');
REPORT_DIR = fullfile(ROOT, 'reports');

BRIDGE = fullfile(REPORT_DIR, '_p02b_bridge_runtime.py');
INPUT = fullfile(REPORT_DIR, '_p02b_real_inputs.mat');
CANDIDATE = fullfile(REPORT_DIR, '_p02b_R_candidate.mat');

REPORT_NEW = fullfile( ...
    REPORT_DIR, 'P0_2b_R_after_mask_fix_20261113.md');

N_CHANNELS = 208;
NPIX = 64;
N_INSIDE = 3228;

TRANSFORMS = { ...
    'identity', 'flipud', 'fliplr', ...
    'rot90_1', 'rot90_2', 'rot90_3', ...
    'transpose', 'anti_transpose'};

fprintf('\n=== P0.2b AFTER DENG MASK FIX ===\n');
fprintf('ROOT=%s\n', ROOT);
fprintf('F1_SOURCE=%s\n', F1_DIR);

if ~exist(F1_DIR, 'dir')
    error('P02B:F1Path', ...
        'F1 source directory not found: %s', F1_DIR);
end

if ~exist(REPORT_DIR, 'dir')
    mkdir(REPORT_DIR);
end

if exist(REPORT_NEW, 'file') || exist(CANDIDATE, 'file')
    error('P02B:ExistingArtifact', ...
        ['A new-run report or candidate already exists. ', ...
         'Inspect it before rerunning.']);
end

if exist(fullfile(REF_DIR, 'R_gn_hpf.npz'), 'file')
    error('P02B:ExistingOperator', ...
        'R_gn_hpf.npz already exists; refusing overwrite.');
end

%% 1. Ensure EIDORS is available.
required = { ...
    'mk_common_model', ...
    'mk_stim_patterns', ...
    'inv_solve', ...
    'calc_slices', ...
    'prior_gaussian_HPF', ...
    'inv_solve_diff_GN_one_step'};

if exist('mk_common_model', 'file') == 0
    eroot = 'E:\Tuan\eidors-v3.12-ng\eidors-v3.12-ng';

    candidate_startups = { ...
        fullfile(eroot, 'startup.m'), ...
        fullfile(eroot, 'eidors', 'startup.m')};

    initialized = false;

    for k = 1:numel(candidate_startups)
        if exist(candidate_startups{k}, 'file')
            fprintf('EIDORS_STARTUP=%s\n', candidate_startups{k});
            run(candidate_startups{k});
            initialized = true;
            break;
        end
    end

    if ~initialized
        error('P02B:EIDORS', ...
            'Cannot locate EIDORS startup.m.');
    end
end

for k = 1:numel(required)
    if exist(required{k}, 'file') == 0
        error('P02B:EIDORSFunction', ...
            'Missing EIDORS function: %s', required{k});
    end
end

fprintf('P02B_EIDORS=PASS\n');

%% 2. Read current NPZ and latest manifest entries.
write_python_bridge(BRIDGE);

cmd = sprintf('py -3.11 "%s" read "%s"', BRIDGE, ROOT);
[rc, msg] = system(cmd);
fprintf('%s\n', msg);

if rc ~= 0
    error('P02B:BridgeRead', ...
        'NPZ and manifest preflight failed.');
end

if ~exist(INPUT, 'file')
    error('P02B:Input', 'Python bridge input MAT missing.');
end

data = load(INPUT);

assert(isequal(size(data.deng_v), [208, 79]));
assert(isequal(size(data.deng_mask), [64, 64, 79]));
assert(isequal(size(data.kit4_v), [208, 22]));
assert(isequal(size(data.kit4_mask), [64, 64, 22]));

groups = double(data.deng_group(:));

assert(numel(groups) == 79);
assert(nnz(groups == 1) == 56);
assert(nnz(groups == 2) == 12);
assert(nnz(groups == 3) == 11);

if any(~isfinite(data.deng_v(:))) || ...
        any(~isfinite(data.kit4_v(:)))
    error('P02B:Voltage', 'Nonfinite real voltage.');
end

fprintf('P02B_REAL_NPZ_PREFLIGHT=PASS\n');

%% 3. Build authoritative F1 inverse configuration.
n_elec = 16;
n_rings = 1;
tank_diam = 28;
tank_rad = tank_diam / 2;

STIM_AMP = 20;
BACKGROUND_SIGMA_MODEL = 1.0;
options = {'no_meas_current', 'no_rotate_meas'};

model = mk_common_model('j2c2', n_elec);

model.fwd_model.electrode = ...
    model.fwd_model.electrode(1:n_elec);

model.fwd_model.nodes = ...
    model.fwd_model.nodes * tank_rad;

model.fwd_model.stimulation = mk_stim_patterns( ...
    n_elec, n_rings, ...
    '{ad}', '{ad}', options, STIM_AMP);

ctrs = interp_mesh(model); %#ok<NASGU>

img_ref = mk_image( ...
    model.fwd_model, BACKGROUND_SIGMA_MODEL);

vh_ref = double(fwd_solve(img_ref).meas);
vh_ref = vh_ref(:);

assert(numel(vh_ref) == N_CHANNELS);
assert(all(isfinite(vh_ref)));

inv_tpl = model;
inv_tpl.reconst_type = 'difference';
inv_tpl.RtR_prior = @prior_gaussian_HPF;
inv_tpl.solve = @inv_solve_diff_GN_one_step;

fprintf('P02B_GN_MODEL=j2c2_16_AD208\n');
fprintf('P02B_STIM_AMP=%.9g\n', STIM_AMP);
fprintf('P02B_GN_PRIOR=prior_gaussian_HPF\n');

if isfield(inv_tpl, 'hyperparameter')
    disp(inv_tpl.hyperparameter);
end

%% 4. Establish 64x64 disk.
img_ref.calc_colours.npoints = NPIX;
img_ref.calc_slices.filter = ones(3) / 9;

ref_slice = calc_slices(img_ref);
assert(isequal(size(ref_slice), [64, 64]));

disk = isfinite(ref_slice);
indices = find(disk);

fprintf('P02B_FINITE_PIXELS=%d | expected 3228\n', ...
    nnz(disk));
fprintf('P02B_NAN_PIXELS=%d | expected 868\n', ...
    nnz(~disk));

if nnz(disk) ~= N_INSIDE
    error('P02B:Disk', 'Unexpected disk mask.');
end

zero_gn = reconstruct_gn( ...
    inv_tpl, vh_ref, zeros(208, 1), NPIX);

if ~isequal(isfinite(zero_gn), disk)
    error('P02B:ZeroMask', 'Zero-image mask mismatch.');
end

zero_max = max(abs(double(zero_gn(disk))));

fprintf('P02B_ZERO_MAX=%.12g\n', zero_max);

if zero_max > 1e-12
    error('P02B:ZeroOffset', 'Nonzero reconstruction offset.');
end

%% 5. Extract R from 208 unit voltage differences.
R = zeros(N_INSIDE, N_CHANNELS);

for j = 1:N_CHANNELS
    basis = zeros(N_CHANNELS, 1);
    basis(j) = 1;

    reconstructed = reconstruct_gn( ...
        inv_tpl, vh_ref, basis, NPIX);

    if ~isequal(isfinite(reconstructed), disk)
        error('P02B:BasisMask', ...
            'Inconsistent basis mask at channel %d.', j);
    end

    R(:, j) = double(reconstructed(disk));

    if mod(j, 32) == 0 || j == 208
        fprintf('P02B_R_BASIS=%d/208\n', j);
    end
end

assert(isequal(size(R), [3228, 208]));
assert(all(isfinite(R(:))));

fprintf('P02B_R_SHAPE=3228x208 | PASS\n');

%% 6. Linearity checks.
a = zeros(208, 1);
b = zeros(208, 1);

a([1 53]) = [0.11; -0.07];
b([2 109]) = [-0.09; 0.05];

matrix_err = norm( ...
    R * (a + b) - (R * a + R * b)) / ...
    max(norm(R * (a + b)), eps);

direct = reconstruct_gn( ...
    inv_tpl, vh_ref, a + b, NPIX);

direct_err = norm( ...
    R * (a + b) - double(direct(disk))) / ...
    max(norm(double(direct(disk))), eps);

fprintf('P02B_LINEAR_MATRIX_RELERR=%.12g\n', matrix_err);
fprintf('P02B_LINEAR_DIRECT_RELERR=%.12g\n', direct_err);

if matrix_err >= 1e-12 || direct_err >= 1e-6
    error('P02B:Linearity', 'Linearity gate failed.');
end

%% 7. Verify against 20 authoritative F1 samples.
f1_err = nan(20, 1);

for p = 1:20
    s = load_f1(F1_DIR, p);

    v = double(s.v_diff_clean(:));
    target = double(s.gt_clean);

    if numel(v) ~= 208 || ...
            ~isequal(size(target), [64, 64])
        error('P02B:F1Schema', ...
            'F1 case %d has incorrect schema.', p);
    end

    if ~isequal(isfinite(target), disk)
        error('P02B:F1Boundary', ...
            'F1 case %d: calc_slices NaN boundary mismatch.', p);
    end

    predicted = R * v;
    observed = target(disk);

    f1_err(p) = norm(predicted - observed) / ...
        max(norm(observed), eps);

    fprintf('P02B_F1_CASE=%02d RELERR=%.12g\n', ...
        p, f1_err(p));
end

f1_max = max(f1_err);

fprintf('P02B_F1_20_MAX_RELERR=%.12g | required < 1e-6\n', ...
    f1_max);

if ~all(isfinite(f1_err)) || f1_max >= 1e-6
    error('P02B:F1Operator', ...
        'F1 operator validation failed.');
end

fprintf('P02B_F1_OPERATOR_GATE=PASS\n');

%% 8. Reconstruct current real-data voltage vectors.
deng_gn = nan(64, 64, 79);
kit4_gn = nan(64, 64, 22);

for p = 1:79
    im = nan(64, 64);
    im(disk) = R * double(data.deng_v(:, p));
    deng_gn(:, :, p) = im;
end

for p = 1:22
    im = nan(64, 64);
    im(disk) = R * double(data.kit4_v(:, p));
    kit4_gn(:, :, p) = im;
end

fprintf('P02B_REAL_GN_IN_MEMORY=79+22 | PASS\n');

%% 9. F1 positive-control D4, 200 samples.
f1_scores = nan(200, 8);

for p = 1:200
    s = load_f1(F1_DIR, p);

    L64 = double(s.gt_image) - 1;

    if ~isequal(isfinite(L64), disk)
        error('P02B:F1ControlMask', ...
            'F1 case %d: inconsistent disk mask.', p);
    end

    im = nan(64, 64);
    im(disk) = R * double(s.v_diff_clean(:));

    for t = 1:8
        f1_scores(p, t) = disk_corr( ...
            d4_transform(L64, t), im, disk);
    end

    if mod(p, 25) == 0
        fprintf('P02B_F1_D4_CONTROL=%d/200\n', p);
    end
end

%% 10. Deng/KIT4 D4.
deng_scores = nan(79, 8);
kit4_scores = nan(22, 8);

for p = 1:79
    mask = double(data.deng_mask(:, :, p));
    gn = deng_gn(:, :, p);

    if groups(p) == 1
        target = -gn;
    elseif groups(p) == 3
        target = gn;
    elseif groups(p) == 2
        target = abs_centered(gn, disk);
    else
        error('P02B:Group', 'Invalid material category.');
    end

    for t = 1:8
        deng_scores(p, t) = disk_corr( ...
            d4_transform(mask, t), target, disk);
    end
end

for p = 1:22
    mask = double(data.kit4_mask(:, :, p));
    target = abs_centered(kit4_gn(:, :, p), disk);

    for t = 1:8
        kit4_scores(p, t) = disk_corr( ...
            d4_transform(mask, t), target, disk);
    end
end

if any(~isfinite(f1_scores(:))) || ...
        any(~isfinite(deng_scores(:))) || ...
        any(~isfinite(kit4_scores(:)))
    error('P02B:D4Finite', ...
        'Undefined D4 Pearson correlation.');
end

TABLE = [ ...
    mean(f1_scores, 1).', ...
    mean(deng_scores(groups == 1, :), 1).', ...
    mean(deng_scores(groups == 3, :), 1).', ...
    mean(deng_scores(groups == 2, :), 1).', ...
    mean(kit4_scores, 1).' ];

fprintf('\n=== P0.2b D4 CORRELATION TABLE ===\n');
fprintf('%-17s %12s %12s %12s %12s %12s\n', ...
    'transform', 'F1_200', 'acrylic', ...
    'metal', 'mixed', 'KIT4');

for t = 1:8
    fprintf('%-17s %12.7f %12.7f %12.7f %12.7f %12.7f\n', ...
        TRANSFORMS{t}, TABLE(t, :));
end

[~, winners] = max(TABLE, [], 1);
margins = zeros(1, 5);

for k = 1:5
    sorted = sort(TABLE(:, k), 'descend');
    margins(k) = sorted(1) - sorted(2);
end

fprintf('P02B_D4_WINNERS=');
for k = 1:5
    fprintf(' %s', TRANSFORMS{winners(k)});
end
fprintf('\n');

fprintf('P02B_D4_MARGINS=');
fprintf(' %.12g', margins);
fprintf('\n');

%% 11. Create revised overlays without modifying stored masks.
draw_overlay( ...
    deng_gn, data.deng_mask, ...
    [60 57 1 2 3 4], ...
    fullfile(REPORT_DIR, ...
        'P0_2b_deng_R_overlay_after_maskfix.png'), ...
    'Deng: R*v_raw, original-source mask orientation');

draw_overlay( ...
    kit4_gn, data.kit4_mask, ...
    [1 3 4 12 21 22], ...
    fullfile(REPORT_DIR, ...
        'P0_2b_kit4_R_overlay_after_maskfix.png'), ...
    'KIT4: R*v_raw, identity CSV mask');

%% 12. Write new audit report, preserving previous STOP report.
fid = fopen(REPORT_NEW, 'w');

if fid < 0
    error('P02B:Report', 'Cannot write P0.2b audit report.');
end

fprintf(fid, '# P0.2b GN and D4 Revalidation\n\n');
fprintf(fid, '- Date: 2026-11-13.\n');
fprintf(fid, '- Deng mask fix approved by Director.\n');
fprintf(fid, '- Deng mask: original source orientation, identity.\n');
fprintf(fid, '- KIT4 mask: CSV identity, unchanged.\n');
fprintf(fid, '- Historical manifest entries retained.\n');
fprintf(fid, '- F1 inverse model: authoritative j2c2 configuration.\n');
fprintf(fid, '- Prior: Gaussian HPF; one-step GN.\n');
fprintf(fid, '- Hyperparameter: unchanged from F1 default.\n');
fprintf(fid, '- STIM_AMP: 20.\n');
fprintf(fid, '- Image: 64x64; filter ones(3)/9.\n');
fprintf(fid, '- R dimensions: 3228x208.\n');
fprintf(fid, '- No F2 source accessed.\n\n');

fprintf(fid, '## Operator validation\n\n');
fprintf(fid, '- F1 cases: 20.\n');
fprintf(fid, '- F1 maximum relative error: %.15g.\n', f1_max);
fprintf(fid, '- Matrix linearity error: %.15g.\n', matrix_err);
fprintf(fid, '- Direct linearity error: %.15g.\n', direct_err);
fprintf(fid, '- Finite pixels: %d.\n', nnz(disk));
fprintf(fid, '- NaN pixels: %d.\n\n', nnz(~disk));

fprintf(fid, '## D4 comparison\n\n');
fprintf(fid, ...
    '| Transform | F1 200 | Deng acrylic | Deng metal | Deng mixed | KIT4 |\n');
fprintf(fid, '|---|---:|---:|---:|---:|---:|\n');

for t = 1:8
    fprintf(fid, ...
        '| %s | %.9g | %.9g | %.9g | %.9g | %.9g |\n', ...
        TRANSFORMS{t}, TABLE(t, :));
end

fprintf(fid, '\n| Group | Winner | Margin |\n');
fprintf(fid, '|---|---|---:|\n');

labels = {'F1 200', 'Deng acrylic', 'Deng metal', ...
          'Deng mixed', 'KIT4'};

for k = 1:5
    fprintf(fid, '| %s | %s | %.12g |\n', ...
        labels{k}, TRANSFORMS{winners(k)}, margins(k));
end

fprintf(fid, '\n## Scientific definitions\n\n');
fprintf(fid, '- Acrylic: Pearson(mask, -gn_hpf).\n');
fprintf(fid, '- Metal: Pearson(mask, +gn_hpf).\n');
fprintf(fid, ...
    '- Mixed and KIT4: Pearson(mask, abs(gn_hpf - median_in_disk)).\n');
fprintf(fid, '- F1: signed L64 versus signed GN.\n');
fprintf(fid, '- D4 acts on the mask, not GN.\n');
fprintf(fid, '- No display-only transpose applied.\n\n');

numeric_margin = 100 * eps(max(1, max(abs(TABLE(:)))));

identity_ok = all(winners == 1) && ...
              all(margins > numeric_margin);

if ~identity_ok
    fprintf(fid, '**D4 STATUS: STOP. Director review required.**\n');
    fprintf(fid, 'No real NPZ or R output committed.\n');
    fclose(fid);

    fprintf('P02B_D4_STATUS=STOP\n');
    fprintf('P02B_NO_NPZ_MODIFICATION=TRUE\n');

    error('P02B:D4ScientificGate', ...
        'D4 identity validation failed. Send full table to Director.');
end

fprintf(fid, '**D4 IDENTITY GATE: PASS.**\n');
fprintf(fid, 'All five columns select identity.\n');
fclose(fid);

fprintf('P02B_D4_STATUS=PASS\n');
fprintf('P02B_D4_IDENTITY=5/5 | PASS\n');

%% 13. Stage validated operator for Python NPZ conversion.
save(CANDIDATE, 'R', 'disk', 'indices', '-v7');

cmd = sprintf('py -3.11 "%s" commit "%s"', BRIDGE, ROOT);
[rc, msg] = system(cmd);

fprintf('%s\n', msg);

if rc ~= 0
    error('P02B:Commit', ...
        ['P0.2b staged commit failed. ', ...
         'Inspect backup/stage and do not rerun blindly.']);
end

fprintf('P02B_R_NPZ=PASS\n');
fprintf('P02B_REAL_GN_COMMIT=PASS\n');
fprintf('P02B_EXIT_CODE=0\n');
fprintf('P02B_ELAPSED_SECONDS=%.3f\n', toc(tstart));

end


function out = reconstruct_gn(imdl, vh, diff, npoints)
inv_image = inv_solve( ...
    imdl, double(vh(:)), double(vh(:)) + double(diff(:)));

inv_image.calc_colours.npoints = npoints;
inv_image.calc_slices.filter = ones(3) / 9;

out = calc_slices(inv_image);

if ~isequal(size(out), [npoints, npoints])
    error('P02B:Slice', 'Unexpected GN output dimensions.');
end
end


function sample = load_f1(folder, p)
path = fullfile(folder, ...
    sprintf('eit_data_pos%06d.mat', p));

if ~exist(path, 'file')
    error('P02B:F1Missing', 'Missing F1 source: %s', path);
end

sample = load(path, ...
    'v_diff_clean', 'gt_clean', 'gt_image');

if ~all(isfield(sample, ...
        {'v_diff_clean', 'gt_clean', 'gt_image'}))
    error('P02B:F1Fields', ...
        'Missing F1 fields at case %d.', p);
end
end


function result = d4_transform(A, k)
switch k
    case 1
        result = A;
    case 2
        result = flipud(A);
    case 3
        result = fliplr(A);
    case 4
        result = rot90(A, 1);
    case 5
        result = rot90(A, 2);
    case 6
        result = rot90(A, 3);
    case 7
        result = A.';
    case 8
        result = flipud(fliplr(A.'));
    otherwise
        error('P02B:D4', 'Invalid D4 transformation.');
end
end


function target = abs_centered(gn, disk)
centre = median(double(gn(disk)));
target = abs(double(gn) - centre);
target(~disk) = NaN;
end


function r = disk_corr(A, B, disk)
valid = disk & isfinite(A) & isfinite(B);

x = double(A(valid));
y = double(B(valid));

if numel(x) < 3
    r = NaN;
    return;
end

x = x - mean(x);
y = y - mean(y);

denom = sqrt(sum(x.^2) * sum(y.^2));

if denom <= 0 || ~isfinite(denom)
    r = NaN;
else
    r = sum(x .* y) / denom;
end
end


function draw_overlay(images, masks, cases, output, caption)
figure('Visible', 'off', 'Position', [50 50 1800 620]);

for k = 1:6
    p = cases(k);
    gn = images(:, :, p);
    mask = double(masks(:, :, p));

    subplot(2, 6, k);
    imagesc(gn);
    axis image ij off;
    colormap(gca, 'parula');
    hold on;
    contour(mask, [0.5 0.5], 'k', 'LineWidth', 1);
    title(sprintf('Case %02d | R*v_{raw}', p));

    subplot(2, 6, k + 6);
    imagesc(mask, [0 1]);
    axis image ij off;
    colormap(gca, 'gray');
    title(sprintf('Mask %02d', p));
end

sgtitle(caption, 'Interpreter', 'none');
saveas(gcf, output);
close(gcf);
end


function write_python_bridge(output)
% Runtime bridge generated by this single MATLAB source file.
% Reads NPZ, validates historical SHA records, and stages the GN commit.

lines = {
"import csv"
"import hashlib"
"import json"
"import os"
"import shutil"
"import sys"
"from datetime import datetime, timezone"
"from pathlib import Path"
"import numpy as np"
"from scipy.io import savemat, loadmat"
""
"ROOT = Path(sys.argv[2])"
"REPORTS = ROOT / 'reports'"
"REF = ROOT / 'ref'"
"MANIFEST = ROOT / 'manifest.csv'"
"FIELDS = ['path', 'sha256', 'p', 'timestamp', 'step']"
"ACTIVE_REPORT = REPORTS / 'P0_2b_R.md'"
"NEW_REPORT = REPORTS / 'P0_2b_R_after_mask_fix_20261113.md'"
"OLD_REPORT = REPORTS / 'P0_2b_R_before_mask_fix_20261113.md'"
"STAGE = REPORTS / '_p02b_commit_stage_20261113'"
"BACKUP = REPORTS / '_p02b_pre_gn_backup_20261113'"
""
"def digest(path):"
"    h = hashlib.sha256()"
"    with open(path, 'rb') as f:"
"        for block in iter(lambda: f.read(1048576), b''):"
"            h.update(block)"
"    return h.hexdigest()"
""
"def key(path):"
"    return str(path).replace('/', chr(92)).casefold()"
""
"def manifest():"
"    with MANIFEST.open('r', newline='', encoding='utf-8-sig') as f:"
"        reader = csv.DictReader(f)"
"        assert reader.fieldnames == FIELDS, reader.fieldnames"
"        rows = list(reader)"
"    latest = {}"
"    for row in rows:"
"        latest[key(row['path'])] = row"
"    return rows, latest"
""
"def case_paths():"
"    for domain, count in [('deng', 79), ('kit4', 22)]:"
"        for p in range(1, count + 1):"
"            path = ROOT / 'data_tok' / domain / ('eit_real_%02d.npz' % p)"
"            yield domain, p, path"
""
"def checked():"
"    rows, latest = manifest()"
"    items = []"
"    for domain, p, path in case_paths():"
"        assert path.is_file(), 'Missing NPZ: ' + str(path)"
"        assert key(path) in latest, 'No active manifest record: ' + str(path)"
"        assert digest(path) == latest[key(path)]['sha256'].lower(), 'Active SHA mismatch: ' + str(path)"
"        with np.load(path, allow_pickle=False) as src:"
"            data = {k: src[k].copy() for k in src.files}"
"        assert str(data['system_id'].item()) == domain"
"        assert str(data['case_id'].item()) == '%s_%02d' % (domain, p)"
"        assert data['v_raw'].shape == (208,)"
"        assert np.isfinite(data['v_raw']).all()"
"        assert data['mask'].shape == (64, 64)"
"        assert data['mask'].dtype == np.uint8"
"        assert np.isin(data['mask'], [0, 1]).all()"
"        assert 'gn_hpf' not in data, 'GN already present: ' + str(path)"
"        meta = json.loads(str(data['meta'].item()))"
"        assert meta.get('mask_transform') == 'identity', 'Mask not identity: ' + str(path)"
"        if domain == 'deng':"
"            assert meta.get('mask_orientation_fix') == 'mask orientation fix 13/11'"
"        else:"
"            assert meta.get('sign_flip') is True"
"        items.append((domain, p, path, data, meta))"
"    assert len(items) == 101"
"    return rows, latest, items"
""
"def do_read():"
"    rows, latest, items = checked()"
"    dv = np.zeros((208, 79), dtype=np.float64)"
"    dm = np.zeros((64, 64, 79), dtype=np.uint8)"
"    dg = np.zeros((79, 1), dtype=np.int8)"
"    kv = np.zeros((208, 22), dtype=np.float64)"
"    km = np.zeros((64, 64, 22), dtype=np.uint8)"
"    codes = {'acrylic': 1, 'mixed': 2, 'metal': 3}"
"    for domain, p, path, data, meta in items:"
"        if domain == 'deng':"
"            dv[:, p - 1] = data['v_raw']"
"            dm[:, :, p - 1] = data['mask']"
"            dg[p - 1, 0] = codes[meta['material_group']]"
"        else:"
"            kv[:, p - 1] = data['v_raw']"
"            km[:, :, p - 1] = data['mask']"
"    savemat(REPORTS / '_p02b_real_inputs.mat', {"
"        'deng_v': dv, 'deng_mask': dm, 'deng_group': dg,"
"        'kit4_v': kv, 'kit4_mask': km"
"    }, do_compression=True)"
"    print('P02B_MANIFEST_HISTORY=PASS | latest row active')"
"    print('P02B_BRIDGE_READ=PASS | Deng=79 KIT4=22')"
""
"def do_commit():"
"    rows, latest, items = checked()"
"    assert NEW_REPORT.is_file(), 'New D4 report missing'"
"    report_text = NEW_REPORT.read_text(encoding='utf-8')"
"    assert '**D4 IDENTITY GATE: PASS.**' in report_text"
"    assert not STAGE.exists(), 'Previous commit stage exists; inspect first'"
"    assert not BACKUP.exists(), 'Previous GN backup exists; inspect first'"
"    assert not OLD_REPORT.exists(), 'Previous STOP-report archive already exists'"
"    operator = REF / 'R_gn_hpf.npz'"
"    assert not operator.exists(), 'Operator already exists'"
"    candidate = REPORTS / '_p02b_R_candidate.mat'"
"    assert candidate.is_file(), 'Missing R candidate'"
"    source = loadmat(candidate)"
"    R = np.asarray(source['R'], dtype=np.float64)"
"    disk = np.asarray(source['disk'], dtype=bool)"
"    indices = np.asarray(source['indices'], dtype=np.int64).reshape(-1)"
"    assert R.shape == (3228, 208)"
"    assert disk.shape == (64, 64) and np.count_nonzero(disk) == 3228"
"    assert np.array_equal(indices, np.flatnonzero(disk.ravel(order='F')) + 1)"
"    assert np.isfinite(R).all()"
"    STAGE.mkdir()"
"    op_stage = STAGE / 'R_gn_hpf.npz'"
"    np.savez_compressed(op_stage, R=R,"
"        disk_mask=disk.astype(np.uint8),"
"        linear_index_matlab_1based=indices.astype(np.int32),"
"        image_shape=np.asarray([64, 64], dtype=np.int16))"
"    op_sha = digest(op_stage)"
"    updates = []"
"    append_rows = []"
"    changed_at = datetime.now(timezone.utc).isoformat()"
"    for domain, p, path, data, meta in items:"
"        oldsha = digest(path)"
"        raw = np.asarray(data['v_raw'], dtype=np.float64)"
"        flat = np.full(4096, np.nan, dtype=np.float32)"
"        flat[indices - 1] = (R @ raw).astype(np.float32)"
"        gn = flat.reshape((64, 64), order='F')"
"        assert np.isfinite(gn[disk]).all()"
"        assert np.isnan(gn[~disk]).all()"
"        meta['gn_hpf_status'] = 'P0.2b_committed'"
"        meta['gn_hpf_operator_sha256'] = op_sha"
"        data['meta'] = np.str_(json.dumps(meta, sort_keys=True))"
"        data['gn_hpf'] = gn"
"        staged = STAGE / (domain + '_%02d.npz' % p)"
"        np.savez_compressed(staged, **data)"
"        with np.load(staged, allow_pickle=False) as test:"
"            assert np.array_equal(test['mask'], data['mask'])"
"            for field in ['v_ref', 'v_obj', 'v_raw']:"
"                assert test[field].tobytes() == data[field].tobytes()"
"            assert np.array_equal(test['gn_hpf'], gn, equal_nan=True)"
"        newsha = digest(staged)"
"        updates.append((path, staged, domain, p, oldsha, newsha))"
"        append_rows.append([str(path), newsha, str(p), changed_at, 'P0.2b:gn_hpf'])"
"    assert len(updates) == 101"
"    append_rows.append([str(operator), op_sha, '1', changed_at, 'P0.2b:R'])"
"    raw_manifest = MANIFEST.read_bytes()"
"    assert raw_manifest.endswith((bytes([10]), bytes([13])))"
"    new_manifest = STAGE / 'manifest.csv'"
"    new_manifest.write_bytes(raw_manifest)"
"    with new_manifest.open('a', encoding='utf-8', newline='') as f:"
"        csv.writer(f).writerows(append_rows)"
"    with new_manifest.open('rb') as f:"
"        assert f.read(len(raw_manifest)) == raw_manifest"
"    report_stage = STAGE / 'P0_2b_R.md'"
"    report_stage.write_text(report_text + chr(10) +"
"        '## GN Commit and Provenance' + chr(10) +"
"        '- R SHA-256: ' + op_sha + chr(10) +"
"        '- Deng GN updated: 79; KIT4 GN updated: 22.' + chr(10) +"
"        '- All previous NPZ and manifest rows backed up.' + chr(10) +"
"        '- New SHA entries appended, old history preserved.' + chr(10),"
"        encoding='utf-8')"
"    BACKUP.mkdir()"
"    shutil.copy2(MANIFEST, BACKUP / 'manifest.csv')"
"    if ACTIVE_REPORT.exists():"
"        shutil.copy2(ACTIVE_REPORT, BACKUP / 'P0_2b_R_old.md')"
"    for path, staged, domain, p, oldsha, newsha in updates:"
"        dest = BACKUP / domain"
"        dest.mkdir(exist_ok=True)"
"        shutil.copy2(path, dest / path.name)"
"        assert digest(dest / path.name) == oldsha"
"    replaced = []"
"    op_done = False"
"    report_done = False"
"    try:"
"        for path, staged, domain, p, oldsha, newsha in updates:"
"            os.replace(staged, path)"
"            replaced.append((path, domain, p))"
"            assert digest(path) == newsha"
"        os.replace(op_stage, operator)"
"        op_done = True"
"        os.replace(new_manifest, MANIFEST)"
"        if ACTIVE_REPORT.exists():"
"            os.replace(ACTIVE_REPORT, OLD_REPORT)"
"        os.replace(report_stage, ACTIVE_REPORT)"
"        report_done = True"
"        _, current_latest = manifest()"
"        for path, staged, domain, p, oldsha, newsha in updates:"
"            assert current_latest[key(path)]['sha256'] == newsha"
"        assert current_latest[key(operator)]['sha256'] == op_sha"
"    except Exception:"
"        for path, domain, p in replaced:"
"            shutil.copy2(BACKUP / domain / path.name, path)"
"        shutil.copy2(BACKUP / 'manifest.csv', MANIFEST)"
"        if op_done and operator.exists():"
"            operator.unlink()"
"        if (BACKUP / 'P0_2b_R_old.md').exists():"
"            shutil.copy2(BACKUP / 'P0_2b_R_old.md', ACTIVE_REPORT)"
"        elif report_done and ACTIVE_REPORT.exists():"
"            ACTIVE_REPORT.unlink()"
"        print('P02B_ROLLBACK=ATTEMPTED; INSPECT BACKUP AND STAGE')"
"        raise"
"    with (REPORTS / 'P0_2b_SHA_changes.csv').open('w',"
"            encoding='utf-8', newline='') as f:"
"        writer = csv.writer(f)"
"        writer.writerow(['path', 'sha256_before', 'sha256_after'])"
"        for path, staged, domain, p, oldsha, newsha in updates:"
"            writer.writerow([str(path), oldsha, newsha])"
"    candidate.unlink()"
"    print('P02B_R_SHA256=' + op_sha)"
"    print('P02B_REAL_NPZ_UPDATED=101/101 | PASS')"
"    print('P02B_MANIFEST_HISTORY_PRESERVED=PASS')"
"    print('P02B_PREVIOUS_STOP_REPORT_ARCHIVED=PASS')"
"    print('P02B_GN_BACKUP=' + str(BACKUP))"
""
"if __name__ == '__main__':"
"    assert len(sys.argv) == 3"
"    if sys.argv[1] == 'read':"
"        do_read()"
"    elif sys.argv[1] == 'commit':"
"        do_commit()"
"    else:"
"        raise ValueError('Unknown operation')"
};

fid = fopen(output, 'w');

if fid < 0
    error('P02B:BridgeWrite', ...
        'Unable to create temporary Python bridge.');
end

for k = 1:numel(lines)
    fprintf(fid, '%s\n', char(lines{k}));
end

fclose(fid);
end

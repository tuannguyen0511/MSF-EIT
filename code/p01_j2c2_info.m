% CHANGED: Read each EIDORS meas_pattern row as one measurement.
% CHANGED: Fix incorrect column iteration that caused empty mplus.
% CHANGED: Remove obsolete %#ok<NASGU> marker (MSNU warning).
% CHANGED: Record j2c2 point-electrode node counts and z_contact.
% CHANGED: Preserve j2c2 GN; finite-width CEM belongs to F2-2.

%% CFG -- values fixed by 05, sections 2, 3 and F2-1
CFG.ROOT = 'E:\Tuan\EIT\Deeplearning\MSF_EIT';
CFG.EIDORS_STARTUP = 'E:\Tuan\eidors-v3.12-ng\eidors-v3.12-ng\eidors\startup.m';
CFG.F1_SYNTH = 'E:\Tuan\EIT\Deeplearning\data\Data_260911_REALDATA01_\eit_data_pos000001.mat';

CFG.TANK_DIAM = 28;
CFG.TANK_RAD = 14;
CFG.N_ELEC = 16;
CFG.N_RINGS = 1;
CFG.STIM_AMP = 20;
CFG.BACKGROUND_SIGMA_MODEL = 1.0;

CFG.IMG_HW = 64;
CFG.EXPECT_CHANNELS = 208;
CFG.EXPECT_NAN_PIXELS = 868;
CFG.F1_L2_LIMIT = 1e-10;

CFG.ELEC_WIDTH_FRAC = 0.019;
CFG.CEM_Z_FACTOR = 0.1;

%% Start EIDORS and create F2 directories
run(CFG.EIDORS_STARTUP);

fprintf('\n== MSF-EIT F2-1 ==\n');
fprintf('MATLAB: %s\n', version);
fprintf('EIDORS: %s\n', char(string(eidors_obj('eidors_version'))));

ref_dir = fullfile(CFG.ROOT, 'ref');
report_dir = fullfile(CFG.ROOT, 'reports');

if ~isfolder(ref_dir)
    mkdir(ref_dir);
end

if ~isfolder(report_dir)
    mkdir(report_dir);
end

%% Exact F1 j2c2 model and GN template
calc_colours('greylev', -.01);

options = {'no_meas_current','no_rotate_meas'};

model = mk_common_model('j2c2', CFG.N_ELEC);

model.fwd_model.electrode = ...
    model.fwd_model.electrode(1:CFG.N_ELEC);

model.fwd_model.nodes = ...
    model.fwd_model.nodes * CFG.TANK_RAD;

model.fwd_model.stimulation = mk_stim_patterns( ...
    CFG.N_ELEC, ...
    CFG.N_RINGS, ...
    '{ad}', ...
    '{ad}', ...
    options, ...
    CFG.STIM_AMP);

ctrs = interp_mesh(model);

img_ref = mk_image( ...
    model.fwd_model, ...
    CFG.BACKGROUND_SIGMA_MODEL);

vh_ref = fwd_solve(img_ref).meas;
vh_ref = vh_ref(:);

inv_tpl = model;
inv_tpl.reconst_type = 'difference';
inv_tpl.RtR_prior = @prior_gaussian_HPF;
inv_tpl.solve = @inv_solve_diff_GN_one_step;

gn_hp_default = inv_tpl.hyperparameter.value;

%% Extract signed stimulation/measurement channel order
% EIDORS convention:
%   stim_pattern: [n_elec, 1]
%   meas_pattern: [n_measurements, n_elec]
% Each ROW of meas_pattern defines one measurement.

stims = model.fwd_model.stimulation;

inj = zeros(CFG.EXPECT_CHANNELS, 2);
meas = zeros(CFG.EXPECT_CHANNELS, 2);

kchan = 0;

for s = 1:numel(stims)

    drive_plus = find(stims(s).stim_pattern > 0);
    drive_minus = find(stims(s).stim_pattern < 0);

    M = stims(s).meas_pattern;

    for j = 1:size(M,1)

        kchan = kchan + 1;

        if kchan > CFG.EXPECT_CHANNELS
            error('MSFEIT_F2_1:Channels', ...
                'More than 208 channels.');
        end

        inj(kchan,:) = ...
            [drive_plus(1), drive_minus(1)] - 1;

        mplus = find(M(j,:) > 0);
        mminus = find(M(j,:) < 0);

        meas(kchan,:) = ...
            [mplus(1), mminus(1)] - 1;

    end
end

%% Point-electrode geometry
% j2c2 uses point electrodes.
% No finite electrode width is inferred from j2c2.

elec_angle_rad = NaN(CFG.N_ELEC,1);
elec_node_count = zeros(CFG.N_ELEC,1);
z_contact_j2c2 = NaN(CFG.N_ELEC,1);
elec_centres = NaN(CFG.N_ELEC,2);

for e = 1:CFG.N_ELEC

    ids = model.fwd_model.electrode(e).nodes(:);

    elec_node_count(e) = numel(ids);

    z_contact_j2c2(e) = ...
        model.fwd_model.electrode(e).z_contact;

    if ~isempty(ids)

        xy = model.fwd_model.nodes(ids,1:2);

        elec_centres(e,:) = mean(xy,1);

        node_theta = atan2(xy(:,2),xy(:,1));

        elec_angle_rad(e) = atan2( ...
            mean(sin(node_theta)), ...
            mean(cos(node_theta)));

    end
end

%% Electrode numbering direction
angle_steps = atan2( ...
    sin(diff(elec_angle_rad)), ...
    cos(diff(elec_angle_rad)));

if median(angle_steps,'omitnan') > 0
    numbering_direction = 'counterclockwise';
else
    numbering_direction = 'clockwise';
end

elec_angle_deg = mod(rad2deg(elec_angle_rad),360);

%% Nominal CEM parameters for F2-2 only
% Do not use j2c2 z_contact as CEM z0.

w_nom = CFG.ELEC_WIDTH_FRAC * ...
    2*pi*CFG.TANK_RAD;

z0_cem = CFG.CEM_Z_FACTOR * ...
    CFG.BACKGROUND_SIGMA_MODEL * w_nom;

%% Pixel coordinates used by calc_slices
img_grid = mk_image( ...
    model.fwd_model, ...
    CFG.BACKGROUND_SIGMA_MODEL);

img_grid.calc_colours.npoints = CFG.IMG_HW;
img_grid.calc_slices.filter = ones(3)/9;

hom_slice = calc_slices(img_grid);

grid_fmdl = img_grid.fwd_model;
grid_fmdl.mdl_slice_mapper.npoints = CFG.IMG_HW;

grid_pts = mdl_slice_mapper( ...
    grid_fmdl, 'get_points');

[pixel_x, pixel_y] = meshgrid( ...
    grid_pts{1}/CFG.TANK_RAD, ...
    grid_pts{2}/CFG.TANK_RAD);

disk_mask = isfinite(hom_slice);

nan_count = sum(isnan(hom_slice(:)));

%% Run-check: protocol
nchan = numel(vh_ref);

pass_channels = ...
    nchan == CFG.EXPECT_CHANNELS && ...
    kchan == CFG.EXPECT_CHANNELS;

overlaps = sum( ...
    any(meas == inj(:,1),2) | ...
    any(meas == inj(:,2),2));

pass_overlap = overlaps == 0;

%% Run-check: homogeneous voltage
pass_sign = ...
    all(vh_ref > 0) || all(vh_ref < 0);

pass_finite = all(isfinite(vh_ref));

%% Run-check: F1 synthetic reference
F1 = load(CFG.F1_SYNTH, 'vh_clean');

f1_hom = double(F1.vh_clean(:));

if numel(f1_hom) == nchan

    rel_l2_f1 = ...
        norm(vh_ref - f1_hom) / norm(f1_hom);

else

    rel_l2_f1 = Inf;

end

pass_f1 = rel_l2_f1 < CFG.F1_L2_LIMIT;

%% Run-check: image
pass_nan = ...
    nan_count == CFG.EXPECT_NAN_PIXELS;

pass_image = ...
    isequal(size(hom_slice), ...
        [CFG.IMG_HW,CFG.IMG_HW]) ...
    && isequal(size(pixel_x),size(hom_slice)) ...
    && pixel_x(1,1) < pixel_x(1,end) ...
    && pixel_y(1,1) > pixel_y(end,1);

%% Point-electrode count is report-only
pass_nodes = all(elec_node_count == 1);

status = {'FAIL','PASS'};

%% Print all run-check values
fprintf('\n=== F2-1 RUN-CHECK ===\n');

fprintf( ...
    'Channels: %d | expected %d | %s\n', ...
    nchan, ...
    CFG.EXPECT_CHANNELS, ...
    status{1+pass_channels});

fprintf( ...
    'Drive overlaps: %d | expected 0 | %s\n', ...
    overlaps, ...
    status{1+pass_overlap});

fprintf( ...
    'Homogeneous sign: %d | expected 1 | %s\n', ...
    pass_sign, ...
    status{1+pass_sign});

fprintf( ...
    'Finite v_hom: %d | expected 1 | %s\n', ...
    pass_finite, ...
    status{1+pass_finite});

fprintf( ...
    'F1 relative L2: %.12g | expected < %.12g | %s\n', ...
    rel_l2_f1, ...
    CFG.F1_L2_LIMIT, ...
    status{1+pass_f1});

fprintf( ...
    'NaN pixels: %d | expected %d | %s\n', ...
    nan_count, ...
    CFG.EXPECT_NAN_PIXELS, ...
    status{1+pass_nan});

fprintf( ...
    'Pixel grid 64x64: %d | expected 1 | %s\n', ...
    pass_image, ...
    status{1+pass_image});

fprintf( ...
    'Point electrodes: %d/16 | expected 16/16 | %s (report only)\n', ...
    sum(elec_node_count == 1), ...
    status{1+pass_nodes});

fprintf( ...
    'Electrode 1 angle: %.8f deg | report\n', ...
    elec_angle_deg(1));

fprintf( ...
    'Numbering: %s | report\n', ...
    numbering_direction);

fprintf( ...
    'GN HP default: %.12g | retained\n', ...
    gn_hp_default);

fprintf( ...
    'CEM w_nom: %.12g | 0.019 * 2*pi*14 (F2-2 only)\n', ...
    w_nom);

fprintf( ...
    'CEM z0: %.12g | 0.1 * 1 * w_nom (F2-2 only)\n', ...
    z0_cem);

fprintf('\nElectrode | Nodes | z_contact(j2c2) | angle(deg)\n');

for e = 1:CFG.N_ELEC

    fprintf( ...
        '%9d | %5d | %16.8g | %10.6f\n', ...
        e, ...
        elec_node_count(e), ...
        z_contact_j2c2(e), ...
        elec_angle_deg(e));

end

%% Stop if any hard check fails
if ~( ...
        pass_channels && ...
        pass_overlap && ...
        pass_sign && ...
        pass_finite && ...
        pass_f1 && ...
        pass_nan && ...
        pass_image)

    error('MSFEIT_F2_1:RunCheck', ...
        'F2-1 hard check FAILED. See actual values above.');

end

%% Save reference information
j2c2_info = struct();

j2c2_info.elec_angle_rad = elec_angle_rad;
j2c2_info.elec_node_count = elec_node_count;
j2c2_info.numbering_direction = numbering_direction;
j2c2_info.z_contact_j2c2 = z_contact_j2c2;

j2c2_info.v_hom = vh_ref;

j2c2_info.pixel_x = pixel_x;
j2c2_info.pixel_y = pixel_y;
j2c2_info.disk_mask = disk_mask;

j2c2_info.gn_hyperparameter_value = ...
    gn_hp_default;

j2c2_info.inj = inj;
j2c2_info.meas = meas;

j2c2_info.w_nom_cem = w_nom;
j2c2_info.z0_cem = z0_cem;

save( ...
    fullfile(ref_dir,'j2c2_info.mat'), ...
    'j2c2_info', ...
    'model', ...
    'inv_tpl', ...
    'CFG', ...
    '-v7');

%% Figure: mesh and homogeneous voltage
fig = figure( ...
    'Visible','off', ...
    'Color','w', ...
    'Position',[100,100,1200,500]);

subplot(1,2,1);

triplot( ...
    model.fwd_model.elems, ...
    model.fwd_model.nodes(:,1), ...
    model.fwd_model.nodes(:,2), ...
    'Color',[0.75,0.75,0.75]);

hold on;

plot( ...
    elec_centres(:,1), ...
    elec_centres(:,2), ...
    'ro', ...
    'MarkerFaceColor','r');

for e = 1:CFG.N_ELEC

    text( ...
        1.07*elec_centres(e,1), ...
        1.07*elec_centres(e,2), ...
        sprintf('%d',e), ...
        'FontSize',9, ...
        'HorizontalAlignment','center');

end

axis equal;
grid on;

xlabel('x');
ylabel('y');
title('j2c2 point electrodes');

subplot(1,2,2);

v_by_drive = reshape( ...
    vh_ref, [], CFG.N_ELEC);

plot( ...
    1:size(v_by_drive,1), ...
    v_by_drive, ...
    'LineWidth',1);

grid on;

xlabel('Measurement within drive (1..13)');
ylabel('Voltage');
title('Homogeneous v_hom: 16 drive patterns');

exportgraphics( ...
    fig, ...
    fullfile(report_dir,'P0_1_j2c2.png'));

close(fig);

%% Director-facing report
md_path = fullfile( ...
    report_dir,'P0_1_j2c2.md');

fid = fopen(md_path,'w');

if fid == -1

    error('MSFEIT_F2_1:Report', ...
        'Cannot create report: %s', md_path);

end

fprintf(fid, ...
    '# F2-1: j2c2 protocol and point-electrode reference\n\n');

fprintf(fid, ...
    'MATLAB: %s  \n', version);

fprintf(fid, ...
    'EIDORS: %s  \n\n', ...
    char(string(eidors_obj('eidors_version'))));

fprintf(fid, ...
    '| Check | Actual | Expected | Result |\n');

fprintf(fid, ...
    '|---|---:|---:|---|\n');

fprintf(fid, ...
    '| Channels | %d | %d | %s |\n', ...
    nchan,CFG.EXPECT_CHANNELS,status{1+pass_channels});

fprintf(fid, ...
    '| Drive overlaps | %d | 0 | %s |\n', ...
    overlaps,status{1+pass_overlap});

fprintf(fid, ...
    '| Same voltage sign | %d | 1 | %s |\n', ...
    pass_sign,status{1+pass_sign});

fprintf(fid, ...
    '| Finite voltage | %d | 1 | %s |\n', ...
    pass_finite,status{1+pass_finite});

fprintf(fid, ...
    '| F1 relative L2 | %.12g | < %.12g | %s |\n', ...
    rel_l2_f1,CFG.F1_L2_LIMIT,status{1+pass_f1});

fprintf(fid, ...
    '| NaN pixels | %d | %d | %s |\n', ...
    nan_count,CFG.EXPECT_NAN_PIXELS,status{1+pass_nan});

fprintf(fid, ...
    '| Pixel-grid orientation | %d | 1 | %s |\n', ...
    pass_image,status{1+pass_image});

fprintf(fid, ...
    '| Point electrodes (report only) | %d/16 | 16/16 | %s |\n\n', ...
    sum(elec_node_count == 1),status{1+pass_nodes});

fprintf(fid, ...
    'Electrode 1: %.8f degrees. Numbering: %s.\n\n', ...
    elec_angle_deg(1),numbering_direction);

fprintf(fid, ...
    'Default GN hyperparameter: %.12g (unchanged).\n\n', ...
    gn_hp_default);

fprintf(fid, ...
    'Nominal CEM F2-2: width = %.12g; z0 = %.12g.\n\n', ...
    w_nom,z0_cem);

fprintf(fid, ...
    '| Electrode | Node count | j2c2 z_contact | Angle (deg) |\n');

fprintf(fid, ...
    '|---:|---:|---:|---:|\n');

for e = 1:CFG.N_ELEC

    fprintf(fid, ...
        '| %d | %d | %.12g | %.8f |\n', ...
        e, ...
        elec_node_count(e), ...
        z_contact_j2c2(e), ...
        elec_angle_deg(e));

end

fprintf(fid, ...
    '\n![j2c2 mesh and homogeneous voltage](P0_1_j2c2.png)\n');

fclose(fid);

%% Final MATLAB status
fprintf('\n========================================\n');
fprintf('F2-1 MATLAB RUN-CHECK: PASS\n');
fprintf('j2c2_info.mat: SAVED\n');
fprintf('P0_1_j2c2.png: SAVED\n');
fprintf('P0_1_j2c2.md: SAVED\n');
fprintf('========================================\n');
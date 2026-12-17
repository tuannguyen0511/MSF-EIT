% CHANGED: Project Netgen boundary nodes onto the exact radius-14 circle.
% CHANGED: Apply projection to both maxh=0.28 and maxh=0.14 meshes.
% CHANGED: Verify signed triangle areas, area ratios and radial errors.
% CHANGED: Aggregate diagnostic failures under rule B5 before stopping.
% CHANGED: Record numerical-geometry decisions in the F2_mesh.md report.

function f2_build_fine_mesh
%F2_BUILD_FINE_MESH Build and validate the F2 forward CEM mesh.
%
% F1 inverse model: j2c2 with point electrodes, unchanged.
% F2 forward model: Netgen fine mesh with finite-width CEM electrodes.
%
% The 1440-point contour approximates a circle with straight chords.
% Netgen may insert nodes along those chords. Every resulting boundary
% node is therefore projected radially onto the exact circle.
%
% Projection is applied to both meshes:
%   Production: maxh = 0.28
%   Convergence: maxh = 0.14
%
% Scientific hard checks:
%   (a) Point FEM versus j2c2: relative L2 < 0.005
%   (b) CEM convergence: relative L2 < 0.005
%
% On FAIL, collect independent diagnostics and write one report.
% Never save the production mesh unless every required check passes.

%% CFG -- Director-approved configuration

CFG.ROOT = 'E:\Tuan\EIT\Deeplearning\MSF_EIT';
CFG.EIDORS_STARTUP = 'E:\Tuan\eidors-v3.12-ng\eidors-v3.12-ng\eidors\startup.m';

CFG.TANK_RAD = 14;
CFG.N_ELEC = 16;
CFG.N_BOUNDARY = 1440;
CFG.MAXH_FRAC = 0.02;
CFG.REFINE_FACTOR = 2;

CFG.BOUNDARY_GAP_LIMIT_DEG = 0.26;
CFG.BOUNDARY_GAP_REPORT_DEG = 0.2;
CFG.BOUNDARY_RADIUS_REL_LIMIT = 1e-6;
CFG.MIN_NARROW_ELECTRODE_NODES = 20;

CFG.BACKGROUND_SIGMA_MODEL = 1.0;
CFG.ELEC_WIDTH_FRAC = 0.019;
CFG.WIDTH_FACTOR_MIN = 0.8;
CFG.CEM_Z_FACTOR = 0.1;

CFG.STIM_AMP = 20;
CFG.EXPECT_CHANNELS = 208;
CFG.HARD_REL_L2_LIMIT = 0.005;

CFG.INC_CX = 0.5;
CFG.INC_CY = 0;
CFG.INC_R = 0.2;
CFG.INC_SIGMA = 2;

CFG.SHIFT_DEG = 2;
CFG.Z_MULTIPLIER = 2;

%% Initialize EIDORS and reference data

run(CFG.EIDORS_STARTUP);

addpath(fullfile(CFG.ROOT,'code'));

fprintf('\n========================================\n');
fprintf('MSF-EIT F2-2: PROJECTED NETGEN MESH\n');
fprintf('========================================\n');

fprintf('MATLAB: %s\n',version);
fprintf('EIDORS: %s\n', ...
    char(string(eidors_obj('eidors_version'))));

REF = load( ...
    fullfile(CFG.ROOT,'ref','j2c2_info.mat'), ...
    'j2c2_info','model');

theta_nom = REF.j2c2_info.elec_angle_rad(:);
z_point = REF.j2c2_info.z_contact_j2c2(:);
v_j2c2 = REF.j2c2_info.v_hom(:);

w_nom = CFG.ELEC_WIDTH_FRAC*2*pi*CFG.TANK_RAD;

z0 = CFG.CEM_Z_FACTOR * ...
    CFG.BACKGROUND_SIGMA_MODEL*w_nom;

width_nom = w_nom*ones(CFG.N_ELEC,1);
zc_nom = z0*ones(CFG.N_ELEC,1);

ref_dir = fullfile(CFG.ROOT,'ref');
report_dir = fullfile(CFG.ROOT,'reports');

if ~isfolder(ref_dir)
    mkdir(ref_dir);
end

if ~isfolder(report_dir)
    mkdir(report_dir);
end

if isfile(fullfile(report_dir,'ng.opt'))
    error('MSFEIT_F2_2:ExistingNgOpt', ...
        'Existing reports/ng.opt would be overwritten.');
end

old_dir = pwd;
restore_dir = onCleanup(@()cd(old_dir));

cd(report_dir);

%% Construct both Netgen meshes

phi = (0:CFG.N_BOUNDARY-1)' * ...
    (2*pi/CFG.N_BOUNDARY);

boundary_xy = CFG.TANK_RAD * ...
    [cos(phi),sin(phi)];

maxh = CFG.MAXH_FRAC*CFG.TANK_RAD;

fprintf('\n=== NETGEN BUILD ===\n');

fprintf('R: %.12g\n',CFG.TANK_RAD);
fprintf('Input contour points: %d\n',CFG.N_BOUNDARY);
fprintf('Production maxh: %.12g\n',maxh);
fprintf('Refined maxh: %.12g\n',maxh/CFG.REFINE_FACTOR);

tic;
fmdl_base = ng_mk_2d_model({boundary_xy,maxh});
t_mesh = toc;

tic;
fmdl_refined = ng_mk_2d_model( ...
    {boundary_xy,maxh/CFG.REFINE_FACTOR});
t_refined_mesh = toc;

fmdl_base.stimulation = ...
    REF.model.fwd_model.stimulation;

fmdl_refined.stimulation = ...
    REF.model.fwd_model.stimulation;

%% Project boundary nodes for BOTH meshes

meshes = {fmdl_base,fmdl_refined};

geo = repmat(struct(),2,1);

sagitta_expected = CFG.TANK_RAD * ...
    (1-cos(pi/CFG.N_BOUNDARY));

for m = 1:2

    fprintf('\n=== MESH %d: BOUNDARY PROJECTION ===\n',m);

    fmdl = meshes{m};

    boundary_edges = find_boundary(fmdl.elems);
    boundary_ids = unique(boundary_edges(:));

    xy_before = fmdl.nodes(boundary_ids,1:2);

    r_before = hypot( ...
        xy_before(:,1),xy_before(:,2));

    radial_error_before = ...
        max(abs(r_before-CFG.TANK_RAD));

    % Signed element areas before projection.
    tri = fmdl.elems(:,1:3);

    x1 = fmdl.nodes(tri(:,1),1);
    y1 = fmdl.nodes(tri(:,1),2);

    x2 = fmdl.nodes(tri(:,2),1);
    y2 = fmdl.nodes(tri(:,2),2);

    x3 = fmdl.nodes(tri(:,3),1);
    y3 = fmdl.nodes(tri(:,3),2);

    area_before = 0.5 * ( ...
        (x2-x1).*(y3-y1) - ...
        (x3-x1).*(y2-y1));

    min_area_before = min(abs(area_before));

    % Director-approved projection:
    % (x,y) <- R*(x,y)/norm(x,y).
    xy_after = CFG.TANK_RAD * ...
        xy_before./r_before;

    fmdl.nodes(boundary_ids,1:2) = xy_after;

    r_after = hypot( ...
        xy_after(:,1),xy_after(:,2));

    radial_error_after = ...
        max(abs(r_after-CFG.TANK_RAD));

    % Signed element areas after projection.
    x1 = fmdl.nodes(tri(:,1),1);
    y1 = fmdl.nodes(tri(:,1),2);

    x2 = fmdl.nodes(tri(:,2),1);
    y2 = fmdl.nodes(tri(:,2),2);

    x3 = fmdl.nodes(tri(:,3),1);
    y3 = fmdl.nodes(tri(:,3),2);

    area_after = 0.5 * ( ...
        (x2-x1).*(y3-y1) - ...
        (x3-x1).*(y2-y1));

    min_area_after = min(abs(area_after));

    % Every triangle must have nonzero area and the same orientation.
    area_nonzero = all(abs(area_after)>0);

    area_same_sign = ...
        all(area_after>0) || all(area_after<0);

    area_sign_preserved = ...
        all(sign(area_before)==sign(area_after));

    pass_area = area_nonzero && ...
        area_same_sign && area_sign_preserved;

    % Ratio of the minimum areas.
    ratio_min_area = ...
        min_area_after/min_area_before;

    % Minimum per-element after/before area ratio.
    if all(abs(area_before)>0)
        ratio_element_min = ...
            min(abs(area_after)./abs(area_before));
    else
        ratio_element_min = NaN;
    end

    % Angular diagnostics after projection.
    th = sort(mod( ...
        atan2(xy_after(:,2),xy_after(:,1)),2*pi));

    gaps_deg = rad2deg(diff([th;th(1)+2*pi]));

    num_boundary = numel(boundary_ids);
    n_short = sum( ...
        gaps_deg < CFG.BOUNDARY_GAP_REPORT_DEG);

    max_gap = max(gaps_deg);

    radius_limit = ...
        CFG.BOUNDARY_RADIUS_REL_LIMIT*CFG.TANK_RAD;

    pass_count = num_boundary >= CFG.N_BOUNDARY;
    pass_gap = max_gap <= CFG.BOUNDARY_GAP_LIMIT_DEG;
    pass_radius = radial_error_after < radius_limit;

    % Store scalar diagnostics only, not a second mesh.
    geo(m).num_nodes = size(fmdl.nodes,1);
    geo(m).num_elems = size(fmdl.elems,1);

    geo(m).num_boundary_edges = ...
        size(boundary_edges,1);

    geo(m).num_boundary = num_boundary;
    geo(m).net_boundary_increase = ...
        num_boundary-CFG.N_BOUNDARY;

    geo(m).gap_min_deg = min(gaps_deg);
    geo(m).gap_median_deg = median(gaps_deg);
    geo(m).gap_max_deg = max_gap;
    geo(m).n_gap_below_0p2_deg = n_short;

    geo(m).radius_before = radial_error_before;
    geo(m).radius_after = radial_error_after;

    geo(m).area_min_before = min_area_before;
    geo(m).area_min_after = min_area_after;

    geo(m).ratio_min_area = ratio_min_area;
    geo(m).ratio_element_min = ratio_element_min;

    geo(m).pass_count = pass_count;
    geo(m).pass_gap = pass_gap;
    geo(m).pass_radius = pass_radius;
    geo(m).pass_area = pass_area;

    geo(m).pass_area_nonzero = area_nonzero;
    geo(m).pass_area_same_sign = area_same_sign;
    geo(m).pass_area_sign_preserved = ...
        area_sign_preserved;

    geo(m).h_min = min( ...
        max([ ...
        hypot(x2-x1,y2-y1), ...
        hypot(x3-x2,y3-y2), ...
        hypot(x1-x3,y1-y3)],[],2));

    geo(m).h_max = max( ...
        max([ ...
        hypot(x2-x1,y2-y1), ...
        hypot(x3-x2,y3-y2), ...
        hypot(x1-x3,y1-y3)],[],2));

    meshes{m} = fmdl;

    fprintf('Method: find_boundary + unique\n');

    fprintf('Boundary edges: %d\n', ...
        geo(m).num_boundary_edges);

    fprintf('Unique boundary nodes: %d\n', ...
        num_boundary);

    fprintf('Net increase versus input: %+d\n', ...
        geo(m).net_boundary_increase);

    fprintf('Gap min/median/max: %.12g / %.12g / %.12g deg\n', ...
        geo(m).gap_min_deg, ...
        geo(m).gap_median_deg, ...
        geo(m).gap_max_deg);

    fprintf('Gaps < 0.2 deg: %d\n',n_short);

    fprintf('Radius error BEFORE: %.12g\n', ...
        radial_error_before);

    fprintf('Radius error AFTER: %.12g\n', ...
        radial_error_after);

    fprintf('Radius limit: < %.12g\n',radius_limit);

    fprintf('Minimum area BEFORE: %.12g\n', ...
        min_area_before);

    fprintf('Minimum area AFTER: %.12g\n', ...
        min_area_after);

    fprintf('Minimum-area after/before ratio: %.12g\n', ...
        ratio_min_area);

    fprintf('Minimum per-element area ratio: %.12g\n', ...
        ratio_element_min);

    fprintf('All signed areas nonzero: %d | expected 1\n', ...
        area_nonzero);

    fprintf('All signed areas same sign: %d | expected 1\n', ...
        area_same_sign);

    fprintf('Element orientation preserved: %d | expected 1\n', ...
        area_sign_preserved);

end

fmdl_base = meshes{1};
fmdl_refined = meshes{2};

clear meshes

%% Geometry hard checks

fprintf('\n=== GEOMETRY HARD CHECK SUMMARY ===\n');

status = {'FAIL','PASS'};

geometry_pass = true;

for m = 1:2

    fprintf('\nMesh %d:\n',m);

    fprintf('Boundary nodes: %d | expected >= %d | %s\n', ...
        geo(m).num_boundary,CFG.N_BOUNDARY, ...
        status{1+geo(m).pass_count});

    fprintf('Maximum gap: %.12g | expected <= %.12g | %s\n', ...
        geo(m).gap_max_deg, ...
        CFG.BOUNDARY_GAP_LIMIT_DEG, ...
        status{1+geo(m).pass_gap});

    fprintf('Radius error AFTER: %.12g | expected < %.12g | %s\n', ...
        geo(m).radius_after,radius_limit, ...
        status{1+geo(m).pass_radius});

    fprintf('Signed-area integrity: %d | expected 1 | %s\n', ...
        geo(m).pass_area, ...
        status{1+geo(m).pass_area});

    geometry_pass = geometry_pass && ...
        geo(m).pass_count && ...
        geo(m).pass_gap && ...
        geo(m).pass_radius && ...
        geo(m).pass_area;

end

%% Electrode node-count diagnostics

fprintf('\n=== ELECTRODE NODE COUNTS ===\n');

fmdl_cem = f2_set_electrodes( ...
    fmdl_base,theta_nom,width_nom,zc_nom);

fmdl_narrow = f2_set_electrodes( ...
    fmdl_base,theta_nom, ...
    CFG.WIDTH_FACTOR_MIN*width_nom,zc_nom);

node_counts_nom = arrayfun( ...
    @(e)numel(e.nodes),fmdl_cem.electrode);

node_counts_narrow = arrayfun( ...
    @(e)numel(e.nodes),fmdl_narrow.electrode);

fprintf('Electrode | Nominal | 0.8 width\n');

for e = 1:CFG.N_ELEC

    fprintf('%9d | %7d | %9d\n', ...
        e,node_counts_nom(e),node_counts_narrow(e));

end

nominal_min = min(node_counts_nom);
nominal_max = max(node_counts_nom);

narrow_min = min(node_counts_narrow);
narrow_max = max(node_counts_narrow);

pass_narrow = all( ...
    node_counts_narrow >= ...
    CFG.MIN_NARROW_ELECTRODE_NODES);

fprintf('Nominal min/max: %d / %d | report\n', ...
    nominal_min,nominal_max);

fprintf('0.8 width min/max: %d / %d | report\n', ...
    narrow_min,narrow_max);

fprintf('Narrow minimum: %d | expected >= %d | %s\n', ...
    narrow_min,CFG.MIN_NARROW_ELECTRODE_NODES, ...
    status{1+pass_narrow});

%% Scientific checks: continue independent diagnostics on FAIL

rel_a = NaN;
rel_b = NaN;

rel_hom_cem_j2c2 = NaN;
rel_dv = NaN;
corr_dv = NaN;

shift_norm = NaN;
z_norm = NaN;

t_point = NaN;
t_cem = NaN;

v_cem = [];

diagnostic_errors = {};

% Do not solve an FEM containing invalid or inverted elements.
can_solve = ...
    geo(1).pass_area && geo(2).pass_area;

%% (a) Point FEM versus j2c2

fprintf('\n=== (a) POINT FEM VS J2C2 ===\n');

if can_solve

    try

        fmdl_point = f2_set_electrodes( ...
            fmdl_base,theta_nom, ...
            zeros(CFG.N_ELEC,1),z_point);

        tic;

        point_data = fwd_solve( ...
            mk_image(fmdl_point, ...
            CFG.BACKGROUND_SIGMA_MODEL));

        t_point = toc;

        v_point = point_data.meas(:);

        if numel(v_point) ~= CFG.EXPECT_CHANNELS
            error('Point FEM channel count is not 208.');
        end

        rel_a = norm(v_point-v_j2c2)/norm(v_j2c2);

    catch ME

        diagnostic_errors{end+1} = ...
            ['(a): ',ME.message];

        fprintf('(a) diagnostic error: %s\n',ME.message);

    end

else

    diagnostic_errors{end+1} = ...
        '(a): skipped because mesh element areas are invalid.';

end

pass_a = isfinite(rel_a) && ...
    rel_a < CFG.HARD_REL_L2_LIMIT;

fprintf('(a) Relative L2: %.12g | expected < %.12g | %s\n', ...
    rel_a,CFG.HARD_REL_L2_LIMIT,status{1+pass_a});

%% (b) CEM convergence

fprintf('\n=== (b) CEM CONVERGENCE ===\n');

if can_solve

    try

        tic;

        cem_data = fwd_solve( ...
            mk_image(fmdl_cem, ...
            CFG.BACKGROUND_SIGMA_MODEL));

        t_cem = toc;

        v_cem = cem_data.meas(:);

        fmdl_refined_cem = f2_set_electrodes( ...
            fmdl_refined,theta_nom,width_nom,zc_nom);

        refined_data = fwd_solve( ...
            mk_image(fmdl_refined_cem, ...
            CFG.BACKGROUND_SIGMA_MODEL));

        v_refined = refined_data.meas(:);

        if numel(v_cem) ~= CFG.EXPECT_CHANNELS || ...
                numel(v_refined) ~= CFG.EXPECT_CHANNELS
            error('CEM channel count is not 208.');
        end

        rel_b = norm(v_cem-v_refined)/norm(v_refined);

    catch ME

        diagnostic_errors{end+1} = ...
            ['(b): ',ME.message];

        fprintf('(b) diagnostic error: %s\n',ME.message);

    end

else

    diagnostic_errors{end+1} = ...
        '(b): skipped because mesh element areas are invalid.';

end

pass_b = isfinite(rel_b) && ...
    rel_b < CFG.HARD_REL_L2_LIMIT;

fprintf('(b) Relative L2: %.12g | expected < %.12g | %s\n', ...
    rel_b,CFG.HARD_REL_L2_LIMIT,status{1+pass_b});

%% (c) Intentional CEM versus j2c2 mismatch

fprintf('\n=== (c) MODEL MISMATCH: REPORT ONLY ===\n');

pass_c = false;

if ~isempty(v_cem)

    try

        rel_hom_cem_j2c2 = ...
            norm(v_cem-v_j2c2)/norm(v_j2c2);

        ctr_fine = interp_mesh(fmdl_base);
        ctr_j2 = interp_mesh(REF.model);

        inc_cx = CFG.INC_CX*CFG.TANK_RAD;
        inc_cy = CFG.INC_CY*CFG.TANK_RAD;
        inc_r = CFG.INC_R*CFG.TANK_RAD;

        inc_mask_fine = ...
            (ctr_fine(:,1)-inc_cx).^2 + ...
            (ctr_fine(:,2)-inc_cy).^2 <= inc_r.^2;

        inc_mask_j2 = ...
            (ctr_j2(:,1)-inc_cx).^2 + ...
            (ctr_j2(:,2)-inc_cy).^2 <= inc_r.^2;

        img_cem_obj = mk_image( ...
            fmdl_cem,CFG.BACKGROUND_SIGMA_MODEL);

        img_cem_obj.elem_data(inc_mask_fine) = ...
            CFG.INC_SIGMA;

        img_j2_obj = mk_image( ...
            REF.model.fwd_model, ...
            CFG.BACKGROUND_SIGMA_MODEL);

        img_j2_obj.elem_data(inc_mask_j2) = ...
            CFG.INC_SIGMA;

        cem_obj_data = fwd_solve(img_cem_obj);
        j2_obj_data = fwd_solve(img_j2_obj);

        dv_cem = cem_obj_data.meas(:)-v_cem;
        dv_j2 = j2_obj_data.meas(:)-v_j2c2;

        rel_dv = norm(dv_cem-dv_j2)/norm(dv_j2);

        corr_matrix = corrcoef(dv_cem,dv_j2);
        corr_dv = corr_matrix(1,2);

        pass_c = true;

    catch ME

        diagnostic_errors{end+1} = ...
            ['(c): ',ME.message];

        fprintf('(c) diagnostic error: %s\n',ME.message);

    end

else

    diagnostic_errors{end+1} = ...
        '(c): unavailable because nominal CEM solve failed.';

end

fprintf('Homogeneous relative L2: %.12g | report\n', ...
    rel_hom_cem_j2c2);

fprintf('Inclusion delta-v relative L2: %.12g | report\n', ...
    rel_dv);

fprintf('Inclusion delta-v correlation: %.12g | report\n', ...
    corr_dv);

%% Actual electrode-width fractions

width_frac_actual = zeros(CFG.N_ELEC,1);

for e = 1:CFG.N_ELEC

    ids = fmdl_cem.electrode(e).nodes(:);

    a = atan2( ...
        fmdl_base.nodes(ids,2), ...
        fmdl_base.nodes(ids,1));

    da = atan2( ...
        sin(a-theta_nom(e)), ...
        cos(a-theta_nom(e)));

    width_frac_actual(e) = ...
        (max(da)-min(da))/(2*pi);

end

%% Electrode perturbations

if ~isempty(v_cem)

    try

        theta_shift = theta_nom;

        theta_shift(1) = ...
            theta_shift(1)+deg2rad(CFG.SHIFT_DEG);

        fmdl_shift = f2_set_electrodes( ...
            fmdl_base,theta_shift,width_nom,zc_nom);

        shift_data = fwd_solve( ...
            mk_image(fmdl_shift, ...
            CFG.BACKGROUND_SIGMA_MODEL));

        shift_norm = ...
            norm(shift_data.meas(:)-v_cem)/norm(v_cem);

        zc_change = zc_nom;

        zc_change(1) = ...
            zc_change(1)*CFG.Z_MULTIPLIER;

        fmdl_zchange = f2_set_electrodes( ...
            fmdl_base,theta_nom,width_nom,zc_change);

        z_data = fwd_solve( ...
            mk_image(fmdl_zchange, ...
            CFG.BACKGROUND_SIGMA_MODEL));

        z_norm = ...
            norm(z_data.meas(:)-v_cem)/norm(v_cem);

    catch ME

        diagnostic_errors{end+1} = ...
            ['Electrode perturbations: ',ME.message];

    end

end

fprintf('Electrode 1 shift +2 deg: %.12g | report\n', ...
    shift_norm);

fprintf('Electrode 1 z_contact x2: %.12g | report\n', ...
    z_norm);

%% Final decision: no production mesh on FAIL

all_hard_pass = ...
    geometry_pass && pass_narrow && pass_a && pass_b;

all_results_available = ...
    pass_c && isfinite(shift_norm) && isfinite(z_norm);

production_pass = ...
    all_hard_pass && all_results_available && ...
    isempty(diagnostic_errors);

fprintf('\n=== F2-2 AGGREGATED CHECKS ===\n');

fprintf('Geometry: %s\n',status{1+geometry_pass});
fprintf('Narrow electrode nodes: %s\n',status{1+pass_narrow});
fprintf('(a) Point FEM: %s\n',status{1+pass_a});
fprintf('(b) CEM convergence: %s\n',status{1+pass_b});
fprintf('(c) Diagnostics available: %s\n',status{1+pass_c});
fprintf('Production readiness: %s\n',status{1+production_pass});

%% Save the production mesh only after complete PASS

if production_pass

    mesh_info = struct( ...
        'geometry',geo, ...
        'sagitta_expected',sagitta_expected, ...
        'node_counts_nom',node_counts_nom, ...
        'node_counts_narrow',node_counts_narrow, ...
        'width_frac_actual',width_frac_actual, ...
        'point_vs_j2c2_rel_l2',rel_a, ...
        'cem_convergence_rel_l2',rel_b, ...
        'cem_vs_j2c2_hom_rel_l2',rel_hom_cem_j2c2, ...
        'delta_v_rel_l2',rel_dv, ...
        'delta_v_corr',corr_dv, ...
        'shift_norm',shift_norm, ...
        'z_norm',z_norm, ...
        't_mesh',t_mesh, ...
        't_refined_mesh',t_refined_mesh, ...
        't_point',t_point, ...
        't_cem',t_cem);

    save( ...
        fullfile(ref_dir,'f2_fine_mesh.mat'), ...
        'fmdl_base','mesh_info','CFG','-v7.3');

    %% Figure 1: mesh and numbered electrodes

    fig = figure('Visible','off','Color','w');

    triplot( ...
        fmdl_base.elems, ...
        fmdl_base.nodes(:,1), ...
        fmdl_base.nodes(:,2));

    hold on;
    axis equal;
    grid on;

    for e = 1:CFG.N_ELEC

        p = CFG.TANK_RAD * ...
            [cos(theta_nom(e)),sin(theta_nom(e))];

        plot(p(1),p(2),'ro','MarkerFaceColor','r');

        text(p(1),p(2),sprintf('%d',e));

    end

    title('F2 fine mesh with projected boundary');

    exportgraphics( ...
        fig,fullfile(report_dir,'F2_mesh.png'));

    close(fig);

    %% Figure 2: electrode 1 zoom

    fig = figure('Visible','off','Color','w');

    triplot( ...
        fmdl_base.elems, ...
        fmdl_base.nodes(:,1), ...
        fmdl_base.nodes(:,2));

    hold on;
    axis equal;
    grid on;

    id1 = fmdl_cem.electrode(1).nodes;

    plot( ...
        fmdl_base.nodes(id1,1), ...
        fmdl_base.nodes(id1,2), ...
        'ro','MarkerFaceColor','r');

    xlim([-w_nom,w_nom]);

    ylim([ ...
        CFG.TANK_RAD-w_nom, ...
        CFG.TANK_RAD+w_nom]);

    title('Projected CEM electrode 1');

    exportgraphics( ...
        fig,fullfile(report_dir,'F2_electrode_zoom.png'));

    close(fig);

end

%% Write one complete PASS or diagnostic FAIL report

md_path = fullfile(report_dir,'F2_mesh.md');

fid = fopen(md_path,'w');

if fid == -1
    error('MSFEIT_F2_2:Report', ...
        'Cannot create F2_mesh.md.');
end

fprintf(fid,'# MSF-EIT F2-2 Mesh Report\n\n');

fprintf(fid,'## Result\n\n');

fprintf(fid,'- Production readiness: **%s**.\n', ...
    status{1+production_pass});

fprintf(fid,'- MATLAB: %s.\n',version);

fprintf(fid,'- EIDORS: %s.\n', ...
    char(string(eidors_obj('eidors_version'))));

fprintf(fid,'- Netgen production maxh: %.12g.\n',maxh);

fprintf(fid,'- Netgen refined maxh: %.12g.\n\n', ...
    maxh/CFG.REFINE_FACTOR);

fprintf(fid,'## Mesh geometry\n\n');

fprintf(fid,'| Metric | Production | Refined |\n');
fprintf(fid,'|---|---:|---:|\n');

fprintf(fid,'| Nodes | %d | %d |\n', ...
    geo(1).num_nodes,geo(2).num_nodes);

fprintf(fid,'| Elements | %d | %d |\n', ...
    geo(1).num_elems,geo(2).num_elems);

fprintf(fid,'| Unique boundary nodes | %d | %d |\n', ...
    geo(1).num_boundary,geo(2).num_boundary);

fprintf(fid,'| Boundary edges | %d | %d |\n', ...
    geo(1).num_boundary_edges,geo(2).num_boundary_edges);

fprintf(fid,'| Minimum element edge scale | %.12g | %.12g |\n', ...
    geo(1).h_min,geo(2).h_min);

fprintf(fid,'| Maximum element edge scale | %.12g | %.12g |\n\n', ...
    geo(1).h_max,geo(2).h_max);

fprintf(fid,'## Boundary diagnostics\n\n');

fprintf(fid,'- Method: find_boundary(fmdl.elems).\n');

fprintf(fid,'- Unique boundary IDs: unique(boundary_edges(:)).\n');

fprintf(fid,'- Input contour points: %d.\n',CFG.N_BOUNDARY);

fprintf(fid,'- Production net increase: %+d nodes.\n', ...
    geo(1).net_boundary_increase);

fprintf(fid,'- Expected chord sagitta: %.12g.\n\n', ...
    sagitta_expected);

fprintf(fid,'| Diagnostic | Production | Refined |\n');
fprintf(fid,'|---|---:|---:|\n');

fprintf(fid,'| Minimum angular gap (deg) | %.12g | %.12g |\n', ...
    geo(1).gap_min_deg,geo(2).gap_min_deg);

fprintf(fid,'| Median angular gap (deg) | %.12g | %.12g |\n', ...
    geo(1).gap_median_deg,geo(2).gap_median_deg);

fprintf(fid,'| Maximum angular gap (deg) | %.12g | %.12g |\n', ...
    geo(1).gap_max_deg,geo(2).gap_max_deg);

fprintf(fid,'| Gaps below 0.2 deg | %d | %d |\n', ...
    geo(1).n_gap_below_0p2_deg, ...
    geo(2).n_gap_below_0p2_deg);

fprintf(fid,'| Radius error before projection | %.12g | %.12g |\n', ...
    geo(1).radius_before,geo(2).radius_before);

fprintf(fid,'| Radius error after projection | %.12g | %.12g |\n', ...
    geo(1).radius_after,geo(2).radius_after);

fprintf(fid,'| Minimum area before | %.12g | %.12g |\n', ...
    geo(1).area_min_before,geo(2).area_min_before);

fprintf(fid,'| Minimum area after | %.12g | %.12g |\n', ...
    geo(1).area_min_after,geo(2).area_min_after);

fprintf(fid,'| Minimum-area after/before ratio | %.12g | %.12g |\n', ...
    geo(1).ratio_min_area,geo(2).ratio_min_area);

fprintf(fid,'| Minimum per-element area ratio | %.12g | %.12g |\n', ...
    geo(1).ratio_element_min,geo(2).ratio_element_min);

fprintf(fid,'| Signed areas valid | %d | %d |\n\n', ...
    geo(1).pass_area,geo(2).pass_area);

fprintf(fid,'## Quyết định kỹ thuật tự xử lý\n\n');

fprintf(fid,['- Phenomenon: Netgen inserts boundary nodes ', ...
    'along polygonal approximations of the circle.\n']);

fprintf(fid,['- Cause: a straight contour chord has inward sagitta ', ...
    'R*(1-cos(pi/N_BOUNDARY)).\n']);

fprintf(fid,'- Calculated sagitta: %.12g.\n', ...
    sagitta_expected);

fprintf(fid,['- Director-approved correction: project every ', ...
    'boundary node to radius R without moving interior nodes.\n']);

fprintf(fid,['- The same correction was applied to ', ...
    'maxh and maxh/2 meshes.\n']);

fprintf(fid,['- Radius limit after projection: ', ...
    '< %.12g.\n'],radius_limit);

fprintf(fid,['- Signed-area and element-orientation ', ...
    'checks were performed after projection.\n\n']);

fprintf(fid,'## Electrode node counts\n\n');

fprintf(fid,'- Nominal width: %.12g.\n',w_nom);

fprintf(fid,'- Nominal z0: %.12g.\n',z0);

fprintf(fid,'- Nominal min/max nodes: %d / %d.\n', ...
    nominal_min,nominal_max);

fprintf(fid,'- Narrow min/max nodes: %d / %d.\n\n', ...
    narrow_min,narrow_max);

fprintf(fid,'| Electrode | Nominal nodes | 0.8 width nodes | Actual width fraction |\n');
fprintf(fid,'|---:|---:|---:|---:|\n');

for e = 1:CFG.N_ELEC

    fprintf(fid,'| %d | %d | %d | %.8f |\n', ...
        e,node_counts_nom(e),node_counts_narrow(e), ...
        width_frac_actual(e));

end

fprintf(fid,'\n## Scientific run-checks\n\n');

fprintf(fid,'| Check | Actual | Expected | PASS |\n');
fprintf(fid,'|---|---:|---:|---:|\n');

fprintf(fid,'| (a) Point FEM vs j2c2 L2 | %.12g | < %.12g | %d |\n', ...
    rel_a,CFG.HARD_REL_L2_LIMIT,pass_a);

fprintf(fid,'| (b) CEM convergence L2 | %.12g | < %.12g | %d |\n\n', ...
    rel_b,CFG.HARD_REL_L2_LIMIT,pass_b);

fprintf(fid,'## CEM versus j2c2 (report only)\n\n');

fprintf(fid,'- Homogeneous relative L2: %.12g.\n', ...
    rel_hom_cem_j2c2);

fprintf(fid,'- Inclusion delta-v relative L2: %.12g.\n', ...
    rel_dv);

fprintf(fid,'- Inclusion delta-v Pearson r: %.12g.\n\n', ...
    corr_dv);

fprintf(fid,'## Electrode perturbations\n\n');

fprintf(fid,'- Electrode 1 shift +2 deg: %.12g.\n', ...
    shift_norm);

fprintf(fid,'- Electrode 1 z_contact x2: %.12g.\n\n', ...
    z_norm);

fprintf(fid,'## Timing\n\n');

fprintf(fid,'- Production Netgen: %.3f s.\n',t_mesh);
fprintf(fid,'- Refined Netgen: %.3f s.\n',t_refined_mesh);
fprintf(fid,'- Point FEM solve: %.3f s.\n',t_point);
fprintf(fid,'- Nominal CEM solve: %.3f s.\n\n',t_cem);

fprintf(fid,'## Diagnostic errors\n\n');

if isempty(diagnostic_errors)

    fprintf(fid,'- None.\n\n');

else

    for k = 1:numel(diagnostic_errors)

        fprintf(fid,'- %s\n',diagnostic_errors{k});

    end

    fprintf(fid,'\n');

end

if production_pass

    fprintf(fid,'## Figures\n\n');

    fprintf(fid,'![Fine mesh](F2_mesh.png)\n\n');

    fprintf(fid,'![Electrode 1](F2_electrode_zoom.png)\n');

else

    fprintf(fid,['**Diagnostic FAIL: production mesh was ', ...
        'not saved. Review all failures before proceeding.**\n']);

end

fclose(fid);

delete(restore_dir);

%% Final result

fprintf('\n========================================\n');

if production_pass

    fprintf('F2-2: PASS\n');
    fprintf('(a): %.12g | expected < %.12g | PASS\n', ...
        rel_a,CFG.HARD_REL_L2_LIMIT);

    fprintf('(b): %.12g | expected < %.12g | PASS\n', ...
        rel_b,CFG.HARD_REL_L2_LIMIT);

    fprintf('Saved: ref/f2_fine_mesh.mat\n');
    fprintf('Saved: reports/F2_mesh.md\n');

else

    fprintf('F2-2: DIAGNOSTIC FAIL\n');
    fprintf('(a): %.12g | expected < %.12g | %s\n', ...
        rel_a,CFG.HARD_REL_L2_LIMIT,status{1+pass_a});

    fprintf('(b): %.12g | expected < %.12g | %s\n', ...
        rel_b,CFG.HARD_REL_L2_LIMIT,status{1+pass_b});

    fprintf('Diagnostic report: reports/F2_mesh.md\n');
    fprintf('Production mesh: NOT SAVED\n');

end

fprintf('========================================\n');

if ~production_pass

    error('MSFEIT_F2_2:AggregatedFailure', ...
        'F2-2 diagnostic FAIL. See reports/F2_mesh.md.');

end

end
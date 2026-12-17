function S = gen_F2_sample(p, CFG, REF)
%GEN_F2_SAMPLE Generate one paired, noiseless synthetic F2 EIT sample.
%
% Geometry is normalized to tank radius R = 1.
% Forward FEM uses the approved, fixed F2-2 mesh.
% GN reconstruction uses the unchanged F1 j2c2 inverse model.
%
% Numerical geometry decisions:
% 1. Curved shape contours use IMG_HW*L64_SUPERSAMPLE points.
% 2. Clearance tests include a conservative curve-approximation bound.
% 3. Polygon vertices are preserved in metadata for reproducibility.
% No scientific CFG parameter or threshold is modified.

total_clock = tic;

if ~isscalar(p) || ~isfinite(p) || ...
        p < 1 || p ~= floor(p) || p > CFG.N_TOTAL
    error('MSFEIT:F2_3:Index', ...
        'p must be an integer between 1 and N_TOTAL.');
end

if ~any(strcmp(CFG.VARIANT, {'main','noelec','nobone'}))
    error('MSFEIT:F2_3:Variant', ...
        'VARIANT must be main, noelec, or nobone.');
end

rng(CFG.BASE_SEED + p*1009, 'twister');

n_elec = CFG.N_ELEC;
max_inc = numel(CFG.P_N_INC);
contour_n = CFG.IMG_HW * CFG.L64_SUPERSAMPLE;

n_geom_retry = 0;
scene_ok = false;

%% 1-4. Draw bone, background, inclusion geometries, and positions

for scene_try = 1:CFG.MAX_SCENE_TRIES

    % 1. Bone: draw all parameters even if bone is absent.
    bone.present = rand < CFG.P_BONE;

    bone.r = CFG.BONE_R_MIN + ...
        (CFG.BONE_R_MAX-CFG.BONE_R_MIN)*rand;

    bone_rho = CFG.BONE_CENTRE_MAX*rand;
    bone_phi = 2*pi*rand;

    bone.cx = bone_rho*cos(bone_phi);
    bone.cy = bone_rho*sin(bone_phi);

    bone.sigma = local_logu( ...
        CFG.BONE_SIGMA_MIN, CFG.BONE_SIGMA_MAX);

    % 2. Global background conductivity drift.
    g = CFG.G_MIN + (CFG.G_MAX-CFG.G_MIN)*rand;

    % 3. Inclusion count and shapes.
    u = rand;
    n_inc = find(u <= cumsum(CFG.P_N_INC), 1, 'first');

    if isempty(n_inc)
        n_inc = max_inc;
    end

    shapes = repmat(struct( ...
        'shape','', ...
        'r_eq',NaN, ...
        'aspect',NaN, ...
        'rot',NaN, ...
        'vx',[], ...
        'vy',[], ...
        'r_bound',NaN, ...
        'arc_err',NaN, ...
        'cx',NaN, ...
        'cy',NaN), 1, n_inc);

    for i = 1:n_inc

        u_shape = rand;
        r_eq = local_logu(CFG.INC_R_MIN,CFG.INC_R_MAX);

        if u_shape < CFG.P_CIRCLE

            name = 'circle';
            aspect = NaN;
            rot = NaN;

            t = (0:contour_n-1)'*(2*pi/contour_n);

            vx = r_eq*cos(t);
            vy = r_eq*sin(t);

            arc_err = r_eq*(2*pi/contour_n)^2/8;

        elseif u_shape < CFG.P_CIRCLE + CFG.P_ELLIPSE

            name = 'ellipse';

            aspect = CFG.ELLIPSE_ASPECT_MIN + ...
                (CFG.ELLIPSE_ASPECT_MAX - ...
                CFG.ELLIPSE_ASPECT_MIN)*rand;

            rot = 2*pi*rand;

            a = r_eq*sqrt(aspect);
            b = r_eq/sqrt(aspect);

            t = (0:contour_n-1)'*(2*pi/contour_n);

            vx = a*cos(t)*cos(rot) - ...
                 b*sin(t)*sin(rot);

            vy = a*cos(t)*sin(rot) + ...
                 b*sin(t)*cos(rot);

            arc_err = a*(2*pi/contour_n)^2/8;

        else

            name = 'polygon';
            aspect = NaN;

            n_vertices = randi( ...
                [CFG.POLY_NV_MIN, CFG.POLY_NV_MAX]);

            rot = 2*pi*rand;

            t = rot + ...
                (0:n_vertices-1)'*(2*pi/n_vertices);

            radii = 1 + CFG.POLY_RADIAL_JITTER* ...
                (2*rand(n_vertices,1)-1);

            vx = radii.*cos(t);
            vy = radii.*sin(t);

            % Exact polygon area equals pi*r_eq^2.
            scale = sqrt(pi*r_eq^2/polyarea(vx,vy));

            vx = vx*scale;
            vy = vy*scale;

            arc_err = 0;

        end

        shapes(i).shape = name;
        shapes(i).r_eq = r_eq;
        shapes(i).aspect = aspect;
        shapes(i).rot = rot;

        shapes(i).vx = vx;
        shapes(i).vy = vy;

        shapes(i).r_bound = max(hypot(vx,vy));
        shapes(i).arc_err = arc_err;

    end

    % 4. Position sampling with geometric rejection.
    if bone.present

        t = (0:contour_n-1)'*(2*pi/contour_n);

        bone_outline = struct( ...
            'vx',bone.cx + bone.r*cos(t), ...
            'vy',bone.cy + bone.r*sin(t), ...
            'arc_err',bone.r*(2*pi/contour_n)^2/8, ...
            'cx',bone.cx, ...
            'cy',bone.cy, ...
            'r_bound',bone.r);

    end

    n_placed = 0;

    for i = 1:n_inc

        placement_ok = false;

        for trial = 1:CFG.MAX_POSITION_TRIES

            if rand < CFG.P_ANNULUS

                rho = CFG.ANNULUS_R_MIN + ...
                    (CFG.ANNULUS_R_MAX - ...
                    CFG.ANNULUS_R_MIN)*rand;

            else

                rho = CFG.AREA_R_MAX*sqrt(rand);

            end

            phi = 2*pi*rand;

            cx = rho*cos(phi);
            cy = rho*sin(phi);

            candidate = shapes(i);

            candidate.cx = cx;
            candidate.cy = cy;

            candidate.vx = shapes(i).vx + cx;
            candidate.vy = shapes(i).vy + cy;

            % Entire geometry must lie within radius 0.95.
            radial_max = max(hypot( ...
                candidate.vx,candidate.vy));

            if radial_max + candidate.arc_err > ...
                    CFG.DOMAIN_R_MAX

                n_geom_retry = n_geom_retry+1;
                continue

            end

            clearance_pass = true;

            for j = 1:n_placed

                if ~local_clearance_ok( ...
                        candidate, shapes(j), ...
                        CFG.MIN_SHAPE_GAP)

                    clearance_pass = false;
                    break

                end

            end

            if clearance_pass && bone.present

                clearance_pass = local_clearance_ok( ...
                    candidate,bone_outline, ...
                    CFG.MIN_SHAPE_GAP);

            end

            if clearance_pass

                shapes(i) = candidate;

                n_placed = n_placed+1;
                placement_ok = true;

                break

            end

            n_geom_retry = n_geom_retry+1;

        end

        if ~placement_ok
            break
        end

    end

    if n_placed == n_inc

        scene_ok = true;
        break

    end

    n_geom_retry = n_geom_retry+1;

end

if ~scene_ok

    error('MSFEIT:F2_3:Placement', ...
        'Cannot place inclusions after %d scene trials.', ...
        CFG.MAX_SCENE_TRIES);

end

%% 5. Draw conductivity contrast and dispersion

contrast = NaN(1,n_inc);
dispersion = NaN(1,n_inc);

for i = 1:n_inc

    contrast(i) = local_logu( ...
        CFG.CONTRAST_MIN,CFG.CONTRAST_MAX);

    if rand < CFG.P_K_ONE

        dispersion(i) = 1;

    else

        dispersion(i) = local_logu( ...
            CFG.DISPERSION_MIN,CFG.DISPERSION_MAX);

    end

end

%% 6. Draw electrode placement and width errors

dtheta_deg = CFG.ELEC_SHIFT_MAX_DEG* ...
    (2*rand(n_elec,1)-1);

wfac = CFG.WIDTH_FACTOR_MIN + ...
    (CFG.WIDTH_FACTOR_MAX-CFG.WIDTH_FACTOR_MIN)* ...
    rand(n_elec,1);

%% 7. Draw reference and object contact impedances

w_nom = CFG.ELEC_WIDTH_FRAC*2*pi*CFG.TANK_RAD;

z0 = CFG.CEM_Z_FACTOR* ...
    CFG.BACKGROUND_SIGMA_MODEL*w_nom;

z_ref = z0*exp( ...
    log(CFG.Z_REF_MULT_MIN) + ...
    log(CFG.Z_REF_MULT_MAX/CFG.Z_REF_MULT_MIN)* ...
    rand(n_elec,1));

z_obj = z_ref.*( ...
    CFG.Z_OBJ_MULT_MIN + ...
    (CFG.Z_OBJ_MULT_MAX-CFG.Z_OBJ_MULT_MIN)* ...
    rand(n_elec,1));

%% Apply variants only after all random quantities have been drawn

if strcmp(CFG.VARIANT,'noelec')

    dtheta_deg(:) = 0;
    wfac(:) = 1;

    z_ref(:) = z0;
    z_obj(:) = z0;

elseif strcmp(CFG.VARIANT,'nobone')

    bone.present = false;

end

%% Diagnostic overrides: CFG.TEST

if ~isempty(CFG.TEST)

    if isfield(CFG.TEST,'bone_present')

        bone.present = logical(CFG.TEST.bone_present);

    end

    if isfield(CFG.TEST,'elec_nominal') && ...
            CFG.TEST.elec_nominal

        dtheta_deg(:) = 0;
        wfac(:) = 1;

        z_ref(:) = z0;
        z_obj(:) = z0;

    end

    if isfield(CFG.TEST,'inc')

        prescribed = CFG.TEST.inc;
        n_inc = numel(prescribed);

        if n_inc > max_inc

            error('MSFEIT:F2_3:TestCount', ...
                'TEST.inc exceeds the maximum inclusion count.');

        end

        shapes = repmat(struct( ...
            'shape','', ...
            'r_eq',NaN, ...
            'aspect',NaN, ...
            'rot',NaN, ...
            'vx',[], ...
            'vy',[], ...
            'r_bound',NaN, ...
            'arc_err',NaN, ...
            'cx',NaN, ...
            'cy',NaN),1,n_inc);

        contrast = NaN(1,n_inc);
        dispersion = NaN(1,n_inc);

        t = (0:contour_n-1)'*(2*pi/contour_n);

        for i = 1:n_inc

            q = prescribed(i);

            if ~strcmp(q.shape,'circle')

                error('MSFEIT:F2_3:TestShape', ...
                    'The prescribed TEST.inc must contain circles.');

            end

            shapes(i).shape = 'circle';
            shapes(i).r_eq = q.r_eq;

            shapes(i).cx = q.cx;
            shapes(i).cy = q.cy;

            shapes(i).vx = q.cx + q.r_eq*cos(t);
            shapes(i).vy = q.cy + q.r_eq*sin(t);

            shapes(i).r_bound = q.r_eq;

            shapes(i).arc_err = ...
                q.r_eq*(2*pi/contour_n)^2/8;

            contrast(i) = q.c;
            dispersion(i) = q.k;

        end

    end

end

%% Assign element conductivities on the fixed forward mesh

centres = interp_mesh(REF.fmdl_base);
centres = centres(:,1:2)/CFG.TANK_RAD;

sigma_ref = CFG.BACKGROUND_SIGMA_MODEL* ...
    ones(size(centres,1),1);

sigma_obj = g*ones(size(centres,1),1);

if bone.present

    bone_mask = hypot( ...
        centres(:,1)-bone.cx, ...
        centres(:,2)-bone.cy) <= bone.r;

    sigma_ref(bone_mask) = bone.sigma;
    sigma_obj(bone_mask) = bone.sigma;

end

for i = 1:n_inc

    mask = local_inside_shape( ...
        centres(:,1),centres(:,2),shapes(i));

    sigma_ref(mask) = contrast(i);

    sigma_obj(mask) = ...
        contrast(i)*g*dispersion(i);

end

%% Two-frame CEM forward solves

theta_nom = REF.j2c2_info.elec_angle_rad(:);

theta = theta_nom + deg2rad(dtheta_deg);
width = w_nom*wfac;

fmdl_ref = f2_set_electrodes( ...
    REF.fmdl_base,theta,width,z_ref);

fmdl_obj = f2_set_electrodes( ...
    REF.fmdl_base,theta,width,z_obj);

fwd_clock = tic;

data_ref = fwd_solve( ...
    mk_image(fmdl_ref,sigma_ref));

data_obj = fwd_solve( ...
    mk_image(fmdl_obj,sigma_obj));

t_fwd_s = toc(fwd_clock);

v_ref = double(data_ref.meas(:));
v_obj = double(data_obj.meas(:));

v_raw = v_obj-v_ref;

%% GN on unchanged F1 point-electrode j2c2

gn_img = inv_solve( ...
    REF.inv_tpl,v_ref,v_obj);

gn_img.calc_colours.npoints = CFG.IMG_HW;
gn_img.calc_slices.filter = ones(3)/9;

gn_hpf = double(squeeze(calc_slices(gn_img)));

%% Analytic rasterization: L64

pixel_x = REF.j2c2_info.pixel_x;
pixel_y = REF.j2c2_info.pixel_y;

disk64 = logical(REF.j2c2_info.disk_mask);

dx = median(diff(pixel_x(1,:)));
dy = median(-diff(pixel_y(:,1)));

L64_raw = zeros(CFG.IMG_HW,CFG.IMG_HW);

for u = 1:CFG.L64_SUPERSAMPLE

    for v = 1:CFG.L64_SUPERSAMPLE

        xq = pixel_x + ...
            ((v-0.5)/CFG.L64_SUPERSAMPLE-0.5)*dx;

        yq = pixel_y - ...
            ((u-0.5)/CFG.L64_SUPERSAMPLE-0.5)*dy;

        L64_raw = L64_raw + local_label_at( ...
            xq,yq,shapes,dispersion,g,bone);

    end

end

L64_raw = L64_raw/CFG.L64_SUPERSAMPLE^2;

% NaN-aware 3x3 local mean, retaining the exact F1 disk mask.
kernel = ones(3);

sum_L = conv2( ...
    L64_raw.*double(disk64),kernel,'same');

n_valid = conv2( ...
    double(disk64),kernel,'same');

L64 = sum_L./n_valid;
L64(~disk64) = NaN;

%% Analytic rasterization: L256, no filtering

dx256 = dx*CFG.IMG_HW/CFG.HR_HW;
dy256 = dy*CFG.IMG_HW/CFG.HR_HW;

x_left = pixel_x(1,1)-dx/2;
y_top = pixel_y(1,1)+dy/2;

x256 = x_left + ...
    ((1:CFG.HR_HW)-0.5)*dx256;

y256 = y_top - ...
    ((1:CFG.HR_HW)-0.5)*dy256;

[xx,yy] = meshgrid(x256,y256);

L256_double = zeros(CFG.HR_HW,CFG.HR_HW);

for u = 1:CFG.L256_SUPERSAMPLE

    for v = 1:CFG.L256_SUPERSAMPLE

        xq = xx + ...
            ((v-0.5)/CFG.L256_SUPERSAMPLE-0.5)*dx256;

        yq = yy - ...
            ((u-0.5)/CFG.L256_SUPERSAMPLE-0.5)*dy256;

        L256_double = L256_double + local_label_at( ...
            xq,yq,shapes,dispersion,g,bone);

    end

end

L256_double = ...
    L256_double/CFG.L256_SUPERSAMPLE^2;

disk256 = xx.^2+yy.^2 <= 1;

L256_double(~disk256) = NaN;

L256 = single(L256_double);

%% id64: categorical label at each pixel centre

id64 = zeros(CFG.IMG_HW,CFG.IMG_HW,'uint8');

if bone.present

    bone_pixel_mask = hypot( ...
        pixel_x-bone.cx,pixel_y-bone.cy) <= bone.r;

    id64(bone_pixel_mask) = uint8(9);

end

for i = 1:n_inc

    mask = local_inside_shape( ...
        pixel_x,pixel_y,shapes(i));

    id64(mask) = uint8(i);

end

id64(~disk64) = uint8(0);

%% Fixed-length inclusion metadata

inc = struct( ...
    'n',n_inc, ...
    'shape',{repmat({''},1,max_inc)}, ...
    'r_eq',NaN(1,max_inc), ...
    'cx',NaN(1,max_inc), ...
    'cy',NaN(1,max_inc), ...
    'aspect',NaN(1,max_inc), ...
    'rot',NaN(1,max_inc), ...
    'c',NaN(1,max_inc), ...
    'k',NaN(1,max_inc), ...
    'L_value',NaN(1,max_inc), ...
    'area_frac',NaN(1,max_inc), ...
    'vertices',{cell(1,max_inc)});

for i = 1:n_inc

    inc.shape{i} = shapes(i).shape;

    inc.r_eq(i) = shapes(i).r_eq;
    inc.cx(i) = shapes(i).cx;
    inc.cy(i) = shapes(i).cy;

    inc.aspect(i) = shapes(i).aspect;
    inc.rot(i) = shapes(i).rot;

    inc.c(i) = contrast(i);
    inc.k(i) = dispersion(i);

    inc.L_value(i) = g*(dispersion(i)-1);

    inc.area_frac(i) = shapes(i).r_eq^2;

    if strcmp(shapes(i).shape,'polygon')

        inc.vertices{i} = ...
            [shapes(i).vx,shapes(i).vy];

    end

end

%% Split metadata

remainder = mod(p,10);

if remainder <= 7

    split = 'train';

elseif remainder == 8

    split = 'val';

else

    split = 'test';

end

%% Final sample

elec = struct( ...
    'dtheta_deg',dtheta_deg, ...
    'wfac',wfac, ...
    'z_ref',z_ref, ...
    'z_obj',z_obj, ...
    'z0',z0);

qc = struct( ...
    'rms_vref',sqrt(mean(v_ref.^2)), ...
    'rms_vraw',sqrt(mean(v_raw.^2)), ...
    't_fwd_s',t_fwd_s, ...
    't_total_s',toc(total_clock), ...
    'n_geom_retry',n_geom_retry);

S = struct( ...
    'v_ref',v_ref, ...
    'v_obj',v_obj, ...
    'v_raw',v_raw, ...
    'L64',L64, ...
    'L256',L256, ...
    'id64',id64, ...
    'gn_hpf',gn_hpf, ...
    'p',p, ...
    'split',split, ...
    'variant',CFG.VARIANT, ...
    'run_name',CFG.RUN_NAME, ...
    'bone',bone, ...
    'g',g, ...
    'inc',inc, ...
    'elec',elec, ...
    'qc',qc, ...
    'cfg_text',jsonencode(orderfields(CFG)));

end

%% Local helper: log-uniform sample

function value = local_logu(lo,hi)

value = exp(log(lo)+(log(hi)-log(lo))*rand);

end

%% Local helper: analytic inclusion membership

function inside = local_inside_shape(x,y,sh)

dx = x-sh.cx;
dy = y-sh.cy;

switch sh.shape

    case 'circle'

        inside = dx.^2+dy.^2 <= sh.r_eq^2;

    case 'ellipse'

        xr = cos(sh.rot)*dx + sin(sh.rot)*dy;
        yr =-sin(sh.rot)*dx + cos(sh.rot)*dy;

        a = sh.r_eq*sqrt(sh.aspect);
        b = sh.r_eq/sqrt(sh.aspect);

        inside = (xr/a).^2+(yr/b).^2 <= 1;

    case 'polygon'

        inside = inpolygon( ...
            x,y,sh.vx,sh.vy);

    otherwise

        error('MSFEIT:F2_3:Shape', ...
            'Unknown inclusion shape.');

end

end

%% Local helper: analytic dispersion label

function L = local_label_at(x,y,shapes,k,g,bone)

L = zeros(size(x));

if bone.present

    bone_mask = hypot( ...
        x-bone.cx,y-bone.cy) <= bone.r;

    L(bone_mask) = 1-g;

end

for i = 1:numel(shapes)

    mask = local_inside_shape( ...
        x,y,shapes(i));

    L(mask) = g*(k(i)-1);

end

end

%% Local helper: conservative contour clearance

function pass = local_clearance_ok(a,b,gap)

% Bounding discs provide an exact early acceptance.
centre_distance = hypot(a.cx-b.cx,a.cy-b.cy);

if centre_distance >= ...
        a.r_bound+b.r_bound+gap+ ...
        a.arc_err+b.arc_err

    pass = true;
    return

end

ax = a.vx(:);
ay = a.vy(:);

bx = b.vx(:);
by = b.vy(:);

% Containment rejection.
if any(inpolygon(ax,ay,bx,by)) || ...
        any(inpolygon(bx,by,ax,ay))

    pass = false;
    return

end

ax1 = ax([2:end,1]);
ay1 = ay([2:end,1]);

bx1 = bx([2:end,1]);
by1 = by([2:end,1]);

avx = ax1-ax;
avy = ay1-ay;

bvx = bx1-bx;
bvy = by1-by;

% Segment crossing without relying on enclosed vertices.
c1 = avx.*(by'-ay) - ...
     avy.*(bx'-ax);

c2 = avx.*(by1'-ay) - ...
     avy.*(bx1'-ax);

d1 = bvx'.*(ay-by') - ...
     bvy'.*(ax-bx');

d2 = bvx'.*(ay1-by') - ...
     bvy'.*(ax1-bx');

if any((c1.*c2 <= 0) & ...
       (d1.*d2 <= 0),'all')

    pass = false;
    return

end

% Distance from every vertex of A to each segment of B.
t = ((ax-bx').*bvx' + ...
     (ay-by').*bvy') ./ ...
     (bvx'.^2+bvy'.^2);

t = max(0,min(1,t));

dist1 = min(hypot( ...
    ax-(bx'+t.*bvx'), ...
    ay-(by'+t.*bvy')),[],'all');

% Distance from every vertex of B to each segment of A.
t = ((bx-ax').*avx' + ...
     (by-ay').*avy') ./ ...
     (avx'.^2+avy'.^2);

t = max(0,min(1,t));

dist2 = min(hypot( ...
    bx-(ax'+t.*avx'), ...
    by-(ay'+t.*avy')),[],'all');

% Conservative interpolation-error allowance.
actual_lower_bound = ...
    min(dist1,dist2)-a.arc_err-b.arc_err;

pass = actual_lower_bound >= gap;

end
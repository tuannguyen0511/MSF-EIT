function fmdl = f2_set_electrodes(fmdl_base, theta_c, width, zc)
%F2_SET_ELECTRODES Assign 16 CEM electrodes to a fixed 2-D circular mesh.
%
% theta_c(e): Geometric angle in radians, measured by atan2(y,x).
%             Positive dtheta moves counterclockwise.
%             Example: electrode 1, 90 deg + 2 deg = 92 deg.
%             This sign does not depend on clockwise electrode numbering.
%
% width(e):   Electrode ARC LENGTH, in the same units as tank_rad (14).
%             A boundary node belongs to electrode e when
%
%             abs(wrapToPi(theta_node-theta_c(e)))
%                 <= width(e)/(2*tank_rad).
%
%             atan2(sin(delta),cos(delta)) implements wrapToPi
%             using base MATLAB functions.
%
%             If width(e)==0, select exactly one nearest boundary node.
%             The zero-width case is for point-electrode run-check only.
%
% zc(e):      CEM contact impedance assigned to electrode e.
%
% The function does not regenerate the mesh or sample random variables.
% The input fmdl_base remains unchanged.

%% CFG -- fixed by Director, file 05
CFG.N_ELEC = 16;
CFG.TANK_RAD = 14;

%% Input vectors
theta_c = theta_c(:);
width = width(:);
zc = zc(:);

if numel(theta_c) ~= CFG.N_ELEC || ...
        numel(width) ~= CFG.N_ELEC || numel(zc) ~= CFG.N_ELEC

    error('MSFEIT_F2_2:InputSize', ...
        'theta_c, width and zc must each contain 16 entries.');

end

if any(~isfinite(theta_c)) || any(~isfinite(width)) || ...
        any(~isfinite(zc)) || any(width < 0) || any(zc <= 0)

    error('MSFEIT_F2_2:InputValues', ...
        'Angles must be finite; widths nonnegative; zc positive.');

end

%% Identify boundary nodes from the triangular mesh
boundary_edges = find_boundary(fmdl_base.elems);

boundary_nodes = unique(boundary_edges(:));

xy = fmdl_base.nodes(boundary_nodes,1:2);

theta_node = atan2(xy(:,2),xy(:,1));

%% Prepare a copy of the forward model
fmdl = fmdl_base;

fmdl.electrode = repmat( ...
    struct('nodes',[],'z_contact',[]), ...
    1,CFG.N_ELEC);

node_owner = zeros(size(fmdl_base.nodes,1),1);

%% Assign electrodes
for e = 1:CFG.N_ELEC

    % Signed angular difference in [-pi,pi].
    delta = atan2( ...
        sin(theta_node-theta_c(e)), ...
        cos(theta_node-theta_c(e)));

    if width(e) == 0

        % Point-electrode case: exactly one nearest boundary node.
        [~,idx] = min(abs(delta));

        ids = boundary_nodes(idx);

    else

        % CEM case: physical arc length converted to angular half-width.
        ids = boundary_nodes( ...
            abs(delta) <= width(e)/(2*CFG.TANK_RAD));

    end

    %% Empty-electrode check
    if isempty(ids)

        error('MSFEIT_F2_2:EmptyElectrode', ...
            'Electrode %d selects 0 boundary nodes; width=%.12g.', ...
            e,width(e));

    end

    %% Prevent any boundary node from belonging to two electrodes
    conflicting = ids(node_owner(ids) ~= 0);

    if ~isempty(conflicting)

        error('MSFEIT_F2_2:Overlap', ...
            'Electrode %d overlaps an earlier electrode at %d nodes.', ...
            e,numel(conflicting));

    end

    %% Store CEM electrode definition
    fmdl.electrode(e).nodes = ids(:)';

    fmdl.electrode(e).z_contact = zc(e);

    node_owner(ids) = e;

end

end
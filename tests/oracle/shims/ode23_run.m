function [t, y, te, ye, ie] = ode23_run(rhs, tspan, y0, optcell, p, ev)
% Solve a named test problem with MATLAB ode23 and return [t, y, te, ye, ie].
% Used by tests/oracle/test_ode23.py to compare solutions and event points
% within a tolerance (no solver internals are recorded).
% ev: '' (no events), 'level' (y(p.ec) - p.el), 'step' (double(y(p.ec) > p.el),
% piecewise constant), 'voxel' (nearest-voxel index, 0 outside the mask, like
% PROTEUS exitVesselFcn). p.eterm, p.edir: isterminal, direction.
switch rhs
    case 'decay',  f = @(t,y) -p.lam(:).*y;
    case 'rot',    f = @(t,y) [-p.w*y(2); p.w*y(1)];
    case 'vdp',    f = @(t,y) [y(2); p.mu*(1-y(1)^2)*y(2)-y(1)];
    case 'scales', f = @(t,y) [-1e3*(y(1)-cos(t)); 1e-6*y(1)-0.1*y(2); y(1)*y(2)*1e4];
    case 'const',  f = @(t,y) p.v(:);
    case 'voxel',  f = @(t,y) voxel_velocity(y, p);
    otherwise, error('ode23_run:rhs', 'unknown rhs %s', rhs);
end
opts = odeset(optcell{:});
switch ev
    case '',      % none
    case 'level', opts = odeset(opts, 'Events', @(t,y) level_event(y, p));
    case 'step',  opts = odeset(opts, 'Events', @(t,y) step_event(y, p));
    case 'voxel', opts = odeset(opts, 'Events', @(t,y) voxel_event(y, p));
    otherwise, error('ode23_run:ev', 'unknown event %s', ev);
end
te = []; ye = []; ie = [];
if isempty(ev)
    [t, y] = ode23(f, tspan, y0, opts);
else
    [t, y, te, ye, ie] = ode23(f, tspan, y0, opts);
end
if isempty(te), te = zeros(0,1); ye = zeros(0, numel(y0)); ie = zeros(0,1); end
end

function [v, term, dir] = level_event(y, p)
v = y(p.ec(:)) - p.el(:); term = p.eterm(:); dir = p.edir(:);
end

function [v, term, dir] = step_event(y, p)
v = double(y(p.ec(:)) > p.el(:)); term = p.eterm(:); dir = p.edir(:);
end

function ind = voxel_index(y, p)
% Linear index of the nearest voxel, 0 outside the grid.
i = round((y(:) - p.x0(:)) ./ p.dx(:)) + 1;
n = p.n(:);
if any(i < 1 | i > n), ind = 0; return; end
ind = i(1) + n(1)*(i(2)-1) + n(1)*n(2)*(i(3)-1);
end

function v = voxel_velocity(y, p)
ind = voxel_index(y, p);
if ind == 0 || p.mask(ind) == 0, v = zeros(3,1); return; end
v = [p.vx(ind); p.vy(ind); p.vz(ind)];
end

function [v, term, dir] = voxel_event(y, p)
ind = voxel_index(y, p);
if ind == 0, m = 0; else, m = p.mask(ind) * ind; end
v = [m; m; m]; term = [1; 1; 1]; dir = [0; 0; 0];
end

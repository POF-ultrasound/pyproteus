% B-336: monopole_delay.py with MATLAB only: k-Wave's own solver (no binary) against PROTEUS's
% run_simulation_homogeneous. Needs KWAVE_MATLAB_PATH and PYPROTEUS_ORACLE. About 1 min.
addpath(getenv('KWAVE_MATLAB_PATH'));
addpath(fullfile(getenv('PYPROTEUS_ORACLE'), 'acoustic-module'));
dx = 1540/2.5e6/8; dt = 14.6666667e-9; pml = 12; N = [196 60 60]; src = [23 30 30];
rec = [62 101 140 179];
nt = floor(13e-3/1540/dt) + floor(1.6e-6/dt); t = (0:nt-1)*dt; t0 = 1e-6;
g = kWaveGrid(N(1), dx, N(2), dx, N(3), dx); g.dt = dt; g.Nt = nt;
ms = 1e-9*sin(2*pi*2.2e6*(t-t0)).*exp(-((t-t0)*2.2e6/1.1).^2);
G = struct('Nx', N(1), 'Ny', N(2), 'Nz', N(3), 'dx', dx, 'dy', dx, 'dz', dx);
med.sound_speed = 1540*ones(N); med.density = 1000*ones(N);
med.alpha_coeff = 0.75*ones(N); med.alpha_power = 1.5;
s = update_source(struct(), ms, 1, sub2ind(N, src(1), src(2), src(3)), G, med);
sen.mask = zeros(N); sen.mask(rec, 30, 30) = 1; sen.record = {'p'};
d = kspaceFirstOrder3D(g, med, s, sen, 'PMLInside', false, 'PMLSize', pml, 'PMLAlpha', 2, ...
    'DataCast', 'single', 'PlotSim', false);
k = double(d.p);
S.mass_source = ms; S.points = src*dx; Q.points = [rec' repmat([30 30], 4, 1)]*dx;
h = run_simulation_homogeneous(struct('gridded', false, 'DATA_CAST', 'off'), g, med, S, Q);
h = double(h.p);
f = [1.9 2.2 2.5]*1e6; q = zeros(1, 3);
for i = 1:4
    r = (rec(i)-src(1))*dx; w = abs(t-(r/1540+t0)) < 1.3e-6;
    for j = 1:3
        e = exp(-2i*pi*f(j)*t).';
        q(j) = -angle(((h(i,:).*w)*e)*conj((k(i,:).*w)*e))/(2*pi*f(j))*1e9;
    end
    fprintf('%.1f mm: hybrid late [ns] at 1.9/2.2/2.5 MHz %.1f/%.1f/%.1f\n', r*1e3, q);
end

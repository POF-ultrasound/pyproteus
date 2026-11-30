function [points, t_end, Tmax, end_velocity, points_start] = proteus_backprop( ...
    vtuStruct, Grid, N, velocityPercentile, stepTolerance, frameRate, numberOfFrames)
% Test shim: the serial branch of PROTEUS streamline-module/backpropagation.m (Nathan
% Blanken, MIT) as a function: no file dialog, plots or saving. Needs the private
% functions of streamline-module on the path.
Tmax = (numberOfFrames-1)/frameRate;
options.MaxStep = get_step_size(vtuStruct, velocityPercentile, stepTolerance);
options = odeset(options,'Events',@(t,y)exitVesselFcn(t,y,Grid));
vtuStruct.velocities = -vtuStruct.velocities;
odefun = @(t,y) transpose(get_velocity(transpose(y), Grid, vtuStruct.velocities));
points_start = zeros(N,3); points = zeros(N,3); end_velocity = zeros(N,3); t_end = zeros(N,1);
for k = 1:N
    startPosition = draw_start_position(1, vtuStruct);
    [t,positions] = ode23(odefun, [0 Tmax], startPosition(:), options);
    points_start(k,:) = startPosition(:);
    points(k,:) = positions(end,:);
    if length(t)>1
        v = positions(end,:) - positions(end-1,:);
        end_velocity(k,:) = v/(t(end) - t(end-1));
    end
    t_end(k) = t(end);
end
end

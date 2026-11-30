function [points, inletNormal] = proteus_filter_points(points, t_end, Tmax, end_velocity, ...
    vtuStruct, Grid, inletDiameter, proximityFactor, givenNormal)
% Test shim: PROTEUS streamline-module/filter_points.m (Nathan Blanken, MIT) as a function.
% givenNormal ([] = none) stands for vtuProperties.inletNormal. Warnings are suppressed.
V = mean(-end_velocity);
[~, normal_axis] = max(abs(V));
inletNormal = zeros(1,3);
inletNormal(normal_axis) = sign(V(normal_axis));
if ~isempty(givenNormal) && ~isequal(inletNormal,givenNormal)
    % overwritten
end
points = points(t_end<Tmax,:);
points = points + 1/2*vtuStruct.cellsize.*inletNormal;
vtuInd = get_vtu_indices(points,Grid);
points(vtuInd==0,:) = [];
maxDistance = inletDiameter*proximityFactor;
points = filter_points_proximity(points, maxDistance);
distance = vecnorm((points - mean(points)),2,2);
points(distance > 2*inletDiameter,:) = [];
[~, normal_axis] = min(std(points));
inletNormal = zeros(1,3);
inletNormal(normal_axis) = sign(V(normal_axis));
vtuInd = get_vtu_indices(points,Grid);
points(:,normal_axis) = vtuStruct.points(vtuInd,normal_axis);
inlet_coordinate = mode(points(:,normal_axis));
distance = abs(points(:,normal_axis) - inlet_coordinate);
points(distance>(vtuStruct.cellsize(normal_axis)/2),:) = [];
distance = vecnorm((points - mean(points)),2,2);
points(distance > inletDiameter,:) = [];
end

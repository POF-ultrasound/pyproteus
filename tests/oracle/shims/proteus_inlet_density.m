function inlet = proteus_inlet_density(points, vtuStruct, Grid, inletNormal, kernelSize, sigma)
% Test shim: PROTEUS streamline-module/get_probability_density.m (Nathan Blanken, MIT) as a
% function (no dialogs, figures or saving).
normal_axis = find(inletNormal);
[grid_points, density] = points_to_distribution(points, Grid, normal_axis);
density = smooth_distribution(density, kernelSize, sigma);
vtuIndGrid = get_vtu_indices(grid_points,Grid);
vesselMask = logical(reshape(vtuIndGrid, size(density)));
density = density.*vesselMask;
density = density/sum(density(:));
points     = grid_points(logical(vtuIndGrid),:);
density    = density(    logical(vtuIndGrid));
vtuIndGrid = vtuIndGrid( logical(vtuIndGrid));
points     = points( logical(vtuStruct.velocities(vtuIndGrid)),:);
density    = density(logical(vtuStruct.velocities(vtuIndGrid)));
points = points(logical(density),:);
density = density(logical(density));
density = density/sum(density(:));
cellsize = vtuStruct.cellsize;
cellsize(normal_axis) = 0;
inlet.cellsize = cellsize;
inlet.points   = points;
inlet.density  = density;
end

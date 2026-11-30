function y = subplus(x)
%SUBPLUS Test-only stand-in for the Curve Fitting Toolbox function (max(x,0)).
% randi_weighted.m of PROTEUS calls it; the toolbox is not licensed on every
% oracle machine. Defined by its documentation: the positive part of x.
y = max(x, 0);
end

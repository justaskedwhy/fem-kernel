// Cook's membrane, finer towards the singular corner at the top left.
// gmsh -2 -format msh41 cook.geo
Point(1) = {0, 0, 0, 4};
Point(2) = {48, 44, 0, 4};
Point(3) = {48, 52, 0, 4};
Point(4) = {48, 60, 0, 4};
Point(5) = {0, 44, 0, 0.5};
Line(1) = {1, 2};
Line(2) = {2, 3};
Line(3) = {3, 4};
Line(4) = {4, 5};
Line(5) = {5, 1};
Curve Loop(1) = {1, 2, 3, 4, 5};
Plane Surface(1) = {1};
Physical Curve("clamped") = {5};
Physical Curve("loaded") = {2, 3};
Physical Surface("plate") = {1};

// A piece of a wall, 0.2 m of brick and 0.1 m of insulation: quadrilaterals.
// gmsh -2 -format msh41 wall.geo
Point(1) = {0, 0, 0};
Point(2) = {0.2, 0, 0};
Point(3) = {0.3, 0, 0};
Point(4) = {0.3, 0.1, 0};
Point(5) = {0.2, 0.1, 0};
Point(6) = {0, 0.1, 0};
Line(1) = {1, 2};
Line(2) = {2, 3};
Line(3) = {3, 4};
Line(4) = {4, 5};
Line(5) = {5, 6};
Line(6) = {6, 1};
Line(7) = {2, 5};
Curve Loop(1) = {1, 7, 5, 6};
Curve Loop(2) = {2, 3, 4, -7};
Plane Surface(1) = {1};
Plane Surface(2) = {2};
Transfinite Curve {1, 5} = 5;
Transfinite Curve {2, 4} = 4;
Transfinite Curve {3, 6, 7} = 3;
Transfinite Surface {1, 2};
Recombine Surface {1, 2};
Physical Curve("inside") = {6};
Physical Curve("outside") = {3};
Physical Surface("brick") = {1};
Physical Surface("wool") = {2};

// A quarter of a steel plate with a hole, and an aluminium strip on its right. In mm.
SetFactory("OpenCASCADE");
Rectangle(1) = {0, 0, 0, 100, 100};
Disk(2) = {0, 0, 0, 20};
BooleanDifference{ Surface{1}; Delete; }{ Surface{2}; Delete; }
Rectangle(3) = {100, 0, 0, 40, 100};
Coherence;  // one line of nodes where the two parts meet

Mesh.MeshSizeFromCurvature = 12;  // elements on a full circle
Mesh.MeshSizeMax = 20;
Mesh.ElementOrder = 2;            // curved edges at the hole
Mesh.MshFileVersion = 4.1;

// A group is a list of curves (sides) or of surfaces (materials). Box: xmin, ymin,
// zmin, xmax, ymax, zmax.
Physical Curve("left") = Curve In BoundingBox{-1, 10, -1, 1, 101, 1};
Physical Curve("bottom") = Curve In BoundingBox{10, -1, -1, 141, 1, 1};
Physical Curve("right") = Curve In BoundingBox{139, -1, -1, 141, 101, 1};
Physical Surface("steel") = Surface In BoundingBox{-1, -1, -1, 101, 101, 1};
Physical Surface("aluminium") = Surface In BoundingBox{99, -1, -1, 141, 101, 1};

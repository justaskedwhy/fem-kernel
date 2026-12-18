"""Regenerates crates/fem-mesh/orderings/{vtk,gmsh}.json (D-017).

Each table lists, per cell type, where every node of the external
convention sits in the pxf-1 reference cell. Coordinates come straight from
the reference software: the Gmsh API (getElementProperties) and VTK
(vtkCell::GetParametricCoords), mapped onto the pxf-1 cell by the affine
map that sends the convention's vertices to pxf-1 vertices (read from the
order-1 entries already in the tables). Entries that already exist must
come out identical, which the script asserts.

    python -m venv venv && venv/bin/pip install gmsh vtk numpy
    venv/bin/python tools/orderings/gen.py
"""
import json, sys
import numpy as np, gmsh, vtk
import os
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../crates/fem-mesh/orderings/')
old={k:json.load(open(ROOT+k+'.json')) for k in ['vtk','gmsh']}
CELLS=['line','tri','quad','tet','hex','wedge','pyramid']
NV={'line':2,'tri':3,'quad':4,'tet':4,'hex':8,'wedge':6,'pyramid':5}
def nodes(c,p):
    return {'line':p+1,'tri':(p+1)*(p+2)//2,'quad':(p+1)**2,'tet':(p+1)*(p+2)*(p+3)//6,
            'hex':(p+1)**3,'wedge':(p+1)**2*(p+2)//2,'pyramid':(p+1)*(p+2)*(2*p+3)//6}[c]
def affine(ext_vertices, pxf_vertices):
    G=np.hstack([np.array(ext_vertices),np.ones((len(ext_vertices),1))])
    X=np.array(pxf_vertices)
    M,res,_,_=np.linalg.lstsq(G,X,rcond=None)
    assert np.abs(G@M-X).max()<1e-12, ('not affine', ext_vertices, pxf_vertices)
    return M
def tomap(M, pts):
    G=np.hstack([np.array(pts),np.ones((len(pts),1))])
    Y=G@M
    Y[np.abs(Y)<1e-14]=0
    return [[float(round(v,15)) for v in row] for row in Y]

gmsh.initialize()
GFAM={'line':'Line','tri':'Triangle','quad':'Quadrangle','tet':'Tetrahedron','hex':'Hexahedron','wedge':'Prism','pyramid':'Pyramid'}
def gmsh_coords(c,p):
    t=gmsh.model.mesh.getElementType(GFAM[c],p)
    name,dim,order,n,lc,npri=gmsh.model.mesh.getElementProperties(t)
    lc=list(lc); pts=[ (lc[i*dim:(i+1)*dim]+[0,0,0])[:3] for i in range(n)]
    return t, pts
VCLS={'line':vtk.vtkLagrangeCurve,'tri':vtk.vtkLagrangeTriangle,'quad':vtk.vtkLagrangeQuadrilateral,
      'tet':vtk.vtkLagrangeTetra,'hex':vtk.vtkLagrangeHexahedron,'wedge':vtk.vtkLagrangeWedge}
CLASSIC={('line',1):vtk.vtkLine,('tri',1):vtk.vtkTriangle,('quad',1):vtk.vtkQuad,('tet',1):vtk.vtkTetra,
  ('hex',1):vtk.vtkHexahedron,('wedge',1):vtk.vtkWedge,('pyramid',1):vtk.vtkPyramid,
  ('line',2):vtk.vtkQuadraticEdge,('tri',2):vtk.vtkQuadraticTriangle,('quad',2):vtk.vtkBiQuadraticQuad,
  ('tet',2):vtk.vtkQuadraticTetra,('hex',2):vtk.vtkTriQuadraticHexahedron,('wedge',2):vtk.vtkBiQuadraticQuadraticWedge}
def vtk_coords(cls,n):
    c=cls()
    c.GetPointIds().SetNumberOfIds(n); c.GetPoints().SetNumberOfPoints(n)
    for i in range(n): c.GetPointIds().SetId(i,i); c.GetPoints().SetPoint(i,0,0,0)
    if hasattr(c,'SetUniformOrderFromNumPoints'): c.SetUniformOrderFromNumPoints(n)
    c.Initialize()
    p=c.GetParametricCoords()
    return c.GetCellType(), [[p[3*i+k] for k in range(3)] for i in range(n)]

out={}
for fmt in ['vtk','gmsh']:
    cells={'point1':[[0,0,0]]}; types={'point1': 1 if fmt=='vtk' else 15}
    for c in CELLS:
        pxf_v=old[fmt]['cells'][f'{c}{NV[c]}']
        for p in range(1,9):
            name=f'{c}{nodes(c,p)}'
            if fmt=='gmsh':
                t,pts=gmsh_coords(c,p)
            else:
                cls=CLASSIC.get((c,p)) or (VCLS.get(c) if p>=3 else None)
                if cls is None: continue
                t,pts=vtk_coords(cls,nodes(c,p))
            M=affine(pts[:NV[c]],pxf_v)
            cells[name]=tomap(M,pts); types[name]=t
            if name in old[fmt]['cells']:
                o=np.array(old[fmt]['cells'][name]); assert np.abs(o-np.array(cells[name])).max()<1e-12,(fmt,name)
    out[fmt]=(cells,types)

DESC={'vtk':"Where each vtk node of a cell sits, written in the pxf-1 reference cell. The kernel matches coordinates to build the permutation, so a new convention is a new file like this one (D-017). Orders 1 and 2 are VTK's classic linear and quadratic cells (VTK_LINE .. VTK_TRIQUADRATIC_HEXAHEDRON, VTK_BIQUADRATIC_QUADRATIC_WEDGE); orders 3 to 8 are VTK's arbitrary-order Lagrange cells (VTK_LAGRANGE_CURVE .. VTK_LAGRANGE_WEDGE). VTK has no Lagrange pyramid. cell_types gives the VTK cell type id. Generated from VTK 9 (vtkCell::GetParametricCoords) by tools/orderings/gen.py.",
'gmsh':"Where each gmsh node of a cell sits, written in the pxf-1 reference cell. The kernel matches coordinates to build the permutation, so a new convention is a new file like this one (D-017). Orders 1 to 8 of every cell. cell_types gives the Gmsh MSH element type number. Generated from the Gmsh 5 API (gmsh.model.mesh.getElementProperties) by tools/orderings/gen.py."}
def fmtnum(v):
    if float(v).is_integer(): return str(int(v))
    return repr(float(v))
for fmt,(cells,types) in out.items():
    lines=['{',f' "ordering": "{fmt}",',f' "description": {json.dumps(DESC[fmt])},',' "cell_types": {']
    lines.append(',\n'.join(f'  "{k}": {v}' for k,v in types.items()))
    lines.append(' },'); lines.append(' "cells": {')
    blocks=[]
    for k,pts in cells.items():
        body=',\n'.join('   ['+', '.join(fmtnum(x) for x in q)+']' for q in pts)
        blocks.append(f'  "{k}": [\n{body}\n  ]')
    lines.append(',\n'.join(blocks)); lines.append(' }'); lines.append('}')
    open(ROOT+fmt+'.json','w').write('\n'.join(lines)+'\n')
    print(fmt, len(cells))

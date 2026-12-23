//! Values from files on the mesh of the run (D-036, D-104).

use std::sync::Arc;

use fem_assembly::CoeffSource;
use fem_ids::codes;
use fem_mesh::{CellBlock, Topology};
use fem_plan::files::{FileValues, Place};
use fem_runtime::TaskCtx;
use fem_schema::ErrorObject;
use fem_space::{Element, FunctionSpace, Lagrange};
use fem_units::Unit;

use crate::system::{FieldSpace, builder, frm_space};

type Res<T> = Result<T, ErrorObject>;

/// The values of a file, laid out for the cells of the mesh.
pub enum Data {
    /// A function of a space: a field's own, or the mesh nodes'.
    Field(Arc<FunctionSpace>, Vec<f64>),
    /// The same numbers in all of a cell.
    Cells(usize, Arc<Vec<f64>>),
}

impl std::fmt::Debug for Data {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Data::Field(_, v) => f.debug_tuple("Field").field(&v.len()).finish(),
            Data::Cells(n, v) => f.debug_tuple("Cells").field(n).field(&v.len()).finish(),
        }
    }
}

impl Data {
    /// Matches the rows of `f` with dofs of one of `fields`, mesh nodes or
    /// cells.
    pub fn new(ctx: &TaskCtx, fields: &[FieldSpace], f: &FileValues) -> Res<Data> {
        let bad = |m: String| ErrorObject::new(codes::PLAN_PROBLEM, format!("{}: {m}", f.label));
        let Some(first) = fields.first() else {
            return Err(bad("there is no field to use it with".into()));
        };
        let mesh = first.space.mesh();
        let (rows, nodes, cells) = (f.rows(), mesh.num_points(), mesh.num_cells());
        let place = match f.place {
            Place::ByCount if rows == nodes && rows == cells => {
                let m = "the mesh has as many nodes as cells; a Field/1.0 object says which it is";
                return Err(bad(m.into()));
            }
            Place::ByCount if rows == nodes => Place::Nodes,
            Place::ByCount if rows == cells => Place::Cells,
            p => p,
        };
        match place {
            Place::Dofs => {
                let n = f.values.len();
                let field = fields.iter().find(|x| x.space.num_dofs() == n);
                let field = field.ok_or_else(|| {
                    let has = fields
                        .iter()
                        .map(|x| format!("{} has {}", x.def.name, x.space.num_dofs()))
                        .collect::<Vec<_>>();
                    bad(format!("{n} dof values, but {}", has.join(", ")))
                })?;
                Ok(Data::Field(field.space.clone(), f.values.to_vec()))
            }
            Place::Nodes if rows == nodes => {
                let space = nodal(ctx, first.space.topology(), f.shape.size())?;
                let v = by_dof(&space, &f.values)?;
                Ok(Data::Field(Arc::new(space), v))
            }
            Place::Cells if rows == cells => Ok(Data::Cells(f.shape.size(), f.values.clone())),
            _ => Err(bad(format!(
                "{rows} rows, but the mesh has {nodes} nodes and {cells} cells"
            ))),
        }
    }

    /// As the coefficient of an integral.
    pub fn source(&self) -> CoeffSource<'_> {
        match self {
            Data::Field(space, values) => CoeffSource::Field { space, values },
            Data::Cells(size, values) => CoeffSource::Cells {
                size: *size,
                values,
            },
        }
    }

    /// Whether these are dof values of `space`.
    pub fn is_of(&self, space: &Arc<FunctionSpace>) -> bool {
        matches!(self, Data::Field(s, _) if Arc::ptr_eq(s, space))
    }

    /// The dof values of `to` that agree with the function at its dof
    /// points; `None` when one of the two has no such values.
    pub fn at_dofs(&self, ctx: &TaskCtx, to: &FunctionSpace) -> Option<Vec<f64>> {
        match self {
            Data::Field(from, v) if std::ptr::eq(&**from, to) => Some(v.clone()),
            Data::Field(from, v) => to.transfer(ctx, from, v).ok(),
            Data::Cells(..) => None,
        }
    }
}

/// The space whose dofs are the mesh nodes, `size` numbers at each.
fn nodal(ctx: &TaskCtx, topo: &Arc<Topology>, size: usize) -> Res<FunctionSpace> {
    let elements = topo.mesh().blocks().iter().map(|b| {
        let (Some(cell), CellBlock::Fixed { order, .. }) = (b.refcell(), b) else {
            let m = "values at mesh nodes need cells with a fixed number of them";
            return Err(ErrorObject::new(codes::PLAN_PROBLEM, m));
        };
        let l = Lagrange::on(cell.clone(), *order).map_err(frm_space)?;
        Ok(Arc::new(l.blocked(size)) as Arc<dyn Element>)
    });
    let elements = elements.collect::<Res<Vec<_>>>()?;
    FunctionSpace::build(ctx, topo.clone(), elements, Arc::new(builder()), Unit::ONE)
        .map_err(frm_space)
}

/// Values node after node, as the dofs of [`nodal`]'s space.
fn by_dof(space: &FunctionSpace, v: &[f64]) -> Res<Vec<f64>> {
    let nc = space.dofmap().block_size();
    let mut out = vec![0.0; space.num_dofs()];
    for (dof, x) in node_dofs(space, nc)?.into_iter().zip(v) {
        // Nodes of no cell have no dof.
        if let Some(y) = out.get_mut(dof) {
            *y = *x;
        }
    }
    Ok(out)
}

/// The dof of every component at every mesh node, for a space that
/// interpolates between the mesh nodes; `usize::MAX` where no cell is.
pub(crate) fn node_dofs(space: &FunctionSpace, nc: usize) -> Res<Vec<usize>> {
    let mesh = space.mesh();
    let mut at = vec![usize::MAX; mesh.num_points() * nc];
    let starts = mesh.block_starts();
    for (b, blk) in mesh.blocks().iter().enumerate() {
        let CellBlock::Fixed { conn, .. } = blk else {
            continue;
        };
        let conn: Vec<i32> = conn
            .to_vec()
            .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
        let width = conn.len() / (starts[b + 1] - starts[b]).max(1);
        for (c, nodes) in conn.chunks(width.max(1)).enumerate() {
            // Element functions and mesh nodes are in the same order
            // (D-017).
            let dofs = space.dofmap().cell_dofs(starts[b] + c);
            for (i, &p) in nodes.iter().enumerate() {
                for s in 0..nc {
                    at[p as usize * nc + s] = dofs[i * nc + s] as usize;
                }
            }
        }
    }
    Ok(at)
}

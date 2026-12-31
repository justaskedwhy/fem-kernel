//! Values from files on the mesh of the run (D-036, D-104).

use std::sync::{Arc, Mutex};

use fem_assembly::CoeffSource;
use fem_ids::codes;
use fem_mesh::{CellBlock, Topology};
use fem_plan::files::{FileValues, Place, Source};
use fem_pxf::{bin, hdf5};
use fem_runtime::TaskCtx;
use fem_schema::ErrorObject;
use fem_space::{Element, FunctionSpace, Lagrange};
use fem_store::{Owner, Reservation, Store};
use fem_units::Unit;

use crate::engine::store_err;
use crate::system::{FieldSpace, builder, frm_space};

type Res<T> = Result<T, ErrorObject>;

/// The values of a file, laid out for the cells of the mesh.
pub enum Data {
    /// A function of a space: a field's own, or the mesh nodes'.
    Field(Arc<FunctionSpace>, Numbers),
    /// The same numbers in all of a cell.
    Cells(usize, Numbers),
}

/// Numbers from a file, with their share of the memory budget (D-056).
#[derive(Debug)]
pub struct Numbers {
    v: Vec<f64>,
    _room: Reservation,
}

impl std::ops::Deref for Numbers {
    type Target = [f64];
    fn deref(&self) -> &[f64] {
        &self.v
    }
}

/// Room for `n` numbers in the store's budget.
fn room(ctx: &TaskCtx, store: &Mutex<Store>, n: usize) -> Res<Reservation> {
    let mut st = store.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = 8 * n as u64;
    st.make_room(ctx, bytes).map_err(store_err)?;
    st.reserve(bytes, Owner::Kernel("value files"))
        .map_err(store_err)
}

/// Reads the numbers planning left in the file.
fn numbers(ctx: &TaskCtx, store: &Mutex<Store>, f: &FileValues) -> Res<Numbers> {
    let room = room(ctx, store, f.len)?;
    let read = || match &f.source {
        Source::Dataset(d) => hdf5::read_dataset(&f.path, d),
        // Mapped, so the file's pages are not in the budget.
        Source::Bin => {
            let alloc = store.lock().unwrap_or_else(|e| e.into_inner());
            let alloc = alloc.allocator().clone();
            bin::map(&f.path, &alloc)?.array("values")?.to_vec()
        }
    };
    let bad = |m: String| ErrorObject::new(codes::PLAN_FILE, format!("{}: {m}", f.label));
    let v = read().map_err(|e| bad(e.to_string()))?;
    if v.len() != f.len {
        return Err(bad("the file changed while the problem was planned".into()));
    }
    if v.iter().any(|v| !v.is_finite()) {
        return Err(bad("not all of its numbers are finite".into()));
    }
    let mut v = v;
    if f.scale != fem_units::Scale::ONE {
        v.iter_mut().for_each(|x| *x = f.scale.apply(*x));
    }
    Ok(Numbers { v, _room: room })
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
    pub fn new(
        ctx: &TaskCtx,
        store: &Mutex<Store>,
        fields: &[FieldSpace],
        f: &FileValues,
    ) -> Res<Data> {
        let bad = |m: String| ErrorObject::new(codes::PLAN_FILE, format!("{}: {m}", f.label));
        let Some(first) = fields.first() else {
            return Err(bad("there is no field to use it with".into()));
        };
        let mesh = first.space.mesh();
        let (rows, nodes, cells) = (f.rows(), mesh.num_points(), mesh.num_cells());
        let place = match f.place {
            Place::ByCount if rows == nodes && rows == cells => {
                let m = "the mesh has as many nodes as cells";
                let hint =
                    "say which one a row belongs to: location = \"node\" or location = \"cell\"";
                return Err(bad(m.into()).with_hint(hint));
            }
            Place::ByCount if rows == nodes => Place::Nodes,
            Place::ByCount if rows == cells => Place::Cells,
            p => p,
        };
        if f.place == Place::ByCount && place != Place::ByCount {
            let what = if place == Place::Nodes {
                "node"
            } else {
                "cell"
            };
            tracing::info!(
                target: "files",
                "{}: {rows} rows, read as one for each {what} of the mesh, in the order of the mesh (location = \"{what}\")",
                f.label
            );
        }
        match place {
            Place::Dofs => {
                let n = f.len;
                let field = fields.iter().find(|x| x.space.num_dofs() == n);
                let field = field.ok_or_else(|| {
                    let has = fields
                        .iter()
                        .map(|x| format!("{} has {}", x.def.name, x.space.num_dofs()))
                        .collect::<Vec<_>>();
                    bad(format!("{n} dof values, but {}", has.join(", ")))
                })?;
                let v = numbers(ctx, store, f)?;
                Ok(Data::Field(field.space.clone(), v))
            }
            Place::Nodes if rows == nodes => {
                let space = nodal(ctx, first.space.topology(), f.shape.size())?;
                let room = room(ctx, store, space.num_dofs())?;
                let v = by_dof(&space, &numbers(ctx, store, f)?)?;
                let v = Numbers { v, _room: room };
                Ok(Data::Field(Arc::new(space), v))
            }
            Place::Cells if rows == cells => {
                Ok(Data::Cells(f.shape.size(), numbers(ctx, store, f)?))
            }
            _ => {
                let e = bad(format!(
                    "{rows} rows, but the mesh has {nodes} nodes and {cells} cells"
                ));
                let same = |x: &&FieldSpace| x.space.num_dofs() == f.len;
                Err(match fields.iter().find(same) {
                    Some(x) if f.place == Place::ByCount => e.with_hint(format!(
                        "{} has as many dofs; if the values are in the kernel's own order of the dofs, as in a results.h5, write location = \"dof\"",
                        x.def.name
                    )),
                    _ => e,
                })
            }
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
            Data::Field(from, v) if std::ptr::eq(&**from, to) => Some(v.to_vec()),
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
    FunctionSpace::build(
        ctx,
        topo.clone(),
        elements,
        Arc::new(builder(false)),
        Unit::ONE,
    )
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

#[cfg(test)]
mod tests {
    use fem_plan::files::FileSource;
    use fem_runtime::{Runtime, RuntimeConfig};
    use fem_store::StoreConfig;

    use super::*;
    use crate::engine::Engine;

    #[test]
    fn the_numbers_of_a_file_count_in_the_budget() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = StoreConfig::new(dir.path().join("spill"), dir.path().join("cache"));
        cfg.limit = 10_000;
        let store = Store::new(cfg).unwrap();
        let v: Vec<f64> = (0..1000).map(f64::from).collect();
        let o = fem_host::plugs::vector(store.allocator(), &v).unwrap();
        bin::write(&o, &dir.path().join("v.pxfb")).unwrap();
        drop(o);
        let v = [v.clone(), v].concat();
        let o = fem_host::plugs::vector(store.allocator(), &v).unwrap();
        let h5 = dir.path().join("v.h5");
        hdf5::write(&o, &h5, &hdf5::H5Options::default()).unwrap();
        drop(o);

        let from = FileSource {
            dir: dir.path().into(),
        };
        let small = from.read("v.pxfb", None, None, None).unwrap();
        let big = from.read("v.h5", None, None, None).unwrap();
        assert_eq!((small.len, big.len), (1000, 2000));
        let rt = Runtime::new(RuntimeConfig::with_cores(1)).unwrap();
        let eng = Engine::new(rt, store, 1);
        let store = eng.store.clone();
        eng.par("test", move |ctx| {
            let budget = store.lock().unwrap().budget().clone();
            let held = numbers(ctx, &store, &small)?;
            assert_eq!((held.len(), held[999]), (1000, 999.0));
            assert_eq!(budget.reserved(), 8000);
            drop(held);
            assert_eq!(budget.reserved(), 0);
            let e = numbers(ctx, &store, &big).expect_err("too big");
            assert_eq!(e.code.as_str(), codes::STORE_OVER_BUDGET.0);
            Ok(())
        })
        .unwrap();
    }
}

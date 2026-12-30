//! A formulation module that assembles the global system itself (capability
//! `assembles_global`, D-138): one call of `assemble` in place of the
//! integrals over blocks of cells. The module gives the matrix or vector
//! with every row and column as assembled; the kernel folds the constraints
//! in, as it does for its own.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

use fem_assembly::CsrMatrix;
use fem_host::host::InstanceId;
use fem_host::{CallSpec, Host};
use fem_ids::codes;
use fem_mesh::Mesh;
use fem_plan::lower::Coeffs;
use fem_plan::units::Val;
use fem_pxf::{DType, PxfBuilder, PxfObject, types};
use fem_schema::ErrorObject;
use fem_units::Unit;
use serde_json::{Value, json};

use crate::files::{Data, node_dofs};
use crate::system::{At, FieldSpace, asm};

type Res<T> = Result<T, ErrorObject>;

/// The module that assembles.
pub(crate) struct Whole {
    host: Arc<Host>,
    id: InstanceId,
    label: String,
    /// Mesh and dof maps, which stay.
    inputs: Vec<(String, Arc<PxfObject>)>,
    /// Name, components and first dof of every field.
    fields: Value,
    /// The coefficients that stay, and those that change with the time.
    fixed: Vec<Arc<PxfObject>>,
    moving: Vec<(String, Vec<Val>)>,
    points: Vec<[f64; 3]>,
    /// The entries a matrix may have.
    pattern: OnceLock<Arc<PxfObject>>,
    /// An instance takes one call at a time, and matrices of different terms
    /// may be asked for side by side.
    turn: Mutex<()>,
}

fn pxf(e: fem_pxf::PxfError) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string())
}

impl Whole {
    /// For the module in the instance `id`, with what it is given in every
    /// call.
    pub(crate) fn new(
        host: Arc<Host>,
        id: InstanceId,
        label: String,
        mesh: &Mesh,
        fields: &[FieldSpace],
        coeffs: &Coeffs,
        files: &BTreeMap<String, Data>,
    ) -> Res<Whole> {
        let alloc = host.allocator_for(id);
        // The arrays are shared, not copied.
        let m = mesh.source();
        let m = PxfObject::assemble(m.header().clone(), m.arrays().clone()).map_err(pxf)?;
        let mut inputs = vec![("mesh".to_string(), Arc::new(m))];
        for (i, f) in fields.iter().enumerate() {
            let o = f.space.dofmap().to_pxf(&alloc, mesh.length_unit());
            let o = o.map_err(crate::system::frm_space)?;
            inputs.push((port("space", i), Arc::new(o)));
        }
        let x: Vec<f64> = mesh.points().to_vec().map_err(pxf)?;
        let mut w = Whole {
            host,
            id,
            label,
            inputs,
            fields: fields
                .iter()
                .map(|f| json!({"name": f.def.name, "components": f.def.ncomp, "start": f.start}))
                .collect(),
            fixed: vec![],
            moving: vec![],
            points: x.chunks(3).map(|p| [p[0], p[1], p[2]]).collect(),
            pattern: OnceLock::new(),
            turn: Mutex::default(),
        };
        for (n, (_, v)) in coeffs {
            if v.iter().any(Val::depends_on_t) {
                w.moving.push((n.clone(), v.clone()));
            } else {
                let o = w.at_nodes(n, v, 0.0)?;
                w.fixed.push(o);
            }
        }
        for (n, d) in files {
            let (place, size, v) = match d {
                Data::Cells(size, v) => ("cell", *size, v.to_vec()),
                Data::Field(space, v) => {
                    let of = fields.iter().find(|f| Arc::ptr_eq(&f.space, space));
                    match of {
                        Some(f) => ("dof", f.def.ncomp, v.to_vec()),
                        None => {
                            let size = space.dofmap().block_size();
                            let at = node_dofs(space, size)?;
                            let of = |d: &usize| v.get(*d).copied().unwrap_or(0.0);
                            ("node", size, at.iter().map(of).collect())
                        }
                    }
                }
            };
            let o = w.field(n, place, size, Unit::ONE, &v)?;
            w.fixed.push(o);
        }
        Ok(w)
    }

    /// An object with the values of the coefficient `name`.
    fn field(
        &self,
        name: &str,
        location: &str,
        size: usize,
        unit: Unit,
        v: &[f64],
    ) -> Res<Arc<PxfObject>> {
        let meta = json!({"name": name, "location": location});
        let alloc = self.host.allocator_for(self.id);
        let mut b = PxfBuilder::of::<types::Field>(&alloc, meta);
        let shape = [v.len() / size.max(1), size];
        let s = b.array("values", DType::F64, &shape, Some(unit));
        b.fill_from(s.map_err(pxf)?, v).map_err(pxf)?;
        Ok(Arc::new(b.finish().map_err(pxf)?))
    }

    fn at_nodes(&self, name: &str, v: &[Val], t: f64) -> Res<Arc<PxfObject>> {
        let all = self
            .points
            .iter()
            .flat_map(|x| v.iter().map(|v| v.at(x, t)));
        self.field(name, "node", v.len(), v[0].unit(), &all.collect::<Vec<_>>())
    }

    fn wrong(&self, m: String) -> ErrorObject {
        ErrorObject::new(codes::HOST_PORT_TYPE, m).with_module(&self.label)
    }

    /// One call of `assemble`.
    fn ask(
        &self,
        term: &str,
        port: &str,
        at: At<'_>,
        more: Option<&Arc<PxfObject>>,
    ) -> Res<Arc<PxfObject>> {
        let ty = if port == "matrix" {
            "CsrMatrix?"
        } else {
            "Vector?"
        };
        let mut spec = CallSpec::run("assemble")
            .param("t", json!(at.t))
            .param("term", json!(term))
            .param("out", json!(port))
            .param("fields", self.fields.clone())
            .output(port, ty);
        if let Some(s) = self.host.step() {
            spec = spec
                .param("dt", json!(s.since(at.t)))
                .param("step", json!(s.step));
        }
        spec.inputs.clone_from(&self.inputs);
        if let Some(u) = at.u {
            let u = fem_host::plugs::vector(self.host.allocator(), u)?;
            spec = spec.input("state", Arc::new(u));
        }
        if let Some(p) = more {
            spec = spec.input("pattern", p.clone());
        }
        let mut list = self.fixed.clone();
        for (n, v) in &self.moving {
            list.push(self.at_nodes(n, v, at.t)?);
        }
        for (i, o) in list.into_iter().enumerate() {
            spec = spec.input(&self::port("coefficients", i), o);
        }
        let turn = self.turn.lock();
        let r = self.host.call(self.id, spec);
        drop(turn);
        r?.output(port).cloned().ok_or_else(|| {
            self.wrong(format!(
                "{} returned no {port} for the term {term}; the kernel needs both the matrix (the derivative) and the vector (the residual) of an equation",
                self.label
            ))
        })
    }

    /// The matrix of a term added, `c` times, to `to`, whose pattern has
    /// every entry the fields couple.
    pub(crate) fn add_matrix(&self, term: &str, c: f64, at: At<'_>, to: &mut CsrMatrix) -> Res<()> {
        let pattern = match self.pattern.get() {
            Some(p) => p.clone(),
            None => {
                let p = CsrMatrix::zeros(to.pattern.clone());
                let p = p.to_pxf(self.host.allocator(), Unit::ONE).map_err(asm)?;
                self.pattern.get_or_init(|| Arc::new(p)).clone()
            }
        };
        let o = self.ask(term, "matrix", at, Some(&pattern))?;
        let m = CsrMatrix::from_pxf(&o).map_err(asm)?;
        let n = to.pattern.rows;
        if (m.pattern.rows, m.pattern.cols) != (n, n) {
            let (r, c) = (m.pattern.rows, m.pattern.cols);
            let e = format!(
                "{} returned a matrix of {r} x {c}, the system has {n} dofs",
                self.label
            );
            return Err(self.wrong(e));
        }
        if let Some(x) = m.data.iter().find(|x| !x.is_finite()) {
            return Err(self.wrong(format!("{} returned a matrix with {x} in it", self.label)));
        }
        let same = m.pattern.indptr == to.pattern.indptr && m.pattern.indices == to.pattern.indices;
        if same {
            to.data
                .iter_mut()
                .zip(&m.data)
                .for_each(|(y, x)| *y += c * x);
            return Ok(());
        }
        for r in 0..n {
            for k in m.pattern.indptr[r] as usize..m.pattern.indptr[r + 1] as usize {
                let (col, x) = (m.pattern.indices[k], m.data[k]);
                match to.pattern.find(r, col) {
                    Some(k) => to.data[k] += c * x,
                    None if x == 0.0 => {}
                    None => {
                        return Err(self.wrong(format!(
                            "{} returned a matrix that couples the dofs {r} and {col}, which share no cell; the input pattern has the entries there can be",
                            self.label
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// The vector of a term, without constraints.
    pub(crate) fn vector(&self, term: &str, n: usize, at: At<'_>) -> Res<Vec<f64>> {
        let o = self.ask(term, "vector", at, None)?;
        let v = fem_assembly::vector_from_pxf(&o).map_err(asm)?;
        if v.len() != n {
            let e = format!(
                "{} returned a vector of {}, the system has {n} dofs",
                self.label,
                v.len()
            );
            return Err(self.wrong(e));
        }
        if let Some(i) = v.iter().position(|x| !x.is_finite()) {
            return Err(self.wrong(format!("{} returned {} at dof {i}", self.label, v[i])));
        }
        Ok(v)
    }
}

/// `name`, `name[1]`, `name[2]`, ...
fn port(name: &str, i: usize) -> String {
    match i {
        0 => name.to_string(),
        i => format!("{name}[{i}]"),
    }
}

impl std::fmt::Debug for Whole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Whole")
            .field("module", &self.label)
            .finish()
    }
}

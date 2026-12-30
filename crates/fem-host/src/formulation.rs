//! A formulation module as fem-form's `LocalKernel` (D-063, D-134): every
//! batch becomes a `CellBatch/1.0` or `FacetBatch/1.0` object and one call
//! of `local`, `local_facets` or `action`.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use fem_form::{
    BasisView, CellBatch, CoefView, FormError, KernelNeeds, LocalKernel, LocalOut, MeasureKind,
    OutKind, QpStateView, Result, Shape,
};
use fem_ids::codes;
use fem_pxf::{DType, PxfBuilder, PxfObject, Slot, types};
use fem_schema::ErrorObject;
use fem_units::Unit;
use serde_json::{Value, json};

use crate::host::{CallOutput, CallSpec, Host, InstanceId};
use crate::plugs::vector;

/// What the module needs to know besides the batch.
#[derive(Debug)]
pub struct FormulationInfo {
    /// Unit of every coefficient and field.
    pub units: BTreeMap<String, Unit>,
    /// Which of them live at quadrature points.
    pub points: Vec<String>,
    /// Coefficients of the kernel the module does not get.
    pub hidden: Vec<String>,
    /// The fields at quadrature points the module writes, with their
    /// components, in the order they have in `CellBatch::qp_state`.
    pub writes: Vec<(String, usize)>,
    /// Unit of the coordinates.
    pub length: Unit,
    /// It has `action`.
    pub action: bool,
    /// Its matrices are symmetric.
    pub symmetric: bool,
    /// Who computes the next block.
    pub turns: Turns,
}

/// Assembly computes blocks side by side, but an instance takes one call at
/// a time (D-087). A library gets a copy for every thread that calls it at
/// once (D-111); with any other module the threads take turns.
#[derive(Debug, Default)]
pub struct Turns {
    /// Held during a call of a module without copies.
    one: Mutex<()>,
    /// Copies no thread is using.
    idle: Mutex<Vec<InstanceId>>,
}

impl Turns {
    /// Calls instance `id` or a copy of it.
    pub fn call(&self, host: &Host, id: InstanceId, spec: CallSpec) -> Res<CallOutput> {
        if !host.takes_copies(id) {
            let turn = self.one.lock();
            let r = host.call(id, spec);
            drop(turn);
            return r;
        }
        let idle = || self.idle.lock().unwrap_or_else(|e| e.into_inner());
        // The first thread takes the module that is already there.
        let free = match self.one.try_lock() {
            Ok(_turn) => return host.call(id, spec),
            Err(_) => idle().pop(),
        };
        let copy = match free {
            Some(c) => c,
            None => host.copy_of(id)?,
        };
        let r = host.call(copy, spec);
        idle().push(copy);
        r
    }
}

/// One integral of a formulation module on one cell block.
pub struct ModuleKernel {
    host: Arc<Host>,
    id: InstanceId,
    module: String,
    info: Arc<FormulationInfo>,
    needs: KernelNeeds,
    /// The term of the equation, as the module knows it.
    term: String,
    block: usize,
    cell: String,
}

impl std::fmt::Debug for ModuleKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModuleKernel")
            .field("module", &self.module)
            .field("term", &self.term)
            .finish()
    }
}

/// Symmetric up to round-off, relative to the largest entry of a matrix.
const SYMMETRY: f64 = 1e-9;

/// Trailing dimensions of values of a shape.
fn dims(s: Shape) -> Vec<usize> {
    match s {
        Shape::Scalar => vec![],
        Shape::Vector(n) => vec![n as usize],
        Shape::Matrix(r, c) => vec![r as usize, c as usize],
    }
}

fn pxf(e: fem_pxf::PxfError) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string())
}

/// Arrays on their way into an object.
struct Arrays<'a> {
    b: PxfBuilder<'a>,
    reals: Vec<(Slot, &'a [f64])>,
    ints: Vec<(Slot, Vec<i32>)>,
}

impl<'a> Arrays<'a> {
    /// What the form does not use has no numbers and stays away.
    fn real(&mut self, path: &str, shape: &[usize], unit: Unit, v: &'a [f64]) -> Res<()> {
        if !v.is_empty() {
            let s = self.b.array(path, DType::F64, shape, Some(unit));
            self.reals.push((s.map_err(pxf)?, v));
        }
        Ok(())
    }

    fn int(&mut self, path: &str, v: Vec<i32>) -> Res<()> {
        let s = self.b.array(path, DType::I32, &[v.len()], None);
        self.ints.push((s.map_err(pxf)?, v));
        Ok(())
    }

    fn done(mut self) -> Res<PxfObject> {
        for (s, v) in &self.reals {
            self.b.fill_from(*s, v).map_err(pxf)?;
        }
        for (s, v) in &self.ints {
            self.b.fill_from(*s, v).map_err(pxf)?;
        }
        self.b.finish().map_err(pxf)
    }
}

type Res<T> = std::result::Result<T, ErrorObject>;

impl ModuleKernel {
    /// The kernel for the integral that `needs` describes, on cell block
    /// `block` with cells of type `cell`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        host: Arc<Host>,
        id: InstanceId,
        module: String,
        info: Arc<FormulationInfo>,
        needs: KernelNeeds,
        term: String,
        (block, cell): (usize, String),
    ) -> ModuleKernel {
        ModuleKernel {
            host,
            id,
            module,
            info,
            needs,
            term,
            block,
            cell,
        }
    }

    fn unit(&self, n: &str) -> Unit {
        self.info.units.get(n).copied().unwrap_or(Unit::ONE)
    }

    /// `basis/<field>/...` and `coefficients/<name>/...` of one side.
    fn side<'a>(
        &self,
        a: &mut Arrays<'a>,
        at: &str,
        basis: &[BasisView<'a>],
        coeffs: &[CoefView<'a>],
        (nc, nq, gdim): (usize, usize, usize),
    ) -> Res<()> {
        for (n, v) in self.needs.fields.iter().zip(basis) {
            let path = |x: &str| format!("{at}basis/{n}/{x}");
            a.real(&path("values"), &[nq, v.ndofs], Unit::ONE, v.values)?;
            a.real(&path("derivs"), &[nq, v.ndofs, v.dim], Unit::ONE, v.derivs)?;
        }
        for (need, v) in self.needs.coefficients.iter().zip(coeffs) {
            let n = &need.name;
            if self.info.hidden.contains(n) {
                continue;
            }
            let mut shape = vec![nc, nq];
            shape.extend(dims(need.shape));
            let unit = self.unit(n);
            if self.info.points.contains(n) {
                a.real(&format!("{at}qp_state/{n}"), &shape, unit, v.values)?;
                continue;
            }
            a.real(
                &format!("{at}coefficients/{n}/values"),
                &shape,
                unit,
                v.values,
            )?;
            shape.push(gdim);
            let unit = unit.div(self.info.length).unwrap_or(Unit::ONE);
            a.real(
                &format!("{at}coefficients/{n}/grads"),
                &shape,
                unit,
                v.grads,
            )?;
        }
        Ok(())
    }

    fn batch(&self, b: &CellBatch<'_>) -> Res<PxfObject> {
        let (nc, nq) = (b.n_cells, b.n_qp);
        let (dim, gdim) = (b.geom.dim, b.geom.gdim);
        let facets = self.needs.measure != MeasureKind::Dx;
        let role = |i: Option<usize>, role: &str| {
            let i = i?;
            let block = b.basis.get(i)?.block;
            Some(json!({"field": self.needs.fields[i], "role": role, "block_size": block}))
        };
        let args = [
            role(self.needs.test, "test"),
            role(self.needs.trial, "trial"),
        ];
        let mine = |n: &&String| !self.info.hidden.contains(n) && !self.info.points.contains(n);
        let names = self.needs.coefficients.iter().map(|c| &c.name);
        let mut meta = json!({
            "cell_block": self.block, "cell_type": self.cell, "dim": dim, "gdim": gdim,
            "time": b.time, "term": self.term,
            "out": match self.needs.out {
                _ if b.qp_state.is_some() => "qp_state",
                OutKind::Matrix => "matrix",
                _ => "vector",
            },
            "arguments": args.into_iter().flatten().collect::<Vec<Value>>(),
            "coefficients": names.filter(mine).collect::<Vec<_>>(),
        });
        if let Some(s) = self.host.step() {
            meta["dt"] = json!(s.since(b.time));
            meta["step"] = json!(s.step);
        }
        let alloc = &self.host.allocator_for(self.id);
        let b0 = if facets {
            meta["interior"] = json!(b.minus.is_some());
            PxfBuilder::of::<types::FacetBatch>(alloc, meta)
        } else {
            PxfBuilder::of::<types::CellBatch>(alloc, meta)
        };
        let mut a = Arrays {
            b: b0,
            reals: vec![],
            ints: vec![],
        };
        let l = self.info.length;
        let of = |n: usize| l.powi(n as i8).unwrap_or(Unit::ONE);
        let inverse = Unit::ONE.div(l).unwrap_or(Unit::ONE);
        a.int("cells", b.items.cells.to_vec())?;
        a.real("weights", &[nq], Unit::ONE, b.qweights)?;
        a.real("x", &[nc, nq, gdim], l, b.geom.x)?;
        let measure = of(if facets { dim - 1 } else { dim });
        a.real("detj", &[nc, nq], measure, b.geom.detj)?;
        a.real("jinv", &[nc, nq, dim, gdim], inverse, b.geom.jinv)?;
        let sizes = (nc, nq, gdim);
        self.side(&mut a, "", b.basis, b.coeffs, sizes)?;
        if facets {
            a.int("facets", vec![i32::from(b.items.facet); nc])?;
            a.real("normal", &[nc, nq, gdim], Unit::ONE, b.geom.normal)?;
            a.real("h", &[nc], l, b.geom.h)?;
        }
        if let Some(m) = &b.minus {
            a.int("minus/cells", b.items.minus.to_vec())?;
            a.real("minus/h", &[nc], l, m.h)?;
            a.real("minus/jinv", &[nc, nq, dim, gdim], inverse, m.jinv)?;
            self.side(&mut a, "minus/", m.basis, m.coeffs, sizes)?;
        }
        a.done()
    }

    fn wrong(&self, m: String) -> ErrorObject {
        ErrorObject::new(codes::HOST_PORT_TYPE, m).with_module(&self.module)
    }

    /// Writes what the module answers to `out`; `None` when it gives nothing.
    fn call(&self, spec: CallSpec, port: &str, out: &mut [f64]) -> Res<Option<()>> {
        let r = self.info.turns.call(&self.host, self.id, spec)?;
        let Some(o) = r.output(port) else {
            return Ok(None);
        };
        let v = o.array("values").map_err(pxf)?;
        let v = v.to_vec::<f64>().map_err(pxf)?;
        if v.len() != out.len() {
            return Err(self.wrong(format!(
                "{} returned {} numbers in {port}, the block needs {}",
                self.module,
                v.len(),
                out.len()
            )));
        }
        if v.iter().any(|v| !v.is_finite()) {
            let m = format!(
                "{} returned numbers in {port} that are not finite",
                self.module
            );
            return Err(self.wrong(m));
        }
        out.copy_from_slice(&v);
        Ok(Some(()))
    }

    fn local(&self, b: &CellBatch<'_>, port: &str, out: &mut [f64]) -> Res<()> {
        out.fill(0.0);
        let facets = self.needs.measure != MeasureKind::Dx;
        let op = if facets { "local_facets" } else { "local" };
        let ty = match port {
            "matrices" => "LocalMatrices?",
            _ => "LocalVectors?",
        };
        let batch = Arc::new(self.batch(b)?);
        let spec = CallSpec::run(op).input("block", batch).output(port, ty);
        let got = self.call(spec, port, out)?;
        let coupling = port == "matrices" && self.needs.test != self.needs.trial;
        if got.is_none() && !facets && !coupling {
            return Err(self.wrong(format!(
                "{} returned no {port} for the term {}; the kernel needs both the matrix (the derivative) and the vector (the residual) of an equation",
                self.module, self.term
            )));
        }
        Ok(())
    }

    /// Has the module write the new values of its fields over the old ones
    /// in `state`.
    fn write_state(&self, b: &CellBatch<'_>, state: &QpStateView<'_>) -> Res<()> {
        let batch = Arc::new(self.batch(b)?);
        let spec = CallSpec::run("local")
            .input("block", batch)
            .output("qp_state", "Field[]?");
        let r = self.info.turns.call(&self.host, self.id, spec)?;
        let mut done = Vec::new();
        let fields = r
            .outputs
            .iter()
            .filter(|(p, _)| p.split('[').next() == Some("qp_state"));
        for (port, o) in fields {
            if o.object_type() != "Field" {
                return Err(self.wrong(format!(
                    "output {port} of {} should be a Field, the module wrote {}",
                    self.module,
                    o.object_type()
                )));
            }
            let name = o.meta()["name"].as_str().unwrap_or_default();
            let mut at = 0;
            let mut own = self.info.writes.iter().map(|(n, size)| {
                at += size;
                (n, at - size, *size)
            });
            let Some((_, first, size)) = own.find(|(n, ..)| *n == name) else {
                return Err(self.wrong(format!(
                    "{} returned new values of {name:?}, which is not a qp_state field of its [[storage]]",
                    self.module
                )));
            };
            if done.contains(&name) {
                return Err(self.wrong(format!(
                    "{} returned new values of {name} twice",
                    self.module
                )));
            }
            done.push(name);
            let a = o.array("values").map_err(pxf)?;
            let (unit, own) = (a.unit().unwrap_or(Unit::ONE), self.unit(name));
            if unit != own {
                let e = ErrorObject::new(
                    codes::HOST_PORT_UNITS,
                    format!(
                        "{} returned {name} in {unit}, the field is in {own}",
                        self.module
                    ),
                );
                self.host.unit_mismatch(e.with_module(&self.module))?;
            }
            let v = a.to_vec::<f64>().map_err(pxf)?;
            let n = b.n_cells * b.n_qp;
            if v.len() != n * size {
                return Err(self.wrong(format!(
                    "{} returned {} numbers for {name}, the block needs {}",
                    self.module,
                    v.len(),
                    n * size
                )));
            }
            if v.iter().any(|v| !v.is_finite()) {
                return Err(self.wrong(format!(
                    "{} returned numbers for {name} that are not finite",
                    self.module
                )));
            }
            for (to, v) in state.values.chunks(state.size).zip(v.chunks(size)) {
                for (to, v) in to[first..].iter().zip(v) {
                    to.set(*v);
                }
            }
        }
        Ok(())
    }

    fn check_symmetry(&self, nc: usize, out: &[f64]) -> Res<()> {
        let per = out.len() / nc.max(1);
        let n = (per as f64).sqrt() as usize;
        for m in out.chunks(per.max(1)) {
            let most = m.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            let off = |i: usize, j: usize| (m[i * n + j] - m[j * n + i]).abs();
            let worst = (0..n).flat_map(|i| (0..i).map(move |j| off(i, j)));
            if worst.fold(0.0, f64::max) > SYMMETRY * most {
                return Err(self.wrong(format!(
                    "{} declares symmetric matrices, but this one is not",
                    self.module
                )));
            }
        }
        Ok(())
    }
}

fn form_err(e: ErrorObject) -> FormError {
    FormError::Unsupported(format!("{}: {}", e.code.as_str(), e.message))
}

impl LocalKernel for ModuleKernel {
    fn needs(&self) -> &KernelNeeds {
        &self.needs
    }

    fn eval(&self, b: &CellBatch<'_>, out: LocalOut<'_>) -> Result<()> {
        if let Some(state) = &b.qp_state {
            return self.write_state(b, state).map_err(form_err);
        }
        match out {
            LocalOut::Matrix(o) => {
                self.local(b, "matrices", o).map_err(form_err)?;
                if self.info.symmetric && self.needs.test == self.needs.trial {
                    self.check_symmetry(b.n_cells, o).map_err(form_err)?;
                }
                Ok(())
            }
            LocalOut::Vector(o) => self.local(b, "vectors", o).map_err(form_err),
            LocalOut::Scalar(_) => Err(FormError::Unsupported(
                "a formulation module has no scalar output".into(),
            )),
        }
    }

    fn has_action(&self) -> bool {
        self.info.action && self.needs.measure == MeasureKind::Dx
    }

    fn eval_action(&self, b: &CellBatch<'_>, u: &[f64], out: &mut [f64]) -> Result<()> {
        out.fill(0.0);
        let u = Arc::new(vector(&self.host.allocator_for(self.id), u).map_err(form_err)?);
        let batch = Arc::new(self.batch(b).map_err(form_err)?);
        let spec = CallSpec::run("action")
            .input("block", batch)
            .input("u", u)
            .output("vectors", "LocalVectors");
        if self.call(spec, "vectors", out).map_err(form_err)?.is_none() {
            let m = format!("{} returned no vectors from action", self.module);
            return Err(form_err(self.wrong(m)));
        }
        Ok(())
    }

    fn any_sides(&self) -> bool {
        true
    }
}

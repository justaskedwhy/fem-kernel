//! Boundary conditions and other linear constraints (D-022, D-097): the
//! kernel's Dirichlet values, those of bc modules, and `[[constraint]]`
//! tables, all as rows `u_i = sum_j c_ij u_j + g_i` of one field.
//!
//! The first row of a dof counts. A later one must say the same, else it
//! is a conflict; only between the kernel's own Dirichlet values may a
//! corner get two values, where the first condition of the file wins and a
//! warning says so ([`Conditions::shared`]).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use fem_assembly::AssemblyPlan;
use fem_form::MeasureKind;
use fem_host::{CallSpec, Host, InstanceId};
use fem_ids::codes;
use fem_mesh::Mesh;
use fem_plan::diag::Diags;
use fem_plan::resolve::SlotUse;
use fem_plan::units::{UnitCtx, Val};
use fem_pxf::{DType, PxfBuilder, PxfObject};
use fem_runtime::TaskCtx;
use fem_schema::ErrorObject;
use fem_schema::generated::problem::{Bc, BcOn, ConstraintKind, ProblemFile};
use fem_space::{Constraints, FunctionSpace};
use fem_units::Unit;
use serde_json::{Value, json};

use crate::system::{FieldSpace, tag_ids};

type Res<T> = Result<T, ErrorObject>;

/// Values at dofs.
enum Values {
    /// One value per component.
    Given(Vec<Val>),
    /// A bc module's.
    Module(Arc<ModuleBc>),
}

/// Prescribed values, resolved to dofs.
struct Dirichlet {
    /// Which `[[bc]]` table they are from.
    table: usize,
    field: usize,
    /// Constrained dofs of the field, ascending.
    dofs: Vec<i32>,
    /// The point of each dof.
    points: Vec<[f64; 3]>,
    values: Values,
}

impl Dirichlet {
    /// The values, or their `deriv`-th time derivative, at `t`.
    fn at(&self, t: f64, deriv: u8) -> Res<Vec<f64>> {
        Ok(match &self.values {
            Values::Given(v) => {
                let v: Vec<Val> = v.iter().map(|v| v.dt(deriv)).collect();
                let one = |(d, x): (&i32, &[f64; 3])| v[*d as usize % v.len()].at(x, t);
                self.dofs.iter().zip(&self.points).map(one).collect()
            }
            Values::Module(m) => m.values(t, deriv)?,
        })
    }
}

/// Rows with masters.
struct Links {
    field: usize,
    rows: Rows,
}

enum Rows {
    Fixed(Constraints),
    Module(Arc<ModuleBc>),
}

/// What one `[[bc]]` or `[[constraint]]` table adds.
#[derive(Default)]
pub struct Condition {
    values: Option<Dirichlet>,
    links: Option<Links>,
}

impl std::fmt::Debug for Condition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let has = (self.values.is_some(), self.links.is_some());
        f.debug_tuple("Condition").field(&has).finish()
    }
}

/// All conditions of the system, in the order they count.
#[derive(Default)]
pub struct Conditions {
    values: Vec<Dirichlet>,
    links: Vec<Links>,
    /// Where time starts.
    pub start: f64,
}

impl std::fmt::Debug for Conditions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let dofs: Vec<usize> = self.values.iter().map(|v| v.dofs.len()).collect();
        f.debug_struct("Conditions")
            .field("values", &dofs)
            .field("links", &self.links.len())
            .finish()
    }
}

/// The value given for (field, dof of it) at a point, if there is one.
pub type Given<'a> = dyn Fn(usize, usize, &[f64; 3]) -> Option<f64> + 'a;

/// Takes a dof, its masters, its value, and whether two such rows may differ.
type RowFn<'a> = dyn FnMut(i32, &[(i32, f64)], Option<f64>, bool) + 'a;

/// Field, point, given value, wanted value.
type Mismatch = (usize, [f64; 3], f64, f64);

/// Dofs for which two `[[bc]]` tables have different values.
#[derive(Clone, Debug)]
pub struct Shared {
    /// The table that counts, and the other one.
    pub tables: (usize, usize),
    /// The field.
    pub field: usize,
    /// How many dofs.
    pub dofs: usize,
    /// The point of the first one.
    pub at: [f64; 3],
    /// What the two tables say there.
    pub values: (f64, f64),
}

impl Conditions {
    /// Puts the conditions together and checks that they agree: two rows
    /// for one dof must mean the same, without loops (D-022).
    pub fn new(list: Vec<Condition>, fields: &[FieldSpace], start: f64) -> Res<Conditions> {
        let mut c = Conditions {
            start,
            ..Conditions::default()
        };
        for x in list {
            c.values.extend(x.values);
            c.links.extend(x.links);
        }
        for (i, f) in fields.iter().enumerate() {
            c.check(i, f)?;
        }
        Ok(c)
    }

    /// Every row of one field at `t`, the ones that count or, with `all`,
    /// also those whose dof has one already.
    fn each(
        &self,
        i: usize,
        space: &FunctionSpace,
        t: f64,
        deriv: u8,
        mut row: impl FnMut(i32, &[(i32, f64)], Option<f64>, bool),
    ) -> Res<()> {
        // `rate`: the right sides are the derivative already.
        let list = |c: &Constraints, rate: bool, row: &mut RowFn<'_>| {
            for k in 0..c.len() {
                let (dof, cols, vals) = c.row(k);
                let m: Vec<(i32, f64)> = cols.iter().copied().zip(vals.iter().copied()).collect();
                let of = |r: &Vec<f64>| if deriv == 0 || rate { r[k] } else { 0.0 };
                row(dof, &m, c.rhs.as_ref().map(of), false);
            }
        };
        list(space.constraints(), false, &mut row);
        for v in self.values.iter().filter(|v| v.field == i) {
            let kernel = matches!(v.values, Values::Given(_));
            for (dof, g) in v.dofs.iter().zip(v.at(t, deriv)?) {
                row(*dof, &[], Some(g), kernel);
            }
        }
        for l in self.links.iter().filter(|l| l.field == i) {
            match &l.rows {
                Rows::Fixed(c) => list(c, false, &mut row),
                Rows::Module(m) => list(&m.rows(t, deriv)?, true, &mut row),
            }
        }
        Ok(())
    }

    /// The rows of field `i` at `t`, or their `deriv`-th time derivative.
    pub fn rows(&self, i: usize, space: &FunctionSpace, t: f64, deriv: u8) -> Res<Constraints> {
        let mut c = Constraints::new();
        let mut seen = BTreeSet::new();
        self.each(i, space, t, deriv, |dof, masters, g, _| {
            if seen.insert(dof) {
                c.push(dof, masters, g);
            }
        })?;
        Ok(c)
    }

    fn check(&self, i: usize, f: &FieldSpace) -> Res<()> {
        type Row = (Vec<(i32, f64)>, f64, bool);
        let mut rows: HashMap<i32, Row> = HashMap::new();
        let mut again: Vec<(i32, Row)> = Vec::new();
        self.each(i, &f.space, self.start, 0, |dof, masters, g, kernel| {
            let r = (masters.to_vec(), g.unwrap_or(0.0), kernel);
            match rows.get(&dof) {
                Some(first) if first.2 && kernel => {}
                Some(_) => again.push((dof, r)),
                None => {
                    rows.insert(dof, r);
                }
            }
        })?;
        let name = format!("the conditions on {}", f.def.name);
        self.rows(i, &f.space, self.start, 0)?
            .check(f.space.num_dofs(), &name)
            .map_err(|e| ErrorObject::new(e.code(), e.to_string()).with_stage("bc"))?;
        // What a combination of dofs is once every row is used.
        let free = |sum: &[(i32, f64)], g: f64| {
            let (mut out, mut g) = (BTreeMap::new(), g);
            let mut todo = sum.to_vec();
            while let Some((d, c)) = todo.pop() {
                match rows.get(&d) {
                    Some((m, h, _)) => {
                        g += c * h;
                        todo.extend(m.iter().map(|(d, a)| (*d, a * c)));
                    }
                    None => *out.entry(d).or_insert(0.0) += c,
                }
            }
            (out, g)
        };
        for (dof, (masters, g, _)) in &again {
            let (a, ga) = free(&[(*dof, 1.0)], 0.0);
            let (b, gb) = free(masters, *g);
            let off = |x: f64, y: f64| (x - y).abs() > 1e-9 * (1.0 + x.abs().max(y.abs()));
            let keys: BTreeSet<&i32> = a.keys().chain(b.keys()).collect();
            let of = |m: &BTreeMap<i32, f64>, k: &i32| m.get(k).copied().unwrap_or(0.0);
            if off(ga, gb) || keys.iter().any(|k| off(of(&a, k), of(&b, k))) {
                let bs = f.space.dofmap().block_size();
                let at = f.space.dofmap().node_coords();
                let at = at.map(|x| format!(" at {:?}", x[*dof as usize / bs]));
                let m = format!(
                    "two conditions want different things of dof {dof} of {}{}: a value of {ga} from {} other dof(s), and {gb} from {}",
                    f.def.name,
                    at.unwrap_or_default(),
                    a.len(),
                    b.len()
                );
                return Err(ErrorObject::new(codes::SPACE_CONSTRAINT_CONFLICT, m).with_stage("bc"));
            }
        }
        Ok(())
    }

    /// Where two tables of the problem file give a dof different values, as
    /// on the corner of two sides: one entry for each pair of tables, with
    /// the table that counts first.
    pub fn shared(&self) -> Vec<Shared> {
        let mut out: Vec<Shared> = Vec::new();
        let mut first: HashMap<(usize, i32), (usize, usize)> = HashMap::new();
        for (n, v) in self.values.iter().enumerate() {
            let Values::Given(own) = &v.values else {
                continue;
            };
            let of = |v: &[Val], dof: i32| v[dof as usize % v.len()].clone();
            for (k, dof) in v.dofs.iter().enumerate() {
                let (m, i) = *first.entry((v.field, *dof)).or_insert((n, k));
                let Values::Given(other) = &self.values[m].values else {
                    continue;
                };
                if m == n {
                    continue;
                }
                let (a, b, x) = (of(other, *dof), of(own, *dof), self.values[m].points[i]);
                // Two values that agree at the start may part later.
                let times = [self.start, self.start + 0.37, self.start + 2.9];
                let mut differ = times.into_iter().filter_map(|t| {
                    let (a, b) = (a.at(&x, t), b.at(&x, t));
                    let off = (a - b).abs() > 1e-9 * a.abs().max(b.abs());
                    off.then_some((a, b))
                });
                let Some((a, b)) = differ.next() else {
                    continue;
                };
                let tables = (self.values[m].table, v.table);
                match out.iter_mut().find(|s| s.tables == tables) {
                    Some(s) => s.dofs += 1,
                    None => out.push(Shared {
                        tables,
                        field: v.field,
                        dofs: 1,
                        at: x,
                        values: (a, b),
                    }),
                }
            }
        }
        out
    }

    /// True when some value changes in time.
    pub fn vary(&self) -> bool {
        let values = self.values.iter().any(|v| match &v.values {
            Values::Given(v) => v.iter().any(Val::depends_on_t),
            Values::Module(m) => m.varies,
        });
        let module = |l: &Links| matches!(&l.rows, Rows::Module(m) if m.varies);
        values || self.links.iter().any(module)
    }

    /// The first boundary point where given values (`None` = not given)
    /// differ from the prescribed ones at `t`. `size` is the largest value
    /// given for a field.
    pub fn mismatch(
        &self,
        given: &Given<'_>,
        size: &dyn Fn(usize) -> f64,
        t: f64,
    ) -> Res<Option<Mismatch>> {
        let wanted = self.values.iter().map(|v| v.at(t, 0));
        let wanted = wanted.collect::<Res<Vec<_>>>()?;
        let mut sizes: BTreeMap<usize, f64> = BTreeMap::new();
        for (v, w) in self.values.iter().zip(&wanted) {
            let s = sizes.entry(v.field).or_insert_with(|| size(v.field));
            *s = w.iter().fold(*s, |s, b| s.max(b.abs()));
        }
        for (v, wanted) in self.values.iter().zip(wanted) {
            let tol = 1e-9 * sizes[&v.field];
            for ((dof, x), b) in v.dofs.iter().zip(&v.points).zip(wanted) {
                let Some(a) = given(v.field, *dof as usize, x) else {
                    continue;
                };
                if (a - b).abs() > tol {
                    return Ok(Some((v.field, *x, a, b)));
                }
            }
        }
        Ok(None)
    }
}

// ------------------------------------------------------------ bc modules

/// What a module answered, by time and derivative.
type Known<T> = Mutex<Vec<((u64, u8), Arc<T>)>>;

/// Answers kept: a step asks for the same few times over and over.
const KEPT: usize = 8;

/// A started bc module on its part of the boundary.
struct ModuleBc {
    host: Arc<Host>,
    id: InstanceId,
    /// Nodes of the boundary, and components per node.
    nodes: usize,
    ncomp: usize,
    unit: Unit,
    varies: bool,
    /// Time derivatives the module gives itself.
    derivatives: u8,
    /// Time difference for those it does not.
    h: f64,
    /// Points and tags, in blocks of at most `max_cells` points.
    blocks: Vec<(Arc<PxfObject>, Arc<PxfObject>)>,
    space: Arc<PxfObject>,
    num_dofs: usize,
    known_values: Known<Vec<f64>>,
    known_rows: Known<Constraints>,
}

impl ModuleBc {
    fn call(&self, op: &str, t: f64, port: &str, ty: &str) -> CallSpec {
        let mut s = CallSpec::run(op).param("t", json!(t)).output(port, ty);
        s.stage = Some(fem_ids::StageId::new("bc"));
        s
    }

    fn wrong(&self, msg: String) -> ErrorObject {
        let i = self.host.instance(self.id);
        let who = i.map(|i| i.record.id.to_string()).unwrap_or_default();
        ErrorObject::new(codes::HOST_PORT_TYPE, msg)
            .with_module(who)
            .with_stage("bc")
    }

    /// `make` unless the answer is known.
    fn once<T>(
        &self,
        known: &Known<T>,
        t: f64,
        k: u8,
        make: impl Fn(f64) -> Res<T>,
    ) -> Res<Arc<T>> {
        // The lock is held during the call: one call at a time (D-087).
        let mut known = known.lock().unwrap_or_else(|e| e.into_inner());
        let key = (if self.varies { t.to_bits() } else { 0 }, k);
        if let Some((_, v)) = known.iter().find(|x| x.0 == key) {
            return Ok(v.clone());
        }
        let v = Arc::new(make(t)?);
        if known.len() == KEPT {
            known.remove(0);
        }
        known.push((key, v.clone()));
        Ok(v)
    }

    /// `values` for some of the points.
    fn block(
        &self,
        t: f64,
        k: u8,
        points: &Arc<PxfObject>,
        tags: &Arc<PxfObject>,
    ) -> Res<Vec<f64>> {
        let mut s = self
            .call("values", t, "values", "Array")
            .input("points", points.clone())
            .input("tags", tags.clone());
        if k > 0 {
            s = s.param("derivative", json!(k));
        }
        let out = self.host.call(self.id, s)?;
        let o = out
            .output("values")
            .ok_or_else(|| self.wrong("values: the module returned none".into()))?;
        let a = o.array("values").map_err(pxf)?;
        let unit = a.unit().filter(|u| k == 0 && *u != Unit::ONE);
        if let Some(hint) = unit.and_then(|u| fem_units::check(self.unit, u).hint()) {
            let (have, want) = (unit.unwrap_or(Unit::ONE), self.unit);
            let m = format!(
                "values in {}, the field has {}",
                have.canonical(),
                want.canonical()
            );
            let e = ErrorObject::new(codes::UNITS_MISMATCH, m).with_hint(hint);
            self.host.unit_mismatch(e.with_stage("bc"))?;
        }
        a.to_vec().map_err(pxf)
    }

    /// The module's own answer for `values`.
    fn ask(&self, t: f64, k: u8) -> Res<Arc<Vec<f64>>> {
        self.once(&self.known_values, t, k, |t| {
            let mut v = Vec::with_capacity(self.nodes * self.ncomp);
            for (points, tags) in &self.blocks {
                v.extend(self.block(t, k, points, tags)?);
            }
            if v.len() != self.nodes * self.ncomp {
                return Err(self.wrong(format!(
                    "values: {} numbers for {} points and {} component(s)",
                    v.len(),
                    self.nodes,
                    self.ncomp
                )));
            }
            if v.iter().any(|x| !x.is_finite()) {
                return Err(self.wrong(format!("values: not finite at t = {t}")));
            }
            Ok(v)
        })
    }

    /// The `k`-th time derivative of `f` at `t` by central differences.
    fn difference(&self, t: f64, k: u8, f: &dyn Fn(f64) -> Res<Vec<f64>>) -> Res<Vec<f64>> {
        let h = if k == 1 { self.h } else { 10.0 * self.h };
        let (a, b) = (f(t - h)?, f(t + h)?);
        if a.len() != b.len() {
            return Err(self.wrong("the constrained dofs change in time".into()));
        }
        if k == 1 {
            return Ok(a.iter().zip(&b).map(|(a, b)| (b - a) / (2.0 * h)).collect());
        }
        let m = f(t)?;
        let mid = a.iter().zip(&b).zip(&m);
        Ok(mid.map(|((a, b), m)| (a - 2.0 * m + b) / (h * h)).collect())
    }

    /// The values, or their `k`-th time derivative.
    fn values(&self, t: f64, k: u8) -> Res<Vec<f64>> {
        if k > 0 && !self.varies {
            return Ok(vec![0.0; self.nodes * self.ncomp]);
        }
        if k <= self.derivatives {
            return Ok(self.ask(t, k)?.to_vec());
        }
        self.difference(t, k, &|t| Ok(self.ask(t, 0)?.to_vec()))
    }

    fn ask_rows(&self, t: f64) -> Res<Arc<Constraints>> {
        self.once(&self.known_rows, t, 0, |t| {
            let s = self
                .call("constraints", t, "constraints", "Constraints")
                .input("space", self.space.clone());
            let out = self.host.call(self.id, s)?;
            let o = out
                .output("constraints")
                .ok_or_else(|| self.wrong("constraints: the module returned none".into()))?;
            let n = o.meta()["num_dofs"].as_u64().unwrap_or(0) as usize;
            if n != self.num_dofs {
                let m = format!("constraints for {n} dofs, the space has {}", self.num_dofs);
                return Err(self.wrong(m));
            }
            Constraints::from_pxf(o, "").map_err(|e| self.wrong(e.to_string()))
        })
    }

    /// The rows, or their `k`-th time derivative.
    fn rows(&self, t: f64, k: u8) -> Res<Constraints> {
        let mut c = (*self.ask_rows(t)?).clone();
        if k > 0 {
            c.rhs = match (&c.rhs, self.varies) {
                (Some(_), true) => Some(self.difference(t, k, &|t| {
                    let c = self.ask_rows(t)?;
                    Ok(c.rhs.clone().unwrap_or_else(|| vec![0.0; c.len()]))
                })?),
                (r, _) => r.as_ref().map(|r| vec![0.0; r.len()]),
            };
        }
        Ok(c)
    }
}

fn pxf(e: fem_pxf::PxfError) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string())
}

/// When the run starts and how long its first step is.
#[derive(Copy, Clone, Debug)]
pub struct Clock {
    /// Start time.
    pub start: f64,
    /// First step.
    pub dt: f64,
}

/// The condition a bc module gives, with its first answer (D-097).
#[allow(clippy::too_many_arguments)]
pub fn module(
    ctx: &TaskCtx,
    mesh: &Mesh,
    fields: &[FieldSpace],
    bc: &Bc,
    (host, id): (Arc<Host>, InstanceId),
    u: &SlotUse,
    clock: Clock,
    d: &mut Diags,
) -> Option<Condition> {
    let p = &u.slot;
    let field = field_of(fields, bc, p, d)?;
    let tags = tags_of(mesh, &bc.on, p, d)?;
    let f = &fields[field];
    let make = || -> Res<Condition> {
        let b = Boundary::new(ctx, &f.space, &tags)?;
        let alloc = &host.allocator_for(id);
        let names: BTreeMap<String, i32> = mesh
            .tag_names(false)
            .iter()
            .map(|(k, v)| (v.clone(), *k))
            .collect();
        // A point is to a bc module what a cell is to the others.
        let most = host.instance(id);
        let most = most.and_then(|i| i.capability("max_cells")?.as_u64());
        let most = most.filter(|n| *n > 0).map_or(usize::MAX, |n| n as usize);
        let mut blocks = Vec::new();
        for (points, tags) in b.points.chunks(most).zip(b.tags.chunks(most)) {
            let mut x = PxfBuilder::of::<fem_pxf::types::Array>(alloc, json!({"name": "points"}));
            let unit = Some(mesh.length_unit());
            let s = x
                .array("values", DType::F64, &[points.len(), 3], unit)
                .map_err(pxf)?;
            x.fill_from(s, points.as_flattened()).map_err(pxf)?;
            let meta = json!({"name": "tags", "ids": names});
            let mut g = PxfBuilder::of::<fem_pxf::types::Array>(alloc, meta);
            let s = g
                .array("indices", DType::I32, &[tags.len()], None)
                .map_err(pxf)?;
            g.fill_from(s, tags).map_err(pxf)?;
            let (x, g) = (x.finish().map_err(pxf)?, g.finish().map_err(pxf)?);
            blocks.push((Arc::new(x), Arc::new(g)));
        }
        let cap = |k: &str| u.record.capability(k);
        let kinds = cap("kinds").and_then(Value::as_array).cloned();
        let kinds = kinds.unwrap_or_else(|| vec![json!("dirichlet")]);
        let space = f.space.dofmap().to_pxf(alloc, mesh.length_unit());
        let m = Arc::new(ModuleBc {
            host: host.clone(),
            id,
            nodes: b.nodes.len(),
            ncomp: f.def.ncomp,
            unit: f.def.unit,
            varies: cap("time_dependent").and_then(Value::as_bool) == Some(true),
            derivatives: cap("derivatives").and_then(Value::as_u64).unwrap_or(0) as u8,
            h: 1e-3 * if clock.dt > 0.0 { clock.dt } else { 1.0 },
            blocks,
            space: Arc::new(space.map_err(|e| ErrorObject::new(e.code(), e.to_string()))?),
            num_dofs: f.space.num_dofs(),
            known_values: Mutex::default(),
            known_rows: Mutex::default(),
        });
        let mut c = Condition::default();
        if kinds.contains(&json!("dirichlet")) {
            m.values(clock.start, 0)?;
            let (dofs, points) = b.dofs(f.def.ncomp, None);
            c.values = Some(Dirichlet {
                table: u
                    .slot
                    .trim_matches(|c: char| !c.is_ascii_digit())
                    .parse()
                    .unwrap_or(0),
                field,
                dofs,
                points,
                values: Values::Module(m.clone()),
            });
        }
        if kinds.iter().any(|k| k != "dirichlet") {
            m.rows(clock.start, 0)?;
            c.links = Some(Links {
                field,
                rows: Rows::Module(m),
            });
        }
        Ok(c)
    };
    match make() {
        Ok(c) => Some(c),
        Err(e) => {
            d.object(&e, p);
            None
        }
    }
}

// ------------------------------------------------------------ the kernel's own

fn field_of(fields: &[FieldSpace], bc: &Bc, p: &str, d: &mut Diags) -> Option<usize> {
    let i = fields.iter().position(|f| f.def.name == bc.field);
    if i.is_none() {
        d.error(
            codes::PLAN_UNKNOWN_FIELD,
            &format!("{p}.field"),
            format!("{} is not an unknown field", bc.field),
        );
    }
    i
}

fn tags_of(mesh: &Mesh, on: &BcOn, p: &str, d: &mut Diags) -> Option<Vec<i32>> {
    match tag_ids(mesh, &on.tags(), false) {
        Ok(t) => Some(t),
        Err(e) => {
            d.error(codes::PLAN_UNKNOWN_TAG, &format!("{p}.on"), e);
            None
        }
    }
}

/// The `[[bc]]` table number `table`, which has no module: Dirichlet values.
pub fn given(
    ctx: &TaskCtx,
    mesh: &Mesh,
    fields: &[FieldSpace],
    (bc, table): (&Bc, usize),
    ucx: &UnitCtx,
    d: &mut Diags,
) -> Option<Condition> {
    let p = &format!("bc[{table}]");
    let i = field_of(fields, bc, p, d)?;
    let def = &fields[i].def;
    let Some(v) = &bc.value else {
        let m = "a bc entry needs a value, or a module in `use`";
        d.error(codes::PLAN_MISSING_KEY, p, m);
        return None;
    };
    let comp = match bc.params.get("component").map(|c| c.as_u64()) {
        None => None,
        Some(Some(c)) if (c as usize) < def.ncomp => Some(c as usize),
        Some(_) => {
            d.error(
                codes::PLAN_BAD_VALUE,
                &format!("{p}.params.component"),
                format!("component must be 0 to {}", def.ncomp - 1),
            );
            return None;
        }
    };
    let values = match comp {
        None => ucx.values(v, def.ncomp),
        Some(_) => ucx.value(v).map(|v| vec![v; def.ncomp]),
    };
    let values = match values {
        Ok(v) => v,
        Err(e) => {
            d.error(codes::PLAN_BAD_VALUE, &format!("{p}.value"), e);
            return None;
        }
    };
    let space = &fields[i].space;
    if space.extraction().is_some() && values.iter().any(|v| !matches!(v, Val::Const(..))) {
        let m = "the unknowns of this space are not values at points, so only a constant can be given; a bc module can set the rest";
        d.error(codes::PLAN_PROBLEM, &format!("{p}.value"), m);
        return None;
    }
    let tags = tags_of(mesh, &bc.on, p, d)?;
    match Boundary::new(ctx, space, &tags) {
        Ok(b) => {
            let (dofs, points) = b.dofs(def.ncomp, comp);
            Some(Condition {
                values: Some(Dirichlet {
                    table,
                    field: i,
                    dofs,
                    points,
                    values: Values::Given(values),
                }),
                links: None,
            })
        }
        Err(e) => {
            d.object(&e, p);
            None
        }
    }
}

/// The `[[constraint]]` tables (D-022).
pub fn tables(
    ctx: &TaskCtx,
    mesh: &Mesh,
    fields: &[FieldSpace],
    doc: &ProblemFile,
    d: &mut Diags,
) -> Vec<Condition> {
    let mut out = Vec::new();
    for (k, c) in doc.constraint.iter().enumerate() {
        if c.kind != ConstraintKind::Periodic {
            // Reported by `resolve`.
            continue;
        }
        for (n, pair) in c.pairs.iter().enumerate() {
            let at = format!("constraint[{k}].pairs[{n}]");
            let on = |side: &dyn ToString| tag_ids(mesh, &[side.to_string()], false);
            let (first, second) = match (on(&pair[0]), on(&pair[1])) {
                (Ok(a), Ok(b)) => (a, b),
                (Err(e), _) | (_, Err(e)) => {
                    d.error(codes::PLAN_UNKNOWN_TAG, &at, e);
                    continue;
                }
            };
            for (field, f) in fields.iter().enumerate() {
                match periodic(ctx, &f.space, &first, &second) {
                    Ok(rows) => out.push(Condition {
                        values: None,
                        links: Some(Links {
                            field,
                            rows: Rows::Fixed(rows),
                        }),
                    }),
                    Err(e) => d.object(&e, &at),
                }
            }
        }
    }
    out
}

/// The rows a mesh transform gives between the nodes of its mesh, for the
/// fields that have their unknowns there. A mesh that marks its hanging
/// faces needs none: the function spaces make their own, for every degree.
pub fn of_mesh(
    mesh: &Mesh,
    fields: &[FieldSpace],
    rows: &PxfObject,
    d: &mut Diags,
) -> Res<Vec<Condition>> {
    let c = Constraints::from_pxf(rows, "")
        .map_err(|e| ErrorObject::new(e.code(), e.to_string()).with_stage("mesh_transform"))?;
    let nodes = mesh.num_points();
    if rows.meta()["num_dofs"].as_u64() != Some(nodes as u64) {
        let m = format!("the constraints of a mesh are between its {nodes} nodes");
        return Err(ErrorObject::new(codes::HOST_PORT_TYPE, m).with_stage("mesh_transform"));
    }
    let mut out = Vec::new();
    for (field, f) in fields.iter().enumerate() {
        let map = f.space.dofmap();
        let mut dof_of = vec![-1; nodes];
        let mut cell = 0;
        for b in mesh.blocks() {
            if let fem_mesh::CellBlock::Fixed { conn, .. } = b {
                let nodes: Vec<i32> = conn.to_vec().map_err(|e| {
                    ErrorObject::new(e.code(), e.to_string()).with_stage("mesh_transform")
                })?;
                for (k, on) in nodes.chunks(conn.shape()[1]).enumerate() {
                    let dofs = map.cell(cell + k);
                    if on.len() == dofs.len() {
                        for (n, d) in on.iter().zip(dofs) {
                            dof_of[*n as usize] = *d;
                        }
                    }
                }
            }
            cell += b.len();
        }
        let used = (0..c.len()).flat_map(|k| {
            let (row, cols, _) = c.row(k);
            std::iter::once(row).chain(cols.iter().copied())
        });
        if used.clone().any(|n| dof_of[n as usize] < 0) {
            if !mesh.has_hanging_faces() {
                d.error(
                    codes::PLAN_NOT_SUPPORTED,
                    &format!("fields.{}.space", f.def.name),
                    "constraints between mesh nodes are not supported yet for a field whose unknowns are elsewhere: the mesh transform can set hanging_faces instead",
                );
            }
            continue;
        }
        let bs = map.block_size() as i32;
        let mut own = Constraints::new();
        for k in 0..c.len() {
            let (row, cols, vals) = c.row(k);
            for s in 0..bs {
                let at = |n: i32| dof_of[n as usize] * bs + s;
                let m: Vec<_> = cols.iter().zip(vals).map(|(n, v)| (at(*n), *v)).collect();
                own.push(at(row), &m, c.rhs.as_ref().map(|r| r[k]));
            }
        }
        out.push(Condition {
            values: None,
            links: Some(Links {
                field,
                rows: Rows::Fixed(own),
            }),
        });
    }
    Ok(out)
}

/// Ties the nodes on `second` to those on `first`, which it is a shifted
/// copy of.
fn periodic(
    ctx: &TaskCtx,
    space: &FunctionSpace,
    first: &[i32],
    second: &[i32],
) -> Res<Constraints> {
    let bad = |m: String| ErrorObject::new(codes::PLAN_PROBLEM, m).with_stage("bc");
    if space.elements().iter().any(|e| e.spec().continuity != "H1") {
        let m = "periodic boundaries need a continuous space, whose unknowns the two sides can share; use a facet term for a discontinuous one";
        return Err(bad(m.into()));
    }
    let (a, b) = (
        Boundary::new(ctx, space, first)?,
        Boundary::new(ctx, space, second)?,
    );
    if a.nodes.len() != b.nodes.len() {
        return Err(bad(format!(
            "the two sides have {} and {} nodes; a periodic mesh has the same on both",
            a.nodes.len(),
            b.nodes.len()
        )));
    }
    let low = |b: &Boundary| {
        let least = |i: usize| b.points.iter().map(|p| p[i]).fold(f64::INFINITY, f64::min);
        [least(0), least(1), least(2)]
    };
    let high = |i: usize| {
        let all = a.points.iter().chain(&b.points).map(|p| p[i]);
        all.fold(f64::NEG_INFINITY, f64::max)
    };
    let (la, lb) = (low(&a), low(&b));
    let size = (0..3)
        .map(|i| high(i) - la[i].min(lb[i]))
        .fold(0.0, f64::max);
    // Nodes by cells of a grid far finer than the mesh.
    let tol = 1e-6 * size.max(f64::MIN_POSITIVE);
    let key = |p: &[f64; 3], low: &[f64; 3], off: [i64; 3]| -> [i64; 3] {
        std::array::from_fn(|i| ((p[i] - low[i]) / tol).round() as i64 + off[i])
    };
    let mut at = HashMap::new();
    for (n, p) in a.nodes.iter().zip(&a.points) {
        at.insert(key(p, &la, [0; 3]), *n);
    }
    let near = |p: &[f64; 3]| {
        let steps = [0, -1, 1];
        let all = steps
            .iter()
            .flat_map(|x| steps.iter().map(move |y| (*x, *y)));
        let mut all = all.flat_map(|(x, y)| steps.iter().map(move |z| [x, y, *z]));
        all.find_map(|o| at.get(&key(p, &lb, o)).copied())
    };
    let bs = space.dofmap().block_size() as i32;
    let mut c = Constraints::new();
    for (n, p) in b.nodes.iter().zip(&b.points) {
        let m = near(p).ok_or_else(|| {
            bad(format!(
                "no node on the first side matches the one at {p:?}; a periodic mesh has the same nodes on both"
            ))
        })?;
        // A node on both sides (a closed ring) is its own copy.
        if m != *n {
            for s in 0..bs {
                c.push(n * bs + s, &[(m * bs + s, 1.0)], None);
            }
        }
    }
    Ok(c)
}

/// The nodes in the closure of tagged boundary facets.
struct Boundary {
    /// Ascending.
    nodes: Vec<i32>,
    points: Vec<[f64; 3]>,
    /// A tag of each node.
    tags: Vec<i32>,
}

impl Boundary {
    fn new(ctx: &TaskCtx, space: &FunctionSpace, tags: &[i32]) -> Res<Boundary> {
        let mesh = space.mesh();
        let dm = space.dofmap();
        let pts = dm.node_coords().ok_or_else(|| {
            ErrorObject::new(codes::PLAN_PROBLEM, "Dirichlet values need a nodal space")
        })?;
        let mut nodes: BTreeMap<i32, i32> = BTreeMap::new();
        for &tag in tags {
            let plan = AssemblyPlan::new(ctx, space, MeasureKind::Ds, &[tag], None, 0)
                .map_err(|e| ErrorObject::new(e.code(), e.to_string()).with_stage("bc"))?;
            if plan.work.is_empty() {
                return Err(crate::system::no_facet(mesh, tag, MeasureKind::Ds));
            }
            for w in &plan.work {
                let b = w.block as usize;
                let el = &space.elements()[b];
                let cell = mesh.blocks()[b]
                    .refcell()
                    .ok_or_else(|| ErrorObject::new(codes::PLAN_PROBLEM, "polyhedral cell"))?;
                let fd = cell.dim - 1;
                // The facets of a line are its ends.
                let end = [w.facet];
                let fv = cell.sub_entities(fd).get(w.facet as usize);
                let fv = fv.map_or(&end[..], |v| &v[..]);
                let mut local: Vec<u16> = el.entity_dofs(fd, w.facet as usize).to_vec();
                for v in fv.iter() {
                    local.extend_from_slice(el.entity_dofs(0, *v as usize));
                }
                for d in 1..fd {
                    for (e, verts) in cell.sub_entities(d).iter().enumerate() {
                        if verts.iter().all(|x| fv.contains(x)) {
                            local.extend_from_slice(el.entity_dofs(d, e));
                        }
                    }
                }
                let mut ex = space.extractor(w.block, &w.cells);
                for (k, &c) in w.cells.iter().enumerate() {
                    let cn = dm.cell(c as usize);
                    let e = ex
                        .get(k)
                        .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
                    match e {
                        None => {
                            for &l in &local {
                                nodes.entry(cn[l as usize]).or_insert(tag);
                            }
                        }
                        // The dofs whose functions are not 0 there.
                        Some((c, _, m)) => {
                            for (i, n) in cn.iter().enumerate() {
                                if local.iter().any(|&l| c[i * m + l as usize].abs() > 1e-14) {
                                    nodes.entry(*n).or_insert(tag);
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(Boundary {
            points: nodes.keys().map(|&n| pts[n as usize]).collect(),
            tags: nodes.values().copied().collect(),
            nodes: nodes.into_keys().collect(),
        })
    }

    /// The dofs at the nodes, all components or `comp`, with their points.
    fn dofs(&self, bs: usize, comp: Option<usize>) -> (Vec<i32>, Vec<[f64; 3]>) {
        let of = |(n, x): (&i32, &[f64; 3])| {
            let (n, x) = (*n, *x);
            let own = (0..bs).filter(move |c| comp.is_none_or(|k| k == *c));
            own.map(move |c| (n * bs as i32 + c as i32, x))
        };
        self.nodes.iter().zip(&self.points).flat_map(of).unzip()
    }
}

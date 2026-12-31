//! qp_state fields (D-041): numbers the kernel keeps at the quadrature
//! points of every cell. The store owns them, with a committed and a trial
//! copy (fem-store). Forms read the committed values as known fields; a
//! compiled kernel or a formulation module writes the new ones, once for
//! each accepted solution.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use fem_assembly::{Points, RuleSource, quadrature::Rule};
use fem_form::{LocalKernel, MeasureKind, NodeKind, OutKind, RefKernel};
use fem_ids::codes;
use fem_mesh::Mesh;
use fem_plan::diag::Diags;
use fem_plan::lower::PointDef;
use fem_plan::units::Val;
use fem_runtime::TaskCtx;
use fem_schema::ErrorObject;
use fem_shm::Segment;
use fem_units::Unit;

use crate::engine::{Engine, Res};
use crate::system::{At, Op, Part, System, asm, frm, point_fn};

/// Quadrature modules by field.
pub type PointRules = BTreeMap<String, Arc<dyn RuleSource>>;

/// One qp_state field.
pub struct PointField {
    /// Its name, size, quadrature degree and unit.
    pub def: PointDef,
    /// Numbers in the whole field.
    pub len: usize,
    /// Where the values of each cell block start.
    first: Vec<usize>,
    rules: Option<Arc<dyn RuleSource>>,
    /// The committed values.
    now: RwLock<Option<Segment>>,
}

impl std::fmt::Debug for PointField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PointField")
            .field("def", &self.def)
            .field("len", &self.len)
            .finish()
    }
}

/// A kernel that writes qp_state fields.
#[derive(Clone, Debug)]
pub(crate) struct Writer {
    /// The fields: one of a compiled kernel, all its own of a module.
    fields: Vec<String>,
    /// Its place among the parts of the operator.
    part: usize,
}

/// The committed values of every qp_state field, for one assembly.
pub(crate) type Held<'a> = BTreeMap<&'a str, (&'a PointField, Vec<f64>)>;

fn wrong(m: String) -> ErrorObject {
    ErrorObject::new(codes::PLAN_PROBLEM, m)
}

impl PointField {
    fn new(mesh: &Mesh, def: PointDef, rules: Option<Arc<dyn RuleSource>>) -> Res<PointField> {
        let mut first = Vec::new();
        let mut len = 0;
        for b in mesh.blocks() {
            let cell = b
                .refcell()
                .ok_or_else(|| wrong("a qp_state field needs cells with a fixed shape".into()))?;
            let rule = fem_assembly::rule_on(rules.as_deref(), cell, def.degree).map_err(asm)?;
            first.push(len);
            len += b.len() * rule.points.len() * def.ncomp;
        }
        Ok(PointField {
            def,
            len,
            first,
            rules,
            now: RwLock::default(),
        })
    }

    /// Where the committed values are from now on.
    pub fn set(&self, s: Segment) {
        *self.now.write().unwrap_or_else(|e| e.into_inner()) = Some(s);
    }

    fn read(&self) -> Res<Vec<f64>> {
        let now = self.now.read().unwrap_or_else(|e| e.into_inner());
        match &*now {
            Some(s) => Engine::read_slot(s),
            None => Ok(vec![0.0; self.len]),
        }
    }

    pub(crate) fn view<'a>(&'a self, values: &'a [f64]) -> Points<'a> {
        Points {
            size: self.def.ncomp,
            first: &self.first,
            values,
        }
    }

    /// The degree and the rules an integral that reads the field uses.
    pub(crate) fn rule(&self) -> (u8, Option<&dyn RuleSource>) {
        (self.def.degree, self.rules.as_deref())
    }

    fn same_rule(&self, o: &PointField) -> bool {
        let same = match (&self.rules, &o.rules) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        same && self.def.degree == o.def.degree
    }
}

impl System {
    /// Makes room for the qp_state fields of the forms and checks how the
    /// forms read them.
    pub fn with_points(mut self, mesh: &Mesh, rules: &PointRules, d: &mut Diags) -> System {
        for def in self.forms.points.clone() {
            let at = format!("fields.{}", def.name);
            match PointField::new(mesh, def.clone(), rules.get(&def.name).cloned()) {
                Ok(p) => self.points.push(p),
                Err(e) => d.object(&e, &at),
            }
        }
        let mut bad = Vec::new();
        for p in self.ops().flat_map(|o| &o.parts) {
            let read: Vec<&PointField> = self.reads(p).collect();
            let Some(first) = read.first() else { continue };
            if p.key.1 != MeasureKind::Dx {
                bad.push(format!(
                    "{}: the qp_state field {} lives inside the cells and has no values on facets",
                    p.form.text(),
                    first.def.name
                ));
            }
            if let Some(o) = read.iter().find(|o| !first.same_rule(o)) {
                bad.push(format!(
                    "{}: the qp_state fields {} and {} live at different quadrature points; give both the same space.degree",
                    p.form.text(),
                    first.def.name,
                    o.def.name
                ));
            }
        }
        for m in bad {
            d.error(codes::PLAN_PROBLEM, "equations.weak_form", m);
        }
        if let Err(e) = self.find_writers() {
            d.object(&e, "equations");
        }
        self
    }

    /// The qp_state fields a kernel reads.
    fn reads<'a>(&'a self, p: &'a Part) -> impl Iterator<Item = &'a PointField> {
        let needs = p.kernel.needs().coefficients.iter();
        needs.filter_map(|c| self.points.iter().find(|p| p.def.name == c.name))
    }

    /// The quadrature a kernel must use when it reads qp_state fields.
    pub(crate) fn point_rule<'a>(
        &'a self,
        p: &'a Part,
    ) -> Option<(u8, Option<&'a dyn RuleSource>)> {
        self.reads(p).next().map(PointField::rule)
    }

    /// The committed values of the fields these operators read.
    pub(crate) fn held<'a>(&'a self, ops: &[(f64, &'a Op)]) -> Res<Held<'a>> {
        let mut out = Held::new();
        for p in ops.iter().flat_map(|(_, o)| &o.parts) {
            for f in self.reads(p) {
                if !out.contains_key(f.def.name.as_str()) {
                    out.insert(&f.def.name, (f, f.read()?));
                }
            }
        }
        Ok(out)
    }

    /// The vector operator whose kernels write qp_state fields: the
    /// residual, or F(t, u) of a time problem.
    fn writing(&self) -> Option<&Op> {
        match self.forms.transient() {
            true => self.rhs.as_ref(),
            false => Some(&self.residual),
        }
    }

    /// Which kernels write which field, once the kernels are there.
    pub(crate) fn find_writers(&mut self) -> Res<()> {
        if self.forms.module.is_some() {
            // Every integral of the module over the cells gets the whole
            // solution, so one call for each block is enough.
            let fields: Vec<String> = self.forms.written().map(|p| p.name.clone()).collect();
            let mut parts = self.writing().into_iter().flat_map(|o| &o.parts);
            let part = parts.position(|p| p.key.1 == MeasureKind::Dx);
            let part = part.filter(|_| !fields.is_empty());
            self.writers = part
                .map(|part| Writer { fields, part })
                .into_iter()
                .collect();
            return Ok(());
        }
        let mut found: BTreeMap<String, usize> = BTreeMap::new();
        for (i, p) in self.writing().iter().flat_map(|o| &o.parts).enumerate() {
            for k in p.compiled.iter().flatten() {
                let Some(q) = &k.needs().qp_state else {
                    continue;
                };
                if *found.entry(q.name.clone()).or_insert(i) != i {
                    return Err(wrong(format!(
                        "two kernels write the qp_state field {}; one integral must hold all of it",
                        q.name
                    )));
                }
            }
        }
        let one = |(name, part)| Writer {
            fields: vec![name],
            part,
        };
        self.writers = found.into_iter().map(one).collect();
        Ok(())
    }

    /// Checks that a kernel with the quadrature `rules` (one per cell
    /// block) can write `name`, and gives its size.
    pub(crate) fn writable(&self, name: &str, block: usize, rule: &Rule) -> Res<usize> {
        let f = self.points.iter().find(|f| f.def.name == name);
        let f = f.ok_or_else(|| wrong(format!("{name} is not a qp_state field")))?;
        let cell = self.mesh.blocks()[block].refcell();
        let cell = cell.ok_or_else(|| wrong("no fixed cells".into()))?;
        let own = fem_assembly::rule_on(f.rules.as_deref(), cell, f.def.degree).map_err(asm)?;
        if own.points != rule.points {
            return Err(wrong(format!(
                "the kernel that writes {name} has other quadrature points than the field: let its form read {name}"
            )));
        }
        Ok(f.def.ncomp)
    }

    /// The new values of every field a kernel writes, at the accepted
    /// solution `at`.
    pub fn new_points(&self, ctx: &TaskCtx, at: At<'_>) -> Res<Vec<(String, Vec<f64>)>> {
        let mut out = Vec::new();
        let Some(op) = self.writing() else {
            return Ok(out);
        };
        for w in &self.writers {
            let of = |name: &String| {
                let f = self.points.iter().find(|f| f.def.name == *name);
                f.ok_or_else(|| wrong(format!("{name} is not a qp_state field")))
            };
            let fields = w.fields.iter().map(of).collect::<Res<Vec<_>>>()?;
            // The numbers of all its fields side by side, point by point.
            // The fields have the same points: the integral reads them all.
            let size: usize = fields.iter().map(|f| f.def.ncomp).sum();
            let Some(one) = fields.first() else { continue };
            let points = one.len / one.def.ncomp;
            let mut old = vec![0.0; points * size];
            let mut start = 0;
            for f in &fields {
                let (n, v) = (f.def.ncomp, f.read()?);
                for (to, v) in old.chunks_mut(size).zip(v.chunks(n)) {
                    to[start..start + n].copy_from_slice(v);
                }
                start += n;
            }
            let first: Vec<usize> = one.first.iter().map(|k| k / one.def.ncomp * size).collect();
            let view = Points {
                size,
                first: &first,
                values: &old,
            };
            let mut new = old.clone();
            self.with_integrals(&self.plans, &[(1.0, op)], at, |ints| {
                let (plan, i) = &ints[w.part];
                fem_assembly::update_points(ctx, plan, i, view, &mut new).map_err(asm)
            })?;
            let mut start = 0;
            for f in &fields {
                let n = f.def.ncomp;
                let v = new.chunks(size).flat_map(|p| &p[start..start + n]);
                out.push((f.def.name.clone(), v.copied().collect()));
                start += n;
            }
        }
        Ok(out)
    }

    /// The value of an expression, written like one of the weak form, at
    /// every quadrature point of the qp_state field `name`: what a module
    /// should write there, by the reference evaluator (D-134).
    pub fn point_values(&self, ctx: &TaskCtx, name: &str, expr: &str, at: At<'_>) -> Res<Vec<f64>> {
        let f = self.points.iter().find(|f| f.def.name == name);
        let f = f.ok_or_else(|| wrong(format!("{name} is not a qp_state field")))?;
        let (n, unit) = (f.def.ncomp, f.def.unit);
        // A test function of the field's own shape beside those of the form.
        let mut sym = self.forms.symbols.clone();
        sym.trial("conform_u", n, unit)
            .test("conform_v", "conform_u");
        let text = format!("inner({expr}, conform_v)*dx");
        let form = fem_form::parse_form(&text, &sym).map_err(frm)?;
        let node = match &form.terms[..] {
            [t] => beside_test(&form.graph, t.expr),
            _ => None,
        };
        let node = node.ok_or_else(|| wrong(format!("{expr} is not one expression")))?;
        let kernel = RefKernel::qp_update(&form, name, node).map_err(frm)?;
        let op = Op {
            parts: vec![Part {
                key: (0, MeasureKind::Dx, vec![]),
                trial: None,
                form,
                fields: Default::default(),
                x: false,
                kernel,
                compiled: vec![],
            }],
            out: OutKind::Vector,
            whole: None,
        };
        let plan = fem_assembly::AssemblyPlan::new(
            ctx,
            &self.fields[0].space,
            MeasureKind::Dx,
            &[],
            None,
            0,
        );
        let plans = [(op.parts[0].key.clone(), plan.map_err(asm)?)].into();
        let old = f.read()?;
        let mut out = old.clone();
        let (degree, rules) = f.rule();
        self.with_integrals(&plans, &[(1.0, &op)], at, |ints| {
            let (plan, i) = &ints[0];
            let i = fem_assembly::Integral {
                degree: Some(degree),
                rules,
                ..*i
            };
            fem_assembly::update_points(ctx, plan, &i, f.view(&old), &mut out).map_err(asm)
        })?;
        Ok(out)
    }

    /// What field `i` starts with: `given` at every quadrature point.
    pub fn first_points(
        &self,
        ctx: &TaskCtx,
        i: usize,
        given: Option<&[Val]>,
        t: f64,
    ) -> Res<Vec<f64>> {
        let f = &self.points[i];
        let mut out = vec![f.def.initial; f.len];
        let Some(v) = given else {
            return Ok(out);
        };
        let mut sym = fem_form::Symbols::new(self.mesh.dim, self.mesh.gdim);
        sym.trial("u", v.len(), Unit::ONE)
            .test("w", "u")
            .coefficient("g", v.len(), Unit::ONE);
        let form = fem_form::parse_form("inner(g, w)*dx", &sym).map_err(frm)?;
        let g = given_node(&form.graph, form.terms[0].expr);
        let g = g.ok_or_else(|| wrong("the form lost its coefficient".into()))?;
        let kernel = RefKernel::qp_update(&form, &f.def.name, g).map_err(frm)?;
        debug_assert_eq!(kernel.needs().out, OutKind::Scalar);
        let space = &*self.fields[0].space;
        let plan = fem_assembly::AssemblyPlan::new(ctx, space, MeasureKind::Dx, &[], None, 0)
            .map_err(asm)?;
        let func = point_fn(v);
        let coeffs = [fem_assembly::CoeffSource::Function {
            size: v.len(),
            f: func.as_ref() as &fem_assembly::PointFn,
        }];
        let (degree, rules) = f.rule();
        let integral = fem_assembly::Integral {
            kernel: &kernel,
            compiled: &[],
            test: space,
            trial: None,
            coeffs: &coeffs,
            scale: 1.0,
            time: t,
            degree: Some(degree),
            place: Default::default(),
            rules,
        };
        let old = out.clone();
        fem_assembly::update_points(ctx, &plan, &integral, f.view(&old), &mut out).map_err(asm)?;
        Ok(out)
    }
}

/// The other factor of a term `expr * v` or `inner(expr, v)`.
fn beside_test(g: &fem_form::Graph, id: fem_form::ExprId) -> Option<fem_form::ExprId> {
    let args = g.args(id);
    let test = |a: &fem_form::ExprId| matches!(g.node(*a).kind, NodeKind::Test(_));
    match args.len() == 2 && args.iter().any(test) {
        true => args.into_iter().find(|a| !test(a)),
        false => None,
    }
}

fn given_node(g: &fem_form::Graph, id: fem_form::ExprId) -> Option<fem_form::ExprId> {
    match &g.node(id).kind {
        NodeKind::Coef(_) => Some(id),
        _ => g.args(id).into_iter().find_map(|a| given_node(g, a)),
    }
}

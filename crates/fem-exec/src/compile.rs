//! Compiled kernels (D-030): the form_compiler module turns each integral
//! into a library, once per form, elements and rule (`.fem/cache`, D-039).
//! A kernel is used only after it agreed with the reference evaluator on a
//! sample; else that evaluator stays in place, with a warning.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fem_assembly::Integral;
use fem_form::{BasisView, LocalKernel, MeasureKind, OutKind};
use fem_host::plugs::{CompiledKernel, element_spec};
use fem_host::{CallSpec, Host, InstanceId, ModuleRecord, list_item};
use fem_ids::{codes, warnings};
use fem_mesh::RefCell;
use fem_pxf::{DType, PxfBuilder, PxfObject};
use fem_schema::ErrorObject;
use fem_space::{BasisTable, Element};
use fem_store::CacheKey;
use fem_units::Unit;
use serde_json::{Value, json};

use crate::engine::{Engine, Res, store_err};
use crate::system::{Part, System, asm};

/// How far a compiled kernel may be from the reference evaluator, relative
/// to the largest entry.
const TOLERANCE: f64 = 1e-12;

/// Kernels by who evaluates them, counted per integral and cell block.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Compiled.
    pub compiled: usize,
    /// Of those, found in the cache.
    pub cached: usize,
    /// Left to the reference evaluator.
    pub reference: usize,
}

/// The started form_compiler module.
pub struct Compiler {
    host: Arc<Host>,
    id: InstanceId,
    record: Arc<ModuleRecord>,
    params: Value,
    engine: Arc<Engine>,
    /// Where the module writes.
    dir: PathBuf,
}

impl std::fmt::Debug for Compiler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Compiler")
            .field(&self.record.label())
            .finish()
    }
}

fn pxf(e: fem_pxf::PxfError) -> ErrorObject {
    ErrorObject::new(e.code(), e.to_string())
}

/// The qp_state field the kernel of a library writes.
fn state_of(o: &PxfObject) -> Option<String> {
    let mut kernels = o.meta()["kernels"].as_array()?.iter();
    kernels.find_map(|k| k["qp_state"].as_str().map(str::to_string))
}

/// `(library, hash)` as `CompiledFormulation/1.0` says them, if the file
/// is there and is the one it speaks of.
fn library_of(o: &PxfObject) -> Option<(PathBuf, String)> {
    let text = |k: &str| o.meta()[k].as_str().map(str::to_string);
    let (path, hash) = (PathBuf::from(text("library")?), text("hash")?);
    let bytes = std::fs::read(&path).ok()?;
    (blake3::hash(&bytes).to_hex().as_str() == hash).then_some((path, hash))
}

impl Compiler {
    /// A started module, which writes its libraries below `dir`.
    pub fn new(
        host: Arc<Host>,
        id: InstanceId,
        record: Arc<ModuleRecord>,
        params: Value,
        engine: Arc<Engine>,
        dir: PathBuf,
    ) -> Compiler {
        Compiler {
            host,
            id,
            record,
            params,
            engine,
            dir,
        }
    }

    fn list(&self, key: &str) -> Vec<String> {
        let l = self.record.capability(key).and_then(Value::as_array);
        let l = l.into_iter().flatten().filter_map(Value::as_str);
        l.map(str::to_string).collect()
    }

    /// Whether the module says it takes such an integral.
    fn takes(&self, p: &Part, cell: &RefCell, elements: &[Arc<dyn Element>]) -> bool {
        let kernels = self.list("kernels");
        let kind = match p.key.1 {
            MeasureKind::Dx => "cell",
            _ => "facet",
        };
        let cells = self.list("cell_types");
        let order = self.record.capability("max_order").and_then(Value::as_u64);
        let order = order.unwrap_or(1);
        (kernels.iter().any(|k| k == kind) || kernels.is_empty() && kind == "cell")
            && (cells.is_empty() || cells.contains(&cell.name))
            && elements.iter().all(|e| u64::from(e.spec().order) <= order)
            && p.kernel.needs().ext_ops.is_empty()
            && !(cell.dim == 1 && kind == "facet")
    }

    /// The kernels of one integral, by cell block.
    pub(crate) fn part(
        &self,
        sys: &System,
        p: &Part,
        i: &Integral<'_>,
        counts: &mut Counts,
    ) -> Res<Vec<Option<Arc<dyn LocalKernel>>>> {
        let mut out: Vec<Option<Arc<dyn LocalKernel>>> = Vec::new();
        for (b, block) in i.test.mesh().blocks().iter().enumerate() {
            let Some(cell) = block.refcell() else {
                out.push(None);
                continue;
            };
            let needs = p.kernel.needs();
            let of = |k: usize| match needs.trial == Some(k) {
                true => i.trial.unwrap_or(i.test).elements()[b].clone(),
                false => i.test.elements()[b].clone(),
            };
            let elements: Vec<_> = (0..needs.fields.len()).map(of).collect();
            if !self.takes(p, cell, &elements) {
                counts.reference += 1;
                out.push(None);
                continue;
            }
            let mut state = None;
            let made = self.kernel(p, i, b, cell, &elements, &mut state);
            let made = made.and_then(|(k, cached)| {
                let Some(name) = &state else {
                    return Ok((k, cached));
                };
                let needs = p.kernel.needs();
                if (needs.out, needs.measure) != (OutKind::Vector, MeasureKind::Dx) {
                    let m = format!("only a vector kernel over dx can write {name}");
                    return Err(ErrorObject::new(codes::PLAN_PROBLEM, m));
                }
                let rule = i.rule_on(cell, i.degree_on(b)).map_err(asm)?;
                let size = sys.writable(name, b, &rule)?;
                let shape = fem_form::Shape::of_components(size);
                let name = name.clone();
                Ok((k.with_state(fem_form::QpNeed { name, shape }), cached))
            });
            match made {
                Ok((k, cached)) => {
                    counts.compiled += 1;
                    counts.cached += usize::from(cached);
                    out.push(Some(Arc::new(k)));
                }
                // Nothing else writes the field.
                Err(e) if state.is_some() => {
                    let e = e.with_module(self.record.id.as_str());
                    return Err(e.with_stage("local_forms"));
                }
                Err(e) => {
                    counts.reference += 1;
                    let m = format!(
                        "{}: {} ({}); the reference evaluator runs {}",
                        self.record.label(),
                        e.message,
                        e.code.as_str(),
                        p.form.text()
                    );
                    let w = ErrorObject::new(warnings::FORM_COMPILER_FALLBACK, m);
                    let w = w.with_module(self.record.id.as_str());
                    self.host.warn(w.with_cause(e));
                    out.push(None);
                }
            }
        }
        Ok(out)
    }

    /// The library for one integral on one cell type, from the cache or the
    /// module, checked; and whether it came from the cache.
    fn kernel(
        &self,
        p: &Part,
        i: &Integral<'_>,
        block: usize,
        cell: &RefCell,
        elements: &[Arc<dyn Element>],
        state: &mut Option<String>,
    ) -> Res<(CompiledKernel, bool)> {
        let needs = p.kernel.needs();
        let alloc = self.host.allocator();
        let degree = i.degree_on(block);
        let on = match needs.measure {
            MeasureKind::Dx => cell.name.clone(),
            _ => match (cell.dim, cell.sub_entities(cell.dim - 1)[0].len()) {
                (2, _) => "line".to_string(),
                (_, 3) => "tri".to_string(),
                _ => "quad".to_string(),
            },
        };
        let rule = match needs.measure {
            MeasureKind::Dx => i.rule_on(cell, degree),
            _ => i.rule(&on, degree),
        };
        let rule = rule.map_err(asm)?;
        let specs = elements
            .iter()
            .map(|e| element_spec(alloc, e.as_ref()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(pxf)?;
        let form = fem_form::to_pxf(&p.form, alloc)
            .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
        let kind = match needs.out {
            OutKind::Matrix => "matrix",
            OutKind::Vector => "vector",
            OutKind::Scalar => "scalar",
        };
        let coefficients: Vec<&String> = needs.coefficients.iter().map(|c| &c.name).collect();
        let key = CacheKey::new(
            &self.record.id,
            &self.record.version.to_string(),
            &json!({
                "artifact": "compiled_kernel", "module": self.record.hash.to_hex(),
                "form": form.meta(), "out": kind, "cell": cell.name,
                "elements": specs.iter().map(|s| s.content_hash().to_hex()).collect::<Vec<_>>(),
                "rule": {"points": rule.points, "weights": rule.weights},
                "basis": needs.fields, "coefficients": coefficients,
                "params": self.params, "target": std::env::consts::ARCH,
            }),
        );
        let known = self.engine.store().cache_get(&key).map_err(store_err)?;
        *state = known.as_ref().and_then(state_of);
        let known = known.as_ref().and_then(library_of);
        let cached = known.is_some();
        let library = match known {
            Some((l, _)) => l,
            None => {
                let name = key.hash().to_hex();
                let dir = self.dir.join(&name[..16]);
                std::fs::create_dir_all(&dir).map_err(|e| {
                    ErrorObject::new(codes::STORE_SPILL_IO, format!("{}: {e}", dir.display()))
                })?;
                let mut spec = CallSpec::run("compile")
                    .param("targets", json!(["cpu"]))
                    .param("out", json!(kind))
                    .param("basis", json!(needs.fields))
                    .param("coefficients", json!(coefficients))
                    .param("dir", json!(dir.display().to_string()))
                    .input("form", Arc::new(form))
                    .input("rule", Arc::new(self.rule(&on, degree, &rule)?));
                for (k, s) in specs.into_iter().enumerate() {
                    spec = spec.input(&list_item("elements", k), Arc::new(s));
                }
                spec.stage = Some(fem_ids::StageId::new("local_forms"));
                let out = self.host.call(self.id, spec)?;
                *state = out.output("library").and_then(|o| state_of(o));
                self.keep(&key, out.output("library"))?
            }
        };
        let points = match needs.measure {
            MeasureKind::Dx => rule,
            // Any points of the cell do for a check.
            _ => i.rule_on(cell, 2).map_err(asm)?,
        };
        let k = self.checked(p, &library, elements, &points, i.test.mesh().gdim)?;
        Ok((k, cached))
    }

    fn rule(&self, on: &str, degree: u8, r: &fem_assembly::quadrature::Rule) -> Res<PxfObject> {
        let dim = if on == "line" {
            1
        } else {
            let three = r.points.iter().any(|p| p[2] != 0.0);
            2 + usize::from(three)
        };
        let meta = json!({"cell_type": on, "degree": degree});
        let mut b = PxfBuilder::of::<fem_pxf::types::QuadratureRule>(self.host.allocator(), meta);
        let shape = [r.points.len(), dim];
        let x = b.array("points", DType::F64, &shape, Some(Unit::ONE));
        let x = x.map_err(pxf)?;
        let w = b.array("weights", DType::F64, &[r.weights.len()], Some(Unit::ONE));
        let w = w.map_err(pxf)?;
        let flat: Vec<f64> = r.points.iter().flat_map(|p| p[..dim].to_vec()).collect();
        b.fill_from(x, &flat).map_err(pxf)?;
        b.fill_from(w, &r.weights).map_err(pxf)?;
        b.finish().map_err(pxf)
    }

    /// Copies what the module built into the cache; gives the copy.
    fn keep(&self, key: &CacheKey, made: Option<&Arc<PxfObject>>) -> Res<PathBuf> {
        let wrong = |m: String| ErrorObject::new(codes::HOST_PORT_TYPE, m);
        let made = made.ok_or_else(|| wrong("compile: the module gave no library".into()))?;
        let (from, _) = library_of(made).ok_or_else(|| {
            wrong(format!(
                "compile: {} is missing or does not have the hash the module gave",
                made.meta()["library"]
            ))
        })?;
        let mut store = self.engine.store();
        let to = store.cache_file(key, std::env::consts::DLL_EXTENSION);
        let io = |e: std::io::Error| {
            ErrorObject::new(codes::STORE_SPILL_IO, format!("{}: {e}", to.display()))
        };
        std::fs::create_dir_all(to.parent().unwrap_or(Path::new("."))).map_err(io)?;
        // Another run may use a file of that name: replace, never rewrite.
        let part = to.with_extension(format!("{}.part", std::process::id()));
        std::fs::copy(&from, &part).map_err(io)?;
        std::fs::rename(&part, &to).map_err(io)?;
        let mut meta = made.meta().clone();
        meta["library"] = json!(to.display().to_string());
        let o = PxfBuilder::of::<fem_pxf::types::CompiledFormulation>(self.host.allocator(), meta);
        let o = o.finish().map_err(pxf)?;
        store.cache_replace(key, &o).map_err(store_err)?;
        Ok(to)
    }

    /// Opens a library and compares it with the reference evaluator.
    fn checked(
        &self,
        p: &Part,
        library: &Path,
        elements: &[Arc<dyn Element>],
        points: &fem_assembly::quadrature::Rule,
        gdim: u8,
    ) -> Res<CompiledKernel> {
        let needs = p.kernel.needs();
        let mut tables = Vec::new();
        for e in elements {
            let mut t = BasisTable::default();
            e.tabulate(&points.points, u8::from(needs.basis_derivs), &mut t)
                .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
            tables.push((t, e.block_size()));
        }
        let dim = elements.first().map_or(gdim, |e| e.refcell().dim);
        let basis: Vec<BasisView<'_>> = tables
            .iter()
            .map(|(t, block)| BasisView {
                ndofs: t.ndofs,
                block: *block,
                dim: dim as usize,
                values: &t.values,
                derivs: &t.derivs,
            })
            .collect();
        let w = &points.weights;
        fem_form::Sample::new(needs, &basis, w, dim as usize, gdim as usize).with(|sample| {
            CompiledKernel::open(
                self.record.id.clone(),
                library,
                &p.kernel,
                sample,
                TOLERANCE,
            )
        })
    }
}

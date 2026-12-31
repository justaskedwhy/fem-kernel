//! Module-backed plugs (LLD 11, "The plugs fem-host implements"): kernel
//! traits whose implementation is a module.
//!
//! - [`ModuleElement`]: fem-space's `Element`, from an element/1 module
//!   (`describe` once, `tabulate` per point set).
//! - [`CompiledKernel`]: fem-form's `LocalKernel`, from a T2 library a
//!   form_compiler built; used only after `crosscheck` against the
//!   reference evaluator passes (D-030).
//! - [`ModuleOperator`]: fem-form's `OpEval`, one batched call of the
//!   operator's `eval_service` per batch (D-032, D-086, D-122).
//!
//! The plugs of a function_space module are in [`crate::space`].

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use fem_ids::{ModuleId, codes};
use fem_mesh::{RefCell, RefCellRegistry};
use fem_pxf::{DType, PxfBuilder, PxfObject};
use fem_schema::ErrorObject;
use fem_space::{BasisTable, Element, ElementSpec, LocalFunctionals, MapKind, Perms};
use serde_json::{Value, json};

use crate::abi::{RawBuf, RawData, T2Handle};
use crate::handle::NoCallbacks;
use crate::host::{CallSpec, Host, InstanceId};

pub(crate) fn space_err(e: ErrorObject) -> fem_space::SpaceError {
    // What the module itself said, not that it failed.
    let mut said = &e;
    while let Some(c) = said.cause.as_deref() {
        said = c;
    }
    let code = said.code.as_str();
    let mut known = fem_ids::ERRORS.iter().map(|c| c.code);
    let code = known.find(|c| c.as_str() == code);
    fem_space::SpaceError::Module {
        code: code.unwrap_or(codes::HOST_MODULE_ERROR),
        module: e.module.unwrap_or_else(|| "a module".into()),
        msg: e.message,
    }
}

// Module failures inside a kernel batch: fem-assembly reports them as
// assembly.kernel with this text.
fn form_err(e: ErrorObject) -> fem_form::FormError {
    fem_form::FormError::Unsupported(format!("{}: {}", e.code.as_str(), e.message))
}

// ------------------------------------------------------------ Element

/// An element/1 module as an [`Element`].
///
/// Local dofs are in the order of pxf-1 (D-158), the one of the kernel's own
/// elements and of the mesh nodes; what a module with another order gives is
/// put into it here, once, before the kernel or another module sees it.
/// Orientation: edge dofs reverse on a flipped edge; faces may carry at
/// most one dof each, since element/1.0 has no way to give face
/// permutations.
pub struct ModuleElement {
    host: Arc<Host>,
    instance: InstanceId,
    spec: ElementSpec,
    refcell: Arc<RefCell>,
    ndofs: usize,
    entity: [Vec<Vec<u16>>; 4],
    /// Number in pxf-1 of each dof of the module's own order, when that is
    /// another one.
    to_pxf1: Option<Vec<usize>>,
    flipped: Vec<Vec<u16>>,
    /// The dofs of every face for every orientation, when there are several.
    faces: Perms,
    functionals: Option<LocalFunctionals>,
    block: usize,
    /// Tables by (derivatives, points): assembly asks for the same few
    /// point sets block after block.
    tables: Mutex<HashMap<(u8, Vec<u64>), BasisTable>>,
}

impl std::fmt::Debug for ModuleElement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModuleElement")
            .field("instance", &self.instance)
            .field("spec", &self.spec)
            .finish()
    }
}

fn map_kind(s: &str) -> MapKind {
    match s {
        "covariant_piola" => MapKind::CovariantPiola,
        "contravariant_piola" => MapKind::ContravariantPiola,
        "double_covariant_piola" => MapKind::DoubleCovariantPiola,
        "double_contravariant_piola" => MapKind::DoubleContravariantPiola,
        _ => MapKind::Identity,
    }
}

/// The dofs of every face of a 3D cell for every orientation code (D-024):
/// what the module gives, or the order of their points.
fn face_perms(
    cell: &RefCell,
    spec: &PxfObject,
    entity: &[Vec<Vec<u16>>; 4],
    nodal: Option<&LocalFunctionals>,
) -> Result<Perms, String> {
    let Some(a) = spec.get("face_perms") else {
        let n = entity[2][0].len();
        let at = nodal.ok_or_else(|| {
            format!("{n} dofs per face need their points (ref_dof_points) or their order for every orientation of the face (face_perms)")
        })?;
        let mut all = fem_space::nodal_perms(cell, &at.points, entity);
        all.retain(|k, _| k.0 == 2);
        return Ok(all);
    };
    let v: Vec<i32> = a.to_vec().map_err(|e| e.to_string())?;
    let k = entity[2][0].len();
    if a.shape() != [entity[2].len(), 8, k] {
        let want = [entity[2].len(), 8, k];
        return Err(format!(
            "face_perms has the shape {:?}, not {want:?}",
            a.shape()
        ));
    }
    let mut out = Perms::new();
    for (f, own) in entity[2].iter().enumerate() {
        for code in 0..2 * cell.sub_entities(2)[f].len() {
            let row = &v[(f * 8 + code) * k..][..k];
            let mut seen = row.to_vec();
            seen.sort_unstable();
            if !seen.iter().copied().eq(0..k as i32) {
                return Err(format!(
                    "face_perms of face {f} and code {code}, {row:?}, is no order of its {k} dofs"
                ));
            }
            let dofs = row.iter().map(|&j| own[j as usize]).collect();
            out.insert((2, f, code as u8), dofs);
        }
    }
    Ok(out)
}

/// The dofs on every vertex, edge, face and inside of the cell, in pxf-1:
/// where an element has as many as a Lagrange element, those of its nodes;
/// else entity by entity. And how many there are.
fn entity_order(
    cell: &RefCell,
    per: [usize; 4],
    faces: Option<[usize; 2]>,
) -> ([Vec<Vec<u16>>; 4], u16) {
    let dim = cell.dim as usize;
    let on = |d: usize| if d == dim { 3 } else { d };
    let mut entity: [Vec<Vec<u16>>; 4] = Default::default();
    let mut next = 0u16;
    for (d, list) in entity.iter_mut().enumerate().take(dim + 1) {
        let n = if d == dim { 1 } else { cell.count(d as u8) };
        for i in 0..n {
            let n = match faces {
                Some([tri, quad]) if d == 2 && dim == 3 => {
                    let triangle = cell.sub_entities(2)[i].len() == 3;
                    if triangle { tri } else { quad }
                }
                _ => per[on(d)],
            } as u16;
            list.push((next..next + n).collect());
            next += n;
        }
    }
    let order = per[on(1)] + 1;
    let nodal = (per[0] == 1)
        .then(|| cell.layout(order.min(255) as u8))
        .flatten();
    if let Some(l) = nodal {
        let alike = (0..=dim).all(|d| {
            let counts = |v: &Vec<Vec<u16>>| v.iter().map(Vec::len).collect::<Vec<_>>();
            counts(&entity[d])
                == l.entity_nodes[d]
                    .iter()
                    .map(|e| e.len())
                    .collect::<Vec<_>>()
        });
        if alike {
            for (d, list) in entity.iter_mut().enumerate().take(dim + 1) {
                *list = l.entity_nodes[d].iter().map(|e| e.to_vec()).collect();
            }
        }
    }
    (entity, next)
}

/// `to_pxf1` of a spec: every dof once.
fn own_order(spec: &PxfObject, n: usize) -> Result<Option<Vec<usize>>, String> {
    let Some(a) = spec.get("to_pxf1") else {
        return Ok(None);
    };
    let v: Vec<i32> = a.to_vec().map_err(|e| e.to_string())?;
    let mut seen = v.clone();
    seen.sort_unstable();
    if !seen.iter().copied().eq(0..n as i32) {
        return Err(format!(
            "to_pxf1 {v:?} is no order of the {n} dofs: it has each number from 0 to {} once",
            n.saturating_sub(1)
        ));
    }
    let same = v.iter().copied().eq(0..n as i32);
    Ok((!same).then(|| v.iter().map(|&i| i as usize).collect()))
}

/// Rows of `width` numbers per dof, `n` dofs at a time, from the module's
/// order to pxf-1.
fn into_pxf1(to: &[usize], width: usize, v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; v.len()];
    let block = to.len() * width;
    for (o, v) in out.chunks_exact_mut(block).zip(v.chunks_exact(block)) {
        for (row, &i) in v.chunks_exact(width).zip(to) {
            o[i * width..][..width].copy_from_slice(row);
        }
    }
    out
}

impl ModuleElement {
    /// Calls `describe` for one cell type and order, and lays out the
    /// local dofs.
    pub fn new(
        host: Arc<Host>,
        instance: InstanceId,
        refcell: Arc<RefCell>,
        order: u8,
    ) -> Result<ModuleElement, ErrorObject> {
        // A module that does not list a registered cell can still have an
        // element for the built-in cell it is another name for (D-042).
        let known = host.instance(instance);
        let known = known.as_ref().and_then(|i| i.capability("cell_types"));
        let known = known.and_then(Value::as_array).cloned().unwrap_or_default();
        let lists = |name: &str| known.iter().any(|k| k == name);
        let mut order_kept = refcell
            .like
            .iter()
            .flat_map(|l| l.vertices.iter().enumerate());
        let asked = match lists(refcell.shape())
            && !lists(&refcell.name)
            && order_kept.all(|(i, v)| i == *v as usize)
        {
            true => refcell.shape().to_string(),
            false => refcell.name.clone(),
        };
        let out = host.call(
            instance,
            CallSpec::run("describe")
                .param("cell_type", json!(asked))
                .param("order", json!(order))
                .output("spec", "ElementSpec"),
        )?;
        let obj = out
            .output("spec")
            .cloned()
            .ok_or_else(|| ErrorObject::new(codes::HOST_PORT_TYPE, "describe returned no spec"))?;
        let m = obj.meta();
        let dpe = &m["dofs_per_entity"];
        let count = |v: &Value| v.as_u64().unwrap_or(0) as usize;
        let on = &dpe["face"];
        let faces = on
            .is_object()
            .then(|| [count(&on["tri"]), count(&on["quad"])]);
        let per = [
            count(&dpe["vertex"]),
            count(&dpe["edge"]),
            faces.map_or(count(on), |[tri, quad]| tri.max(quad)),
            count(&dpe["cell"]),
        ];
        let cell_type = m["cell_type"].as_str().unwrap_or_default().to_string();
        let reg = RefCellRegistry::builtin();
        let named = reg
            .resolve(&cell_type)
            .map(|(id, ..)| reg.get(id).name.clone());
        if cell_type != asked && named.is_ok_and(|n| n != asked) {
            let m = format!("describe: the element is on {cell_type}, asked for {asked}");
            return Err(ErrorObject::new(codes::HOST_PORT_TYPE, m));
        }
        if m["order"].as_u64() != Some(order.into()) {
            let m = format!(
                "describe: the element has order {}, asked for order {order} on {asked}",
                m["order"]
            );
            let hint = "in the module, answer with the order of the call, or refuse it with the code element.unsupported_degree; max_order in [capabilities] says how high it goes";
            return Err(ErrorObject::new(codes::HOST_PORT_TYPE, m).with_hint(hint));
        }
        let dim = refcell.dim as usize;
        let spec = ElementSpec {
            family: m["family"].as_str().unwrap_or_default().to_string(),
            order,
            highest_degree: m["highest_degree"].as_u64().map(|n| n.min(100) as u8),
            cell_type,
            value_shape: m["value_shape"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_u64)
                        .map(|x| x as usize)
                        .collect()
                })
                .unwrap_or_default(),
            dofs_per_entity: per,
            faces,
            continuity: m["continuity"].as_str().unwrap_or("H1").to_string(),
            mapping: map_kind(m["mapping"].as_str().unwrap_or("identity")),
        };
        let (entity, next) = entity_order(&refcell, per, faces);
        let wrong = |m: String| {
            let id = host.instance(instance).map(|i| i.record.id.to_string());
            ErrorObject::new(codes::HOST_PORT_TYPE, format!("describe: {m}"))
                .with_module(id.unwrap_or_default())
        };
        let to_pxf1 = own_order(&obj, next.into()).map_err(wrong)?;
        let flipped = entity[1]
            .iter()
            .map(|v| v.iter().rev().copied().collect())
            .collect();
        // Nodal elements give the point of each dof (spec ElementSpec).
        let functionals = match obj.get("ref_dof_points") {
            None => None,
            Some(a) => {
                let v: Vec<f64> = a
                    .to_vec()
                    .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
                if v.len() != next as usize * dim {
                    return Err(ErrorObject::new(
                        codes::HOST_PORT_TYPE,
                        format!(
                            "describe: {} numbers for the points of {next} dofs",
                            v.len()
                        ),
                    ));
                }
                let v = match &to_pxf1 {
                    Some(to) => into_pxf1(to, dim.max(1), &v),
                    None => v,
                };
                let points: Vec<[f64; 3]> = v
                    .chunks_exact(dim.max(1))
                    .map(|p| {
                        let mut x = [0.0; 3];
                        x[..dim].copy_from_slice(p);
                        x
                    })
                    .collect();
                // A module with another order that does not say so.
                for (own, at) in entity[0].iter().zip(&refcell.vertices) {
                    let [i] = own[..] else { continue };
                    let x = &points[usize::from(i)];
                    if (0..dim).any(|a| (x[a] - at[a]).abs() > 1e-6) {
                        let m = format!(
                            "dof {i} on {} is the one of the corner {:?}, but its point is {:?}",
                            refcell.name,
                            &at[..dim],
                            &x[..dim]
                        );
                        return Err(wrong(m).with_hint(
                            "the dofs are in the order pxf-1, which the page Element of the guide shows; an element with another order gives to_pxf1 in its spec",
                        ));
                    }
                }
                Some(LocalFunctionals { points })
            }
        };
        let faces = match dim >= 3 && per[2] > 1 {
            true => face_perms(&refcell, &obj, &entity, functionals.as_ref()).map_err(wrong)?,
            false => Perms::new(),
        };
        Ok(ModuleElement {
            functionals,
            faces,
            block: 1,
            tables: Mutex::default(),
            host,
            instance,
            spec,
            refcell,
            ndofs: next as usize,
            entity,
            to_pxf1,
            flipped,
        })
    }
}

impl ModuleElement {
    /// The same element with `block` interleaved copies (a vector field
    /// from a scalar basis, D-083).
    pub fn blocked(mut self, block: usize) -> ModuleElement {
        self.block = block.max(1);
        self
    }

    fn call_tabulate(&self, pts: &[[f64; 3]], nderiv: u8) -> fem_space::Result<BasisTable> {
        let dim = self.refcell.dim as usize;
        let flat: Vec<f64> = pts.iter().flat_map(|p| p[..dim].iter().copied()).collect();
        let points = array(
            &self.host.allocator_for(self.instance),
            &[pts.len(), dim],
            &flat,
        )
        .map_err(space_err)?;
        let spec = CallSpec::run("tabulate")
            .param("cell_type", json!(self.spec.cell_type))
            .param("order", json!(self.spec.order))
            .param("nderiv", json!(nderiv))
            .input("points", Arc::new(points))
            .output("table", "BasisTable");
        let res = self.host.call_in_turn(self.instance, spec);
        let res = res.map_err(space_err)?;
        let t = res.output("table").ok_or_else(|| {
            space_err(ErrorObject::new(
                codes::HOST_PORT_TYPE,
                "tabulate returned no table",
            ))
        })?;
        let read = |a: &fem_pxf::PxfArray| -> fem_space::Result<Vec<f64>> {
            a.to_vec()
                .map_err(|e| space_err(ErrorObject::new(e.code(), e.to_string())))
        };
        let values = read(
            t.array("values")
                .map_err(|e| space_err(ErrorObject::new(e.code(), e.to_string())))?,
        )?;
        let derivs = match t.get("derivs") {
            Some(a) if nderiv > 0 => read(a)?,
            _ => vec![],
        };
        let ncomp = self.spec.value_shape.iter().product::<usize>().max(1);
        let want = pts.len() * self.ndofs * ncomp;
        if values.len() != want || (nderiv > 0 && derivs.len() != want * dim) {
            return Err(space_err(ErrorObject::new(
                codes::HOST_PORT_TYPE,
                format!(
                    "tabulate: {} values / {} derivatives for {} points x {} dofs",
                    values.len(),
                    derivs.len(),
                    pts.len(),
                    self.ndofs
                ),
            )));
        }
        let (values, derivs) = match &self.to_pxf1 {
            Some(to) => (
                into_pxf1(to, ncomp, &values),
                into_pxf1(to, dim * ncomp, &derivs),
            ),
            None => (values, derivs),
        };
        Ok(BasisTable {
            npts: pts.len(),
            ndofs: self.ndofs,
            dim,
            ncomp,
            nderiv: nderiv.min(1),
            values,
            derivs,
            hess: vec![],
        })
    }
}

impl ModuleElement {
    /// Whether the module has an `evaluate` of its own.
    fn has_evaluate(&self) -> bool {
        let i = self.host.instance(self.instance);
        i.is_some_and(|i| i.capability("evaluate") == Some(&true.into()))
    }
}

impl Element for ModuleElement {
    fn spec(&self) -> &ElementSpec {
        &self.spec
    }

    fn refcell(&self) -> &Arc<RefCell> {
        &self.refcell
    }

    fn ndofs(&self) -> usize {
        self.ndofs
    }

    fn block_size(&self) -> usize {
        self.block
    }

    fn entity_dofs(&self, dim: u8, entity: usize) -> &[u16] {
        let d = if dim == self.refcell.dim {
            3
        } else {
            dim as usize
        };
        let d = if d == 3 { self.refcell.dim as usize } else { d };
        self.entity[d].get(entity).map_or(&[], Vec::as_slice)
    }

    fn entity_perm(&self, dim: u8, entity: usize, code: u8) -> &[u16] {
        if dim == 1 && code & 1 == 1 {
            return self.flipped.get(entity).map_or(&[], Vec::as_slice);
        }
        match self.faces.get(&(dim, entity, code)) {
            Some(p) => p,
            None => self.entity_dofs(dim, entity),
        }
    }

    fn tabulate(
        &self,
        pts: &[[f64; 3]],
        nderiv: u8,
        out: &mut BasisTable,
    ) -> fem_space::Result<()> {
        let key = (
            nderiv,
            pts.iter()
                .flatten()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
        );
        let mut tables = self.tables.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = tables.get(&key) {
            out.clone_from(t);
            return Ok(());
        }
        *out = self.call_tabulate(pts, nderiv)?;
        tables.insert(key, out.clone());
        Ok(())
    }

    fn tabulate_once(
        &self,
        pts: &[[f64; 3]],
        nderiv: u8,
        out: &mut BasisTable,
    ) -> fem_space::Result<()> {
        *out = self.call_tabulate(pts, nderiv)?;
        Ok(())
    }

    fn evaluates(&self) -> bool {
        self.has_evaluate()
    }

    fn evaluate(&self, dofs: &[f64], pts: &[[f64; 3]]) -> fem_space::Result<Option<Vec<f64>>> {
        if !self.has_evaluate() {
            return Ok(None);
        }
        let dim = self.refcell.dim as usize;
        let n = dofs.len() / self.ndofs.max(1);
        let own: Option<Vec<f64>> = self.to_pxf1.as_ref().map(|to| {
            let each = dofs.chunks_exact(to.len());
            each.flat_map(|u| to.iter().map(|&i| u[i])).collect()
        });
        let dofs = own.as_deref().unwrap_or(dofs);
        let flat: Vec<f64> = pts.iter().flat_map(|p| p[..dim].iter().copied()).collect();
        let a = self.host.allocator_for(self.instance);
        let given = |shape: &[usize], v: &[f64]| array(&a, shape, v).map_err(space_err);
        let spec = CallSpec::run("evaluate")
            .param("cell_type", json!(self.spec.cell_type))
            .param("order", json!(self.spec.order))
            .input("dofs", Arc::new(given(&[n, self.ndofs], dofs)?))
            .input("points", Arc::new(given(&[pts.len(), dim], &flat)?))
            .output("values", "Array");
        let res = self.host.call_in_turn(self.instance, spec);
        let res = res.map_err(space_err)?;
        let wrong = |m: String| space_err(ErrorObject::new(codes::HOST_PORT_TYPE, m));
        let values = res.output("values");
        let values = values.ok_or_else(|| wrong("evaluate returned no values".into()))?;
        let read = |e: fem_pxf::PxfError| space_err(ErrorObject::new(e.code(), e.to_string()));
        let v: Vec<f64> = values
            .array("values")
            .and_then(|a| a.to_vec())
            .map_err(read)?;
        if v.len() != n * pts.len() {
            return Err(wrong(format!(
                "evaluate: {} values for {n} functions at {} points",
                v.len(),
                pts.len()
            )));
        }
        Ok(Some(v))
    }

    fn functionals(&self) -> Option<&LocalFunctionals> {
        self.functionals.as_ref()
    }
}

/// `ElementSpec/1.0` of an element, with its dof points when it has some.
pub fn element_spec(
    alloc: &fem_shm::Allocator,
    e: &dyn Element,
) -> Result<PxfObject, fem_pxf::PxfError> {
    let mut b = PxfBuilder::of::<fem_pxf::types::ElementSpec>(alloc, e.spec().to_json());
    if let Some(f) = e.functionals() {
        let dim = e.refcell().dim as usize;
        let flat: Vec<f64> = f.points.iter().flat_map(|p| p[..dim].to_vec()).collect();
        let shape = [f.points.len(), dim];
        let s = b.array(
            "ref_dof_points",
            DType::F64,
            &shape,
            Some(fem_units::Unit::ONE),
        )?;
        b.fill_from(s, &flat)?;
    }
    b.finish()
}

// ------------------------------------------------------------ LocalKernel

/// A T2 kernel library as a [`fem_form::LocalKernel`] (D-030).
///
/// Protocol: method `kernel.eval`, params `{n_cells, n_qp, gdim, dim, out,
/// len, time, basis: [{ndofs, block, dim}], test, trial}`; buffers
/// `qweights`, `basis<i>.values`, `basis<i>.derivs`, `geom.x`, `geom.detj`,
/// `geom.jinv`, `coef<i>.values`, `coef<i>.grads` (read-only) and `out`
/// (written, overwritten). On facets also `geom.normal`; with `h` in the
/// form `geom.h`; on interior facets the same names with `minus.` in front
/// for the other side. A kernel that writes a qp_state field (D-041) also
/// gets the buffer `qp_state` (the values before, to overwrite) with its
/// size per point in the params, when the kernel wants the new values.
pub struct CompiledKernel {
    module: ModuleId,
    library: PathBuf,
    needs: fem_form::KernelNeeds,
    /// Opened tables no thread is using. A table takes one call at a time
    /// (D-087), so every thread that evaluates at once has its own.
    idle: Mutex<Vec<T2Handle>>,
}

impl std::fmt::Debug for CompiledKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledKernel")
            .field("library", &self.library)
            .finish()
    }
}

/// The buffers of one side of a batch, with their names.
fn side_buffers<'a>(
    prefix: &str,
    basis: &[fem_form::BasisView<'a>],
    jinv: &'a [f64],
    coeffs: &[fem_form::CoefView<'a>],
    h: &'a [f64],
) -> Vec<(String, &'a [f64])> {
    let mut v = Vec::new();
    for (i, b) in basis.iter().enumerate() {
        v.push((format!("{prefix}basis{i}.values"), b.values));
        v.push((format!("{prefix}basis{i}.derivs"), b.derivs));
    }
    v.push((format!("{prefix}geom.jinv"), jinv));
    v.push((format!("{prefix}geom.h"), h));
    for (i, c) in coeffs.iter().enumerate() {
        v.push((format!("{prefix}coef{i}.values"), c.values));
        v.push((format!("{prefix}coef{i}.grads"), c.grads));
    }
    v
}

impl CompiledKernel {
    /// Opens the library `module` made and checks it against `reference`
    /// on `sample` (relative tolerance `rtol`). A kernel that disagrees is
    /// rejected with `form.kernel_mismatch`, citing the worst entry.
    pub fn open(
        module: ModuleId,
        library: &Path,
        reference: &dyn fem_form::LocalKernel,
        sample: &fem_form::CellBatch<'_>,
        rtol: f64,
    ) -> Result<CompiledKernel, ErrorObject> {
        let k = CompiledKernel {
            module: module.clone(),
            library: library.to_path_buf(),
            needs: reference.needs().clone(),
            idle: Mutex::default(),
        };
        let first = k.another()?;
        k.idle.lock().unwrap_or_else(|e| e.into_inner()).push(first);
        fem_form::crosscheck(reference, &k, sample, rtol).map_err(|e| {
            ErrorObject::new(
                codes::FORM_KERNEL_MISMATCH,
                format!("{module} disagrees with the reference evaluator: {e}"),
            )
            .with_module(module.as_str())
            .with_hint("the compiled kernel is not used; the reference evaluator stays in place")
        })?;
        Ok(k)
    }

    /// The kernel also writes a qp_state field.
    pub fn with_state(mut self, state: fem_form::QpNeed) -> CompiledKernel {
        self.needs.qp_state = Some(state);
        self
    }

    fn another(&self) -> Result<T2Handle, ErrorObject> {
        T2Handle::load(self.module.clone(), &self.library, "fem_module_open_v1")
    }
}

impl fem_form::LocalKernel for CompiledKernel {
    fn needs(&self) -> &fem_form::KernelNeeds {
        &self.needs
    }

    fn eval(
        &self,
        b: &fem_form::CellBatch<'_>,
        out: fem_form::LocalOut<'_>,
    ) -> fem_form::Result<()> {
        let (kind, out) = match out {
            fem_form::LocalOut::Matrix(o) => ("matrix", o),
            fem_form::LocalOut::Vector(o) => ("vector", o),
            fem_form::LocalOut::Scalar(o) => ("scalar", o),
        };
        let mut list = vec![
            ("qweights".to_string(), b.qweights),
            ("geom.x".to_string(), b.geom.x),
            ("geom.detj".to_string(), b.geom.detj),
            ("geom.normal".to_string(), b.geom.normal),
        ];
        list.extend(side_buffers("", b.basis, b.geom.jinv, b.coeffs, b.geom.h));
        if let Some(m) = &b.minus {
            list.extend(side_buffers("minus.", m.basis, m.jinv, m.coeffs, m.h));
        }
        let len = out.len();
        let mut bufs: Vec<RawBuf<'_>> = list
            .iter()
            .map(|(name, data)| RawBuf {
                name,
                data: RawData::Read(data),
            })
            .collect();
        bufs.push(RawBuf {
            name: "out",
            data: RawData::Write(out),
        });
        let mut state = b.qp_state.map(|s| s.to_vec());
        if let Some(s) = &mut state {
            bufs.push(RawBuf {
                name: "qp_state",
                data: RawData::Write(s),
            });
        }
        let mut params = json!({
            "n_cells": b.n_cells,
            "n_qp": b.n_qp,
            "gdim": b.geom.gdim,
            "dim": b.geom.dim,
            "out": kind,
            "len": len,
            "time": b.time,
            "basis": b.basis.iter().map(|x| json!({"ndofs": x.ndofs, "block": x.block, "dim": x.dim})).collect::<Vec<_>>(),
            "test": self.needs.test,
            "trial": self.needs.trial,
        });
        if let Some(s) = &b.qp_state {
            params["qp_state"] = json!(s.size);
        }
        let idle = || self.idle.lock().unwrap_or_else(|e| e.into_inner());
        let free = idle().pop();
        let t2 = match free {
            Some(t) => t,
            None => self.another().map_err(form_err)?,
        };
        let done = t2.call_raw("kernel.eval", &params, &mut bufs, &mut NoCallbacks);
        idle().push(t2);
        done.map_err(form_err)?;
        if let (Some(new), Some(s)) = (state, &b.qp_state) {
            s.values.iter().zip(new).for_each(|(to, v)| to.set(v));
        }
        Ok(())
    }
}

// ------------------------------------------------------------ OpEval

/// A module operator for the reference evaluator (D-032): one call of
/// its `eval_service` per batch with params `n`, `sizes` and input
/// `args`, a Vector holding every argument's `n * size` values one
/// argument after the other; the reply's `ref` is a Vector of
/// `n * result size` values.
pub struct ModuleOperator {
    alloc: fem_shm::Allocator,
    host: Arc<Host>,
    service: String,
}

impl std::fmt::Debug for ModuleOperator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModuleOperator")
            .field("service", &self.service)
            .finish()
    }
}

impl ModuleOperator {
    /// The operator `name` as a module of `host` declares it in
    /// `[[provides.operator]]`. `form.unsupported` when it has no
    /// `eval_service`.
    pub fn new(host: Arc<Host>, name: &str) -> Result<ModuleOperator, ErrorObject> {
        let (service, shared) = eval_service(&host, name)?;
        let alloc = host.allocator().placed(shared);
        Ok(ModuleOperator {
            host,
            service,
            alloc,
        })
    }
}

/// The service that evaluates the operator `name` (its full name), and
/// whether a process serves it, which needs its input in shared memory.
fn eval_service(host: &Host, name: &str) -> Result<(String, bool), ErrorObject> {
    for m in host.registry().modules() {
        let Some(op) = m.operators().find(|o| o.name == name) else {
            continue;
        };
        let Some(svc) = op.entry.eval_service.as_ref() else {
            return Err(ErrorObject::new(
                codes::FORM_UNSUPPORTED,
                format!("operator {name} of {} has no eval_service", m.label()),
            )
            .with_module(m.id.as_str()));
        };
        let process = host.planned_tier(m) == Some(crate::Tier::T1);
        return Ok((svc.to_string(), process));
    }
    Err(ErrorObject::new(
        codes::FORM_UNSUPPORTED,
        format!("no installed module provides operator {name}"),
    ))
}

/// What an operator of the class `time` is at a time (D-139): its value is
/// `memory + weight * u`.
#[derive(Clone, Debug)]
pub struct TimeValue {
    /// What the state now counts.
    pub weight: f64,
    /// The part of the states before: a number per dof of the field, or
    /// none for 0.
    pub memory: Option<Vec<f64>>,
}

/// Asks the operator `name` of the class `time` for its value: one call of its
/// `eval_service` with params `t`, `history` (a handle that core.history
/// services read), `n` (dofs of the field) and `args`. The reply has
/// `weight` and, unless there is no memory, `ref`: a Vector.
pub fn time_value(
    host: &Host,
    name: &str,
    t: f64,
    history: &str,
    n: usize,
    args: &[f64],
) -> Result<TimeValue, ErrorObject> {
    let params = json!({"t": t, "history": history, "n": n, "args": args});
    let (service, _) = eval_service(host, name)?;
    let bad = |m: String| ErrorObject::new(codes::HOST_PORT_TYPE, format!("{service} {m}"));
    let (v, outs) = host.call_service(&service, params)?;
    let weight = v.get("weight").and_then(Value::as_f64);
    let weight = weight.filter(|w| w.is_finite());
    let weight = weight.ok_or_else(|| bad(format!("returned no finite weight, but {v}")))?;
    let memory = match v.get("ref").and_then(Value::as_str) {
        None => None,
        Some(id) => {
            let o = outs.iter().find(|(k, _)| k == id);
            let (_, o) = o.ok_or_else(|| bad(format!("returned no object {id}")))?;
            let err = |e: fem_pxf::PxfError| ErrorObject::new(e.code(), e.to_string());
            let x: Vec<f64> = o.array("values").and_then(|a| a.to_vec()).map_err(err)?;
            if x.len() != n {
                let m = format!("returned {} values for {n} dofs", x.len());
                return Err(bad(m));
            }
            if let Some(i) = x.iter().position(|v| !v.is_finite()) {
                return Err(bad(format!("returned {} at dof {i}", x[i])));
            }
            Some(x)
        }
    };
    Ok(TimeValue { weight, memory })
}

/// A dimensionless `Array` of numbers.
pub fn array(
    alloc: &fem_shm::Allocator,
    shape: &[usize],
    values: &[f64],
) -> Result<PxfObject, ErrorObject> {
    let err = |e: fem_pxf::PxfError| ErrorObject::new(e.code(), e.to_string());
    let mut b = PxfBuilder::of::<fem_pxf::types::Array>(alloc, json!({}));
    let s = b
        .array("values", DType::F64, shape, Some(fem_units::Unit::ONE))
        .map_err(err)?;
    b.fill_from(s, values).map_err(err)?;
    b.finish().map_err(err)
}

/// A Vector of plain numbers.
pub fn vector(alloc: &fem_shm::Allocator, values: &[f64]) -> Result<PxfObject, ErrorObject> {
    let mut b = PxfBuilder::of::<fem_pxf::types::Vector>(alloc, json!({}));
    let s = b
        .array(
            "values",
            DType::F64,
            &[values.len()],
            Some(fem_units::Unit::ONE),
        )
        .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
    b.fill_from(s, values)
        .map_err(|e| ErrorObject::new(e.code(), e.to_string()))?;
    b.finish()
        .map_err(|e| ErrorObject::new(e.code(), e.to_string()))
}

impl fem_form::OpEval for ModuleOperator {
    fn eval(&self, n: usize, args: &[&[f64]], out: &mut [f64]) -> fem_form::Result<()> {
        // One Vector with the arguments one after the other: `sizes[k]`
        // values per point for argument k.
        let sizes: Vec<usize> = args
            .iter()
            .map(|a| a.len().checked_div(n).unwrap_or(0))
            .collect();
        // Written once, where the module reads it.
        let err = |e: fem_pxf::PxfError| fem_form::FormError::Unsupported(e.to_string());
        let mut b = PxfBuilder::of::<fem_pxf::types::Vector>(&self.alloc, json!({}));
        let all = args.iter().map(|a| a.len()).sum();
        let slot = b.array("values", DType::F64, &[all], Some(fem_units::Unit::ONE));
        let fill = |mut to: &mut [f64]| {
            for a in args {
                let (own, rest) = to.split_at_mut(a.len());
                own.copy_from_slice(a);
                to = rest;
            }
        };
        b.fill(slot.map_err(err)?, fill).map_err(err)?;
        let obj = Arc::new(b.finish().map_err(err)?);
        let (v, outs) = self
            .host
            .call_service_with(
                &self.service,
                json!({"n": n, "sizes": sizes, "args": "obj:1"}),
                vec![obj],
            )
            .map_err(form_err)?;
        let id = v.get("ref").and_then(Value::as_str).unwrap_or_default();
        let obj = outs
            .iter()
            .find(|(k, _)| k == id)
            .map(|(_, o)| o.clone())
            .ok_or_else(|| {
                fem_form::FormError::Unsupported(format!("{} returned no Vector", self.service))
            })?;
        let vals = obj.array("values").and_then(|a| a.read()).map_err(err)?;
        let vals: &[f64] = vals.as_slice().map_err(err)?;
        if vals.len() != out.len() {
            return Err(fem_form::FormError::Unsupported(format!(
                "{} returned {} values, expected {}",
                self.service,
                vals.len(),
                out.len()
            )));
        }
        out.copy_from_slice(vals);
        Ok(())
    }
}
